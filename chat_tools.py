"""Инструменты MCP для чтения и публикации в Толк.Чатах."""

import asyncio
import logging
import os
import sqlite3
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, suppress
from hashlib import sha256
from pathlib import Path
from typing import Annotated

import httpx2
from fastmcp import FastMCP
from fastmcp.exceptions import ToolError
from mcp_types import ToolAnnotations
from pydantic import Field

from chat_api import CHAT_API_URL, POLL_TIMEOUT, ChatApi, ChatApiError, MessageFormat
from chat_archive import Channel, ChatArchive, ChatMessage

logger = logging.getLogger(__name__)

RoomId = Annotated[str, Field(min_length=1, description="Идентификатор канала в Толк.Чатах.")]
Limit = Annotated[int, Field(ge=1, le=100)]
Offset = Annotated[int, Field(ge=0)]


class ChatBot:
    def __init__(self, api: ChatApi, archive: ChatArchive):
        self.api = api
        self.archive = archive

    async def collect_updates(self) -> None:
        while True:
            try:
                with self.archive.poll_transaction() as db:
                    updates = await self.api.get_updates()
                    self.archive.save_updates(db, updates)
            except ChatApiError as error:
                logger.warning("Не удалось получить события чат-бота. %s", error)
                await asyncio.sleep(POLL_TIMEOUT)
            except sqlite3.Error as error:
                if getattr(error, "sqlite_errorcode", None) != sqlite3.SQLITE_BUSY:
                    logger.warning("Ошибка локального архива чатов (%s).", type(error).__name__)
                await asyncio.sleep(2)
            else:
                # Даём другим задачам выполнить работу и при мгновенном ответе API.
                await asyncio.sleep(0 if updates else 1)

    def register_tools(self, server: FastMCP) -> None:
        read_only = ToolAnnotations(read_only_hint=True)

        @server.tool(name="Chats_ListChannels", annotations=read_only)
        def list_channels() -> list[Channel]:
            """Показать каналы Толк.Чатов, по которым бот получил события, и их room_id."""
            return self.archive.list_channels()

        @server.tool(name="Chats_ReadMessages", annotations=read_only)
        def read_messages(
            room_id: RoomId, query: str | None = None, limit: Limit = 20, offset: Offset = 0
        ) -> list[ChatMessage]:
            """Читать полученные ботом тексты в канале, начиная с последних. query ищет по тексту."""
            return self.archive.read_messages(room_id, query, limit, offset)

        @server.tool(name="Chats_ReadThread", annotations=read_only)
        async def read_thread(
            room_id: RoomId,
            thread_id: Annotated[str, Field(min_length=1)],
            limit: Limit = 20,
            offset: Offset = 0,
        ) -> list[ChatMessage]:
            """Прочитать тексты обсуждения из API Толк.Чатов по room_id и thread_id."""
            try:
                events = await self.api.get_thread_messages(room_id, thread_id, limit, offset)
            except ChatApiError as error:
                raise ToolError(str(error)) from None
            messages = []
            for event in events:
                channel = Channel.from_event(event)
                if channel is not None and channel.room_id == room_id:
                    message = ChatMessage.from_event(event, channel)
                    if message is not None:
                        messages.append(message)
            return messages

        @server.tool(
            name="Chats_SendMessage",
            annotations=ToolAnnotations(
                read_only_hint=False, destructive_hint=False, idempotent_hint=False
            ),
        )
        async def send_message(
            room_id: RoomId,
            message: Annotated[str, Field(min_length=1, max_length=16384)],
            thread_id: Annotated[str, Field(min_length=1)] | None = None,
            message_format: Annotated[
                MessageFormat, Field(alias="format", description="Формат текста сообщения.")
            ] = "plain",
        ) -> dict[str, str]:
            """Опубликовать указанный текст в канале или обсуждении по явному запросу пользователя."""
            if not message.strip():
                raise ToolError("Введите текст сообщения.")
            try:
                event_id = await self.api.send_message(
                    room_id, message, thread_id, message_format=message_format
                )
            except ChatApiError as error:
                raise ToolError(str(error)) from None
            return {"room_id": room_id, "event_id": event_id}


@asynccontextmanager
async def configured_chat_bot(project_dir: Path) -> AsyncIterator[ChatBot | None]:
    token = os.getenv("KTALK_CHAT_BOT_TOKEN", "").strip()
    if not token:
        yield None
        return

    cache_id = sha256(token.encode()).hexdigest()[:16]
    archive = ChatArchive(project_dir / ".chat-data" / f"{cache_id}.sqlite3")
    archive.initialize()
    async with httpx2.AsyncClient(base_url=CHAT_API_URL, timeout=30) as client:
        bot = ChatBot(ChatApi(client, token), archive)
        collector = asyncio.create_task(bot.collect_updates())
        try:
            yield bot
        finally:
            collector.cancel()
            with suppress(asyncio.CancelledError):
                await collector
