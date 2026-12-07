"""Инструменты MCP для чтения и публикации в Толк.Чатах."""

import asyncio
import logging
import os
import re
import sqlite3
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, suppress
from hashlib import sha256
from pathlib import Path
from typing import Annotated, TypedDict
from urllib.parse import quote

import httpx2
from fastmcp import FastMCP
from fastmcp.exceptions import ToolError
from mcp_types import ToolAnnotations
from pydantic import Field, StringConstraints, TypeAdapter, ValidationError

from chat_api import CHAT_API_URL, POLL_TIMEOUT, ChatApi, ChatApiError, MessageFormat
from chat_archive import USER_ID_PATTERN, ChatArchive, ChatMessage, ChatRoom

logger = logging.getLogger(__name__)

RoomId = Annotated[str, Field(min_length=1, description="Идентификатор комнаты в Толк.Чатах.")]
Limit = Annotated[int, Field(ge=1, le=100)]
Offset = Annotated[int, Field(ge=0)]
UserId = Annotated[str, Field(pattern=USER_ID_PATTERN)]
ConfiguredRoomId = Annotated[str, Field(pattern=r"^![^:\s]+:[^\s]+$")]
RoomName = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
CONFIGURED_ROOMS = TypeAdapter(dict[ConfiguredRoomId, RoomName])


class ChatRoomInfo(TypedDict):
    room_id: str
    name: str | None
    last_seen_ms: int | None


class ChatMention(TypedDict):
    user_id: str
    display_name: str
    last_seen_ms: int
    markdown_tag: str


class ChatBot:
    def __init__(
        self,
        api: ChatApi,
        archive: ChatArchive,
        space_url: httpx2.URL,
        *,
        configured_rooms: dict[str, str] | None = None,
    ):
        self.api = api
        self.archive = archive
        self.space_url = str(space_url).rstrip("/")
        self.configured_rooms = dict(configured_rooms or {})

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
        def list_rooms() -> list[ChatRoomInfo]:
            """Показать комнаты из архива и конфигурации. Это локальный список, данные о членстве не проверяются."""
            rooms: list[ChatRoomInfo] = [
                {
                    "room_id": room.room_id,
                    "name": room.name or self.configured_rooms.get(room.room_id),
                    "last_seen_ms": room.last_seen_ms,
                }
                for room in self.archive.list_rooms()
            ]
            observed = {room["room_id"] for room in rooms}
            rooms.extend(
                {"room_id": room_id, "name": name, "last_seen_ms": None}
                for room_id, name in self.configured_rooms.items()
                if room_id not in observed
            )
            return rooms

        @server.tool(name="Chats_FindParticipants", annotations=read_only)
        def find_participants(
            room_id: RoomId, query: Annotated[str, Field(min_length=1)], limit: Limit = 10
        ) -> list[ChatMention]:
            """Найти по имени авторов событий комнаты и получить GFM-теги для упоминания."""
            if not query.strip():
                raise ToolError("Введите имя или часть имени участника.")
            mentions: list[ChatMention] = []
            for participant in self.archive.find_participants(room_id, query, limit):
                label = re.sub(r"([\\\[\]*_\x60~<>!&])", r"\\\1", participant.display_name)
                user_path = quote(participant.user_id, safe="@:")
                profile_url = f"{self.space_url}/app/messenger/#/user/{user_path}"
                mentions.append({
                    "user_id": participant.user_id,
                    "display_name": participant.display_name,
                    "last_seen_ms": participant.last_seen_ms,
                    "markdown_tag": f"[@{label}]({profile_url})",
                })
            return mentions

        @server.tool(name="Chats_ReadMessages", annotations=read_only)
        def read_messages(
            room_id: RoomId,
            query: str | None = None,
            limit: Limit = 20,
            offset: Offset = 0,
            before_event_id: Annotated[
                str, Field(min_length=1, description="event_id последнего сообщения предыдущей страницы.")
            ] | None = None,
        ) -> list[ChatMessage]:
            """Читать локальный архив текстов комнаты от новых к старым. Для обхода передавай before_event_id."""
            if offset and before_event_id is not None:
                raise ToolError("Для пагинации укажите либо before_event_id, либо offset.")
            try:
                return self.archive.read_messages(
                    room_id, query, limit, offset, before_event_id=before_event_id
                )
            except ValueError as error:
                raise ToolError(str(error)) from None

        @server.tool(name="Chats_ReadThread", annotations=read_only)
        async def read_thread(
            room_id: RoomId,
            thread_id: Annotated[str, Field(min_length=1)],
            limit: Limit = 20,
            offset: Offset = 0,
            include_root: bool = False,
        ) -> list[ChatMessage]:
            """Прочитать страницу ответов обсуждения. include_root добавляет корневое сообщение."""
            try:
                events = await self.api.get_thread_messages(
                    room_id, thread_id, limit, offset, include_root=include_root
                )
            except ChatApiError as error:
                raise ToolError(str(error)) from None
            messages = []
            for event in events:
                room = ChatRoom.from_event(event)
                if room is not None and room.room_id == room_id:
                    message = ChatMessage.from_event(event, room)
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
            mentions: Annotated[
                list[UserId] | None, Field(description="Идентификаторы упомянутых пользователей.")
            ] = None,
        ) -> dict[str, str]:
            """Опубликовать указанный текст в канале или обсуждении по явному запросу пользователя."""
            if not message.strip():
                raise ToolError("Введите текст сообщения.")
            try:
                event_id = await self.api.send_message(
                    room_id, message, thread_id, message_format=message_format, mentions=mentions
                )
            except ChatApiError as error:
                raise ToolError(str(error)) from None
            return {"room_id": room_id, "event_id": event_id}


def read_configured_rooms() -> dict[str, str]:
    raw_rooms = os.getenv("KTALK_CHAT_ROOMS", "").strip()
    if not raw_rooms:
        return {}
    try:
        return CONFIGURED_ROOMS.validate_json(raw_rooms)
    except ValidationError:
        raise SystemExit(
            'В KTALK_CHAT_ROOMS укажите JSON-объект вида {"!room:host": "Название комнаты"}.'
        ) from None


@asynccontextmanager
async def configured_chat_bot(
    project_dir: Path, space_url: httpx2.URL
) -> AsyncIterator[ChatBot | None]:
    token = os.getenv("KTALK_CHAT_BOT_TOKEN", "").strip()
    if not token:
        yield None
        return

    rooms = read_configured_rooms()
    cache_id = sha256(token.encode()).hexdigest()[:16]
    archive = ChatArchive(project_dir / ".chat-data" / f"{cache_id}.sqlite3")
    archive.initialize()
    async with httpx2.AsyncClient(base_url=CHAT_API_URL, timeout=30) as client:
        bot = ChatBot(ChatApi(client, token), archive, space_url, configured_rooms=rooms)
        collector = asyncio.create_task(bot.collect_updates())
        try:
            yield bot
        finally:
            collector.cancel()
            with suppress(asyncio.CancelledError):
                await collector
