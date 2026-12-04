import asyncio
import json
import sqlite3
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import httpx2
from fastmcp import Client

from chat_api import CHAT_API_URL, POLL_TIMEOUT, ChatApi
from chat_archive import ChatArchive
from chat_tools import ChatBot
from main import create_server

TOKEN = "test.bot.token"
CHANNEL = "!project:host"
THREAD = "$discussion"
SPACE_URL = httpx2.URL("https://company.ktalk.ru")
ALICE = "@alice:host"


def event(
    event_id: str,
    text: str,
    timestamp: int,
    room_id: str = CHANNEL,
    room_type: str = "msg.channel",
    *,
    sender_id: str = ALICE,
    sender_name: str = "Алиса",
) -> dict:
    return {
        "event_id": event_id,
        "type": "m.room.message",
        "message_type": "m.text",
        "body": text,
        "timestamp": timestamp,
        "room": {"room_id": room_id, "name": "Проект", "type": room_type},
        "sender": {
            "user_id": sender_id,
            "display_name": sender_name,
            "email": "alice@example.test",
        },
        "thread_id": THREAD,
    }


class ChatArchiveTests(unittest.TestCase):
    def test_persists_channel_texts_once_and_searches_case_insensitively(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "chat.sqlite3"
            archive = ChatArchive(path)
            archive.initialize()
            message = event("$1", "План на РЕЛИЗ", 100)
            with archive.poll_transaction() as db:
                archive.save_updates(db, [
                    message,
                    event("$2", "Ночное обновление", 200),
                    message,
                    event("$3", "Личное сообщение", 300, "!personal:host", "msg.dm"),
                    event("$4", "Групповой чат", 400, "!group:host", "msg.chat"),
                ])
                # Второй процесс должен ждать запись, при этом чтение доступно.
                with self.assertRaises(sqlite3.OperationalError) as error:
                    with ChatArchive(path).poll_transaction():
                        self.fail("Получена вторая блокировка записи")
                self.assertEqual(error.exception.sqlite_errorcode, sqlite3.SQLITE_BUSY)
                self.assertEqual(archive.list_channels(), [])

            reopened = ChatArchive(path)
            self.assertEqual([channel.room_id for channel in reopened.list_channels()], [CHANNEL])
            self.assertEqual([msg.event_id for msg in reopened.read_messages(CHANNEL, None, 10, 0)], [
                "$2", "$1",
            ])
            self.assertEqual([msg.event_id for msg in reopened.read_messages(CHANNEL, "релиз", 10, 0)], [
                "$1",
            ])
            self.assertEqual(reopened.read_messages("!personal:host", None, 10, 0), [])


class ChatToolsTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        archive = ChatArchive(root / "chat.sqlite3")
        archive.initialize()
        self.requests = []
        self.responses = []

        def respond(request: httpx2.Request) -> httpx2.Response:
            self.requests.append(request)
            response = self.responses.pop(0)
            if isinstance(response, int):
                return httpx2.Response(response, json={"error": f"Failed at {request.url}"})
            return httpx2.Response(200, json=response)

        chat_http = await self.enterAsyncContext(httpx2.AsyncClient(
            base_url=CHAT_API_URL, transport=httpx2.MockTransport(respond)
        ))
        talk_http = await self.enterAsyncContext(httpx2.AsyncClient(base_url=SPACE_URL))
        bot = ChatBot(ChatApi(chat_http, TOKEN), archive, SPACE_URL)
        server = create_server(talk_http, chat_bot=bot)
        self.client = await self.enterAsyncContext(Client(server, timeout=10, init_timeout=10))
        self.archive = archive

    async def test_list_and_read_cached_messages_via_mcp(self):
        with self.archive.poll_transaction() as db:
            self.archive.save_updates(db, [event("$1", "Релиз завтра", 100)])

        tools = {tool.name: tool for tool in await self.client.list_tools()}
        self.assertIn("Users_Get", tools)
        self.assertTrue(tools["Chats_ReadMessages"].annotations.read_only_hint)
        self.assertFalse(tools["Chats_SendMessage"].annotations.read_only_hint)
        self.assertNotIn(TOKEN, str(tools))
        channels = await self.client.call_tool("Chats_ListChannels", {})
        self.assertEqual(channels.structured_content["result"][0]["room_id"], CHANNEL)

        messages = await self.client.call_tool("Chats_ReadMessages", {
            "room_id": CHANNEL, "query": "РЕЛИЗ",
        })
        self.assertEqual(messages.structured_content["result"][0]["text"], "Релиз завтра")
        self.assertNotIn("alice@example.test", str(messages.structured_content))
        self.assertEqual(self.requests, [])

    async def test_reads_thread_with_documented_request(self):
        self.responses.append({"messages": [event("$1", "Ответ в обсуждении", 100)]})
        result = await self.client.call_tool("Chats_ReadThread", {
            "room_id": CHANNEL, "thread_id": THREAD, "limit": 5, "offset": 4,
        })
        request = self.requests[0]
        self.assertEqual(request.method, "POST")
        self.assertEqual(request.url.path, f"/_matrix/client/read/api/v1/bot/{TOKEN}/get_messages_in_thread")
        self.assertEqual(json.loads(request.content), {
            "room_id": CHANNEL, "thread_id": THREAD, "limit": 5, "offset": 4,
        })
        self.assertEqual(result.structured_content["result"][0]["event_id"], "$1")

    async def test_sends_plain_text_without_logging_credentials(self):
        self.responses.append({"event_id": "$new"})
        with self.assertNoLogs("httpx2", level="INFO"):
            result = await self.client.call_tool("Chats_SendMessage", {
                "room_id": CHANNEL, "thread_id": THREAD, "message": "Готово **точно**",
            })
        request = self.requests[0]
        self.assertEqual(request.method, "POST")
        self.assertEqual(request.url.path, f"/_matrix/client/write/api/v1/bot/{TOKEN}/send_message")
        self.assertEqual(json.loads(request.content), {
            "room_id": CHANNEL, "thread_id": THREAD, "format": "plain", "message": "Готово **точно**",
        })
        self.assertNotIn("X-Auth-Token", request.headers)
        self.assertEqual(result.structured_content, {"room_id": CHANNEL, "event_id": "$new"})

    async def test_sends_markdown_unchanged_with_requested_format(self):
        self.responses.append({"event_id": "$markdown"})
        message = "**Ближайшие планы**\n\n[US-311](https://tracker.yandex.ru/US-311)"

        result = await self.client.call_tool("Chats_SendMessage", {
            "room_id": CHANNEL, "format": "markdown", "message": message,
        })

        self.assertEqual(len(self.requests), 1)
        self.assertEqual(json.loads(self.requests[0].content), {
            "room_id": CHANNEL, "format": "markdown", "message": message,
        })
        self.assertEqual(result.structured_content, {"room_id": CHANNEL, "event_id": "$markdown"})

    async def test_finds_mentions_in_target_room_and_sends_markdown_with_ids(self):
        with self.archive.poll_transaction() as db:
            self.archive.save_updates(db, [
                event("$1", "Вопрос", 100, sender_name="Алёна [команда]"),
                event("$2", "Ответ", 200, sender_id="@other:host", sender_name="Алёна Петрова"),
                event("$3", "Привет", 300, "!other:host", sender_id="@outsider:host", sender_name="Алёна"),
                event("$4", "Привет", 400, sender_name="Старое имя"),
                event("$5", "Вопрос", 500, sender_name="Алёна [команда]"),
            ])

        result = await self.client.call_tool("Chats_FindParticipants", {
            "room_id": CHANNEL, "query": "АЛЕНА",
        })
        candidates = result.structured_content["result"]
        self.assertEqual([candidate["user_id"] for candidate in candidates], [ALICE, "@other:host"])
        tag = r"[@Алёна \[команда\]](https://company.ktalk.ru/app/messenger/#/user/@alice:host)"
        self.assertEqual(candidates[0]["markdown_tag"], tag)
        self.assertEqual(candidates[0]["last_seen_ms"], 500)

        self.responses.append({"event_id": "$mentioned"})
        message = f"@room\n\n{tag}, срок — *5 декабря*."
        sent = await self.client.call_tool("Chats_SendMessage", {
            "room_id": CHANNEL, "format": "markdown", "message": message, "mentions": [ALICE],
        })
        self.assertEqual(sent.structured_content["event_id"], "$mentioned")
        self.assertEqual(json.loads(self.requests[0].content), {
            "room_id": CHANNEL, "format": "markdown", "message": message, "mentions": [ALICE],
        })

    async def test_room_tag_is_not_accepted_as_an_individual_mention(self):
        result = await self.client.call_tool(
            "Chats_SendMessage",
            {"room_id": CHANNEL, "message": "@room", "mentions": ["@room"]},
            raise_on_error=False,
        )
        self.assertTrue(result.is_error)
        self.assertEqual(self.requests, [])

    async def test_failed_publication_is_not_retried_and_token_is_not_returned(self):
        self.responses.append(403)
        result = await self.client.call_tool(
            "Chats_SendMessage", {"room_id": CHANNEL, "message": "Сообщение"}, raise_on_error=False
        )
        self.assertTrue(result.is_error)
        self.assertIn("403", result.content[0].text)
        self.assertNotIn(TOKEN, result.content[0].text)
        self.assertEqual(len(self.requests), 1)


class ChatCollectorTests(unittest.IsolatedAsyncioTestCase):
    async def test_polls_and_commits_batch_before_next_request(self):
        path = Path(self.enterContext(TemporaryDirectory())) / "chat.sqlite3"
        archive = ChatArchive(path)
        archive.initialize()
        requests = []
        second_poll = asyncio.Event()

        async def respond(request: httpx2.Request) -> httpx2.Response:
            requests.append(request)
            if len(requests) == 1:
                return httpx2.Response(200, json={"updates": [event("$1", "Собрано", 100)]})
            second_poll.set()
            await asyncio.Future()

        async with httpx2.AsyncClient(
            base_url=CHAT_API_URL, transport=httpx2.MockTransport(respond)
        ) as http:
            bot = ChatBot(ChatApi(http, TOKEN), archive, SPACE_URL)
            task = asyncio.create_task(bot.collect_updates())
            try:
                await asyncio.wait_for(second_poll.wait(), timeout=5)
                request = requests[0]
                self.assertEqual(request.method, "GET")
                self.assertEqual(request.url.path, f"/_matrix/client/write/api/v1/bot/{TOKEN}/get_updates")
                self.assertEqual(request.url.params["timeout"], str(POLL_TIMEOUT))
                self.assertEqual(archive.read_messages(CHANNEL, None, 10, 0)[0].text, "Собрано")
            finally:
                task.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await task
