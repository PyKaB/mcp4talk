import base64
import json
import sys
import unittest
from email import policy
from email.parser import BytesParser
from pathlib import Path
from tempfile import TemporaryDirectory

import httpx2
from fastmcp import Client
from fastmcp.client.transports import StdioTransport

from main import OPENAPI_PATH, PROJECT_DIR, create_api_client, create_server

BASE_URL = httpx2.URL("https://company.ktalk.ru")
TOKEN = "test-token"


class InterruptedStream(httpx2.AsyncByteStream):
    async def __aiter__(self):
        yield b"partial"
        raise httpx2.ReadError("Download interrupted")


class ServerTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.download_dir = Path(self.enterContext(TemporaryDirectory()))
        self.requests: list[httpx2.Request] = []
        self.responses: list[httpx2.Response] = []

        def respond(request: httpx2.Request) -> httpx2.Response:
            self.requests.append(request)
            return self.responses.pop(0)

        http = create_api_client(BASE_URL, TOKEN, transport=httpx2.MockTransport(respond))
        await self.enterAsyncContext(http)
        server = create_server(http, self.download_dir)
        self.client = await self.enterAsyncContext(Client(server, timeout=10, init_timeout=10))

    async def test_catalog_covers_the_openapi_spec(self):
        spec = json.loads(OPENAPI_PATH.read_text(encoding="utf-8-sig"))
        operation_ids = {
            operation["operationId"]
            for path in spec["paths"].values()
            for operation in path.values()
        }
        operation_ids.remove("RecordingsTranscription_GetRecordingTranscriptSummaryByType")
        operation_ids.add("RecordingsTranscription_GetTranscriptSummaryByType")

        tools = await self.client.list_tools()
        self.assertCountEqual([tool.name for tool in tools], operation_ids)
        read_only = {tool.name: tool.annotations.read_only_hint for tool in tools}
        self.assertTrue(read_only["Users_Get"])
        self.assertFalse(read_only["Users_CreateOrUpdate"])
        self.assertTrue(read_only["Recordings_DownloadFile"])
        self.assertFalse(read_only["Users_UploadAvatar2"])
        self.assertEqual(self.requests, [])

    async def test_generated_query_and_json_body(self):
        self.responses.extend([
            httpx2.Response(200, json={"users": []}),
            httpx2.Response(200, json={"users": []}),
        ])
        emails = ["first@example.com", "second@example.com"]
        result = await self.client.call_tool("Users_Get", {"email": emails, "top": 2})
        self.assertEqual(result.structured_content, {"users": []})
        request = self.requests[0]
        self.assertEqual(request.method, "GET")
        self.assertEqual(request.url.path, "/api/Users")
        self.assertEqual(request.url.params.get_list("email"), emails)
        self.assertEqual(request.url.params["top"], "2")
        self.assertEqual(request.headers["X-Auth-Token"], TOKEN)

        users = [{"userKey": "alice", "firstname": "Alice"}]
        await self.client.call_tool("Users_CreateOrUpdate", {"body": users})
        request = self.requests[1]
        self.assertEqual(request.method, "POST")
        self.assertEqual(request.headers["Content-Type"], "application/json")
        self.assertEqual(json.loads(request.content), users)

    async def test_calendar_preserves_null_fields_in_structured_output(self):
        response = {
            "items": [
                {
                    "timezone": "GMT+3",
                    "start": "2026-12-07T07:00:00Z",
                    "end": "2026-12-07T08:00:00Z",
                    "subject": None,
                    "description": None,
                    "location": None,
                    "locationAttendee": None,
                    "organizer": {"user": {"avatarInfo": {"face": None}}},
                    "requiredAttendees": [{"user": None, "mailbox": "guest@example.test"}],
                    "stream": None,
                    "room": None,
                    "onlineMeetingUrl": None,
                    "externalMeeting": None,
                    "recurrence": None,
                },
                {
                    "timezone": "GMT+3",
                    "subject": "Test meeting",
                    "organizer": None,
                    "room": {
                        "conferenceId": "test-conference",
                        "roomName": "test-room",
                        "stageConferenceId": "test-stage",
                        "participantsAbilities": None,
                        "sipSettings": None,
                        "roomStream": None,
                        "autoStartStreamingRecognition": None,
                    },
                },
            ],
        }
        self.responses.append(httpx2.Response(200, json=response))

        result = await self.client.call_tool("EmailCalendar_GetAll", {
            "email": "calendar@example.test",
            "start": "2026-12-07T00:00:00Z",
            "end": "2026-12-08T00:00:00Z",
        })

        self.assertEqual(result.structured_content, response)
        self.assertEqual(self.requests[0].method, "GET")

    async def test_calendar_rejects_wrong_non_null_types_and_missing_required_fields(self):
        for item in ({"timezone": "GMT+3", "subject": 17}, {"subject": "Test meeting"}):
            with self.subTest(item=item):
                self.responses.append(httpx2.Response(200, json={"items": [item]}))
                with self.assertRaisesRegex(
                    RuntimeError, "Invalid structured content returned by tool EmailCalendar_GetAll"
                ):
                    await self.client.call_tool("EmailCalendar_GetAll", {
                        "email": "calendar@example.test",
                        "start": "2026-12-07T00:00:00Z",
                        "take": 1,
                    })

    async def test_calendar_nullability_does_not_change_room_output(self):
        self.responses.append(httpx2.Response(200, json={
            "conferenceId": "test-conference",
            "roomName": "test-room",
            "stageConferenceId": "test-stage",
            "participantsAbilities": None,
        }))

        with self.assertRaisesRegex(
            RuntimeError, "Invalid structured content returned by tool Rooms_Get"
        ):
            await self.client.call_tool("Rooms_Get", {"roomName": "test-room"})

    async def test_generated_errors_are_reported_to_the_client(self):
        invalid = await self.client.call_tool(
            "Rooms_Get", {"unknown": "room"}, raise_on_error=False
        )
        self.assertTrue(invalid.is_error)
        self.assertEqual(self.requests, [])

        self.responses.append(httpx2.Response(403, json={"message": "insufficient permissions"}))
        forbidden = await self.client.call_tool(
            "Rooms_Get", {"roomName": "room"}, raise_on_error=False
        )
        self.assertTrue(forbidden.is_error)
        self.assertIn("403", forbidden.content[0].text)

    async def test_upload_sends_repeated_binary_file_parts(self):
        files = {"first.png": b"first image", "second.png": b"second image"}
        self.responses.append(httpx2.Response(200, json={"items": []}))
        await self.client.call_tool("Kiosk_UploadWallpapers", {
            "wallpaper": [
                {"filename": name, "content_base64": base64.b64encode(data).decode("ascii")}
                for name, data in files.items()
            ],
        })

        request = self.requests[0]
        self.assertEqual(request.url.path, "/api/Kiosk/wallpapers")
        mime_headers = f"Content-Type: {request.headers['Content-Type']}\r\n\r\n".encode("ascii")
        message = BytesParser(policy=policy.default).parsebytes(mime_headers + request.content)
        parts = list(message.iter_parts())
        self.assertEqual([part.get_param("name", header="Content-Disposition") for part in parts], [
            "wallpaper", "wallpaper",
        ])
        self.assertEqual({part.get_filename(): part.get_payload(decode=True) for part in parts}, files)

    async def test_download_follows_https_redirect_without_forwarding_api_key(self):
        self.responses.extend([
            httpx2.Response(302, headers={"Location": "https://storage.example.com/recording"}),
            httpx2.Response(200, content=b"video", headers={"Content-Type": "video/mp4"}),
        ])
        result = await self.client.call_tool(
            "Recordings_DownloadFile", {"recordingKey": "rec", "qualityName": "900 p"}
        )
        metadata = result.structured_content
        path = Path(metadata["path"])
        self.assertEqual(path.parent, self.download_dir.resolve())
        self.assertEqual(path.read_bytes(), b"video")
        self.assertEqual(metadata["size_bytes"], 5)
        self.assertEqual(metadata["content_type"], "video/mp4")

        talk, storage = self.requests
        self.assertEqual(talk.url.raw_path, b"/api/Recordings/rec/file/900%20p")
        self.assertEqual(talk.headers["X-Auth-Token"], TOKEN)
        self.assertNotIn("X-Auth-Token", storage.headers)

    async def test_interrupted_download_discards_partial_file(self):
        self.responses.append(httpx2.Response(200, stream=InterruptedStream()))
        start = "2026-11-20T00:00:00Z"
        result = await self.client.call_tool(
            "RoomReport_GetDomainStatisticsExcelReport",
            {"from": start},
            raise_on_error=False,
        )
        self.assertTrue(result.is_error)
        self.assertEqual(self.requests[0].url.params["from"], start)
        self.assertEqual(list(self.download_dir.iterdir()), [])

    async def test_download_refuses_http_redirect(self):
        self.responses.append(
            httpx2.Response(302, headers={"Location": "http://storage.example.com/recording"})
        )
        result = await self.client.call_tool(
            "Recordings_DownloadFile",
            {"recordingKey": "rec", "qualityName": "900p"},
            raise_on_error=False,
        )
        self.assertTrue(result.is_error)
        self.assertEqual(len(self.requests), 1)
        self.assertEqual(list(self.download_dir.iterdir()), [])


class StdioTests(unittest.IsolatedAsyncioTestCase):
    async def test_main_starts_an_mcp_server_over_stdio(self):
        with TemporaryDirectory() as other_directory:
            transport = StdioTransport(
                command=sys.executable,
                args=[str(PROJECT_DIR / "main.py")],
                env={
                    "KTALK_BASE_URL": str(BASE_URL),
                    "KTALK_API_TOKEN": TOKEN,
                    "KTALK_CHAT_BOT_TOKEN": "",
                },
                cwd=other_directory,
                keep_alive=False,
            )
            async with Client(transport, timeout=20, init_timeout=20) as client:
                tools = await client.list_tools()
                self.assertEqual(len(tools), 131)
                self.assertIn("Users_Get", {tool.name for tool in tools})
