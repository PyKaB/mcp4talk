"""Клиент официального Bot API Толк.Чатов."""

import logging
from typing import Any, Literal
from urllib.parse import quote

import httpx2

CHAT_API_URL = "https://chat.ktalk.ru"
POLL_TIMEOUT = 15
BOT_PATH = "/_matrix/client/{access}/api/v1/bot/"

type JsonObject = dict[str, Any]
MessageFormat = Literal["plain", "markdown"]


class ChatApiError(Exception):
    """Безопасное для журналов и MCP описание ошибки Bot API."""


class BotUrlFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        # httpx2 пишет URL в журнал, а Bot API принимает токен в пути.
        return not any(
            isinstance(value, httpx2.URL) and value.path.startswith("/_matrix/client/")
            for value in (record.args or ())
        )


bot_url_filter = BotUrlFilter()


class ChatApi:
    def __init__(self, client: httpx2.AsyncClient, token: str):
        self._client = client
        self._token = quote(token, safe="")
        logging.getLogger("httpx2").addFilter(bot_url_filter)

    async def get_updates(self) -> list[JsonObject]:
        data = await self._request(
            "GET",
            "write",
            "get_updates",
            params={"timeout": POLL_TIMEOUT, "include_bot_messages": True},
        )
        return self._events(data, "updates")

    async def get_thread_messages(
        self, room_id: str, thread_id: str, limit: int, offset: int, *, include_root: bool = False
    ) -> list[JsonObject]:
        data = await self._request(
            "POST",
            "read",
            "get_messages_in_thread",
            json={"room_id": room_id, "thread_id": thread_id, "limit": limit, "offset": offset},
        )
        messages = self._events(data, "messages")
        root = data.get("root")
        if include_root and isinstance(root, dict):
            return [root, *messages]
        return messages

    async def send_message(
        self,
        room_id: str,
        message: str,
        thread_id: str | None,
        *,
        message_format: MessageFormat = "plain",
        mentions: list[str] | None = None,
    ) -> str:
        payload: JsonObject = {"room_id": room_id, "format": message_format, "message": message}
        if thread_id is not None:
            payload["thread_id"] = thread_id
        if mentions:
            payload["mentions"] = mentions
        data = await self._request("POST", "write", "send_message", json=payload)
        event_id = data.get("event_id")
        if not isinstance(event_id, str) or not event_id:
            raise ChatApiError("Толк.Чаты вернули ответ без идентификатора сообщения.")
        return event_id

    async def _request(
        self, method: str, access: str, operation: str, **kwargs: Any
    ) -> JsonObject:
        path = f"{BOT_PATH.format(access=access)}{self._token}/{operation}"
        try:
            response = await self._client.request(method, path, follow_redirects=False, **kwargs)
        except httpx2.RequestError:
            raise ChatApiError("Не удалось получить ответ от API Толк.Чатов.") from None

        if response.status_code == 401:
            raise ChatApiError("Толк.Чаты отклонили токен бота (HTTP 401).")
        if response.status_code == 403:
            raise ChatApiError("У бота нет прав на операцию в Толк.Чатах (HTTP 403).")
        if not response.is_success:
            raise ChatApiError(f"API Толк.Чатов вернул HTTP {response.status_code}.")

        try:
            data = response.json()
        except ValueError:
            raise ChatApiError("API Толк.Чатов вернул некорректный JSON.") from None
        if not isinstance(data, dict):
            raise ChatApiError("API Толк.Чатов вернул неожиданный формат ответа.")
        return data

    @staticmethod
    def _events(data: JsonObject, key: str) -> list[JsonObject]:
        events = data.get(key)
        if not isinstance(events, list) or not all(isinstance(event, dict) for event in events):
            raise ChatApiError(f"В ответе API Толк.Чатов отсутствует список {key}.")
        return events
