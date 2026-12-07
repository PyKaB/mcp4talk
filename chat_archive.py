"""Локальный архив текстов из событий каналов и групп Толк.Чатов."""

import re
import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager
from dataclasses import dataclass
from pathlib import Path

from chat_api import JsonObject

USER_ID_PATTERN = r"^@[^:\s]+:[^\s]+$"


def optional_text(value: object) -> str | None:
    return value if isinstance(value, str) else None


@dataclass(frozen=True)
class ChatRoom:
    room_id: str
    name: str | None
    last_seen_ms: int

    @classmethod
    def from_event(cls, event: JsonObject) -> ChatRoom | None:
        room = event.get("room")
        timestamp = event.get("timestamp")
        if not isinstance(room, dict) or room.get("type") not in ("msg.channel", "msg.chat"):
            return None
        room_id = room.get("room_id")
        if not isinstance(room_id, str) or not room_id or type(timestamp) is not int:
            return None
        return cls(room_id, optional_text(room.get("name")), timestamp)


@dataclass(frozen=True)
class ChatParticipant:
    user_id: str
    display_name: str
    last_seen_ms: int

    @classmethod
    def from_event(cls, event: JsonObject, room: ChatRoom) -> ChatParticipant | None:
        sender = event.get("sender")
        if not isinstance(sender, dict):
            return None
        user_id = sender.get("user_id")
        display_name = optional_text(sender.get("display_name"))
        if not isinstance(user_id, str) or not re.fullmatch(USER_ID_PATTERN, user_id):
            return None
        if not display_name or not display_name.strip():
            return None
        return cls(user_id, " ".join(display_name.split()), room.last_seen_ms)


@dataclass(frozen=True)
class ChatMessage:
    event_id: str
    room_id: str
    timestamp_ms: int
    text: str
    sender_name: str | None
    thread_id: str | None
    reply_id: str | None

    @classmethod
    def from_event(cls, event: JsonObject, room: ChatRoom) -> ChatMessage | None:
        text = event.get("body")
        event_id = event.get("event_id")
        if event.get("message_type") != "m.text" or not isinstance(text, str):
            return None
        if not isinstance(event_id, str) or not event_id:
            return None
        sender = event.get("sender")
        sender_name = optional_text(sender.get("display_name")) if isinstance(sender, dict) else None
        return cls(
            event_id=event_id,
            room_id=room.room_id,
            timestamp_ms=room.last_seen_ms,
            text=text,
            sender_name=sender_name,
            thread_id=optional_text(event.get("thread_id")),
            reply_id=optional_text(event.get("reply_id")),
        )


class ChatArchive:
    def __init__(self, path: Path):
        self.path = path

    def initialize(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.path)) as db:
            db.execute("PRAGMA journal_mode = WAL")
            db.executescript(
                """
                CREATE TABLE IF NOT EXISTS channels (
                    room_id TEXT PRIMARY KEY,
                    name TEXT,
                    last_seen_ms INTEGER NOT NULL
                );
                CREATE TABLE IF NOT EXISTS messages (
                    event_id TEXT PRIMARY KEY,
                    room_id TEXT NOT NULL,
                    timestamp_ms INTEGER NOT NULL,
                    text TEXT NOT NULL,
                    search_text TEXT NOT NULL,
                    sender_name TEXT,
                    thread_id TEXT,
                    reply_id TEXT
                );
                CREATE INDEX IF NOT EXISTS messages_by_channel
                ON messages (room_id, timestamp_ms DESC, event_id DESC);
                CREATE TABLE IF NOT EXISTS channel_participants (
                    room_id TEXT NOT NULL,
                    user_id TEXT NOT NULL,
                    display_name TEXT NOT NULL,
                    search_name TEXT NOT NULL,
                    last_seen_ms INTEGER NOT NULL,
                    PRIMARY KEY (room_id, user_id)
                );
                """
            )

    @contextmanager
    def poll_transaction(self) -> Iterator[sqlite3.Connection]:
        # Один процесс читает очередь бота. WAL позволяет другим процессам читать архив.
        with closing(sqlite3.connect(self.path, timeout=0)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            yield db

    @staticmethod
    def save_updates(db: sqlite3.Connection, updates: list[JsonObject]) -> None:
        for event in updates:
            room = ChatRoom.from_event(event)
            if room is None:
                continue
            db.execute(
                """
                INSERT INTO channels VALUES (?, ?, ?)
                ON CONFLICT (room_id) DO UPDATE SET
                    name = excluded.name, last_seen_ms = excluded.last_seen_ms
                WHERE excluded.last_seen_ms >= channels.last_seen_ms
                """,
                (room.room_id, room.name, room.last_seen_ms),
            )
            participant = ChatParticipant.from_event(event, room)
            if participant is not None:
                db.execute(
                    """
                    INSERT INTO channel_participants VALUES (?, ?, ?, ?, ?)
                    ON CONFLICT (room_id, user_id) DO UPDATE SET
                        display_name = excluded.display_name, search_name = excluded.search_name,
                        last_seen_ms = excluded.last_seen_ms
                    WHERE excluded.last_seen_ms >= channel_participants.last_seen_ms
                    """,
                    (
                        room.room_id, participant.user_id, participant.display_name,
                        participant.display_name.casefold().replace("ё", "е"),
                        participant.last_seen_ms,
                    ),
                )
            message = ChatMessage.from_event(event, room)
            if message is None:
                continue
            db.execute(
                """
                INSERT INTO messages VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT (event_id) DO NOTHING
                """,
                (
                    message.event_id, message.room_id, message.timestamp_ms,
                    message.text, message.text.casefold(), message.sender_name,
                    message.thread_id, message.reply_id,
                ),
            )

    def list_rooms(self) -> list[ChatRoom]:
        with closing(sqlite3.connect(self.path)) as db:
            rows = db.execute(
                "SELECT room_id, name, last_seen_ms FROM channels ORDER BY last_seen_ms DESC, room_id"
            )
            return [ChatRoom(*row) for row in rows]

    def find_participants(self, room_id: str, query: str, limit: int) -> list[ChatParticipant]:
        name = " ".join(query.split()).casefold().replace("ё", "е")
        with closing(sqlite3.connect(self.path)) as db:
            rows = db.execute(
                """
                SELECT user_id, display_name, last_seen_ms FROM channel_participants
                WHERE room_id = ? AND instr(search_name, ?) > 0
                ORDER BY (search_name = ?) DESC, last_seen_ms DESC, user_id
                LIMIT ?
                """,
                (room_id, name, name, limit),
            )
            return [ChatParticipant(*row) for row in rows]

    def read_messages(
        self,
        room_id: str,
        query: str | None,
        limit: int,
        offset: int,
        *,
        before_event_id: str | None = None,
    ) -> list[ChatMessage]:
        params: dict[str, str | int] = {
            "room_id": room_id,
            "query": (query or "").casefold(),
            "limit": limit,
            "offset": offset,
        }
        where = "WHERE room_id = :room_id AND instr(search_text, :query) > 0"

        with closing(sqlite3.connect(self.path)) as db:
            if before_event_id is not None:
                cursor = db.execute(
                    "SELECT timestamp_ms FROM messages WHERE room_id = ? AND event_id = ?",
                    (room_id, before_event_id),
                ).fetchone()
                if cursor is None:
                    raise ValueError("Курсор не найден в архиве этой комнаты.")
                where += " AND (timestamp_ms, event_id) < (:before_timestamp, :before_event_id)"
                params.update(before_timestamp=cursor[0], before_event_id=before_event_id)

            rows = db.execute(
                f"""
                SELECT event_id, room_id, timestamp_ms, text, sender_name, thread_id, reply_id
                FROM messages
                {where}
                ORDER BY timestamp_ms DESC, event_id DESC
                LIMIT :limit OFFSET :offset
                """,
                params,
            )
            return [ChatMessage(*row) for row in rows]
