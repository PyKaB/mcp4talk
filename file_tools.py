"""Загрузка и скачивание файлов через публичный API Контур.Толка."""

import base64
from mimetypes import guess_file_type
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Annotated, Literal, TypedDict
from urllib.parse import quote
from uuid import uuid4

import httpx2
from anyio import open_file
from fastmcp import FastMCP
from fastmcp.exceptions import ToolError
from mcp_types import ToolAnnotations
from pydantic import BaseModel, Field

MIB = 1024 * 1024
ConferenceKey = Annotated[str, Field(alias="conferenceKey")]


class UploadFile(BaseModel):
    filename: str = Field(description="Имя файла с расширением, например avatar.png.")
    content_base64: str = Field(description="Содержимое файла в Base64.")


class DownloadedFile(TypedDict):
    path: str
    content_type: str
    size_bytes: int


def path_segment(value: str) -> str:
    if value in {"", ".", ".."} or any(char in value for char in "/\\"):
        raise ToolError("Укажите непустой идентификатор без разделителей пути.")
    return quote(value, safe="")


def check_response(response: httpx2.Response) -> None:
    if not response.is_success:
        raise ToolError(
            f"Контур.Толк вернул HTTP {response.status_code} ({response.reason_phrase})."
        )


def register_file_tools(
    server: FastMCP,
    client: httpx2.AsyncClient,
    download_dir: Path,
) -> set[str]:
    """Регистрирует файловые операции и возвращает их идентификаторы OpenAPI."""

    async def download(
        path: str,
        suffix: str,
        params: dict[str, str] | None = None,
    ) -> DownloadedFile:
        try:
            async with client.stream(
                "GET",
                path,
                params=params,
                headers={"Accept": "*/*"},
                follow_redirects=True,
            ) as response:
                check_response(response)
                content_type = response.headers.get("content-type", "application/octet-stream")
                if content_type.partition(";")[0].lower() == "text/html":
                    raise ToolError("Контур.Толк вернул HTML-страницу вместо файла.")

                download_dir.mkdir(parents=True, exist_ok=True)
                target = download_dir / f"{uuid4().hex}{suffix}"
                size = 0
                with TemporaryDirectory(dir=download_dir) as staging:
                    temporary_file = Path(staging) / target.name
                    async with await open_file(temporary_file, "wb") as output:
                        async for chunk in response.aiter_bytes():
                            size += await output.write(chunk)
                    temporary_file.rename(target)
        except httpx2.RequestError as error:
            raise ToolError(f"Не удалось скачать файл ({type(error).__name__}).") from None
        except OSError as error:
            raise ToolError(f"Не удалось сохранить файл ({type(error).__name__}).") from None

        return {"path": str(target.resolve()), "content_type": content_type, "size_bytes": size}

    async def upload(
        path: str,
        field: str,
        files: list[UploadFile],
        max_size: int,
    ) -> dict[str, object]:
        parts = []
        total_size = 0
        for file in files:
            if file.filename in {"", ".", ".."} or any(
                char in file.filename for char in "/\\\r\n\0"
            ):
                raise ToolError("Укажите имя файла без разделителей пути и управляющих символов.")
            try:
                content = base64.b64decode(file.content_base64, validate=True)
            except ValueError:
                raise ToolError("Укажите содержимое файла в Base64.") from None

            total_size += len(content)
            if not content or total_size > max_size:
                raise ToolError(
                    f"Файлы должны быть непустыми и занимать суммарно до {max_size // MIB} МБ."
                )

            content_type = guess_file_type(file.filename)[0] or "application/octet-stream"
            parts.append((field, (file.filename, content, content_type)))

        response = await client.post(path, files=parts)
        check_response(response)
        return response.json()

    async def download_recording(
        recording_key: Annotated[str, Field(alias="recordingKey")],
        quality_name: Annotated[
            str, Field(alias="qualityName", description="Качество записи, например 900p.")
        ],
    ) -> DownloadedFile:
        """Скачать видеозапись по ключу записи и сохранить её локально."""
        return await download(
            f"/api/Recordings/{path_segment(recording_key)}/file/{path_segment(quality_name)}",
            ".mp4",
        )

    async def download_deepfake_report(
        conference_key: ConferenceKey,
        timezone: str | None = None,
        report_format: Annotated[Literal["xlsx", "json"], Field(alias="format")] = "xlsx",
    ) -> DownloadedFile:
        """Скачать отчёт о проверке на дипфейки в формате XLSX или JSON."""
        params = {"format": report_format}
        if timezone is not None:
            params["timezone"] = timezone
        return await download(
            f"/api/DeepFakeDetector/conference/{path_segment(conference_key)}/report",
            f".{report_format}",
            params,
        )

    async def download_deepfake_source(
        conference_key: ConferenceKey,
        task_key: Annotated[str, Field(alias="taskKey")],
    ) -> DownloadedFile:
        """Скачать файл, на основании которого Толк выполнил проверку на дипфейки."""
        return await download(
            f"/api/DeepFakeDetector/conference/{path_segment(conference_key)}"
            f"/task/{path_segment(task_key)}/file",
            ".mp4",
        )

    async def download_deepfake_sources(conference_key: ConferenceKey) -> DownloadedFile:
        """Скачать ZIP-архив видеофайлов, проверенных на дипфейки во встрече."""
        return await download(
            f"/api/DeepFakeDetector/conference/{path_segment(conference_key)}/tasks/files",
            ".zip",
        )

    async def download_conference_questions(conference_key: ConferenceKey) -> DownloadedFile:
        """Скачать список вопросов из чата конференции в формате XLSX."""
        return await download(
            f"/api/ConferenceReports/{path_segment(conference_key)}/questions",
            ".xlsx",
        )

    async def download_attendance_report(
        from_: Annotated[
            str, Field(alias="from", description="Начало периода в формате ISO 8601 UTC.")
        ],
        to: Annotated[str | None, Field(description="Конец периода в формате ISO 8601 UTC.")] = None,
    ) -> DownloadedFile:
        """Скачать отчёт о посещаемости пространства за период до 365 дней в формате XLSX."""
        params = {"from": from_}
        if to is not None:
            params["to"] = to
        return await download("/api/RoomReport/statistics", ".xlsx", params)

    async def upload_avatar(
        user_key: Annotated[str, Field(alias="userKey")],
        avatar: UploadFile,
    ) -> dict[str, object]:
        """Загрузить аватар пользователя в формате JPG, PNG или TIFF размером до 10 МБ."""
        path = f"/api/Users/{path_segment(user_key)}/avatar"
        return await upload(path, "avatar", [avatar], 10 * MIB)

    async def upload_screensavers(
        screensaver: Annotated[list[UploadFile], Field(min_length=1, max_length=1000)],
    ) -> dict[str, object]:
        """Загрузить до 1000 заставок киоска общим размером до 5 МБ."""
        return await upload("/api/Kiosk/screensavers", "screensaver", screensaver, 5 * MIB)

    async def upload_wallpapers(
        wallpaper: Annotated[list[UploadFile], Field(min_length=1, max_length=1000)],
    ) -> dict[str, object]:
        """Загрузить до 1000 фоновых изображений киоска общим размером до 5 МБ."""
        return await upload("/api/Kiosk/wallpapers", "wallpaper", wallpaper, 5 * MIB)

    downloads = {
        "Recordings_DownloadFile": download_recording,
        "DeepFakeDetector_GetConferenceReport": download_deepfake_report,
        "DeepFakeDetector_GetTaskSourceFile": download_deepfake_source,
        "DeepFakeDetector_GetTaskSourceFiles": download_deepfake_sources,
        "ConferenceReports_GetConferenceQuestionsExcelReport": download_conference_questions,
        "RoomReport_GetDomainStatisticsExcelReport": download_attendance_report,
    }
    uploads = {
        "Users_UploadAvatar2": upload_avatar,
        "Kiosk_UploadScreensavers": upload_screensavers,
        "Kiosk_UploadWallpapers": upload_wallpapers,
    }
    for name, tool in downloads.items():
        server.tool(tool, name=name, annotations=ToolAnnotations(read_only_hint=True))
    for name, tool in uploads.items():
        server.tool(tool, name=name, annotations=ToolAnnotations(read_only_hint=False))
    return downloads.keys() | uploads.keys()
