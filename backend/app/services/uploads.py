from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import os
from pathlib import Path
import uuid

from fastapi import HTTPException, UploadFile


UPLOAD_DIR = Path(os.getenv("AEGIS_UPLOAD_DIR", "secure_temp_uploads"))
UPLOAD_DIR.mkdir(mode=0o700, parents=True, exist_ok=True)
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
VIDEO_EXTENSIONS = {".mp4", ".mov", ".webm"}
ALLOWED_EXTENSIONS = IMAGE_EXTENSIONS | VIDEO_EXTENSIONS
ALLOWED_CONTENT_TYPES = {
    "image/jpeg",
    "image/png",
    "image/webp",
    "video/mp4",
    "video/quicktime",
    "video/webm",
}
MAX_IMAGE_SIZE = 15 * 1024 * 1024
MAX_VIDEO_SIZE = 50 * 1024 * 1024


@dataclass(frozen=True)
class StagedUpload:
    path: Path
    extension: str
    size: int
    filename: str


@contextmanager
def stage_upload(file: UploadFile):
    path: Path | None = None
    try:
        filename = file.filename or ""
        extension = Path(filename).suffix.lower()
        if extension not in ALLOWED_EXTENSIONS:
            raise HTTPException(status_code=400, detail="Unsupported media extension")
        if file.content_type not in ALLOWED_CONTENT_TYPES:
            raise HTTPException(status_code=415, detail="Unsupported media MIME type")

        max_file_size = MAX_VIDEO_SIZE if extension in VIDEO_EXTENSIONS else MAX_IMAGE_SIZE
        path = UPLOAD_DIR / f"{uuid.uuid4().hex}{extension}"
        size = 0
        with path.open("xb") as output:
            while chunk := file.file.read(1024 * 1024):
                size += len(chunk)
                if size > max_file_size:
                    raise HTTPException(
                        status_code=413,
                        detail=f"File size exceeds {max_file_size // (1024 * 1024)} MB",
                    )
                output.write(chunk)
        yield StagedUpload(path=path, extension=extension, size=size, filename=filename)
    finally:
        file.file.close()
        if path is not None:
            path.unlink(missing_ok=True)
