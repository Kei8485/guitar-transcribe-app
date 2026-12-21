from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import uuid

MAX_UPLOAD_BYTES = 50 * 1024 * 1024  # 50 MB
MAX_DURATION_SEC = 480.0  # 8 minutes


class UploadValidationError(ValueError):
    """Raised when an uploaded file fails magic-byte, size, or ffprobe checks."""


def detect_media_magic(header: bytes) -> str | None:
    """Return a canonical container tag if `header` matches a known audio/video format."""
    if len(header) < 12:
        return None
    if header.startswith(b"ID3") or (header[0] == 0xFF and (header[1] & 0xE0) == 0xE0):
        return "mp3"
    if header.startswith(b"RIFF") and header[8:12] == b"WAVE":
        return "wav"
    if header.startswith(b"fLaC"):
        return "flac"
    if header.startswith(b"OggS"):
        return "ogg"
    if header[4:8] == b"ftyp":
        return "mp4"
    if header.startswith(b"\x1a\x45\xdf\xa3"):
        return "webm"
    return None


def probe_media_duration(path: Path) -> float:
    """Validate with ffprobe that `path` has an audio stream and return duration in seconds."""
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "a:0",
        "-show_entries",
        "stream=codec_type:format=duration",
        "-of",
        "json",
        str(path),
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=20)
    except FileNotFoundError as exc:
        raise UploadValidationError("ffprobe is not installed on the server.") from exc
    except subprocess.TimeoutExpired as exc:
        raise UploadValidationError("Media probe timed out.") from exc

    if proc.returncode != 0:
        raise UploadValidationError("Unsupported or corrupted audio/video file.")

    try:
        info = json.loads(proc.stdout or "{}")
    except json.JSONDecodeError as exc:
        raise UploadValidationError("Could not inspect uploaded media.") from exc

    if not info.get("streams"):
        raise UploadValidationError("Uploaded file contains no audio stream.")

    try:
        duration = float(info["format"]["duration"])
    except (KeyError, TypeError, ValueError) as exc:
        raise UploadValidationError("Could not determine audio duration.") from exc

    if duration <= 0.0:
        raise UploadValidationError("Audio duration must be greater than 0 seconds.")
    if duration > MAX_DURATION_SEC:
        raise UploadValidationError(f"Audio exceeds the 8-minute limit ({duration:.1f}s).")
    return duration


def transcode_to_mp3(src_path: Path, dst_path: Path) -> Path:
    """Strip video (if any) and encode audio to a compact 192k MP3 for playback & storage."""
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(src_path),
        "-vn",
        "-acodec",
        "libmp3lame",
        "-b:a",
        "192k",
        str(dst_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=120)
    if proc.returncode != 0 or not dst_path.exists():
        raise RuntimeError(f"ffmpeg failed to normalize audio: {proc.stderr[-300:]}")
    return dst_path


class LocalStorageService:
    """Local filesystem storage for DEV_LOCAL_MODE (swappable with Supabase/R2 in Phase 6)."""

    def __init__(self, root: Path | None = None) -> None:
        default_root = Path(__file__).resolve().parents[1] / ".local_data"
        self.root = Path(os.getenv("LOCAL_STORAGE_DIR", str(root or default_root)))
        self.uploads_dir = self.root / "uploads"
        self.jobs_dir = self.root / "jobs"
        self.uploads_dir.mkdir(parents=True, exist_ok=True)
        self.jobs_dir.mkdir(parents=True, exist_ok=True)

    def new_upload_path(self, suffix: str) -> Path:
        safe_suffix = suffix if suffix.startswith(".") else f".{suffix}"
        return self.uploads_dir / f"{uuid.uuid4().hex}{safe_suffix}"

    def job_dir(self, job_id: str, *, create: bool = False) -> Path:
        uid = str(uuid.UUID(job_id))
        d = self.jobs_dir / uid
        if create:
            d.mkdir(parents=True, exist_ok=True)
        return d

    def score_path(self, job_id: str, *, create: bool = False) -> Path:
        return self.job_dir(job_id, create=create) / "score.json"

    def audio_path(self, job_id: str, kind: str) -> Path | None:
        if kind not in ("original", "guitar"):
            return None
        d = self.job_dir(job_id, create=False)
        if not d.exists():
            return None
        for ext in (".mp3", ".wav"):
            p = d / f"{kind}{ext}"
            if p.exists():
                return p
        return None
