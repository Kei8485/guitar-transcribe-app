from __future__ import annotations

import json
import os
from pathlib import Path
import re
from typing import Literal
import uuid

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel

from app.jobs import JobManager, JobOptions, JobRecord
from app.storage import (
    MAX_UPLOAD_BYTES,
    LocalStorageService,
    UploadValidationError,
    detect_media_magic,
    probe_media_duration,
)
from pipeline.cli import TUNING_PRESETS
from pipeline.frets import FretMode
from pipeline.transcribe import TranscriberBackend

app = FastAPI(title="Guitar Transcribe API", version="0.1.0")

frontend_origin = os.getenv("FRONTEND_ORIGIN", "http://localhost:5173")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[frontend_origin],
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE"],
    allow_headers=["Authorization", "Content-Type"],
)

storage = LocalStorageService()
job_manager = JobManager(storage=storage)


class JobResponse(BaseModel):
    jobId: str
    status: Literal["queued", "processing", "ready", "failed"]
    stage: str
    progress: int
    error: str | None = None
    scoreUrl: str | None = None
    originalAudioUrl: str | None = None
    guitarAudioUrl: str | None = None


def _to_job_response(rec: JobRecord) -> JobResponse:
    is_ready = rec.status == "ready"
    return JobResponse(
        jobId=rec.job_id,
        status=rec.status,
        stage=rec.stage,
        progress=rec.progress,
        error=rec.error,
        scoreUrl=f"/scores/{rec.job_id}" if is_ready else None,
        originalAudioUrl=f"/audio/{rec.job_id}/original" if (is_ready and rec.has_original_audio) else None,
        guitarAudioUrl=f"/audio/{rec.job_id}/guitar" if (is_ready and rec.has_guitar_audio) else None,
    )


def _require_dev_or_auth(authorization: str | None = Header(default=None)) -> None:
    """Allow unauthenticated access only when DEV_LOCAL_MODE=true (Phase 6 wires Supabase JWT)."""
    dev_mode = os.getenv("DEV_LOCAL_MODE", "true").lower() in ("1", "true", "yes")
    if dev_mode:
        return
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Authentication required.")


def _validate_uuid(raw_id: str) -> str:
    try:
        return str(uuid.UUID(raw_id))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="Invalid job ID.") from exc


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/jobs", response_model=JobResponse, status_code=202, dependencies=[Depends(_require_dev_or_auth)])
async def create_job(
    file: UploadFile = File(...),
    title: str | None = Form(default=None),
    tuning: str = Form(default="auto"),
    capo: int = Form(default=0),
    model: TranscriberBackend = Form(default="auto"),
    fret_mode: FretMode = Form(default="adaptive"),
    anchor_fret: int | None = Form(default=None),
    skip_separation: bool = Form(default=False),
    allow_no_guitar: bool = Form(default=False),
) -> JobResponse:
    if tuning != "auto" and tuning not in TUNING_PRESETS:
        raise HTTPException(status_code=400, detail=f"Unknown tuning preset: {tuning}")
    if not (0 <= capo <= 12):
        raise HTTPException(status_code=400, detail="capo must be between 0 and 12.")
    if anchor_fret is not None and not (0 <= anchor_fret <= 20):
        raise HTTPException(status_code=400, detail="anchor_fret must be between 0 and 20.")
    if fret_mode == "position_lock" and anchor_fret is None:
        raise HTTPException(status_code=400, detail="anchor_fret is required when fret_mode='position_lock'.")

    header = await file.read(64)
    media_kind = detect_media_magic(header)
    if media_kind is None:
        raise HTTPException(status_code=400, detail="Unsupported file format (failed magic-byte check).")

    dest_path = storage.new_upload_path(media_kind)
    total_bytes = len(header)
    try:
        with dest_path.open("wb") as out:
            out.write(header)
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                total_bytes += len(chunk)
                if total_bytes > MAX_UPLOAD_BYTES:
                    raise HTTPException(status_code=413, detail="File exceeds the 50 MB upload limit.")
                out.write(chunk)

        await run_in_threadpool(probe_media_duration, dest_path)
    except HTTPException:
        dest_path.unlink(missing_ok=True)
        raise
    except UploadValidationError as exc:
        dest_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    raw_title = (title or "").strip() or Path(file.filename or "Untitled").stem
    resolved_title = re.sub(r"[\x00-\x1f\x7f]+", " ", raw_title).strip()[:120] or "Untitled"
    rec = job_manager.submit(
        dest_path,
        JobOptions(
            title=resolved_title,
            tuning=tuning,
            capo=capo,
            model=model,
            fret_mode=fret_mode,
            anchor_fret=anchor_fret,
            skip_separation=skip_separation,
            allow_no_guitar=allow_no_guitar,
        ),
    )
    return _to_job_response(rec)


@app.get("/jobs/{job_id}", response_model=JobResponse, dependencies=[Depends(_require_dev_or_auth)])
def get_job(job_id: str) -> JobResponse:
    uid = _validate_uuid(job_id)
    rec = job_manager.get(uid)
    if rec is None:
        raise HTTPException(status_code=404, detail="Job not found.")
    return _to_job_response(rec)


@app.post("/jobs/{job_id}/cancel", response_model=JobResponse, dependencies=[Depends(_require_dev_or_auth)])
def cancel_job(job_id: str) -> JobResponse:
    uid = _validate_uuid(job_id)
    rec = job_manager.cancel(uid)
    if rec is None:
        raise HTTPException(status_code=404, detail="Job not found.")
    return _to_job_response(rec)


@app.get("/scores/{job_id}", dependencies=[Depends(_require_dev_or_auth)])
def get_score(job_id: str) -> JSONResponse:
    uid = _validate_uuid(job_id)
    score_file = storage.score_path(uid)
    if not score_file.exists():
        raise HTTPException(status_code=404, detail="Score not found.")
    data = json.loads(score_file.read_text(encoding="utf-8"))
    return JSONResponse(content=data)


@app.get("/audio/{job_id}/{kind}", dependencies=[Depends(_require_dev_or_auth)])
def get_audio(job_id: str, kind: Literal["original", "guitar"]) -> FileResponse:
    uid = _validate_uuid(job_id)
    path = storage.audio_path(uid, kind)
    if path is None or not path.exists():
        raise HTTPException(status_code=404, detail="Audio stem not found.")
    media_type = "audio/mpeg" if path.suffix.lower() == ".mp3" else "audio/wav"
    return FileResponse(path, media_type=media_type, filename=path.name)
