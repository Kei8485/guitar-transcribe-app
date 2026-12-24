from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
import shutil
import threading
from typing import Callable, Literal
import uuid

from app.storage import LocalStorageService, transcode_to_mp3
from pipeline.cli import VIDEO_EXTENSIONS, transcribe_file_to_score
from pipeline.frets import FretMode
from pipeline.score import Score
from pipeline.transcribe import TranscriberBackend

JobStatus = Literal["queued", "processing", "ready", "failed"]


class JobCancelledError(RuntimeError):
    """Raised when a queued or running transcription job is cancelled by the user."""


@dataclass(slots=True)
class JobOptions:
    title: str | None = None
    tuning: str = "auto"
    capo: int = 0
    model: TranscriberBackend = "auto"
    fret_mode: FretMode = "adaptive"
    anchor_fret: int | None = None
    skip_separation: bool = False
    allow_no_guitar: bool = False


@dataclass(slots=True)
class JobRecord:
    job_id: str
    upload_path: Path
    options: JobOptions
    status: JobStatus = "queued"
    stage: str = "queued"
    progress: int = 0
    error: str | None = None
    has_original_audio: bool = False
    has_guitar_audio: bool = False
    cancel_event: threading.Event = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.cancel_event is None:
            self.cancel_event = threading.Event()


PipelineRunner = Callable[[Path, Path, JobOptions, Callable[[str, int], None]], Score]


def _default_pipeline_runner(
    upload_path: Path,
    job_dir: Path,
    options: JobOptions,
    on_progress: Callable[[str, int], None],
) -> Score:
    on_progress("normalizing", 10)
    original_mp3 = job_dir / "original.mp3"
    transcode_to_mp3(upload_path, original_mp3)

    stems_dir = job_dir / "stems"
    video_input = upload_path if upload_path.suffix.lower() in VIDEO_EXTENSIONS else None
    score = transcribe_file_to_score(
        original_mp3,
        title=options.title,
        tuning_preset=options.tuning,
        capo=options.capo,
        backend=options.model,
        fret_mode=options.fret_mode,
        anchor_fret=options.anchor_fret,
        skip_separation=options.skip_separation,
        allow_no_guitar=options.allow_no_guitar,
        stems_dir=stems_dir if not options.skip_separation else None,
        video_path=video_input,
        on_stage=on_progress,
    )

    on_progress("finalizing", 92)
    if not options.skip_separation and stems_dir.exists():
        stem_wav = next(stems_dir.glob("*.wav"), None)
        if stem_wav is not None:
            transcode_to_mp3(stem_wav, job_dir / "guitar.mp3")
        shutil.rmtree(stems_dir, ignore_errors=True)
    elif options.skip_separation:
        shutil.copy2(original_mp3, job_dir / "guitar.mp3")

    return score


class JobManager:
    """Single-GPU-worker background job queue for local audio-to-tab transcription."""

    def __init__(
        self,
        storage: LocalStorageService | None = None,
        runner: PipelineRunner | None = None,
    ) -> None:
        self.storage = storage or LocalStorageService()
        self.runner = runner or _default_pipeline_runner
        self._lock = threading.Lock()
        self._jobs: dict[str, JobRecord] = {}
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="transcribe-job")

    def submit(self, upload_path: Path, options: JobOptions) -> JobRecord:
        job_id = str(uuid.uuid4())
        rec = JobRecord(job_id=job_id, upload_path=upload_path, options=options)
        with self._lock:
            self._jobs[job_id] = rec
        self._executor.submit(self._run_job, job_id)
        return rec

    def get(self, job_id: str) -> JobRecord | None:
        with self._lock:
            rec = self._jobs.get(job_id)
        if rec is not None:
            return rec
        # Recover completed jobs from disk after server restart
        if self.storage.score_path(job_id, create=False).exists():
            return JobRecord(
                job_id=job_id,
                upload_path=Path(),
                options=JobOptions(),
                status="ready",
                stage="ready",
                progress=100,
                has_original_audio=self.storage.audio_path(job_id, "original") is not None,
                has_guitar_audio=self.storage.audio_path(job_id, "guitar") is not None,
            )
        return None

    def cancel(self, job_id: str) -> JobRecord | None:
        with self._lock:
            rec = self._jobs.get(job_id)
            if rec is None:
                return None
            rec.cancel_event.set()
            if rec.status == "queued":
                rec.status = "failed"
                rec.stage = "failed"
                rec.error = "Cancelled by user."
            return rec

    def _update(
        self,
        job_id: str,
        *,
        status: JobStatus | None = None,
        stage: str | None = None,
        progress: int | None = None,
        error: str | None = None,
        has_original_audio: bool | None = None,
        has_guitar_audio: bool | None = None,
    ) -> None:
        with self._lock:
            rec = self._jobs.get(job_id)
            if rec is None:
                return
            if status is not None:
                rec.status = status
            if stage is not None:
                rec.stage = stage
            if progress is not None:
                rec.progress = progress
            if error is not None:
                rec.error = error
            if has_original_audio is not None:
                rec.has_original_audio = has_original_audio
            if has_guitar_audio is not None:
                rec.has_guitar_audio = has_guitar_audio

    def _run_job(self, job_id: str) -> None:
        rec = self.get(job_id)
        if rec is None:
            return

        if rec.cancel_event.is_set():
            rec.upload_path.unlink(missing_ok=True)
            self._update(job_id, status="failed", stage="failed", error="Cancelled by user.")
            return

        self._update(job_id, status="processing", stage="normalizing", progress=5)

        def _on_progress(stage: str, pct: int) -> None:
            if rec.cancel_event.is_set():
                raise JobCancelledError("Cancelled by user.")
            self._update(job_id, stage=stage, progress=pct)

        try:
            job_dir = self.storage.job_dir(job_id, create=True)
            score = self.runner(rec.upload_path, job_dir, rec.options, _on_progress)
            if rec.cancel_event.is_set():
                raise JobCancelledError("Cancelled by user.")
            self.storage.score_path(job_id, create=True).write_text(
                score.model_dump_json(by_alias=True, indent=2, exclude_none=True),
                encoding="utf-8",
            )
            self._update(
                job_id,
                status="ready",
                stage="ready",
                progress=100,
                has_original_audio=self.storage.audio_path(job_id, "original") is not None,
                has_guitar_audio=self.storage.audio_path(job_id, "guitar") is not None,
            )
        except Exception as exc:
            shutil.rmtree(self.storage.job_dir(job_id, create=False), ignore_errors=True)
            self._update(job_id, status="failed", stage="failed", error=str(exc))
        finally:
            rec.upload_path.unlink(missing_ok=True)
