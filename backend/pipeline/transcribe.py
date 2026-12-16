from __future__ import annotations

from pathlib import Path
import shutil
import subprocess
import tempfile

from pipeline.score import RawNote


class AudioNormalizationError(RuntimeError):
    """Raised when ffmpeg cannot normalize or validate an audio/video file."""


def normalize_to_wav(input_path: Path, output_wav: Path, *, sample_rate: int = 22050) -> Path:
    """Convert any audio or video file to a mono WAV using ffmpeg."""
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise AudioNormalizationError(
            "ffmpeg not found on PATH. Install ffmpeg and ensure it is available."
        )

    cmd = [
        ffmpeg_bin,
        "-y",
        "-i",
        str(input_path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(sample_rate),
        "-c:a",
        "pcm_s16le",
        str(output_wav),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0 or not output_wav.exists():
        raise AudioNormalizationError(f"ffmpeg failed ({proc.returncode}): {proc.stderr.strip()}")
    return output_wav


def transcribe_audio(
    audio_path: Path,
    *,
    onset_threshold: float = 0.5,
    frame_threshold: float = 0.3,
    minimum_note_length_ms: float = 58.0,
    minimum_frequency: float = 70.0,
    maximum_frequency: float = 1400.0,
) -> list[RawNote]:
    """Run Basic Pitch on an audio file and return raw detected notes."""
    try:
        from basic_pitch import ICASSP_2022_MODEL_PATH, ONNX_PRESENT
        from basic_pitch.inference import Model, predict
    except ImportError as exc:
        raise RuntimeError(
            "basic-pitch is not installed in this environment. "
            "Install ML dependencies with: pip install -r requirements-ml.txt"
        ) from exc

    onnx_path = Path(f"{ICASSP_2022_MODEL_PATH}.onnx")
    model = Model(onnx_path) if (ONNX_PRESENT and onnx_path.exists()) else ICASSP_2022_MODEL_PATH

    with tempfile.TemporaryDirectory() as tmpdir:
        wav_path = Path(tmpdir) / "normalized.wav"
        normalize_to_wav(audio_path, wav_path, sample_rate=22050)

        _, _, note_events = predict(
            str(wav_path),
            model_or_model_path=model,
            onset_threshold=onset_threshold,
            frame_threshold=frame_threshold,
            minimum_note_length=minimum_note_length_ms,
            minimum_frequency=minimum_frequency,
            maximum_frequency=maximum_frequency,
        )

    raw_notes: list[RawNote] = []
    for start_t, end_t, pitch, amplitude, _bends in note_events:
        raw_notes.append(
            RawNote(
                pitch=int(round(pitch)),
                start_sec=float(start_t),
                end_sec=float(end_t),
                confidence=float(amplitude),
            )
        )
    raw_notes.sort(key=lambda n: (n.start_sec, n.pitch))
    return raw_notes


def estimate_audio_tempo(audio_path: Path, *, start_bpm: float = 85.0) -> float | None:
    """Estimate BPM from audio using librosa onset strength (Phase 2 pre-beat_this)."""
    try:
        import librosa
        import numpy as np
    except ImportError:
        return None

    with tempfile.TemporaryDirectory() as tmpdir:
        wav_path = Path(tmpdir) / "tempo.wav"
        normalize_to_wav(audio_path, wav_path, sample_rate=22050)
        y, sr = librosa.load(str(wav_path), sr=22050, mono=True)
        if len(y) == 0:
            return None
        tempo, _ = librosa.beat.beat_track(y=y, sr=sr, start_bpm=start_bpm)
        val = float(np.asarray(tempo).item())
        return round(val) if val > 0 else None
