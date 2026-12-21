from __future__ import annotations

import gc
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import types
from typing import Literal

from pipeline.score import RawNote

TranscriberBackend = Literal["auto", "yourmt3", "guitar_fl", "guitar_gaps", "basic_pitch"]

_GUITAR_MODEL_CACHE: dict[tuple[str, str], object] = {}
_YOURMT3_MODEL_CACHE: dict[str, object] = {}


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


def transcribe_with_basic_pitch(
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


def _get_guitar_model(checkpoint: str = "guitar-fl.pth", device: str = "auto"):
    """Load and cache a PyTorch guitar transcription model from xavriley/midi-transcription-models."""
    cache_key = (checkpoint, device)
    if cache_key in _GUITAR_MODEL_CACHE:
        return _GUITAR_MODEL_CACHE[cache_key]

    try:
        import truststore

        truststore.inject_into_ssl()
    except ImportError:
        pass

    from huggingface_hub import hf_hub_download
    from hf_midi_transcription import MidiTranscriptionModel

    try:
        ckpt_path = hf_hub_download(
            repo_id="xavriley/midi-transcription-models",
            filename=checkpoint,
            local_files_only=True,
        )
    except Exception:
        ckpt_path = hf_hub_download(repo_id="xavriley/midi-transcription-models", filename=checkpoint)
    model = MidiTranscriptionModel(
        instrument="guitar",
        checkpoint_path=ckpt_path,
        device=device,
        batch_size=2,
        onset_threshold=0.40,
        offset_threshold=0.35,
        frame_threshold=0.25,
    )
    _GUITAR_MODEL_CACHE[cache_key] = model
    return model


def transcribe_with_guitar_model(
    audio_path: Path,
    *,
    checkpoint: str = "guitar-fl.pth",
    device: str = "auto",
) -> list[RawNote]:
    """Run PyTorch GPU guitar transcription model (guitar-fl or guitar-gaps) and return RawNotes."""
    try:
        import librosa
    except ImportError as exc:
        raise RuntimeError("librosa is required for GPU guitar transcription.") from exc

    model = _get_guitar_model(checkpoint=checkpoint, device=device)

    with tempfile.TemporaryDirectory() as tmpdir:
        wav_path = Path(tmpdir) / "normalized_16k.wav"
        midi_path = Path(tmpdir) / "out.mid"
        normalize_to_wav(audio_path, wav_path, sample_rate=16000)
        audio_arr, _ = librosa.load(str(wav_path), sr=16000, mono=True)
        _, result = model.transcribe_audio_array(audio_arr, str(midi_path), activations=True)

    events = result.get("est_note_events", [])
    raw_notes: list[RawNote] = []
    for ev in events:
        conf = max(0.35, min(1.0, float(ev.get("velocity", 80)) / 100.0))
        raw_notes.append(
            RawNote(
                pitch=int(ev["midi_note"]),
                start_sec=float(ev["onset_time"]),
                end_sec=float(ev["offset_time"]),
                confidence=conf,
            )
        )
    raw_notes.sort(key=lambda n: (n.start_sec, n.pitch))
    return raw_notes


def release_transcriber_vram() -> None:
    """Free cached GPU models and flush CUDA VRAM (4 GB RTX 3050 Ti safety rule)."""
    _GUITAR_MODEL_CACHE.clear()
    _YOURMT3_MODEL_CACHE.clear()
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def _yourmt3_root() -> Path:
    return Path(__file__).resolve().parent.parent / "models" / "yourmt3"


def _yourmt3_available() -> bool:
    root = _yourmt3_root()
    ckpt = (
        root
        / "amt"
        / "logs"
        / "2024"
        / "ptf_all_cross_rebal5_mirst_xk2_edr005_attend_c_full_plus_b100"
        / "checkpoints"
        / "model.ckpt"
    )
    return (root / "model_helper.py").exists() and ckpt.exists()


def _get_yourmt3_model(device: str = "auto"):
    """Load and cache YourMT3+ (YPTF+Single) PyTorch Transformer."""
    import torch

    dev = "cuda" if (device == "auto" and torch.cuda.is_available()) else (
        "cpu" if device == "auto" else device
    )
    if dev in _YOURMT3_MODEL_CACHE:
        return _YOURMT3_MODEL_CACHE[dev]

    root = _yourmt3_root()
    if not _yourmt3_available():
        raise RuntimeError(
            f"YourMT3+ model files not found at {root}. "
            "Download YPTF+Single from Hugging Face Space mimbres/YourMT3."
        )

    if "wandb" not in sys.modules:
        sys.modules["wandb"] = types.SimpleNamespace(
            init=lambda *a, **k: None,
            log=lambda *a, **k: None,
            Table=lambda *a, **k: None,
            Audio=lambda *a, **k: None,
        )

    for p in (str(root), str(root / "amt" / "src")):
        if p not in sys.path:
            sys.path.insert(0, p)

    orig_cwd = os.getcwd()
    try:
        os.chdir(root)
        from model_helper import load_model_checkpoint

        args = [
            "ptf_all_cross_rebal5_mirst_xk2_edr005_attend_c_full_plus_b100@model.ckpt",
            "-p",
            "2024",
            "-enc",
            "perceiver-tf",
            "-ac",
            "spec",
            "-hop",
            "300",
            "-atc",
            "1",
            "-pr",
            "16" if dev == "cuda" else "32",
        ]
        model = load_model_checkpoint(args=args, device="cpu").to(dev)
    finally:
        os.chdir(orig_cwd)

    _YOURMT3_MODEL_CACHE[dev] = model
    return model


def transcribe_with_yourmt3(
    audio_path: Path,
    *,
    device: str = "auto",
) -> list[RawNote]:
    """Run YourMT3+ (YPTF+Single) GPU Transformer and return RawNotes."""
    import pretty_midi

    model = _get_yourmt3_model(device=device)
    root = _yourmt3_root()

    with tempfile.TemporaryDirectory() as tmpdir:
        wav_path = Path(tmpdir) / "normalized_16k.wav"
        normalize_to_wav(audio_path, wav_path, sample_rate=16000)

        orig_cwd = os.getcwd()
        try:
            os.chdir(root)
            from model_helper import transcribe as ymt3_transcribe

            track_name = f"ymt3_{os.getpid()}_{abs(hash(str(audio_path))) % 100000}"
            mid_rel = ymt3_transcribe(
                model,
                {"filepath": str(wav_path.resolve()), "track_name": track_name},
            )
            mid_path = (root / mid_rel).resolve()
        finally:
            os.chdir(orig_cwd)

        pm = pretty_midi.PrettyMIDI(str(mid_path))
        if mid_path.exists():
            mid_path.unlink(missing_ok=True)

    raw_notes: list[RawNote] = []
    for inst in pm.instruments:
        if inst.is_drum:
            continue
        for n in inst.notes:
            conf = max(0.45, min(1.0, float(n.velocity) / 100.0))
            raw_notes.append(
                RawNote(
                    pitch=int(n.pitch),
                    start_sec=float(n.start),
                    end_sec=float(n.end),
                    confidence=conf,
                )
            )
    raw_notes.sort(key=lambda n: (n.start_sec, n.pitch))
    return raw_notes


def time_stretch_wav(input_path: Path, output_wav: Path, *, tempo_factor: float = 0.75) -> Path:
    """Pitch-preserving time stretch via ffmpeg atempo (0.5..1.0) for clearer fast-run transcription."""
    if not (0.5 <= tempo_factor <= 1.0):
        raise ValueError("tempo_factor must be between 0.5 and 1.0.")
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(input_path),
        "-vn",
        "-filter:a",
        f"atempo={tempo_factor:.4f}",
        str(output_wav),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=120)
    if proc.returncode != 0 or not output_wav.exists():
        raise AudioNormalizationError(f"ffmpeg time-stretch failed: {proc.stderr[-300:]}")
    return output_wav


def transcribe_audio(
    audio_path: Path,
    *,
    backend: TranscriberBackend = "auto",
    slow_mo_factor: float = 1.0,
    onset_threshold: float = 0.5,
    frame_threshold: float = 0.3,
    minimum_note_length_ms: float = 58.0,
    minimum_frequency: float = 70.0,
    maximum_frequency: float = 1400.0,
) -> list[RawNote]:
    """Transcribe guitar audio using YourMT3+, Guitar-FL, Guitar-GAPS, or Basic Pitch.

    When `0.5 <= slow_mo_factor < 1.0`, the isolated guitar audio is pitch-preservingly
    slowed before inference and all note timestamps are scaled back to 1.0x.
    """
    if not (0.5 <= slow_mo_factor <= 1.0):
        raise ValueError("slow_mo_factor must be between 0.5 and 1.0.")

    if slow_mo_factor < 1.0:
        try:
            with tempfile.TemporaryDirectory(prefix="slowmo_") as tmpdir:
                stretched = Path(tmpdir) / "stretched.wav"
                time_stretch_wav(audio_path, stretched, tempo_factor=slow_mo_factor)
                slow_notes = transcribe_audio(
                    stretched,
                    backend=backend,
                    slow_mo_factor=1.0,
                    onset_threshold=onset_threshold,
                    frame_threshold=frame_threshold,
                    minimum_note_length_ms=minimum_note_length_ms,
                    minimum_frequency=minimum_frequency,
                    maximum_frequency=maximum_frequency,
                )
                return [
                    RawNote(
                        pitch=n.pitch,
                        start_sec=n.start_sec * slow_mo_factor,
                        end_sec=n.end_sec * slow_mo_factor,
                        confidence=n.confidence,
                    )
                    for n in slow_notes
                ]
        except AudioNormalizationError:
            pass
    if backend == "yourmt3":
        return transcribe_with_yourmt3(audio_path)
    if backend == "guitar_fl":
        return transcribe_with_guitar_model(audio_path, checkpoint="guitar-fl.pth")
    if backend == "guitar_gaps":
        return transcribe_with_guitar_model(audio_path, checkpoint="guitar-gaps.pth")
    if backend == "basic_pitch":
        return transcribe_with_basic_pitch(
            audio_path,
            onset_threshold=onset_threshold,
            frame_threshold=frame_threshold,
            minimum_note_length_ms=minimum_note_length_ms,
            minimum_frequency=minimum_frequency,
            maximum_frequency=maximum_frequency,
        )

    # auto: prefer YourMT3+ (highest onset & duration F1 in docs/eval.md) > Guitar-FL > Basic Pitch
    if _yourmt3_available():
        try:
            return transcribe_with_yourmt3(audio_path)
        except Exception:
            release_transcriber_vram()
    try:
        import hf_midi_transcription  # noqa: F401

        return transcribe_with_guitar_model(audio_path, checkpoint="guitar-fl.pth")
    except Exception:
        release_transcriber_vram()
        return transcribe_with_basic_pitch(
            audio_path,
            onset_threshold=onset_threshold,
            frame_threshold=frame_threshold,
            minimum_note_length_ms=minimum_note_length_ms,
            minimum_frequency=minimum_frequency,
            maximum_frequency=maximum_frequency,
        )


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
