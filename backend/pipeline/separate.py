from __future__ import annotations

from dataclasses import dataclass
import gc
import math
from pathlib import Path
import re
from typing import Callable


class NoGuitarDetectedError(ValueError):
    """Raised when the separated guitar stem contains negligible guitar energy."""


@dataclass(slots=True)
class SeparationResult:
    guitar_stem: Path
    rms_db: float
    active_ratio: float
    model_used: str
    is_solo_guitar: bool = False
    non_guitar_rms_db: float | None = None


def _release_vram() -> None:
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def check_guitar_presence(
    stem_path: Path,
    *,
    min_rms_db: float = -42.0,
    min_active_ratio: float = 0.03,
) -> tuple[bool, float, float]:
    """Return (has_guitar, rms_db, active_frame_ratio) for a separated guitar stem."""
    import numpy as np
    import soundfile as sf

    data, sr = sf.read(str(stem_path), dtype="float32", always_2d=True)
    if data.size == 0:
        return False, -120.0, 0.0

    # Measure per-channel RMS and take max so opposite-phase stereo channels don't cancel out
    ch_rms = [float(np.sqrt(np.mean(data[:, c] * data[:, c]))) for c in range(data.shape[1])]
    rms = max(ch_rms)
    rms_db = 20.0 * math.log10(max(rms, 1e-9))

    frame_len = max(1, int(sr * 0.05))
    num_frames = data.shape[0] // frame_len
    if num_frames == 0:
        return rms_db >= min_rms_db, round(rms_db, 2), (1.0 if rms_db >= min_rms_db else 0.0)

    usable = data[: num_frames * frame_len].reshape(num_frames, frame_len, data.shape[1])
    frame_rms = np.sqrt(np.mean(usable * usable, axis=1)).max(axis=1)
    frame_db = 20.0 * np.log10(np.maximum(frame_rms, 1e-9))
    active_ratio = float(np.mean(frame_db >= -45.0))

    has_guitar = rms_db >= min_rms_db and active_ratio >= min_active_ratio
    return has_guitar, round(rms_db, 2), round(active_ratio, 4)


def _match_guitar_stem(paths: list[Path]) -> Path | None:
    """Match the exact stem tag emitted by audio-separator (e.g. `_(guitar)_model` or `(Guitar)`)."""
    stem_tag_re = re.compile(r"\(guitar\)", re.IGNORECASE)
    for p in paths:
        if p.exists() and stem_tag_re.search(p.stem):
            return p
    return next((p for p in paths if p.exists() and p.stem.lower() == "guitar"), None)


def _run_audio_separator_with_stats(
    audio_path: Path, out_dir: Path, model_name: str
) -> tuple[Path, float | None, float | None]:
    from audio_separator.separator import Separator

    out_dir.mkdir(parents=True, exist_ok=True)
    model_cache = Path.home() / ".cache" / "audio-separator-models"
    model_cache.mkdir(parents=True, exist_ok=True)

    separator = Separator(
        model_file_dir=str(model_cache),
        output_dir=str(out_dir),
        output_format="WAV",
        use_autocast=True,
        mdxc_params={"segment_size": 256, "override_model_segment_size": False, "batch_size": 1, "overlap": None, "pitch_shift": 0},
        demucs_params={"segment_size": "Default", "shifts": 1, "overlap": 0.25, "segments_enabled": True},
    )
    try:
        separator.load_model(model_filename=model_name)
        output_files = separator.separate(str(audio_path))
    finally:
        del separator
        _release_vram()

    resolved = [out_dir / Path(p).name for p in output_files]
    guitar_path = _match_guitar_stem(resolved)
    if guitar_path is None:
        raise RuntimeError(f"Model {model_name} did not produce a guitar stem in {out_dir}")

    # Measure non-guitar stem energy to detect drumless solo guitar, then remove to save disk space
    max_other_rms_db: float | None = None
    max_other_active: float | None = None
    for p in resolved:
        if p != guitar_path and p.exists():
            _, other_rms_db, other_active = check_guitar_presence(p)
            max_other_rms_db = (
                other_rms_db if max_other_rms_db is None else max(max_other_rms_db, other_rms_db)
            )
            max_other_active = (
                other_active if max_other_active is None else max(max_other_active, other_active)
            )
            p.unlink(missing_ok=True)

    return guitar_path, max_other_rms_db, max_other_active


def _run_audio_separator(audio_path: Path, out_dir: Path, model_name: str) -> Path:
    guitar_path, _, _ = _run_audio_separator_with_stats(audio_path, out_dir, model_name)
    return guitar_path


def separate_guitar_stem(
    audio_path: Path,
    out_dir: Path,
    *,
    model_name: str = "BS-Roformer-SW.ckpt",
    fallback_model: str = "htdemucs_6s.yaml",
    allow_no_guitar: bool = False,
    separator_fn: Callable[[Path, Path, str], Path] | None = None,
) -> SeparationResult:
    """Isolate the guitar stem with BS-Roformer-SW (4 GB VRAM safe) and verify guitar presence."""
    def _run(path: Path, dest: Path, model: str) -> tuple[Path, float | None, float | None]:
        if separator_fn is not None:
            return separator_fn(path, dest, model), None, None
        return _run_audio_separator_with_stats(path, dest, model)

    used_model = model_name
    primary_failed = False
    guitar_stem: Path | None = None
    max_other_rms_db: float | None = None
    max_other_active: float | None = None

    try:
        guitar_stem, max_other_rms_db, max_other_active = _run(audio_path, out_dir, model_name)
    except Exception:
        if not fallback_model or fallback_model == model_name:
            raise
        primary_failed = True

    # Run fallback outside the except block so traceback frames don't pin GPU tensors
    if primary_failed:
        _release_vram()
        used_model = fallback_model
        guitar_stem, max_other_rms_db, max_other_active = _run(audio_path, out_dir, fallback_model)

    assert guitar_stem is not None
    has_guitar, rms_db, active_ratio = check_guitar_presence(guitar_stem)
    if not has_guitar and not allow_no_guitar:
        raise NoGuitarDetectedError(
            f"No guitar detected in separated stem (RMS={rms_db} dBFS, active={active_ratio:.1%}). "
            "Pass allow_no_guitar=True to transcribe anyway."
        )

    is_solo_guitar = (
        max_other_rms_db is not None
        and max_other_active is not None
        and (max_other_rms_db < -42.0 or max_other_rms_db < rms_db - 22.0)
        and max_other_active < 0.05
    )

    return SeparationResult(
        guitar_stem=guitar_stem,
        rms_db=rms_db,
        active_ratio=active_ratio,
        model_used=used_model,
        is_solo_guitar=is_solo_guitar,
        non_guitar_rms_db=max_other_rms_db,
    )
