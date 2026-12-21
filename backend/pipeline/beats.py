from __future__ import annotations

from dataclasses import dataclass, replace
import gc
from pathlib import Path
from statistics import median
from typing import Callable

from pipeline.score import RawNote, SyncPoint


@dataclass(slots=True)
class BeatTrackResult:
    beats: list[float]
    downbeats: list[float]
    bpm: float
    time_signature: tuple[int, int] = (4, 4)


def _release_vram() -> None:
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def _run_beat_this(audio_path: Path) -> tuple[list[float], list[float]]:
    import torch
    from beat_this.inference import File2Beats

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tracker = File2Beats(
        checkpoint_path="final0",
        device=device,
        float16=(device == "cuda"),
        dbn=False,
    )
    try:
        beats, downbeats = tracker(str(audio_path))
    finally:
        del tracker
        _release_vram()

    return [float(b) for b in beats], [float(d) for d in downbeats]


def _infer_bpm_and_meter(beats: list[float], downbeats: list[float]) -> tuple[float, tuple[int, int]]:
    if len(beats) >= 2:
        ibis = [beats[i + 1] - beats[i] for i in range(len(beats) - 1) if 0.25 <= (beats[i + 1] - beats[i]) <= 1.5]
        bpm = round(60.0 / median(ibis), 1) if ibis else 120.0
    else:
        bpm = 120.0

    beats_per_bar = 4
    if len(downbeats) >= 2 and len(beats) >= 4:
        counts: list[int] = []
        for i in range(len(downbeats) - 1):
            lo, hi = downbeats[i] - 0.04, downbeats[i + 1] - 0.04
            cnt = sum(1 for b in beats if lo <= b < hi)
            if 2 <= cnt <= 6:
                counts.append(cnt)
        if counts:
            med_cnt = round(median(counts))
            if med_cnt in (3, 4):
                beats_per_bar = med_cnt

    return bpm, (beats_per_bar, 4)


def track_beats(
    audio_path: Path,
    *,
    tracker_fn: Callable[[Path], tuple[list[float], list[float]]] | None = None,
) -> BeatTrackResult:
    """Detect beats and downbeats from full-mix audio using beat_this."""
    runner = tracker_fn or _run_beat_this
    beats, downbeats = runner(audio_path)
    beats = sorted(b for b in beats if b >= 0.0)
    downbeats = sorted(d for d in downbeats if d >= 0.0)
    bpm, time_sig = _infer_bpm_and_meter(beats, downbeats)

    # If downbeats drift to half-bars (common on fusion/jazz), reconstruct every Nth beat from `beats`
    if len(downbeats) >= 3:
        expected_bar = (60.0 / max(20.0, bpm)) * time_sig[0]
        bar_durs = [downbeats[i + 1] - downbeats[i] for i in range(len(downbeats) - 1)]
        med_bar = median(bar_durs)
        if abs(med_bar - expected_bar) > expected_bar * 0.25:
            step = time_sig[0]
            rebuilt: list[float] = []
            if len(beats) >= step + 1:
                anchor = downbeats[0]
                start_idx = min(range(len(beats)), key=lambda i: abs(beats[i] - anchor))
                cand = beats[start_idx::step]
                if len(cand) >= 2:
                    cand_med = median(cand[i + 1] - cand[i] for i in range(len(cand) - 1))
                    if abs(cand_med - expected_bar) <= expected_bar * 0.25:
                        rebuilt = cand
            downbeats = rebuilt

    return BeatTrackResult(beats=beats, downbeats=downbeats, bpm=bpm, time_signature=time_sig)


def warp_notes_to_downbeats(
    notes: list[RawNote],
    downbeats: list[float],
    bpm: float,
    time_signature: tuple[int, int] = (4, 4),
) -> tuple[list[RawNote], float, list[SyncPoint]]:
    """Piecewise-linearly map real audio timestamps onto a constant-BPM bar grid.

    Returns (warped_notes, grid_offset_sec=0.0, sync_points) so variable-tempo
    performances quantize cleanly to bars while `sync_points` preserve real bar times.
    """
    if not notes or not downbeats:
        return notes, (notes[0].start_sec if notes else 0.0), []

    bar_sec = (60.0 / max(1.0, bpm)) * time_signature[0] * (4.0 / max(1, time_signature[1]))
    anchors = list(downbeats)
    # Preserve pickup notes played before the first detected downbeat by prepending a pickup bar anchor
    has_pickup = any(n.start_sec < anchors[0] - 0.08 for n in notes)
    if has_pickup and anchors[0] >= bar_sec * 0.2:
        anchors.insert(0, max(0.0, anchors[0] - bar_sec))
    if len(anchors) == 1:
        anchors.append(anchors[0] + bar_sec)

    def _map_time(t: float) -> float:
        if t <= anchors[0]:
            return max(0.0, t - anchors[0])
        for i in range(len(anchors) - 1):
            d0, d1 = anchors[i], anchors[i + 1]
            if t <= d1:
                frac = (t - d0) / max(1e-4, d1 - d0)
                return (i + frac) * bar_sec
        # Extrapolate past last downbeat using the median bar duration
        last_dur = max(1e-4, anchors[-1] - anchors[-2])
        return (len(anchors) - 1) * bar_sec + (t - anchors[-1]) * (bar_sec / last_dur)

    warped: list[RawNote] = []
    for n in notes:
        s_new = _map_time(n.start_sec)
        e_new = max(s_new + 0.02, _map_time(n.end_sec))
        warped.append(replace(n, start_sec=s_new, end_sec=e_new))

    sync_points = [SyncPoint(bar=i, timeSec=round(d, 4)) for i, d in enumerate(anchors)]
    return warped, 0.0, sync_points
