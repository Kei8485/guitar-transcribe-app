from __future__ import annotations

from dataclasses import dataclass, replace
import gc
from pathlib import Path
from statistics import median
from typing import Any, Callable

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
        # A mix of 2- and 4-beat intervals can have a median of 3 without a
        # single waltz bar. Require actual evidence for triple meter.
        if counts.count(3) > len(counts) / 2:
            beats_per_bar = 3

    return bpm, (beats_per_bar, 4)


def _load_mono_audio(
    audio_path: Path,
    target_sr: int = 22050,
    max_sec: float = 30.0,
) -> tuple[Any, int] | None:
    from math import gcd

    import numpy as np
    import soundfile as sf

    if not audio_path.is_file():
        return None
    try:
        with sf.SoundFile(str(audio_path)) as f:
            sr = int(f.samplerate)
            if sr <= 0:
                return None
            max_frames = max(1, int(round(max_sec * sr)))
            samples = f.read(frames=max_frames, dtype="float32", always_2d=True)
    except Exception:
        return None
    if samples.size == 0:
        return None

    mono = samples.mean(axis=1, dtype=np.float32)
    if sr > target_sr:
        g = gcd(sr, target_sr)
        up = target_sr // g
        down = sr // g
        try:
            from scipy.signal import resample_poly

            mono = resample_poly(mono, up, down).astype(np.float32, copy=False)
            sr = target_sr
        except ImportError:
            # Fallback: low-pass via FFT-based resampling to avoid aliasing
            n_out = max(1, int(round(len(mono) * target_sr / sr)))
            spec = np.fft.rfft(mono)
            out_spec = np.zeros(n_out // 2 + 1, dtype=spec.dtype)
            k = min(len(spec), len(out_spec))
            out_spec[:k] = spec[:k]
            mono = np.fft.irfft(out_spec, n=n_out).astype(np.float32, copy=False) * (n_out / len(mono))
            sr = target_sr
    return mono, sr


def _refine_half_bar_downbeat_phase(
    audio_path: Path,
    beats: list[float],
    downbeats: list[float],
    bpm: float,
    time_signature: tuple[int, int],
) -> list[float]:
    """Check whether beat_this locked onto beat 3 instead of beat 1 in 4/4 time.

    Uses low-frequency percussive onset flux, broadband onset flux, and
    harmonic/spectral novelty across beat boundaries from the opening segment
    of the full-mix audio, requiring multi-cue agreement and bar-by-bar
    consistency so well-aligned tracks are left untouched.
    """
    if time_signature != (4, 4) or len(downbeats) < 2 or len(beats) < 6:
        return downbeats

    beat_period = 60.0 / max(20.0, bpm)
    start_idx = min(range(len(beats)), key=lambda i: abs(beats[i] - downbeats[0]))
    if abs(beats[start_idx] - downbeats[0]) > beat_period * 0.25:
        return downbeats

    phase0_start = start_idx % 4
    phase2_start = (start_idx + 2) % 4
    phase2 = beats[phase2_start::4]
    if len(beats[phase0_start::4]) < 2 or len(phase2) < 2:
        return downbeats

    loaded = _load_mono_audio(audio_path, target_sr=22050, max_sec=30.0)
    if loaded is None:
        return downbeats
    mono, sr = loaded

    import numpy as np

    duration = len(mono) / sr
    if duration < beat_period * 4.0:
        return downbeats

    n_fft = 2048
    hop = 256
    if len(mono) < n_fft:
        return downbeats

    n_frames = 1 + (len(mono) - n_fft) // hop
    if n_frames < 8:
        return downbeats

    window = np.hanning(n_fft).astype(np.float32)
    frames = np.lib.stride_tricks.sliding_window_view(mono, n_fft)[::hop] * window
    spec = np.abs(np.fft.rfft(frames, axis=1))
    log_spec = np.log1p(10.0 * spec)

    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
    low_mask = (freqs >= 30.0) & (freqs <= 180.0)
    full_mask = (freqs >= 30.0) & (freqs <= 8000.0)
    harm_mask = (freqs >= 80.0) & (freqs <= 2000.0)

    diff = np.maximum(0.0, np.diff(log_spec, axis=0, prepend=log_spec[:1]))
    flux_low = diff[:, low_mask].sum(axis=1)
    flux_full = diff[:, full_mask].sum(axis=1)
    harm_spec = log_spec[:, harm_mask]

    fps = sr / hop
    win_frames = max(1, int(round(0.045 * fps)))
    ctx_start = max(1, int(round(0.05 * fps)))
    ctx_end = max(ctx_start + 1, int(round(0.8 * beat_period * fps)))

    def _beat_features(t: float) -> tuple[float, float, float] | None:
        # Timestamp STFT frames at their center sample (i * hop + n_fft / 2)
        idx = int(round((t * sr - 0.5 * n_fft) / hop))
        if idx < ctx_end or idx + ctx_end >= n_frames:
            return None
        lo = max(0, idx - win_frames)
        hi = min(n_frames, idx + win_frames + 1)
        f_low = float(flux_low[lo:hi].max())
        f_full = float(flux_full[lo:hi].max())

        before = harm_spec[idx - ctx_end : idx - ctx_start].mean(axis=0)
        after = harm_spec[idx + ctx_start : idx + ctx_end].mean(axis=0)
        denom = float(np.linalg.norm(before) * np.linalg.norm(after))
        novelty = float(np.clip(1.0 - float(np.dot(before, after)) / denom, 0.0, 1.0)) if denom > 1e-9 else 0.0
        return f_low, f_full, novelty

    pairs: list[tuple[tuple[float, float, float], tuple[float, float, float]]] = []
    for i in range(phase0_start, len(beats) - 2, 4):
        f0 = _beat_features(beats[i])
        f2 = _beat_features(beats[i + 2])
        if f0 is not None and f2 is not None:
            pairs.append((f0, f2))
    if len(pairs) < 2:
        return downbeats

    feats0 = [p[0] for p in pairs]
    feats2 = [p[1] for p in pairs]

    def _robust_level(vals: list[float]) -> float:
        return 0.5 * float(np.mean(vals)) + 0.5 * float(median(vals))

    def _rel_advantage(idx: int) -> float:
        m0 = _robust_level([f[idx] for f in feats0])
        m2 = _robust_level([f[idx] for f in feats2])
        return (m2 - m0) / (m2 + m0 + 1e-9)

    rel_low = _rel_advantage(0)
    rel_full = _rel_advantage(1)
    rel_harm = _rel_advantage(2)
    rels = (rel_low, rel_full, rel_harm)

    # Never flip if broadband onset or harmonic novelty strongly contradicts phase2
    if rel_full < -0.05 or rel_harm < -0.05:
        return downbeats

    bass_override = False
    if rel_low < -0.05:
        # Permit strong joint harmonic + broadband agreement to override a
        # contradicting low-frequency cue when their combined advantage clearly
        # outweighs the opposing bass cue and repeated bar-level evidence exists.
        joint_adv = rel_full + rel_harm
        if (
            len(pairs) < 3
            or rel_full < 0.06
            or rel_harm < 0.06
            or joint_adv < 0.18
            or joint_adv <= abs(rel_low) + 0.06
        ):
            return downbeats
        bass_override = True
    else:
        # Require independent agreement across at least two cues (e.g. harmonic +
        # broadband with near-neutral bass, or bass + harmonic/broadband)
        supporting = [r for r in rels if r > 0.04]
        if len(supporting) < 2 or (sum(supporting) / len(supporting)) < 0.08:
            return downbeats

    # Check bar-by-bar consistency across paired (phase0, phase2) beats from
    # the same bar, weighted by positive cue evidence so neutral cues do not
    # drown out agreeing cues.
    raw_weights = [max(0.0, r) for r in rels]
    w_sum = sum(raw_weights)
    if w_sum <= 1e-9:
        return downbeats
    weights = [w / w_sum for w in raw_weights]

    scale = [
        max(1e-9, _robust_level([f[k] for f in feats0 + feats2]))
        for k in range(3)
    ]
    wins = 0
    for f0, f2 in pairs:
        s0 = sum(weights[k] * (f0[k] / scale[k]) for k in range(3))
        s2 = sum(weights[k] * (f2[k] / scale[k]) for k in range(3))
        if s2 > s0:
            wins += 1
    min_win_rate = 0.65 if bass_override else 0.60
    if wins / len(pairs) < min_win_rate:
        return downbeats

    return phase2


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
        half_bars = sum(abs(d - expected_bar / 2) < expected_bar * 0.1 for d in bar_durs)
        if abs(med_bar - expected_bar) > expected_bar * 0.25 or half_bars >= 2:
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

    if tracker_fn is None:
        downbeats = _refine_half_bar_downbeat_phase(audio_path, beats, downbeats, bpm, time_sig)

    return BeatTrackResult(beats=beats, downbeats=downbeats, bpm=bpm, time_signature=time_sig)


def warp_notes_to_downbeats(
    notes: list[RawNote],
    downbeats: list[float],
    bpm: float,
    time_signature: tuple[int, int] = (4, 4),
) -> tuple[list[RawNote], float, list[SyncPoint]]:
    """Piecewise-linearly map real audio timestamps onto a constant-BPM bar grid.

    For a partial pickup the theoretical start of bar one may precede the
    recording. Return that negative offset and relative, nonnegative sync points.
    """
    if not notes or not downbeats:
        return notes, (notes[0].start_sec if notes else 0.0), []

    bar_sec = (60.0 / max(1.0, bpm)) * time_signature[0] * (4.0 / max(1, time_signature[1]))
    anchors = list(downbeats)
    # Preserve pickup notes played before the first detected downbeat by prepending a pickup bar anchor
    has_pickup = any(n.start_sec < anchors[0] - 0.08 for n in notes)
    if has_pickup:
        # Use a full bar of grid time even when the file starts mid-measure.
        # Clamping the anchor to zero stretches the pickup and changes its rhythm.
        period = anchors[1] - anchors[0] if len(anchors) > 1 else bar_sec
        if not 0.8 * bar_sec <= period <= 1.2 * bar_sec:
            period = bar_sec
        anchors.insert(0, anchors[0] - period)
    offset = min(0.0, anchors[0])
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
        s_new = _map_time(n.start_sec) + offset
        e_new = max(s_new + 0.02, _map_time(n.end_sec) + offset)
        warped.append(replace(n, start_sec=s_new, end_sec=e_new))

    sync_points = [SyncPoint(bar=i, timeSec=round(d - offset, 4)) for i, d in enumerate(anchors)]
    return warped, round(offset, 4), sync_points
