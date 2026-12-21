from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from statistics import median
from typing import Literal

from pipeline.score import Bar, Note, SyncPoint

TechniqueSlide = Literal["legato", "shift"]


@dataclass(slots=True)
class NoteSpan:
    bar_idx: int
    beat_idx: int
    note: Note
    start_sec: float
    end_sec: float


def _score_time_to_audio_sec(
    score_sec: float,
    bar_sec: float,
    offset_sec: float,
    sync_points: list[SyncPoint],
) -> float:
    if len(sync_points) >= 2:
        base_off = offset_sec if sync_points[0].time_sec == 0.0 else 0.0
        bar_f = score_sec / max(0.05, bar_sec)
        idx = min(len(sync_points) - 2, max(0, int(bar_f)))
        frac = bar_f - idx
        t0, t1 = sync_points[idx].time_sec, sync_points[idx + 1].time_sec
        return base_off + t0 + frac * (t1 - t0)
    if len(sync_points) == 1:
        base_off = offset_sec if sync_points[0].time_sec == 0.0 else 0.0
        return base_off + sync_points[0].time_sec + score_sec
    return offset_sec + score_sec


def _collect_monophonic_spans(
    bars: list[Bar],
    bpm: float,
    offset_sec: float,
    time_signature: tuple[int, int],
    sync_points: list[SyncPoint],
) -> list[NoteSpan]:
    quarter_sec = 60.0 / max(20.0, bpm)
    bar_sec = quarter_sec * time_signature[0] * (4.0 / max(1, time_signature[1]))
    dur_q = {1: 4.0, 2: 2.0, 4: 1.0, 8: 0.5, 16: 0.25, 32: 0.125}

    spans: list[NoteSpan] = []
    for b_idx, bar in enumerate(bars):
        pos_q = b_idx * time_signature[0] * (4.0 / max(1, time_signature[1]))
        for bt_idx, beat in enumerate(bar.beats):
            d_q = dur_q[beat.duration]
            if beat.dotted:
                d_q *= 1.5
            if beat.tuplet == 3:
                d_q *= 2.0 / 3.0
            s_score = pos_q * quarter_sec
            e_score = (pos_q + d_q) * quarter_sec
            if not beat.rest and len(beat.notes) == 1:
                s_aud = _score_time_to_audio_sec(s_score, bar_sec, offset_sec, sync_points)
                e_aud = _score_time_to_audio_sec(e_score, bar_sec, offset_sec, sync_points)
                n0 = beat.notes[0]
                if n0.tie and spans and spans[-1].note.string == n0.string and spans[-1].note.pitch == n0.pitch:
                    spans[-1].end_sec = max(spans[-1].end_sec, e_aud)
                elif not n0.tie:
                    spans.append(NoteSpan(b_idx, bt_idx, n0, s_aud, e_aud))
            pos_q += d_q
    return spans


def _classify_pitch_contour(midi_curve: list[float], nominal_pitch: int) -> tuple[Literal[2, 4] | None, bool]:
    """Detect bend (half=2, full=4) and vibrato from a per-frame MIDI pitch contour."""
    valid = [p for p in midi_curve if abs(p - nominal_pitch) <= 3.5]
    if len(valid) < 6:
        return None, False

    # Trim trailing 15% of frames so the next ascending legato note does not bleed in as a fake bend
    body_end = max(5, int(len(valid) * 0.85))
    body = valid[:body_end]
    start_ref = median(body[: max(2, len(body) // 4)])
    diffs = [p - start_ref for p in body]

    def _has_sustained_rise(threshold: float, min_run: int = 3) -> bool:
        run = 0
        for d in diffs:
            if d >= threshold:
                run += 1
                if run >= min_run:
                    return True
            else:
                run = 0
        return False

    if _has_sustained_rise(1.45, min_run=3):
        return 4, False
    if _has_sustained_rise(0.75, min_run=3):
        return 2, False

    # Vibrato: oscillatory pitch deviation around median (>= 3 sign flips, 0.20..0.70 semitone amplitude)
    med_p = median(body)
    centered = [p - med_p for p in body]
    amp = max(abs(x) for x in centered)
    if 0.20 <= amp <= 0.70 and len(body) >= 12:
        signs = [1 if x > 0.08 else (-1 if x < -0.08 else 0) for x in centered]
        nz = [s for s in signs if s != 0]
        flips = sum(1 for i in range(1, len(nz)) if nz[i] != nz[i - 1])
        if flips >= 3:
            return None, True

    return None, False


def annotate_techniques_from_audio(
    audio_path: Path,
    bars: list[Bar],
    *,
    bpm: float,
    offset_sec: float = 0.0,
    time_signature: tuple[int, int] = (4, 4),
    sync_points: list[SyncPoint] | None = None,
    min_midi: int = 36,
) -> list[Bar]:
    """Annotate Lead bars with DSP-detected bends, vibrato, slides, and hammer-ons/pull-offs."""
    import librosa
    import numpy as np

    spans = _collect_monophonic_spans(bars, bpm, offset_sec, time_signature, sync_points or [])
    if not spans:
        return bars

    y, sr = librosa.load(str(audio_path), sr=22050, mono=True)
    if y.size == 0:
        return bars

    hop = 256
    f0, _, _ = librosa.pyin(
        y,
        fmin=float(librosa.midi_to_hz(max(24, min_midi - 2))),
        fmax=float(librosa.note_to_hz("E6")),
        sr=sr,
        hop_length=hop,
    )
    times = librosa.times_like(f0, sr=sr, hop_length=hop)

    # High-frequency (>2 kHz) spectral flux proxy for pick-attack sharpness
    stft = np.abs(librosa.stft(y, n_fft=1024, hop_length=hop))
    freqs = librosa.fft_frequencies(sr=sr, n_fft=1024)
    hf_mask = freqs >= 2000.0
    hf_energy = np.mean(stft[hf_mask, :], axis=0)
    total_energy = np.mean(stft, axis=0) + 1e-7
    hf_ratio = hf_energy / total_energy

    def _frames_for(t0: float, t1: float) -> list[int]:
        i0 = int(np.searchsorted(times, max(0.0, t0)))
        i1 = int(np.searchsorted(times, max(t0, t1)))
        return list(range(max(0, i0), min(len(times), max(i0 + 1, i1))))

    # Measure onset HF pick-attack ratio per note
    onset_ratios: list[float] = []
    for sp in spans:
        fr = _frames_for(sp.start_sec - 0.015, sp.start_sec + 0.035)
        onset_ratios.append(float(np.max(hf_ratio[fr])) if fr else 0.0)
    med_attack = median(onset_ratios) if onset_ratios else 0.0

    # 1. Per-note bend & vibrato from F0 contour (require >=0.24s so fast 16ths aren't misread)
    for sp in spans:
        if (sp.end_sec - sp.start_sec) < 0.24:
            continue
        fr = _frames_for(sp.start_sec, sp.end_sec)
        midi_vals = [float(librosa.hz_to_midi(f0[i])) for i in fr if not np.isnan(f0[i]) and f0[i] > 0]
        bend, vib = _classify_pitch_contour(midi_vals, sp.note.pitch)
        if bend is not None:
            sp.note.bend = bend
        elif vib:
            sp.note.vibrato = True

    # 2. Pairwise same-string slides & hammer-ons/pull-offs
    for idx in range(len(spans) - 1):
        a = spans[idx]
        b = spans[idx + 1]
        if a.note.string != b.note.string:
            continue
        fret_diff = abs(b.note.fret - a.note.fret)
        gap = b.start_sec - a.end_sec
        if fret_diff == 0 or gap > 0.045:
            continue

        # Check F0 transition between a and b for a directional continuous slide glide
        trans_fr = _frames_for(a.end_sec - 0.04, b.start_sec + 0.04)
        trans_midi = [float(librosa.hz_to_midi(f0[i])) for i in trans_fr if not np.isnan(f0[i]) and f0[i] > 0]
        lo_p, hi_p = min(a.note.pitch, b.note.pitch), max(a.note.pitch, b.note.pitch)
        mid_points = [p for p in trans_midi if (lo_p + 0.35) < p < (hi_p - 0.35)]
        direction = 1 if b.note.pitch > a.note.pitch else -1
        is_directional = (
            len(mid_points) >= 2
            and (mid_points[-1] - mid_points[0]) * direction > 0.25
        )
        if fret_diff >= 2 and is_directional and a.note.bend is None:
            a.note.slide = "legato"
            continue

        # Soft attack on b (significantly less HF pick click than median) -> hammer-on / pull-off
        if 1 <= fret_diff <= 4 and med_attack > 0.0 and onset_ratios[idx + 1] < med_attack * 0.72:
            a.note.hammer_on = True

    return bars
