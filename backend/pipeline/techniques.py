from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from statistics import median
from typing import Literal

from pipeline.score import Bar, Note, SyncPoint
from pipeline.sustain import _has_energy_attack, _has_spectral_flux_spike

TechniqueSlide = Literal["legato", "shift"]


@dataclass(slots=True)
class NoteSpan:
    bar_idx: int
    beat_idx: int
    note: Note
    start_sec: float
    end_sec: float
    tied_notes: list[Note] = field(default_factory=list)
    start_beat_seq: int = 0
    end_beat_seq: int = 0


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
    beat_seq = 0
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
                    spans[-1].end_beat_seq = beat_seq
                    spans[-1].tied_notes.append(n0)
                elif not n0.tie:
                    spans.append(NoteSpan(b_idx, bt_idx, n0, s_aud, e_aud, start_beat_seq=beat_seq, end_beat_seq=beat_seq))
            pos_q += d_q
            beat_seq += 1
    return spans


def _classify_pitch_contour(midi_curve: list[float], nominal_pitch: int) -> tuple[Literal[2, 4] | None, bool]:
    """Detect bend (half=2, full=4) and vibrato from a per-frame MIDI pitch contour."""
    valid = [p for p in midi_curve if abs(p - nominal_pitch) <= 3.5]
    if len(valid) < 6:
        return None, False

    # Trim trailing 15% of frames so the next ascending legato note does not bleed in as a fake bend
    body = midi_curve[:max(5, int(len(midi_curve) * 0.85))]

    def _has_bend(target: int) -> bool:
        # The preceding note may leak into the start of a quantized span.
        # Require movement FROM the fretted pitch, not just a rise TO it.
        if target == 1:
            tol = 0.20
            min_crossing = 2
            min_held = 4
        else:
            tol = 0.35
            min_crossing = 1
            min_held = 3

        base_frames = crossing_frames = held = 0
        reached_peak = False
        for pitch in body:
            delta = pitch - nominal_pitch
            if abs(delta) <= tol:
                base_frames += 1
                crossing_frames = 0
                held = 0
            elif base_frames >= 2 and tol < delta < target - tol:
                crossing_frames += 1
                held = 0
            elif crossing_frames >= min_crossing and abs(delta - target) <= tol:
                held += 1
                if held >= min_held:
                    reached_peak = True
                    return True
            else:
                # Unvoiced frames, abrupt steps and overshoots break the gesture.
                base_frames = crossing_frames = held = 0
        return reached_peak

    if _has_bend(2):
        return 4, False

    finite = [p for p in body if math.isfinite(p)]
    flips = 0
    amp = 0.0
    if len(finite) >= 12:
        med_p = median(finite)
        centered = [p - med_p for p in finite]
        amp = max(abs(x) for x in centered)
        signs = [1 if x > 0.08 else (-1 if x < -0.08 else 0) for x in centered]
        nz = [s for s in signs if s != 0]
        flips = sum(1 for i in range(1, len(nz)) if nz[i] != nz[i - 1])

    is_oscillating = len(finite) >= 12 and flips >= 3

    def _drops_back_after_peak() -> bool:
        seen_peak = False
        for p in body:
            if not math.isfinite(p):
                continue
            delta = p - nominal_pitch
            if delta >= 0.80:
                seen_peak = True
            elif seen_peak and delta < 0.25:
                return True
        return False

    if _has_bend(1) and not (is_oscillating and _drops_back_after_peak()):
        return 2, False

    # Vibrato: oscillatory pitch deviation around median (>= 3 sign flips, 0.20..0.70 semitone amplitude)
    if is_oscillating and 0.20 <= amp <= 0.70:
        return None, True

    return None, False


def _has_split_bend_contour(
    midi_curve: list[float],
    nominal_pitch: int,
    target: int,
    boundary_idx: int,
) -> bool:
    """Detect a genuine gradual bend glide across the actual note boundary with a sustained target."""
    if target not in (1, 2) or len(midi_curve) < 14:
        return False

    # Trim trailing 15% so a following ascending note does not bleed into the target hold
    body = midi_curve[:max(12, int(len(midi_curve) * 0.85))]
    if target == 2:
        # Real guitar bends often begin rising immediately after the pick attack
        # (e.g. +0.5 -> +0.6 -> +0.9 -> +1.2 -> +1.5 -> +1.8 -> +2.0) and hold
        # on the follower side for >= 200 ms.
        cross_lo, cross_hi = 0.20, 1.75
        hold_lo, hold_hi = 1.70, 2.40
        min_crossing = 4
        min_held = 18
        min_crossing_span = 0.80
        if boundary_idx < 2 or (len(body) - boundary_idx) < 6:
            return False

        crossing_frames = 0
        held_frames = 0
        glide_start_idx = -1
        glide_end_idx = -1
        min_crossing_delta = float("inf")
        max_crossing_delta = 0.0
        prev_delta: float | None = None

        def _reset2() -> None:
            nonlocal crossing_frames, held_frames
            nonlocal glide_start_idx, glide_end_idx, min_crossing_delta, max_crossing_delta, prev_delta
            crossing_frames = held_frames = 0
            glide_start_idx = glide_end_idx = -1
            min_crossing_delta = float("inf")
            max_crossing_delta = 0.0
            prev_delta = None

        for i, pitch in enumerate(body):
            delta = pitch - nominal_pitch
            if not math.isfinite(delta):
                if held_frames == 0:
                    _reset2()
                continue
            if held_frames == 0 and delta <= cross_lo and crossing_frames == 0:
                prev_delta = delta
            elif held_frames == 0 and cross_lo < delta < cross_hi:
                if (
                    crossing_frames == 0
                    and delta <= 0.70
                ) or (
                    crossing_frames > 0
                    and prev_delta is not None
                    and (delta - prev_delta) <= 0.45
                    and delta >= max_crossing_delta - 0.10
                ):
                    if crossing_frames == 0:
                        glide_start_idx = i
                    crossing_frames += 1
                    min_crossing_delta = min(min_crossing_delta, delta)
                    max_crossing_delta = max(max_crossing_delta, delta)
                    prev_delta = delta
                else:
                    _reset2()
            elif (
                crossing_frames >= min_crossing
                and (max_crossing_delta - min_crossing_delta) >= min_crossing_span
                and hold_lo <= delta <= hold_hi
            ):
                if held_frames == 0:
                    glide_end_idx = i
                held_frames += 1
                prev_delta = delta
                if held_frames >= min_held:
                    if glide_start_idx <= boundary_idx + 2 and i >= boundary_idx + min_held // 2:
                        return True
            else:
                _reset2()
        return False

    # target == 1: At hop=256 / 22050 Hz (~11.6 ms/frame), ordinary pYIN smoothing across a fret step
    # is ~1-3 frames. Require a longer gradual glide (>=5 frames) and sustained hold.
    min_base = 3
    base_tol = 0.20
    cross_lo, cross_hi = 0.20, 0.80
    hold_lo, hold_hi = 0.80, 1.20
    min_crossing = 5
    min_held = 5
    min_crossing_span = 0.35
    if boundary_idx < 4 or (len(body) - boundary_idx) < 6:
        return False

    base_frames = 0
    crossing_frames = 0
    held_frames = 0
    glide_start_idx = -1
    glide_end_idx = -1
    min_crossing_delta = float("inf")
    max_crossing_delta = 0.0
    prev_delta: float | None = None

    def _reset() -> None:
        nonlocal base_frames, crossing_frames, held_frames
        nonlocal glide_start_idx, glide_end_idx, min_crossing_delta, max_crossing_delta, prev_delta
        base_frames = crossing_frames = held_frames = 0
        glide_start_idx = glide_end_idx = -1
        min_crossing_delta = float("inf")
        max_crossing_delta = 0.0
        prev_delta = None

    for i, pitch in enumerate(body):
        delta = pitch - nominal_pitch
        if crossing_frames == 0 and abs(delta) <= base_tol:
            base_frames += 1
            held_frames = 0
            prev_delta = delta
        elif base_frames >= min_base and held_frames == 0 and cross_lo < delta < cross_hi:
            # Reject abrupt fret jumps (>0.45 st/frame) and downward reversals
            if prev_delta is not None and (delta - prev_delta) <= 0.45 and delta >= max_crossing_delta - 0.10:
                if crossing_frames == 0:
                    glide_start_idx = i
                crossing_frames += 1
                min_crossing_delta = min(min_crossing_delta, delta)
                max_crossing_delta = max(max_crossing_delta, delta)
                prev_delta = delta
            else:
                _reset()
        elif (
            crossing_frames >= min_crossing
            and (max_crossing_delta - min_crossing_delta) >= min_crossing_span
            and hold_lo <= delta <= hold_hi
        ):
            if held_frames == 0:
                glide_end_idx = i
            held_frames += 1
            prev_delta = delta
            if held_frames >= min_held:
                # Require the glide to actually straddle the note boundary and hold on the follower side
                if (
                    glide_start_idx <= boundary_idx + 2
                    and glide_end_idx >= boundary_idx - 2
                    and i >= boundary_idx + min_held - 2
                ):
                    return True
        else:
            # Unvoiced frames (NaN), abrupt legato steps, and overshoots break the gesture.
            _reset()

    return False


def _merge_span_as_tie(head: NoteSpan, follower: NoteSpan) -> None:
    """Convert a split-bend follower span (and its ties) into tied continuations of head."""
    head.end_sec = max(head.end_sec, follower.end_sec)
    head.end_beat_seq = max(head.end_beat_seq, follower.end_beat_seq)
    for note in (follower.note, *follower.tied_notes):
        note.pitch = head.note.pitch
        note.string = head.note.string
        note.fret = head.note.fret
        note.tie = True
        note.bend = None
        note.vibrato = None
        note.slide = None
        note.hammer_on = None
        head.tied_notes.append(note)


def annotate_techniques_from_audio(
    audio_path: Path,
    bars: list[Bar],
    *,
    bpm: float,
    offset_sec: float = 0.0,
    time_signature: tuple[int, int] = (4, 4),
    sync_points: list[SyncPoint] | None = None,
    min_midi: int = 36,
    merge_split_bends: bool = True,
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
    y = np.ascontiguousarray(y, dtype=np.float32)
    audio_dur = float(y.size) / float(sr)

    def _has_pick_attack(t_boundary: float, prev_start: float, curr_end: float) -> bool:
        return _has_energy_attack(
            y,
            sr,
            t_boundary,
            prev_start,
            curr_end,
            max_rise_db=3.0,
            max_dip_rise_db=5.0,
        ) or _has_spectral_flux_spike(
            y,
            sr,
            t_boundary,
            prev_start,
            curr_end,
            max_flux_ratio=2.5,
            min_flux_abs=1.5,
        )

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

    # 0. Conservatively reconstruct full-step bends split into 2 or 3 adjacent MIDI notes
    if merge_split_bends:
        merged_spans: list[NoteSpan] = []
        merged_onset_ratios: list[float] = []
        idx = 0
        while idx < len(spans):
            head = spans[idx]
            merged_count = 1

            if head.note.bend is None:
                for group_len in (2, 3):
                    if idx + group_len > len(spans):
                        continue
                    group = spans[idx : idx + group_len]
                    p0 = head.note.pitch
                    if group_len == 2:
                        if group[1].note.pitch != p0 + 2:
                            continue
                    else:
                        if group[1].note.pitch != p0 + 1 or group[2].note.pitch != p0 + 2:
                            continue

                    # Reject fast runs: require enough combined duration for a real bend + hold
                    if (group[-1].end_sec - head.start_sec) < 0.40:
                        continue

                    # Require sustained target hold relative to the brief pre-bend base
                    if (group[-1].end_sec - group[1].start_sec) < 1.5 * (head.end_sec - head.start_sec):
                        continue

                    # Never merge across rests or chords: require strict beat adjacency and tight timing
                    contiguous = all(
                        group[k + 1].start_beat_seq == group[k].end_beat_seq + 1
                        and -0.02 <= (group[k + 1].start_sec - group[k].end_sec) <= 0.045
                        for k in range(group_len - 1)
                    )
                    if not contiguous:
                        continue

                    # Require no pick attack on any follower boundary
                    if any(
                        _has_pick_attack(group[k].start_sec, group[k - 1].start_sec, group[k].end_sec)
                        for k in range(1, group_len)
                    ):
                        continue

                    fr = _frames_for(head.start_sec, group[-1].end_sec)
                    if not fr:
                        continue
                    boundary_frame = int(np.searchsorted(times, max(0.0, group[1].start_sec)))
                    boundary_idx = boundary_frame - fr[0]
                    midi_vals = librosa.hz_to_midi(f0[fr]).tolist()
                    if _has_split_bend_contour(midi_vals, p0, 2, boundary_idx):
                        for follower in group[1:]:
                            _merge_span_as_tie(head, follower)
                        head.note.bend = 4
                        head.note.vibrato = None
                        head.note.slide = None
                        head.note.hammer_on = None
                        merged_count = group_len
                        break

            merged_spans.append(head)
            merged_onset_ratios.append(onset_ratios[idx])
            idx += merged_count

        spans = merged_spans
        onset_ratios = merged_onset_ratios

    # 1. Per-note bend & vibrato from F0 contour (require >=0.24s normally; allow isolated full-step bends before rests)
    for idx, sp in enumerate(spans):
        if sp.note.bend is not None:
            continue
        dur = sp.end_sec - sp.start_sec
        if dur >= 0.24:
            fr = _frames_for(sp.start_sec, sp.end_sec)
            # Keep the frame spacing. Dropping unvoiced frames can join separate attacks.
            midi_vals = librosa.hz_to_midi(f0[fr]).tolist()
            bend, vib = _classify_pitch_contour(midi_vals, sp.note.pitch)
            if bend is not None:
                sp.note.bend = bend
            elif vib:
                sp.note.vibrato = True
        elif dur >= 0.10:
            next_start = spans[idx + 1].start_sec if idx + 1 < len(spans) else audio_dur
            rest_gap = next_start - sp.end_sec
            if rest_gap >= 0.25:
                ext_end = min(sp.end_sec + 0.30, next_start - 0.03)
                if ext_end > sp.end_sec:
                    fr = _frames_for(sp.start_sec, ext_end)
                    midi_vals = librosa.hz_to_midi(f0[fr]).tolist()
                    bend, _ = _classify_pitch_contour(midi_vals, sp.note.pitch)
                    if bend == 4:
                        sp.note.bend = 4

    # 2. Pairwise same-string slides & hammer-ons/pull-offs
    for idx in range(len(spans) - 1):
        a = spans[idx]
        b = spans[idx + 1]
        if a.note.string != b.note.string or a.note.bend is not None:
            continue
        fret_diff = abs(b.note.fret - a.note.fret)
        gap = b.start_sec - a.end_sec
        if fret_diff == 0 or gap > 0.045:
            continue

        # Both slides and H/P require no pick attack on b
        if _has_pick_attack(b.start_sec, a.start_sec, b.end_sec):
            continue

        # Check F0 transition between a and b for a sustained directional slide glide
        trans_fr = _frames_for(a.end_sec - 0.04, b.start_sec + 0.04)
        trans_midi = [float(librosa.hz_to_midi(f0[i])) for i in trans_fr if not np.isnan(f0[i]) and f0[i] > 0]
        lo_p, hi_p = min(a.note.pitch, b.note.pitch), max(a.note.pitch, b.note.pitch)
        mid_points = [p for p in trans_midi if (lo_p + 0.35) < p < (hi_p - 0.35)]
        direction = 1 if b.note.pitch > a.note.pitch else -1
        is_directional = False
        if len(mid_points) >= 4:
            span_req = max(0.50, 0.45 * (hi_p - lo_p))
            if (mid_points[-1] - mid_points[0]) * direction >= span_req:
                steps = [
                    (mid_points[i] - mid_points[i - 1]) * direction
                    for i in range(1, len(mid_points))
                ]
                is_directional = (sum(1 for s in steps if s >= -0.05) / len(steps)) >= 0.75
        if fret_diff >= 2 and is_directional:
            a.note.slide = "legato"
            continue

        # Soft attack on b (significantly less HF pick click than median and softer than a) -> hammer-on / pull-off
        if (
            1 <= fret_diff <= 4
            and a.note.slide is None
            and med_attack > 0.0
            and onset_ratios[idx + 1] < med_attack * 0.55
            and onset_ratios[idx + 1] < onset_ratios[idx] * 0.75
        ):
            a.note.hammer_on = True

    return bars
