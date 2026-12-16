from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import math
from statistics import median
from typing import Literal

from pipeline.score import Bar, Beat, Note, Phrase, RawNote

DurationVal = Literal[1, 2, 4, 8, 16, 32]

# Duration in 16th-note units (16th = 1, 8th = 2, quarter = 4, half = 8, whole = 16)
DURATION_SPECS: list[tuple[int, DurationVal, bool]] = [
    (16, 1, False),
    (12, 2, True),
    (8, 2, False),
    (6, 4, True),
    (4, 4, False),
    (3, 8, True),
    (2, 8, False),
    (1, 16, False),
]


@dataclass(slots=True)
class QuantizedBeatSlot:
    start_slot: int
    slots: int
    raw_notes: list[RawNote]


def estimate_bpm(notes: list[RawNote], default_bpm: float = 110.0) -> float:
    """Estimate constant BPM from note onset intervals (Phase 2 fallback before beat_this)."""
    if len(notes) < 4:
        return default_bpm

    onsets = sorted({round(n.start_sec, 3) for n in notes})
    iois = [
        onsets[i + 1] - onsets[i]
        for i in range(len(onsets) - 1)
        if 0.12 <= (onsets[i + 1] - onsets[i]) <= 1.5
    ]
    if not iois:
        return default_bpm

    step = median(iois)
    # Fold step into typical quarter-note range (70..155 BPM)
    bpm = 60.0 / max(step, 1e-4)
    while bpm > 155.0:
        bpm /= 2.0
    while bpm < 70.0:
        bpm *= 2.0
    return round(bpm)


def refine_tempo_and_offset(
    notes: list[RawNote],
    initial_bpm: float,
) -> tuple[float, float]:
    """Find the BPM and Beat-1 offset that best align note onsets to a 16th/8th rhythm grid.

    Builds candidate BPMs from both `initial_bpm` and note inter-onset intervals (16th-note
    and 8th-note hypotheses) so drumless solo guitar tracks don't get stuck on a wrong librosa
    tempo (e.g. 96.5 BPM instead of 76 BPM on straight 16th-note runs).
    """
    if len(notes) < 6:
        return round(initial_bpm, 1), (max(0.0, notes[0].start_sec) if notes else 0.0)

    onsets = sorted({round(n.start_sec, 4) for n in notes})
    anchor_candidates = onsets[: min(5, len(onsets))]

    # Compute IOI-based BPM hypotheses (16th-note pulse and 8th-note pulse)
    iois = [
        onsets[i + 1] - onsets[i]
        for i in range(len(onsets) - 1)
        if 0.08 <= (onsets[i + 1] - onsets[i]) <= 1.2
    ]
    centers: list[float] = [initial_bpm]
    if iois:
        med_ioi = median(iois)
        bpm_as_16th = 60.0 / (med_ioi * 4.0)
        bpm_as_8th = 60.0 / (med_ioi * 2.0)
        for cand in (bpm_as_16th, bpm_as_8th):
            if 55.0 <= cand <= 165.0:
                centers.append(cand)

    bpm_set: set[float] = set()
    for c in centers:
        lo = max(55.0, c * 0.92)
        hi = min(165.0, c * 1.08)
        b = round(lo * 2.0) / 2.0
        while b <= hi + 1e-6:
            bpm_set.add(b)
            b += 0.5
    bpm_candidates = sorted(bpm_set)

    best_bpm = round(initial_bpm, 1)
    best_anchor = anchor_candidates[0]
    best_loss = float("inf")

    for bpm in bpm_candidates:
        slot_sec = (60.0 / bpm) / 4.0  # 16th-note slot
        # Gentle comfort-zone prior: prefer 68..132 BPM over extreme double/half time on ties
        comfort_pen = 0.0
        if bpm > 132.0:
            comfort_pen = (bpm - 132.0) * 0.004
        elif bpm < 68.0:
            comfort_pen = (68.0 - bpm) * 0.004

        for anchor in anchor_candidates:
            total_err = 0.0
            for t in onsets:
                pos = (t - anchor) / slot_sec
                nearest = round(pos)
                total_err += abs(pos - nearest)
            loss = (total_err / len(onsets)) + comfort_pen
            if loss < best_loss - 1e-5:
                best_loss = loss
                best_bpm = bpm
                best_anchor = anchor

    # Step best_anchor back by 8th-note increments so we never drop real opening notes
    eighth_sec = (60.0 / best_bpm) / 2.0
    slot_sec = eighth_sec / 2.0
    first_real = onsets[0]
    if len(notes) >= 2 and notes[0].confidence < 0.78 and (notes[1].start_sec - notes[0].start_sec) > slot_sec * 1.2:
        first_real = notes[1].start_sec
    best_offset = best_anchor
    while best_offset - eighth_sec >= first_real - eighth_sec * 0.55:
        best_offset -= eighth_sec

    return round(best_bpm, 1), max(0.0, best_offset)


def decompose_slots(total_slots: int) -> list[tuple[DurationVal, bool]]:
    """Break a positive integer number of 16th-note slots into standard tab durations."""
    out: list[tuple[DurationVal, bool]] = []
    remaining = total_slots
    while remaining > 0:
        matched = False
        for size, dur, dotted in DURATION_SPECS:
            if size <= remaining:
                out.append((dur, dotted))
                remaining -= size
                matched = True
                break
        if not matched:
            out.append((16, False))
            remaining -= 1
    return out


def _slots_per_bar(time_signature: tuple[int, int]) -> int:
    num, den = time_signature
    return max(4, round(num * (16 / max(1, den))))


def _try_triplet_beat(
    beat_notes: list[RawNote],
    beat_start_sec: float,
    quarter_sec: float,
) -> list[Beat] | None:
    """If notes in a quarter-note beat fit an 8th-note triplet (3) or 16th-note triplet (6) grid
    strictly better than straight 16ths, emit tuplet=3 Beats; otherwise return None."""
    if len(beat_notes) < 3:
        return None

    # Group into distinct onset clusters (>= 25ms apart)
    ordered = sorted(beat_notes, key=lambda n: (n.start_sec, n.pitch))
    groups: list[list[RawNote]] = []
    for n in ordered:
        if groups and (n.start_sec - groups[-1][0].start_sec) < 0.025:
            groups[-1].append(n)
        else:
            groups.append([n])

    if len(groups) not in (3, 5, 6):
        return None

    sub_div = 3 if len(groups) == 3 else 6
    dur_val: DurationVal = 8 if sub_div == 3 else 16
    trip_step = quarter_sec / sub_div
    sixteenth_step = quarter_sec / 4.0

    onsets = [g[0].start_sec - beat_start_sec for g in groups]
    trip_err = sum(abs(t / trip_step - round(t / trip_step)) for t in onsets) / len(onsets)
    sixteenth_err = sum(abs(t / sixteenth_step - round(t / sixteenth_step)) for t in onsets) / len(onsets)

    if trip_err >= 0.22 or trip_err * 1.15 >= sixteenth_err:
        return None

    # Map groups to triplet slots 0..sub_div-1
    buckets: dict[int, list[RawNote]] = defaultdict(list)
    for g in groups:
        idx = max(0, min(sub_div - 1, round((g[0].start_sec - beat_start_sec) / trip_step)))
        buckets[idx].extend(g)

    if len(buckets) < 3:
        return None

    out: list[Beat] = []
    for sub in range(sub_div):
        if sub not in buckets:
            out.append(Beat(duration=dur_val, tuplet=3, rest=True, notes=[]))
        else:
            by_pitch: dict[int, RawNote] = {}
            for rn in buckets[sub]:
                if rn.pitch not in by_pitch or rn.confidence > by_pitch[rn.pitch].confidence:
                    by_pitch[rn.pitch] = rn
            p_notes = [
                Note(
                    id=f"qt-{round(beat_start_sec, 3)}-{sub}-{i}",
                    string=1,
                    fret=0,
                    pitch=rn.pitch,
                    confidence=round(rn.confidence, 3),
                )
                for i, rn in enumerate(sorted(by_pitch.values(), key=lambda x: x.pitch)[:6])
            ]
            out.append(Beat(duration=dur_val, tuplet=3, notes=p_notes))
    return out


def quantize_to_bars(
    notes: list[RawNote],
    *,
    bpm: float,
    offset_sec: float = 0.0,
    time_signature: tuple[int, int] = (4, 4),
    total_bars: int | None = None,
    is_lead: bool = False,
) -> list[Bar]:
    """Snap RawNotes onto a 16th-note (or triplet) bar/beat grid, filling rests cleanly."""
    slots_per_bar = _slots_per_bar(time_signature)
    slot_sec = (60.0 / max(20.0, bpm)) / 4.0  # duration of one 16th note
    quarter_sec = slot_sec * 4.0

    if not notes:
        n_bars = max(1, total_bars or 1)
        return [
            Bar(
                beats=[
                    Beat(duration=dur, dotted=dotted or None, rest=True, notes=[])
                    for dur, dotted in decompose_slots(slots_per_bar)
                ]
            )
            for _ in range(n_bars)
        ]

    # Never drop real opening notes; only drop an isolated quiet pre-attack > 1 slot before offset_sec
    valid_notes = [n for n in notes if n.start_sec >= offset_sec - slot_sec * 1.2 or n.confidence >= 0.78]
    if not valid_notes:
        valid_notes = notes

    # Pre-check quarter-note beats for triplets on Lead tracks
    triplet_beats: dict[int, list[Beat]] = {}
    triplet_covered_notes: set[int] = set()
    if is_lead and slots_per_bar % 4 == 0:
        max_time = max(n.start_sec for n in valid_notes)
        total_quarters = max(1, math.ceil((max_time - offset_sec + slot_sec) / quarter_sec))
        for q_idx in range(total_quarters):
            b_start_sec = offset_sec + q_idx * quarter_sec
            b_end_sec = b_start_sec + quarter_sec
            in_beat = [
                (ni, n)
                for ni, n in enumerate(valid_notes)
                if (b_start_sec - slot_sec * 0.35) <= n.start_sec < (b_end_sec - slot_sec * 0.35)
            ]
            t_beats = _try_triplet_beat([n for _, n in in_beat], b_start_sec, quarter_sec)
            if t_beats is not None:
                triplet_beats[q_idx * 4] = t_beats
                for ni, _ in in_beat:
                    triplet_covered_notes.add(ni)

    # Map remaining notes onto 16th slots
    slot_buckets: dict[int, list[RawNote]] = defaultdict(list)
    max_end_slot = max((q + 4 for q in triplet_beats), default=0)
    for ni, n in enumerate(valid_notes):
        if ni in triplet_covered_notes:
            continue
        rel_start = max(0.0, n.start_sec - offset_sec)
        slot_idx = round(rel_start / slot_sec)
        dur_slots = max(1, round(n.duration_sec / slot_sec))
        max_end_slot = max(max_end_slot, slot_idx + dur_slots)
        slot_buckets[slot_idx].append(n)

    # On Lead tracks, don't collapse sequential fast notes (>=25ms apart) into a fake chord
    if is_lead:
        for s in sorted(list(slot_buckets.keys())):
            bucket = sorted(slot_buckets[s], key=lambda x: (x.start_sec, -x.confidence))
            if len(bucket) <= 1:
                continue
            head = bucket[0]
            stay: list[RawNote] = [head]
            for rn in bucket[1:]:
                if (rn.start_sec - head.start_sec) >= 0.025 and (s + 1) not in slot_buckets and (s + 1) not in triplet_beats:
                    slot_buckets[s + 1].append(rn)
                elif abs(rn.pitch - head.pitch) <= 2:
                    # Drop minor 2nd / major 2nd smear inside a lead slot
                    continue
                else:
                    stay.append(rn)
            slot_buckets[s] = stay

    num_bars = max(total_bars or 0, math.ceil(max(1, max_end_slot) / slots_per_bar))
    bars: list[Bar] = []

    for bar_idx in range(num_bars):
        bar_start = bar_idx * slots_per_bar
        bar_end = bar_start + slots_per_bar

        active_slots = sorted(s for s in slot_buckets if bar_start <= s < bar_end)
        bar_triplets = sorted(q for q in triplet_beats if bar_start <= q < bar_end)
        if not active_slots and not bar_triplets:
            bars.append(
                Bar(
                    beats=[
                        Beat(duration=dur, dotted=dotted or None, rest=True, notes=[])
                        for dur, dotted in decompose_slots(slots_per_bar)
                    ]
                )
            )
            continue

        beats: list[Beat] = []
        cursor = bar_start

        # Merge normal slots and triplet quarter-beats chronologically
        events: list[tuple[int, str]] = [(s, "slot") for s in active_slots] + [
            (q, "triplet") for q in bar_triplets
        ]
        events.sort(key=lambda x: x[0])

        for ev_idx, (s, kind) in enumerate(events):
            if s < cursor:
                continue
            if s > cursor:
                for dur, dotted in decompose_slots(s - cursor):
                    beats.append(Beat(duration=dur, dotted=dotted or None, rest=True, notes=[]))
                cursor = s

            if kind == "triplet":
                beats.extend(triplet_beats[s])
                cursor = s + 4
                continue

            next_onset = events[ev_idx + 1][0] if ev_idx + 1 < len(events) else bar_end
            bucket = slot_buckets[s]
            # Deduplicate identical pitches in same slot (keep highest confidence)
            by_pitch: dict[int, RawNote] = {}
            for rn in bucket:
                if rn.pitch not in by_pitch or rn.confidence > by_pitch[rn.pitch].confidence:
                    by_pitch[rn.pitch] = rn
            deduped = sorted(by_pitch.values(), key=lambda x: x.pitch)

            desired_slots = max(1, round(max(r.duration_sec for r in deduped) / slot_sec))
            span_slots = min(next_onset - s, max(1, desired_slots))
            if span_slots < next_onset - s and (next_onset - s) <= 4:
                # Sustain to next beat if short gap (< quarter), avoids tiny clutter rests
                span_slots = next_onset - s

            dur_parts = decompose_slots(span_slots)
            # Emit primary note beat on first part; pad remainder with rests if shorter than next_onset
            first_dur, first_dotted = dur_parts[0]
            placeholder_notes = [
                Note(
                    id=f"q-{bar_idx}-{s}-{i}",
                    string=1,
                    fret=0,
                    pitch=rn.pitch,
                    confidence=round(rn.confidence, 3),
                )
                for i, rn in enumerate(deduped[:6])
            ]
            beats.append(Beat(duration=first_dur, dotted=first_dotted or None, notes=placeholder_notes))

            consumed = next(sz for sz, d, dt in DURATION_SPECS if d == first_dur and dt == first_dotted)
            cursor = s + consumed

        if cursor < bar_end:
            for dur, dotted in decompose_slots(bar_end - cursor):
                beats.append(Beat(duration=dur, dotted=dotted or None, rest=True, notes=[]))

        bars.append(Bar(beats=beats))

    return bars


def extract_phrases(bars: list[Bar], bars_per_phrase: int = 4) -> list[Phrase]:
    """Split bars into musical phrases (every `bars_per_phrase` bars or at full-rest bars)."""
    if not bars:
        return []

    phrases: list[Phrase] = []
    start = 0
    for i, bar in enumerate(bars):
        all_rest = all(b.rest or not b.notes for b in bar.beats)
        is_last = i == len(bars) - 1
        length = i - start + 1
        if is_last or (all_rest and length >= 2) or length >= bars_per_phrase:
            phrases.append(Phrase(index=len(phrases) + 1, startBar=start, endBar=i))
            start = i + 1

    return phrases
