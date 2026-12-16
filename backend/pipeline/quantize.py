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


def quantize_to_bars(
    notes: list[RawNote],
    *,
    bpm: float,
    offset_sec: float = 0.0,
    time_signature: tuple[int, int] = (4, 4),
    total_bars: int | None = None,
) -> list[Bar]:
    """Snap RawNotes onto a 16th-note bar/beat grid, filling rests cleanly."""
    slots_per_bar = _slots_per_bar(time_signature)
    slot_sec = (60.0 / max(20.0, bpm)) / 4.0  # duration of one 16th note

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

    # Map each note onset to nearest 16th slot
    slot_buckets: dict[int, list[RawNote]] = defaultdict(list)
    max_end_slot = 0
    for n in notes:
        rel_start = max(0.0, n.start_sec - offset_sec)
        slot_idx = round(rel_start / slot_sec)
        dur_slots = max(1, round(n.duration_sec / slot_sec))
        max_end_slot = max(max_end_slot, slot_idx + dur_slots)
        slot_buckets[slot_idx].append(n)

    num_bars = max(total_bars or 0, math.ceil(max(1, max_end_slot) / slots_per_bar))
    bars: list[Bar] = []

    for bar_idx in range(num_bars):
        bar_start = bar_idx * slots_per_bar
        bar_end = bar_start + slots_per_bar

        active_slots = sorted(s for s in slot_buckets if bar_start <= s < bar_end)
        if not active_slots:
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

        for idx, s in enumerate(active_slots):
            if s > cursor:
                for dur, dotted in decompose_slots(s - cursor):
                    beats.append(Beat(duration=dur, dotted=dotted or None, rest=True, notes=[]))
                cursor = s

            next_onset = active_slots[idx + 1] if idx + 1 < len(active_slots) else bar_end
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
