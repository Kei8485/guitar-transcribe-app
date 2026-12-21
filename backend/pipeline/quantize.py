from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import math
from statistics import median
from typing import Literal

from pipeline.score import Bar, Beat, Note, Phrase, RawNote, SyncPoint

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


def _phrase_openers(notes: list[RawNote]) -> tuple[float, list[float]]:
    """Identify the musical start timestamp and genuine phrase-opening downbeats."""
    if not notes:
        return 0.0, []
    ordered = sorted(notes, key=lambda n: (n.start_sec, n.pitch))
    start_floor = ordered[0].start_sec
    # Ignore a lone opening -12 subharmonic pre-ring overlapping the first melodic note
    if (
        len(ordered) >= 2
        and ordered[1].pitch == ordered[0].pitch + 12
        and (ordered[1].start_sec - ordered[0].start_sec) < 0.30
        and ordered[0].end_sec > ordered[1].start_sec + 0.05
    ):
        start_floor = ordered[1].start_sec
    # Or a short (<130ms) isolated pick click well before the opening phrase
    elif (
        len(ordered) >= 2
        and ordered[0].duration_sec < 0.13
        and (ordered[1].start_sec - ordered[0].end_sec) >= 0.15
    ):
        start_floor = ordered[1].start_sec

    openers: list[float] = [start_floor]
    for i in range(1, len(ordered)):
        if ordered[i].start_sec <= start_floor + 1e-4:
            continue
        dt_gap = ordered[i].start_sec - ordered[i - 1].end_sec
        dt_start = ordered[i].start_sec - ordered[i - 1].start_sec
        # Require a true silence gap or a clear sustained note after a long IOI (not short trailing echoes)
        if dt_gap >= 0.15 or (dt_start >= 0.42 and ordered[i].duration_sec >= 0.17):
            openers.append(ordered[i].start_sec)
    return start_floor, openers


def refine_tempo_and_offset(
    notes: list[RawNote],
    initial_bpm: float,
    time_signature: tuple[int, int] = (4, 4),
) -> tuple[float, float]:
    """Find the BPM and Beat-1 offset that best align note onsets and phrase downbeats.

    Builds candidate BPMs from both `initial_bpm` and note inter-onset intervals (16th-note
    and 8th-note hypotheses), optimizes fine 16th-grid phase across all onsets, and scores
    the 16 beat-1 phase alignments against phrase openers so Beat 1 does not drift by
    half a beat onto pre-song clicks or off-beats.
    """
    if len(notes) < 6:
        return round(initial_bpm, 1), (max(0.0, notes[0].start_sec) if notes else 0.0)

    ordered = sorted(notes, key=lambda n: (n.start_sec, n.pitch))
    onsets = sorted({round(n.start_sec, 4) for n in ordered})
    start_floor, openers = _phrase_openers(ordered)
    beats_per_bar = time_signature[0] * (4.0 / max(1, time_signature[1]))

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
    best_offset = max(0.0, start_floor)
    best_score = float("inf")

    for bpm in bpm_candidates:
        quarter_sec = 60.0 / bpm
        slot_sec = quarter_sec / 4.0
        comfort_pen = 0.0
        if bpm > 135.0:
            comfort_pen = (bpm - 135.0) * 0.004
        elif bpm < 62.0:
            comfort_pen = (62.0 - bpm) * 0.004

        best_phi = 0.0
        best_p_err = float("inf")
        for p_idx in range(16):
            phi = slot_sec * (p_idx / 16.0)
            perr = sum(min((t - phi) % slot_sec, slot_sec - ((t - phi) % slot_sec)) for t in onsets) / slot_sec
            if perr < best_p_err:
                best_p_err = perr
                best_phi = phi

        base_k = round((start_floor - best_phi) / slot_sec)
        for dk in range(-1, 16):
            off = best_phi + (base_k + dk) * slot_sec
            if off < 0.0 or (off - start_floor) > 2.0 * quarter_sec:
                continue

            skipped_pen = sum(
                (1.5 if n.duration_sec >= 0.15 else 0.25)
                for n in ordered
                if n.start_sec >= start_floor - 0.02 and n.start_sec < off - slot_sec * 0.6
            )

            op_err = 0.0
            for t in openers:
                beat = (t - off) / quarter_sec
                q_dist = abs(beat - round(beat))
                bar_dist = min(beat % beats_per_bar, beats_per_bar - (beat % beats_per_bar))
                op_err += q_dist * 1.5 + (0.0 if bar_dist < 0.25 else 0.4)

            active_onsets = [t for t in onsets if t >= start_floor - 0.02]
            all_err = (
                sum(abs((t - off) / slot_sec - round((t - off) / slot_sec)) for t in active_onsets)
                / max(1, len(active_onsets))
            )
            score = all_err * 2.0 + op_err / max(1, len(openers)) + skipped_pen + comfort_pen
            if score < best_score - 1e-5:
                best_score = score
                best_bpm = bpm
                best_offset = off

    return round(best_bpm, 1), max(0.0, best_offset)


def align_notes_to_bar_sync_points(
    notes: list[RawNote],
    *,
    bpm: float,
    offset_sec: float,
    time_signature: tuple[int, int] = (4, 4),
) -> tuple[list[RawNote], float, list[SyncPoint]]:
    """Track human tempo drift across bars with Viterbi DP and return beat-warped notes + SyncPoints."""
    quarter_sec = 60.0 / max(20.0, bpm)
    beats_per_bar = time_signature[0] * (4.0 / max(1, time_signature[1]))
    bar_sec = beats_per_bar * quarter_sec
    slots_per_bar = _slots_per_bar(time_signature)
    slot_sec = bar_sec / slots_per_bar

    if len(notes) < 8:
        n_bars = 1
        return notes, offset_sec, [SyncPoint(bar=0, timeSec=0.0)]

    start_floor, openers = _phrase_openers(notes)
    active = [n for n in notes if n.start_sec >= start_floor - slot_sec * 0.6]
    if len(active) < 8:
        active = notes

    max_t = max(n.start_sec for n in active)
    n_bars = max(1, math.ceil((max_t - offset_sec + slot_sec) / bar_sec))
    if n_bars < 2:
        return active, offset_sec, [SyncPoint(bar=0, timeSec=0.0)]

    deltas = [round(-0.22 + i * 0.02, 2) for i in range(23)]
    states = [[max(0.0, offset_sec + b * bar_sec + d) for d in deltas] for b in range(n_bars + 1)]
    dp: list[list[float]] = [[0.0] * len(deltas) for _ in range(n_bars + 1)]
    bp: list[list[int]] = [[-1] * len(deltas) for _ in range(n_bars + 1)]
    sustained_onsets = [n.start_sec for n in active if n.duration_sec >= 0.16]

    def bar_cost(t0: float, t1: float) -> float:
        b_len = t1 - t0
        if b_len < bar_sec * 0.88 or b_len > bar_sec * 1.12:
            return 1e6
        loc_s16 = b_len / slots_per_bar
        in_bar = [n.start_sec for n in active if t0 - loc_s16 * 0.45 <= n.start_sec < t1 - loc_s16 * 0.45]
        if not in_bar:
            return 0.0
        phase_err = sum(abs((t - t0) / loc_s16 - round((t - t0) / loc_s16)) for t in in_bar) / len(in_bar)
        return phase_err * 2.0

    def node_bonus(t: float) -> float:
        if any(abs(t - op) < 0.06 for op in openers):
            return -0.35
        if any(abs(t - st) < 0.05 for st in sustained_onsets):
            return -0.10
        return 0.0

    for j, d in enumerate(deltas):
        dp[0][j] = abs(d) * 1.5 + node_bonus(states[0][j])

    for b in range(1, n_bars + 1):
        for j, t1 in enumerate(states[b]):
            nb = node_bonus(t1)
            best_val = 1e9
            best_idx = 0
            for i, t0 in enumerate(states[b - 1]):
                c = bar_cost(t0, t1)
                if c > 1e5:
                    continue
                stretch_pen = abs((t1 - t0) - bar_sec) / bar_sec * 1.2
                drift_pen = abs(deltas[j]) * 0.25
                val = dp[b - 1][i] + c + stretch_pen + drift_pen + nb
                if val < best_val:
                    best_val = val
                    best_idx = i
            dp[b][j] = best_val
            bp[b][j] = best_idx

    idx = min(range(len(deltas)), key=lambda k: dp[n_bars][k])
    bar_starts = [0.0] * (n_bars + 1)
    for b in range(n_bars, -1, -1):
        bar_starts[b] = states[b][idx]
        if b > 0:
            idx = bp[b][idx]

    synced_offset = bar_starts[0]
    warped: list[RawNote] = []
    for n in active:
        for b in range(len(bar_starts) - 1):
            b_len = max(0.25, bar_starts[b + 1] - bar_starts[b])
            loc_s16 = b_len / slots_per_bar
            if n.start_sec < bar_starts[b + 1] - loc_s16 * 0.5 or b == len(bar_starts) - 2:
                rel_bars = b + (n.start_sec - bar_starts[b]) / b_len
                w_start = synced_offset + rel_bars * bar_sec
                w_dur = n.duration_sec * (bar_sec / b_len)
                warped.append(
                    RawNote(
                        pitch=n.pitch,
                        start_sec=max(synced_offset, w_start),
                        end_sec=max(synced_offset + 0.05, w_start + w_dur),
                        confidence=n.confidence,
                    )
                )
                break

    sync_points = [
        SyncPoint(bar=i, timeSec=round(max(0.0, bar_starts[i] - synced_offset), 4))
        for i in range(n_bars)
    ]
    return warped, round(synced_offset, 4), sync_points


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

    distinct_pitches = {n.pitch for g in groups for n in g}
    if len(distinct_pitches) < 2 and trip_err >= 0.10:
        return None
    if trip_err >= 0.16 or trip_err * 1.30 >= sixteenth_err:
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


def _try_32nd_beat(
    beat_notes: list[RawNote],
    beat_start_sec: float,
    quarter_sec: float,
) -> list[Beat] | None:
    """Detect fast 32nd-note runs (5..8 notes in a single quarter beat) so notes aren't dropped."""
    if not (5 <= len(beat_notes) <= 8):
        return None
    step32 = quarter_sec / 8.0
    ordered = sorted(beat_notes, key=lambda n: (n.start_sec, -n.confidence))
    # Order-preserving monotonic slot assignment in 0..7
    assigned_idx: list[int] = []
    for i, rn in enumerate(ordered):
        desired = max(0, min(7, round((rn.start_sec - beat_start_sec) / step32)))
        min_allowed = assigned_idx[-1] + 1 if assigned_idx else 0
        max_allowed = 7 - (len(ordered) - 1 - i)
        assigned_idx.append(max(min_allowed, min(max_allowed, desired)))

    slots: list[RawNote | None] = [None] * 8
    for idx, rn in zip(assigned_idx, ordered, strict=True):
        slots[idx] = rn

    beats_out: list[Beat] = []
    for i, rn in enumerate(slots):
        if rn is None:
            beats_out.append(Beat(duration=32, rest=True, notes=[]))
        else:
            beats_out.append(
                Beat(
                    duration=32,
                    notes=[
                        Note(
                            id=f"s32-{round(beat_start_sec * 1000)}-{i}",
                            string=1,
                            fret=0,
                            pitch=rn.pitch,
                            confidence=round(rn.confidence, 3),
                        )
                    ],
                )
            )
    return beats_out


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

    # On Lead tracks, collapse sustain-tail re-detections (<20ms gap after >=0.35s sustain of same pitch)
    if is_lead and len(valid_notes) >= 2:
        merged_lead: list[RawNote] = []
        for rn in sorted(valid_notes, key=lambda x: (x.start_sec, x.pitch)):
            if merged_lead and merged_lead[-1].pitch == rn.pitch:
                prev = merged_lead[-1]
                if (rn.start_sec - prev.end_sec) <= 0.020 and prev.duration_sec >= 0.35 and rn.duration_sec <= 0.25:
                    merged_lead[-1] = RawNote(
                        pitch=prev.pitch,
                        start_sec=prev.start_sec,
                        end_sec=max(prev.end_sec, rn.end_sec),
                        confidence=max(prev.confidence, rn.confidence),
                    )
                    continue
            merged_lead.append(rn)
        valid_notes = merged_lead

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
            if t_beats is None:
                t_beats = _try_32nd_beat([n for _, n in in_beat], b_start_sec, quarter_sec)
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

    # On Lead tracks, don't collapse sequential fast notes (>=45ms apart) into a fake chord
    if is_lead:
        split_thresh = max(0.045, slot_sec * 0.35)
        for s in sorted(list(slot_buckets.keys())):
            bucket = sorted(slot_buckets[s], key=lambda x: (x.start_sec, -x.confidence))
            if len(bucket) <= 1:
                continue
            head = bucket[0]
            stay: list[RawNote] = [head]
            for rn in bucket[1:]:
                if (rn.start_sec - head.start_sec) >= split_thresh and (s + 1) not in slot_buckets and (s + 1) not in triplet_beats:
                    slot_buckets[s + 1].append(rn)
                    rn_dur = max(1, round(rn.duration_sec / slot_sec))
                    max_end_slot = max(max_end_slot, s + 1 + rn_dur)
                elif abs(rn.pitch - head.pitch) <= 2:
                    # Drop minor 2nd / major 2nd smear inside a lead slot
                    continue
                else:
                    stay.append(rn)
            slot_buckets[s] = stay

    def _make_notes(deduped_notes: list[RawNote], bar_i: int, slot_i: int, part_i: int, *, tie: bool = False) -> list[Note]:
        return [
            Note(
                id=f"q-{bar_i}-{slot_i}-{part_i}-{i}",
                string=1,
                fret=0,
                pitch=rn.pitch,
                confidence=round(rn.confidence, 3),
                tie=True if tie else None,
            )
            for i, rn in enumerate(deduped_notes[:6])
        ]

    def _emit_segmented_span(
        beats_out: list[Beat],
        note_ends: list[tuple[RawNote, int]],
        start_s: int,
        end_s: int,
        bar_i: int,
        *,
        initial_tie: bool,
    ) -> None:
        """Emit beats over [start_s, end_s), splitting whenever a chord member ends early."""
        bps = sorted({end_s, *(es for _, es in note_ends if start_s < es < end_s)})
        cur = start_s
        for bp in bps:
            active = [rn for rn, es in note_ends if es > cur]
            if not active:
                break
            for p_idx, (dur, dotted) in enumerate(decompose_slots(bp - cur)):
                beats_out.append(
                    Beat(
                        duration=dur,
                        dotted=dotted or None,
                        notes=_make_notes(active, bar_i, cur, p_idx, tie=(initial_tie or cur > start_s or p_idx > 0)),
                    )
                )
            cur = bp
        if cur < end_s:
            for dur, dotted in decompose_slots(end_s - cur):
                beats_out.append(Beat(duration=dur, dotted=dotted or None, rest=True, notes=[]))

    all_event_slots = sorted(set(slot_buckets.keys()) | set(triplet_beats.keys()))
    next_global_map = {
        all_event_slots[i]: (all_event_slots[i + 1] if i + 1 < len(all_event_slots) else None)
        for i in range(len(all_event_slots))
    }
    num_bars = max(total_bars or 0, math.ceil(max(1, max_end_slot) / slots_per_bar))
    bars: list[Bar] = []
    carry_items: list[tuple[RawNote, int]] = []

    for bar_idx in range(num_bars):
        bar_start = bar_idx * slots_per_bar
        bar_end = bar_start + slots_per_bar

        active_slots = sorted(s for s in slot_buckets if bar_start <= s < bar_end)
        bar_triplets = sorted(q for q in triplet_beats if bar_start <= q < bar_end)

        # Merge normal slots and triplet quarter-beats chronologically
        events: list[tuple[int, str]] = [(s, "slot") for s in active_slots] + [
            (q, "triplet") for q in bar_triplets
        ]
        events.sort(key=lambda x: x[0])

        if not events and not carry_items:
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

        if carry_items:
            first_ev = events[0][0] if events else bar_end
            max_carry_end = max(es for _, es in carry_items)
            emit_end = min(max_carry_end, first_ev, bar_end)
            if emit_end > cursor:
                _emit_segmented_span(beats, carry_items, cursor, emit_end, bar_idx, initial_tie=True)
                cursor = emit_end
            if events:
                carry_items = []
            else:
                carry_items = [(rn, es) for rn, es in carry_items if es > bar_end]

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

            next_in_bar = events[ev_idx + 1][0] if ev_idx + 1 < len(events) else bar_end
            next_global = next_global_map.get(s)
            bucket = slot_buckets[s]
            # Deduplicate identical pitches in same slot (keep highest confidence)
            by_pitch: dict[int, RawNote] = {}
            for rn in bucket:
                if rn.pitch not in by_pitch or rn.confidence > by_pitch[rn.pitch].confidence:
                    by_pitch[rn.pitch] = rn
            deduped = sorted(by_pitch.values(), key=lambda x: x.pitch)[:6]

            note_ends: list[tuple[RawNote, int]] = []
            for rn in deduped:
                desired = max(1, round(rn.duration_sec / slot_sec))
                if next_global is not None:
                    span = min(desired, next_global - s)
                    if span < next_global - s and (next_global - s) <= 4:
                        span = next_global - s
                else:
                    span = desired
                note_ends.append((rn, s + max(1, span)))

            max_end_here = max(es for _, es in note_ends)
            emit_end = min(next_in_bar, max_end_here)
            _emit_segmented_span(beats, note_ends, s, emit_end, bar_idx, initial_tie=False)
            cursor = emit_end

            if ev_idx == len(events) - 1 and max_end_here > bar_end:
                carry_items = [(rn, es) for rn, es in note_ends if es > bar_end]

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
