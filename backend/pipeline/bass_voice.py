from __future__ import annotations

from pipeline.score import RawNote


def _circular_phase_distance(a: float, b: float, period: float) -> float:
    diff = abs((a % period) - (b % period))
    return min(diff, period - diff)


def _is_isolated_low_candidate(
    ordered_lead: list[RawNote],
    index: int,
    *,
    beat_sec: float,
    max_bass_pitch: int,
    min_melody_pitch: int,
    min_melody_gap: int,
    min_following_ascent: int,
    chord_window_sec: float,
    run_window_beats: float,
    context_window_beats: float,
) -> bool:
    note = ordered_lead[index]
    if note.pitch > max_bass_pitch:
        return False

    run_window_sec = run_window_beats * beat_sec
    context_window_sec = context_window_beats * beat_sec
    max_window_sec = max(chord_window_sec, run_window_sec, context_window_sec)

    has_high_before = False
    has_high_after = False
    has_high_simultaneous = False
    has_prev = False
    has_next = False
    nearest_prev: RawNote | None = None
    nearest_next: RawNote | None = None

    # Scan backward within local window only (ordered_lead is sorted by start_sec, pitch).
    for j in range(index - 1, -1, -1):
        other = ordered_lead[j]
        dt = note.start_sec - other.start_sec
        if dt > max_window_sec:
            has_prev = True
            break
        if dt <= chord_window_sec:
            # Simultaneous low/mid companion -> chord or double-stop, not isolated bass.
            if (other.pitch - note.pitch) < min_melody_gap:
                return False
            if other.pitch >= min_melody_pitch:
                has_high_simultaneous = True
            continue

        has_prev = True
        if nearest_prev is None or other.start_sec == nearest_prev.start_sec:
            nearest_prev = other
        if (
            dt <= context_window_sec
            and other.pitch >= min_melody_pitch
            and (other.pitch - note.pitch) >= min_melody_gap
        ):
            has_high_before = True

    # Scan forward within local window only.
    for j in range(index + 1, len(ordered_lead)):
        other = ordered_lead[j]
        dt = other.start_sec - note.start_sec
        if dt > max_window_sec:
            has_next = True
            break
        if dt <= chord_window_sec:
            # Simultaneous low/mid companion -> chord or double-stop, not isolated bass.
            if (other.pitch - note.pitch) < min_melody_gap:
                return False
            if other.pitch >= min_melody_pitch:
                has_high_simultaneous = True
            continue

        has_next = True
        if nearest_next is None:
            nearest_next = other
        if (
            dt <= context_window_sec
            and other.pitch >= min_melody_pitch
            and (other.pitch - note.pitch) >= min_melody_gap
        ):
            has_high_after = True

    # Protect descending runs and genuine low lines: previous leap must remain >= min_melody_gap.
    if (
        nearest_prev is not None
        and (note.start_sec - nearest_prev.start_sec) <= run_window_sec
        and (nearest_prev.pitch - note.pitch) < min_melody_gap
    ):
        return False
    # Allow nearby following lead to start with a 5+ semitone ascent back toward high context.
    if (
        nearest_next is not None
        and (nearest_next.start_sec - note.start_sec) <= run_window_sec
        and (nearest_next.pitch - note.pitch) < min_following_ascent
    ):
        return False

    # Require a distant high melody surrounding the note (or on the available side at phrase edges).
    if (has_high_before or has_high_simultaneous) and (has_high_after or has_high_simultaneous):
        return True
    if not has_prev and has_high_after:
        return True
    if not has_next and has_high_before:
        return True
    return False


def _find_metrically_supported_indices(
    ordered_lead: list[RawNote],
    candidate_indices: list[int],
    *,
    beat_sec: float,
    min_occurrences: int,
    phase_tol_beats: float,
    periods_beats: tuple[float, ...] = (4.0, 8.0),
) -> set[int]:
    if len(candidate_indices) < min_occurrences:
        return set()

    beat_positions = {idx: ordered_lead[idx].start_sec / beat_sec for idx in candidate_indices}
    supported: set[int] = set()

    for period in periods_beats:
        max_step = 2.0 * period + phase_tol_beats
        min_step = 0.5
        for anchor in candidate_indices:
            anchor_beat = beat_positions[anchor]
            aligned = [
                idx
                for idx in candidate_indices
                if _circular_phase_distance(beat_positions[idx], anchor_beat, period)
                <= phase_tol_beats
            ]
            if len(aligned) < min_occurrences:
                continue

            # Split into contiguous rhythmic chains where consecutive hits recur within <= 2 periods.
            aligned.sort(key=lambda idx: beat_positions[idx])
            chain: list[int] = [aligned[0]]
            for idx in aligned[1:]:
                step = beat_positions[idx] - beat_positions[chain[-1]]
                if step < min_step:
                    continue
                if step <= max_step:
                    chain.append(idx)
                else:
                    if len(chain) >= min_occurrences:
                        supported.update(chain)
                    chain = [idx]
            if len(chain) >= min_occurrences:
                supported.update(chain)

    return supported


def split_bass_voice(
    lead: list[RawNote],
    rhythm: list[RawNote],
    bpm: float,
    *,
    max_bass_pitch: int = 52,
    min_melody_pitch: int = 57,
    min_melody_gap: int = 12,
    min_following_ascent: int = 5,
    chord_window_sec: float = 0.045,
    run_window_beats: float = 1.5,
    context_window_beats: float = 2.5,
    min_occurrences: int = 3,
    phase_tol_beats: float = 0.15,
) -> tuple[list[RawNote], list[RawNote]]:
    """Route recurrent isolated low-register backing bass notes from Lead to Rhythm.

    Intended for use after ``split_lead_rhythm`` on beat-warped notes from separated
    full mixes. A low-register note in ``lead`` is routed to ``rhythm`` only when:
    - It is isolated in the low register (not part of a low chord, double-stop,
      descending/ascending run, or genuine low-register line),
    - A distant high melody surrounds it, and
    - It participates in a repeating metrical pattern (at least ``min_occurrences``
      phase-aligned hits).

    Never deletes notes or mutates input lists or ``RawNote`` instances.
    """
    if not lead or bpm <= 0:
        return list(lead), list(rhythm)

    beat_sec = 60.0 / bpm
    ordered_lead = sorted(lead, key=lambda n: (n.start_sec, n.pitch))

    candidate_indices = [
        idx
        for idx in range(len(ordered_lead))
        if _is_isolated_low_candidate(
            ordered_lead,
            idx,
            beat_sec=beat_sec,
            max_bass_pitch=max_bass_pitch,
            min_melody_pitch=min_melody_pitch,
            min_melody_gap=min_melody_gap,
            min_following_ascent=min_following_ascent,
            chord_window_sec=chord_window_sec,
            run_window_beats=run_window_beats,
            context_window_beats=context_window_beats,
        )
    ]

    routed_indices = _find_metrically_supported_indices(
        ordered_lead,
        candidate_indices,
        beat_sec=beat_sec,
        min_occurrences=min_occurrences,
        phase_tol_beats=phase_tol_beats,
    )

    if not routed_indices:
        return list(ordered_lead), sorted(rhythm, key=lambda n: (n.start_sec, n.pitch))

    new_lead = [note for idx, note in enumerate(ordered_lead) if idx not in routed_indices]
    new_rhythm = sorted(
        [*rhythm, *(ordered_lead[idx] for idx in routed_indices)],
        key=lambda n: (n.start_sec, n.pitch),
    )
    return new_lead, new_rhythm
