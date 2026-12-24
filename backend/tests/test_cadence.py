from __future__ import annotations

import pytest

from pipeline.cadence import refine_cadence
from pipeline.score import RawNote


def _make_sixteenth_phrase(
    *,
    true_bpm: float,
    first_onset: float,
    span_beats: int,
    final_beats: float = 2.0,
    jitter_pattern: tuple[float, ...] = (0.0,),
) -> list[RawNote]:
    """Build a synthetic 16th-note run ending on a sustained resolution note."""
    beat_sec = 60.0 / true_bpm
    step = beat_sec / 4.0
    total_steps = span_beats * 4
    notes: list[RawNote] = []
    for i in range(total_steps):
        jitter = jitter_pattern[i % len(jitter_pattern)]
        start = first_onset + i * step + jitter
        end = start + step * 0.9
        notes.append(RawNote(pitch=60 + (i % 7), start_sec=start, end_sec=end, confidence=0.9))
    final_start = first_onset + total_steps * step
    notes.append(
        RawNote(
            pitch=60,
            start_sec=final_start,
            end_sec=final_start + final_beats * beat_sec,
            confidence=0.95,
        )
    )
    return notes


@pytest.mark.parametrize("rest_beats", [1, 2, 3])
def test_refines_pickup_cadence_for_1_to_3_beats_rest(rest_beats: int) -> None:
    true_bpm = 120.0
    first_onset = 1.0
    span_beats = 8 - rest_beats  # 7, 6, or 5 beats -> final lands on bar 3 downbeat
    notes = _make_sixteenth_phrase(
        true_bpm=true_bpm,
        first_onset=first_onset,
        span_beats=span_beats,
        final_beats=2.0,
    )
    # Initial auto-tempo is slightly off (within 5%) and anchored at first attack.
    init_bpm = 117.0
    init_offset = first_onset + 0.01

    refined_bpm, refined_offset = refine_cadence(notes, init_bpm, init_offset)

    assert refined_bpm == pytest.approx(true_bpm, rel=1e-4)
    beat_sec = 60.0 / refined_bpm
    assert refined_offset == pytest.approx(first_onset - rest_beats * beat_sec, abs=1e-4)
    final_beat_pos = (notes[-1].start_sec - refined_offset) / beat_sec
    assert final_beat_pos == pytest.approx(round(final_beat_pos), abs=1e-4)
    assert round(final_beat_pos) % 4 == 0


def test_preserves_ordinary_on_beat_opening() -> None:
    notes = _make_sixteenth_phrase(true_bpm=120.0, first_onset=0.5, span_beats=8, final_beats=2.0)
    bpm, offset = refine_cadence(notes, 118.0, 0.5)
    assert (bpm, offset) == (118.0, 0.5)


def test_preserves_existing_pickup_offset() -> None:
    notes = _make_sixteenth_phrase(true_bpm=120.0, first_onset=1.0, span_beats=7, final_beats=2.0)
    # Offset already placed 1 beat before first attack.
    bpm, offset = refine_cadence(notes, 120.0, 0.5)
    assert (bpm, offset) == (120.0, 0.5)


def test_rejects_short_final_resolution() -> None:
    notes = _make_sixteenth_phrase(true_bpm=120.0, first_onset=1.0, span_beats=7, final_beats=1.5)
    bpm, offset = refine_cadence(notes, 118.0, 1.0)
    assert (bpm, offset) == (118.0, 1.0)


def test_rejects_tempo_outside_five_percent_window() -> None:
    notes = _make_sixteenth_phrase(true_bpm=120.0, first_onset=1.0, span_beats=7, final_beats=2.0)
    # 110 BPM is > 5% away from 120 BPM.
    bpm, offset = refine_cadence(notes, 110.0, 1.0)
    assert (bpm, offset) == (110.0, 1.0)


def test_rejects_ambiguous_non_integer_beat_span() -> None:
    true_bpm = 120.0
    beat_sec = 60.0 / true_bpm
    step = beat_sec / 4.0
    # 26 sixteenths = 6.5 beats (halfway between 6 and 7 quarter beats).
    notes = [
        RawNote(pitch=60 + (i % 5), start_sec=1.0 + i * step, end_sec=1.0 + (i + 0.9) * step, confidence=0.9)
        for i in range(26)
    ]
    final_start = 1.0 + 26 * step
    notes.append(RawNote(pitch=60, start_sec=final_start, end_sec=final_start + 2.0 * beat_sec, confidence=0.95))

    bpm, offset = refine_cadence(notes, 120.0, 1.0)
    assert (bpm, offset) == (120.0, 1.0)


def test_rejects_sparse_clip() -> None:
    beat_sec = 0.5
    notes = [
        RawNote(pitch=60, start_sec=1.0 + i * beat_sec, end_sec=1.0 + (i + 0.8) * beat_sec, confidence=0.9)
        for i in range(7)
    ]
    notes.append(RawNote(pitch=60, start_sec=4.5, end_sec=5.5, confidence=0.95))
    bpm, offset = refine_cadence(notes, 120.0, 1.0)
    assert (bpm, offset) == (120.0, 1.0)


def test_rejects_tempo_change_between_opening_and_closing() -> None:
    # Opening at 120 BPM (0.125s/16th), closing slows to 108 BPM (~0.1389s/16th).
    notes: list[RawNote] = []
    t = 1.0
    for i in range(12):
        step = 0.125
        notes.append(RawNote(pitch=60 + (i % 5), start_sec=t, end_sec=t + step * 0.9, confidence=0.9))
        t += step
    for i in range(12):
        step = 60.0 / 108.0 / 4.0
        notes.append(RawNote(pitch=64 + (i % 5), start_sec=t, end_sec=t + step * 0.9, confidence=0.9))
        t += step
    notes.append(RawNote(pitch=60, start_sec=t, end_sec=t + 1.2, confidence=0.95))

    bpm, offset = refine_cadence(notes, 114.0, 1.0)
    assert (bpm, offset) == (114.0, 1.0)


@pytest.mark.parametrize("middle_shift_sixteenths", [0.45, -0.45])
def test_refines_expressive_jitter_and_mid_phrase_rubato(middle_shift_sixteenths: float) -> None:
    true_bpm = 120.0
    beat_sec = 60.0 / true_bpm
    step = beat_sec / 4.0
    first_onset = 1.0
    span_beats = 7  # 1 beat of opening rest -> final lands on bar 3 downbeat
    total_steps = span_beats * 4

    # Opening/closing runs have expressive jitter (gaps [0.105, 0.148, 0.125, 0.122],
    # spread ~1.41 > old 1.35 and <= 1.5), while the middle of the phrase shifts
    # late or early (rubato) before returning.
    notes: list[RawNote] = []
    for i in range(total_steps):
        if i in (1, total_steps - 3):
            jitter = -0.020
        elif i in (2, 3, total_steps - 2, total_steps - 1):
            jitter = 0.003
        elif 6 <= i <= total_steps - 7:
            jitter = middle_shift_sixteenths * step
        else:
            jitter = 0.0
        start = first_onset + i * step + jitter
        notes.append(RawNote(pitch=60 + (i % 7), start_sec=start, end_sec=start + step * 0.85, confidence=0.9))

    final_start = first_onset + total_steps * step
    notes.append(RawNote(pitch=60, start_sec=final_start, end_sec=final_start + 2.0 * beat_sec, confidence=0.95))

    refined_bpm, refined_offset = refine_cadence(notes, 117.0, first_onset)

    assert refined_bpm == pytest.approx(true_bpm, rel=1e-4)
    assert refined_offset == pytest.approx(first_onset - beat_sec, abs=1e-4)


def test_protects_clip_with_no_leading_silence() -> None:
    # At 120 BPM, 0.4 beat is 0.2s; first onset at 0.1s has no leading silence to justify a rest.
    notes = _make_sixteenth_phrase(true_bpm=120.0, first_onset=0.1, span_beats=7, final_beats=2.0)
    bpm, offset = refine_cadence(notes, 118.0, 0.1)
    assert (bpm, offset) == (118.0, 0.1)


def test_rejects_span_over_eight_bars() -> None:
    notes = _make_sixteenth_phrase(true_bpm=120.0, first_onset=1.0, span_beats=35, final_beats=2.0)
    bpm, offset = refine_cadence(notes, 118.0, 1.0)
    assert (bpm, offset) == (118.0, 1.0)


def test_rejects_low_sixteenth_gap_fraction() -> None:
    beat_sec = 0.5
    step = beat_sec / 4.0
    notes: list[RawNote] = []
    t = 1.0
    # 4 opening 16th gaps
    for i in range(5):
        notes.append(RawNote(pitch=60 + i, start_sec=t, end_sec=t + step * 0.85, confidence=0.9))
        t += step
    # 12 quarter-note gaps in the middle -> only 8 / 20 (40% < 50%) 16th gaps total
    t += beat_sec - step
    for i in range(12):
        notes.append(RawNote(pitch=65, start_sec=t, end_sec=t + beat_sec * 0.8, confidence=0.9))
        t += beat_sec
    # 4 closing 16th gaps + final sustained note
    for i in range(4):
        notes.append(RawNote(pitch=60 + i, start_sec=t, end_sec=t + step * 0.85, confidence=0.9))
        t += step
    notes.append(RawNote(pitch=60, start_sec=t, end_sec=t + 2.0 * beat_sec, confidence=0.95))

    bpm, offset = refine_cadence(notes, 120.0, 1.0)
    assert (bpm, offset) == (120.0, 1.0)


def _make_sixteenth_then_sextuplet_phrase(
    *,
    true_bpm: float = 75.0,
    first_onset: float = 0.25,
    opening_bars: int = 2,
    sextuplet_bars: int = 1,
    first_duration_ratio: float = 0.9,
) -> list[RawNote]:
    """Build steady 16th-note opening bars followed by sextuplet bars."""
    beat_sec = 60.0 / true_bpm
    sixteenth = beat_sec / 4.0
    sextuplet = beat_sec / 6.0
    notes: list[RawNote] = []
    t = first_onset
    for i in range(opening_bars * 16):
        dur = sixteenth * (first_duration_ratio if i == 0 else 0.9)
        notes.append(RawNote(pitch=60 + (i % 7), start_sec=t, end_sec=t + dur, confidence=0.9))
        t += sixteenth
    for i in range(sextuplet_bars * 24):
        notes.append(RawNote(pitch=67 + (i % 6), start_sec=t, end_sec=t + sextuplet * 0.9, confidence=0.9))
        t += sextuplet
    return notes


def test_refines_lagging_opening_sixteenth_pulse_with_sextuplet_bar() -> None:
    true_bpm = 75.0
    init_bpm = 72.5
    init_sixteenth = (60.0 / init_bpm) / 4.0
    first_onset = 0.25
    lagging_offset = first_onset + 0.56 * init_sixteenth
    notes = _make_sixteenth_then_sextuplet_phrase(true_bpm=true_bpm, first_onset=first_onset)

    refined_bpm, refined_offset = refine_cadence(notes, init_bpm, lagging_offset)

    assert refined_bpm == pytest.approx(true_bpm, rel=1e-4)
    assert refined_offset == pytest.approx(first_onset, abs=1e-6)


def test_lagging_pulse_rejects_pickup_beyond_one_sixteenth() -> None:
    init_bpm = 72.5
    init_sixteenth = (60.0 / init_bpm) / 4.0
    first_onset = 0.25
    pickup_offset = first_onset + 1.6 * init_sixteenth
    notes = _make_sixteenth_then_sextuplet_phrase(true_bpm=75.0, first_onset=first_onset)

    bpm, offset = refine_cadence(notes, init_bpm, pickup_offset)
    assert (bpm, offset) == (init_bpm, pickup_offset)


@pytest.mark.parametrize("lag_ratio", [0.0, 0.15])
def test_lagging_pulse_rejects_on_beat_opening(lag_ratio: float) -> None:
    init_bpm = 72.5
    init_sixteenth = (60.0 / init_bpm) / 4.0
    first_onset = 0.25
    offset_sec = first_onset + lag_ratio * init_sixteenth
    notes = _make_sixteenth_then_sextuplet_phrase(true_bpm=75.0, first_onset=first_onset)

    bpm, offset = refine_cadence(notes, init_bpm, offset_sec)
    assert (bpm, offset) == (init_bpm, offset_sec)


def test_lagging_pulse_rejects_large_tempo_mismatch() -> None:
    init_bpm = 68.0  # > 6% away from 75 BPM
    init_sixteenth = (60.0 / init_bpm) / 4.0
    first_onset = 0.25
    lagging_offset = first_onset + 0.56 * init_sixteenth
    notes = _make_sixteenth_then_sextuplet_phrase(true_bpm=75.0, first_onset=first_onset)

    bpm, offset = refine_cadence(notes, init_bpm, lagging_offset)
    assert (bpm, offset) == (init_bpm, lagging_offset)


def test_lagging_pulse_rejects_short_ghost_first_note() -> None:
    init_bpm = 72.5
    init_sixteenth = (60.0 / init_bpm) / 4.0
    first_onset = 0.25
    lagging_offset = first_onset + 0.56 * init_sixteenth
    notes = _make_sixteenth_then_sextuplet_phrase(
        true_bpm=75.0,
        first_onset=first_onset,
        first_duration_ratio=0.5,
    )

    bpm, offset = refine_cadence(notes, init_bpm, lagging_offset)
    assert (bpm, offset) == (init_bpm, lagging_offset)


def test_lagging_pulse_rejects_irregular_opening() -> None:
    init_bpm = 72.5
    init_sixteenth = (60.0 / init_bpm) / 4.0
    true_sixteenth = (60.0 / 75.0) / 4.0
    first_onset = 0.25
    lagging_offset = first_onset + 0.56 * init_sixteenth

    # Alternate short/long gaps so too few intervals match median and < 4 clean 8-note spans exist.
    notes: list[RawNote] = []
    t = first_onset
    for i in range(24):
        step = true_sixteenth * (0.6 if i % 2 == 0 else 1.45)
        notes.append(RawNote(pitch=60 + (i % 5), start_sec=t, end_sec=t + step * 0.85, confidence=0.9))
        t += step

    bpm, offset = refine_cadence(notes, init_bpm, lagging_offset)
    assert (bpm, offset) == (init_bpm, lagging_offset)
