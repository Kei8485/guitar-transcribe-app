from __future__ import annotations

import pytest

from pipeline.score import RawNote
from pipeline.subdivision import align_subdivision_runs


def _notes_from_beats(
    beat_positions: list[float],
    *,
    bpm: float = 120.0,
    offset_sec: float = 0.5,
    dur_beats: float = 0.15,
    base_pitch: int = 60,
) -> list[RawNote]:
    sec_per_beat = 60.0 / bpm
    return [
        RawNote(
            pitch=base_pitch + (i % 12),
            start_sec=offset_sec + b * sec_per_beat,
            end_sec=offset_sec + (b + dur_beats) * sec_per_beat,
            confidence=0.9,
        )
        for i, b in enumerate(beat_positions)
    ]


def _beats_of(notes: list[RawNote], *, bpm: float = 120.0, offset_sec: float = 0.5) -> list[float]:
    sec_per_beat = 60.0 / bpm
    return [(n.start_sec - offset_sec) / sec_per_beat for n in notes]


def test_aligns_straight_sixteenths_into_sextuplets_and_preserves_outside() -> None:
    bpm = 120.0
    offset = 0.5
    # Outside prefix (beat 0.0, 1.0)
    prefix = [0.0, 1.0]
    # 6 straight 16ths shifted late by +0.12 beats -> transition at 4.12 (closest beat 4.0)
    straight = [2.62 + i * 0.25 for i in range(6)]
    # 12 sextuplets starting at 4.12 (ending at 6.12 -> diff 0.12 <= 0.20)
    sext = [4.12 + k / 6.0 for k in range(13)]
    # Outside suffix (beat 7.5, 8.5)
    suffix = [7.5, 8.5]

    raw = _notes_from_beats(prefix + straight + sext + suffix, bpm=bpm, offset_sec=offset)
    aligned = align_subdivision_runs(raw, bpm=bpm, offset_sec=offset)

    assert len(aligned) == len(raw)
    got = _beats_of(aligned, bpm=bpm, offset_sec=offset)

    # Outside notes untouched
    assert got[0] == pytest.approx(0.0, abs=1e-9)
    assert got[1] == pytest.approx(1.0, abs=1e-9)
    assert got[-2] == pytest.approx(7.5, abs=1e-9)
    assert got[-1] == pytest.approx(8.5, abs=1e-9)

    # Straight run snapped backwards from beat 4.0
    expected_straight = [4.0 - (6 - i) * 0.25 for i in range(6)]
    assert got[2:8] == pytest.approx(expected_straight, abs=1e-6)

    # Sextuplet run snapped forwards from beat 4.0
    expected_sext = [4.0 + k / 6.0 for k in range(13)]
    assert got[8:21] == pytest.approx(expected_sext, abs=1e-6)

    # Strictly increasing, durations preserved
    for i in range(len(aligned) - 1):
        assert aligned[i].start_sec < aligned[i + 1].start_sec
    for orig, out in zip(raw, aligned, strict=True):
        assert out.pitch == orig.pitch
        assert out.duration_sec == pytest.approx(orig.duration_sec, abs=1e-6)


def test_allows_local_sextuplet_slowing_up_to_019() -> None:
    # 4 straight 16ths ending at transition beat 4.10
    beats = [3.10 + i * 0.25 for i in range(4)]
    # 12 sextuplet intervals with a couple locally slowed to 0.19
    sext_iois = [0.165, 0.165, 0.190, 0.160, 0.165, 0.190, 0.160, 0.165, 0.165, 0.165, 0.160, 0.165]
    pos = 4.10
    beats.append(pos)
    for dt in sext_iois:
        pos += dt
        beats.append(pos)

    raw = _notes_from_beats(beats)
    aligned = align_subdivision_runs(raw, bpm=120.0, offset_sec=0.5)
    got = _beats_of(aligned)

    assert got[4] == pytest.approx(4.0, abs=1e-6)
    assert got[-1] == pytest.approx(6.0, abs=1e-6)
    assert got[0:4] == pytest.approx([3.0, 3.25, 3.5, 3.75], abs=1e-6)


def test_rejects_when_start_shift_exceeds_030() -> None:
    # Transition at 4.35 -> closest whole beat 4.0 (shift 0.35 > 0.30)
    beats = [3.35 + i * 0.25 for i in range(4)] + [4.35 + k / 6.0 for k in range(13)]
    raw = _notes_from_beats(beats)
    aligned = align_subdivision_runs(raw, bpm=120.0, offset_sec=0.5)
    assert _beats_of(aligned) == pytest.approx(beats, abs=1e-9)


def test_rejects_when_ending_error_exceeds_020() -> None:
    # Transition at 4.10 (shift 0.10 <= 0.30), but sextuplets run slightly slow so end is 6.26
    beats = [3.10 + i * 0.25 for i in range(4)] + [4.10 + k * 0.18 for k in range(13)]
    raw = _notes_from_beats(beats)
    aligned = align_subdivision_runs(raw, bpm=120.0, offset_sec=0.5)
    assert _beats_of(aligned) == pytest.approx(beats, abs=1e-9)


def test_rejects_too_short_runs() -> None:
    # Only 3 straight intervals (< 4)
    short_straight = [3.30 + i * 0.25 for i in range(3)] + [4.05 + k / 6.0 for k in range(13)]
    raw1 = _notes_from_beats(short_straight)
    assert _beats_of(align_subdivision_runs(raw1, bpm=120.0, offset_sec=0.5)) == pytest.approx(
        short_straight, abs=1e-9
    )

    # Only 9 sextuplet intervals (< 10)
    short_sext = [3.05 + i * 0.25 for i in range(4)] + [4.05 + k / 6.0 for k in range(10)]
    raw2 = _notes_from_beats(short_sext)
    assert _beats_of(align_subdivision_runs(raw2, bpm=120.0, offset_sec=0.5)) == pytest.approx(
        short_sext, abs=1e-9
    )


def test_protects_straight_and_32nd_runs() -> None:
    # Pure straight 16ths
    straight_only = [1.05 + i * 0.25 for i in range(20)]
    raw_straight = _notes_from_beats(straight_only)
    assert _beats_of(
        align_subdivision_runs(raw_straight, bpm=120.0, offset_sec=0.5)
    ) == pytest.approx(straight_only, abs=1e-9)

    # Straight 16ths -> 32nd notes (0.125 beats)
    thirty_seconds = [3.05 + i * 0.25 for i in range(4)] + [4.05 + k * 0.125 for k in range(17)]
    raw_32 = _notes_from_beats(thirty_seconds)
    assert _beats_of(align_subdivision_runs(raw_32, bpm=120.0, offset_sec=0.5)) == pytest.approx(
        thirty_seconds, abs=1e-9
    )


def test_protects_chords_and_ambiguous_transitions() -> None:
    # Chord (simultaneous note) right at the transition breaks the monophonic run
    chord_beats = [3.05 + i * 0.25 for i in range(4)] + [4.05, 4.05] + [
        4.05 + k / 6.0 for k in range(1, 13)
    ]
    raw_chord = _notes_from_beats(chord_beats)
    assert _beats_of(
        align_subdivision_runs(raw_chord, bpm=120.0, offset_sec=0.5)
    ) == pytest.approx(chord_beats, abs=1e-9)

    # Gradual accelerando (ambiguous transition via dead-zone interval 0.205)
    accel_iois = [0.25, 0.24, 0.23, 0.22, 0.205, 0.18, 0.17] + [0.1667] * 10
    accel_beats = [2.0]
    for dt in accel_iois:
        accel_beats.append(accel_beats[-1] + dt)
    raw_accel = _notes_from_beats(accel_beats)
    assert _beats_of(
        align_subdivision_runs(raw_accel, bpm=120.0, offset_sec=0.5)
    ) == pytest.approx(accel_beats, abs=1e-9)


def test_prevents_boundary_crossing() -> None:
    # A note sits at 2.95, right before the straight run starting at 3.10.
    # Snapping backwards from 4.0 would place the first straight note at 3.00 (safe),
    # whereas a note at 3.02 would be crossed by 3.00 -> must reject alignment.
    beats = [3.02] + [3.10 + i * 0.25 for i in range(4)] + [4.10 + k / 6.0 for k in range(13)]
    raw = _notes_from_beats(beats)
    aligned = align_subdivision_runs(raw, bpm=120.0, offset_sec=0.5)
    assert _beats_of(aligned) == pytest.approx(beats, abs=1e-9)


def test_aligns_expressive_jitter_early_transition_and_slower_sextuplets() -> None:
    # Straight intervals with expressive jitter in [0.20, 0.32], early transition at 3.90 -> 4.0,
    # and slower sextuplets (median 0.190 <= 0.195) ending at 6.18 (error 0.18 <= 0.20).
    straight_iois = [0.21, 0.30, 0.22, 0.29]
    sext_iois = [0.192, 0.188, 0.195, 0.185, 0.190, 0.192, 0.188, 0.194, 0.186, 0.190, 0.192, 0.188]
    beats = [3.90 - sum(straight_iois)]
    for dt in straight_iois + sext_iois:
        beats.append(beats[-1] + dt)

    raw = _notes_from_beats(beats)
    aligned = align_subdivision_runs(raw, bpm=120.0, offset_sec=0.5)
    got = _beats_of(aligned)

    assert got[4] == pytest.approx(4.0, abs=1e-6)
    assert got[0:4] == pytest.approx([3.0, 3.25, 3.5, 3.75], abs=1e-6)
    assert got[-1] == pytest.approx(6.0, abs=1e-6)


def test_rejects_cumulative_drift_exceeding_035() -> None:
    # Transition at 4.25 (shift 0.25 <= 0.30), end at 6.17 (error 0.17 <= 0.20),
    # straight median 0.225, sextuplet median 0.160, but first straight note at 2.90
    # would shift to 2.50 (displacement 0.40 > 0.35).
    straight_iois = [0.21, 0.21, 0.21, 0.24, 0.24, 0.24]
    sext_iois = [0.16] * 12
    beats = [4.25 - sum(straight_iois)]
    for dt in straight_iois + sext_iois:
        beats.append(beats[-1] + dt)

    raw = _notes_from_beats(beats)
    aligned = align_subdivision_runs(raw, bpm=120.0, offset_sec=0.5)
    assert _beats_of(aligned) == pytest.approx(beats, abs=1e-9)


def test_rejects_chord_split_at_run_boundaries() -> None:
    # Chord at start boundary: early transition 3.90 -> 4.0 shifts start later (2.90 -> 3.00),
    # which would not cross the chord partner at 2.90 but would split the chord.
    start_chord = [2.90] + [2.90 + i * 0.25 for i in range(4)] + [3.90 + k / 6.0 for k in range(13)]
    raw_start = _notes_from_beats(start_chord)
    assert _beats_of(
        align_subdivision_runs(raw_start, bpm=120.0, offset_sec=0.5)
    ) == pytest.approx(start_chord, abs=1e-9)

    # Chord at end boundary: late transition 4.10 -> 4.0 shifts end earlier (6.10 -> 6.00),
    # which would not cross the chord partner at 6.10 but would split the chord.
    end_chord = [3.10 + i * 0.25 for i in range(4)] + [4.10 + k / 6.0 for k in range(13)] + [6.10]
    raw_end = _notes_from_beats(end_chord)
    assert _beats_of(
        align_subdivision_runs(raw_end, bpm=120.0, offset_sec=0.5)
    ) == pytest.approx(end_chord, abs=1e-9)


def test_rejects_staggered_chord_split_at_run_boundaries() -> None:
    # At 120 BPM (0.5s/beat), 0.04 beats = 20ms <= 45ms chord onset tolerance.
    # Start boundary: strummed chord partner at 2.86 (20ms before 2.90); shifting 2.90 -> 3.00
    # would split the strummed chord.
    start_staggered = [2.86] + [2.90 + i * 0.25 for i in range(4)] + [
        3.90 + k / 6.0 for k in range(13)
    ]
    raw_start = _notes_from_beats(start_staggered)
    assert _beats_of(
        align_subdivision_runs(raw_start, bpm=120.0, offset_sec=0.5)
    ) == pytest.approx(start_staggered, abs=1e-9)

    # End boundary: strummed chord partner at 6.14 (20ms after 6.10); shifting 6.10 -> 6.00
    # would split the strummed chord.
    end_staggered = (
        [3.10 + i * 0.25 for i in range(4)] + [4.10 + k / 6.0 for k in range(13)] + [6.14]
    )
    raw_end = _notes_from_beats(end_staggered)
    assert _beats_of(
        align_subdivision_runs(raw_end, bpm=120.0, offset_sec=0.5)
    ) == pytest.approx(end_staggered, abs=1e-9)


def test_rejects_moving_boundary_into_45ms_window() -> None:
    # At 120 BPM (0.5s/beat), 0.15 beats = 75ms (> 45ms) originally,
    # while 0.05 beats = 25ms (<= 45ms) after alignment (no crossing, but would merge into a chord).
    # Start boundary: 3.10 -> 3.00 moves within 25ms of outside neighbor at 2.95.
    start_merge = [2.95] + [3.10 + i * 0.25 for i in range(4)] + [
        4.10 + k / 6.0 for k in range(13)
    ]
    raw_start = _notes_from_beats(start_merge)
    assert _beats_of(
        align_subdivision_runs(raw_start, bpm=120.0, offset_sec=0.5)
    ) == pytest.approx(start_merge, abs=1e-9)

    # End boundary: 5.82 -> 6.00 moves within 20ms (0.04 beats) of outside neighbor at 6.04,
    # while original gap is 0.22 beats (110ms > 45ms, outside sextuplet IOI range).
    end_merge = (
        [2.82 + i * 0.25 for i in range(4)] + [3.82 + k / 6.0 for k in range(13)] + [6.04]
    )
    raw_end = _notes_from_beats(end_merge)
    assert _beats_of(
        align_subdivision_runs(raw_end, bpm=120.0, offset_sec=0.5)
    ) == pytest.approx(end_merge, abs=1e-9)
