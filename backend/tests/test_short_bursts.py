from __future__ import annotations

from pipeline.quantize import _try_32nd_beat, quantize_to_bars
from pipeline.score import Beat, RawNote


def _beat_32nd_units(beats: list[Beat]) -> float:
    """Return total duration in 32nd-note units (1 quarter beat == 8.0)."""
    units = {1: 32.0, 2: 16.0, 4: 8.0, 8: 4.0, 16: 2.0, 32: 1.0}
    total = 0.0
    for b in beats:
        u = units[b.duration] * (1.5 if b.dotted else 1.0)
        if b.tuplet == 3:
            u *= 2.0 / 3.0
        total += u
    return total


def test_four_regular_32nd_notes_preserve_all_attacks_and_full_beat() -> None:
    # 120 BPM => quarter = 0.5s, 32nd = 0.0625s
    pitches = [60, 62, 64, 65]
    notes = [
        RawNote(pitch=p, start_sec=i * 0.0625, end_sec=(i + 0.85) * 0.0625, confidence=0.9)
        for i, p in enumerate(pitches)
    ]

    beats = _try_32nd_beat(notes, beat_start_sec=0.0, quarter_sec=0.5)
    assert beats is not None
    assert _beat_32nd_units(beats) == 8.0
    attack_pitches = [b.notes[0].pitch for b in beats if not b.rest and b.notes and not b.notes[0].tie]
    assert attack_pitches == pitches

    # End-to-end via quantize_to_bars
    bars = quantize_to_bars(notes, bpm=120.0, time_signature=(4, 4), is_lead=True)
    assert len(bars) == 1
    assert _beat_32nd_units(bars[0].beats) == 32.0
    bar_attacks = [b.notes[0].pitch for b in bars[0].beats if not b.rest and b.notes and not b.notes[0].tie]
    assert bar_attacks == pitches


def test_simultaneous_chord_tones_not_forced_to_sequential_32nd_slots() -> None:
    # Two 3-note chords in one beat (6 RawNotes, but only 2 onset groups) -> must NOT become 32nd run
    notes = [
        RawNote(pitch=60, start_sec=0.000, end_sec=0.20, confidence=0.9),
        RawNote(pitch=64, start_sec=0.005, end_sec=0.20, confidence=0.9),
        RawNote(pitch=67, start_sec=0.010, end_sec=0.20, confidence=0.9),
        RawNote(pitch=62, start_sec=0.250, end_sec=0.45, confidence=0.9),
        RawNote(pitch=65, start_sec=0.254, end_sec=0.45, confidence=0.9),
        RawNote(pitch=69, start_sec=0.259, end_sec=0.45, confidence=0.9),
    ]
    assert _try_32nd_beat(notes, beat_start_sec=0.0, quarter_sec=0.5) is None


def test_32nd_burst_with_chord_preserves_unique_ids_all_pitches_and_beat_length() -> None:
    # 4 onset groups at 32nd spacing, with the first and last groups being 2-note chords
    notes = [
        RawNote(pitch=60, start_sec=0.000, end_sec=0.055, confidence=0.9),
        RawNote(pitch=67, start_sec=0.006, end_sec=0.055, confidence=0.85),
        RawNote(pitch=62, start_sec=0.0625, end_sec=0.115, confidence=0.9),
        RawNote(pitch=64, start_sec=0.125, end_sec=0.180, confidence=0.9),
        RawNote(pitch=65, start_sec=0.1875, end_sec=0.450, confidence=0.9),
        RawNote(pitch=72, start_sec=0.192, end_sec=0.450, confidence=0.88),
    ]
    beats = _try_32nd_beat(notes, beat_start_sec=0.0, quarter_sec=0.5)
    assert beats is not None
    assert _beat_32nd_units(beats) == 8.0

    # Unique note IDs across all emitted beats (including tied continuations)
    all_ids = [n.id for b in beats for n in b.notes]
    assert len(all_ids) == len(set(all_ids))

    # Attack chords preserved in order
    attack_chords = [
        [n.pitch for n in b.notes]
        for b in beats
        if not b.rest and b.notes and not any(n.tie for n in b.notes)
    ]
    assert attack_chords == [[60, 67], [62], [64], [65, 72]]


def test_jittered_regular_16ths_are_not_promoted_to_32nds() -> None:
    # 120 BPM => 16th = 0.125s. Four 16ths with realistic human jitter (+/-15ms)
    jittered_starts = [0.008, 0.112, 0.262, 0.365]
    notes = [
        RawNote(pitch=60 + i * 2, start_sec=t, end_sec=t + 0.10, confidence=0.9)
        for i, t in enumerate(jittered_starts)
    ]
    assert _try_32nd_beat(notes, beat_start_sec=0.0, quarter_sec=0.5) is None

    bars = quantize_to_bars(notes, bpm=120.0, time_signature=(4, 4), is_lead=True)
    assert all(b.duration != 32 for b in bars[0].beats)
    first_four = [b for b in bars[0].beats[:4] if not b.rest and b.notes]
    assert [b.duration for b in first_four] == [16, 16, 16, 16]
    assert [b.notes[0].pitch for b in first_four] == [60, 62, 64, 66]


def test_four_groups_without_consecutive_32nd_intervals_rejected() -> None:
    # Only one 32nd interval (between 0 and 0.0625), followed by 16th/8th spacing
    starts = [0.0, 0.0625, 0.25, 0.375]
    notes = [
        RawNote(pitch=60 + i, start_sec=t, end_sec=t + 0.05, confidence=0.9)
        for i, t in enumerate(starts)
    ]
    assert _try_32nd_beat(notes, beat_start_sec=0.0, quarter_sec=0.5) is None
