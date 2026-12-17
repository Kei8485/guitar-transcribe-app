from pipeline.cleanup import cleanup_notes
from pipeline.score import RawNote


def test_cleanup_filters_range_duration_and_confidence():
    notes = [
        RawNote(pitch=30, start_sec=0.0, end_sec=0.4, confidence=0.9),  # too low
        RawNote(pitch=95, start_sec=0.5, end_sec=0.9, confidence=0.9),  # too high
        RawNote(pitch=64, start_sec=1.0, end_sec=1.02, confidence=0.9),  # too short
        RawNote(pitch=64, start_sec=1.2, end_sec=1.6, confidence=0.1),  # too quiet
        RawNote(pitch=64, start_sec=2.0, end_sec=2.5, confidence=0.85),  # valid
    ]
    out = cleanup_notes(notes)
    assert len(out) == 1
    assert out[0].pitch == 64 and out[0].start_sec == 2.0


def test_cleanup_merges_fragmented_notes():
    notes = [
        RawNote(pitch=60, start_sec=0.0, end_sec=0.2, confidence=0.7),
        RawNote(pitch=60, start_sec=0.22, end_sec=0.45, confidence=0.8),
    ]
    out = cleanup_notes(notes, merge_gap_sec=0.03)
    assert len(out) == 1
    assert out[0].start_sec == 0.0
    assert out[0].end_sec == 0.45
    assert out[0].confidence == 0.8


def test_cleanup_drops_octave_and_twelfth_ghosts():
    notes = [
        RawNote(pitch=45, start_sec=0.0, end_sec=0.5, confidence=0.9),  # A2 fundamental
        RawNote(pitch=57, start_sec=0.01, end_sec=0.48, confidence=0.45),  # +12 octave ghost
        RawNote(pitch=64, start_sec=0.02, end_sec=0.45, confidence=0.4),  # +19 harmonic ghost
    ]
    out = cleanup_notes(notes)
    assert [n.pitch for n in out] == [45]


def test_cleanup_caps_polyphony_at_six():
    notes = [RawNote(pitch=40 + i, start_sec=0.0, end_sec=0.5, confidence=0.4 + i * 0.05) for i in range(9)]
    out = cleanup_notes(notes)
    assert len(out) == 6
    # Highest-confidence 6 notes kept (pitches 43..48)
    assert [n.pitch for n in out] == [43, 44, 45, 46, 47, 48]


def test_cleanup_collapses_vibrato_semitone_oscillations():
    notes = [
        RawNote(pitch=74, start_sec=1.00, end_sec=1.18, confidence=0.8),
        RawNote(pitch=75, start_sec=1.18, end_sec=1.30, confidence=0.7),
        RawNote(pitch=74, start_sec=1.30, end_sec=1.48, confidence=0.82),
        RawNote(pitch=75, start_sec=1.48, end_sec=1.60, confidence=0.68),
        RawNote(pitch=74, start_sec=1.60, end_sec=1.78, confidence=0.75),
    ]
    out = cleanup_notes(notes)
    assert len(out) == 1
    assert out[0].pitch == 74
    assert out[0].start_sec == 1.00
    assert out[0].end_sec == 1.78


def test_cleanup_preserves_confident_chromatic_and_trill_runs():
    # 5 zero-gap alternating notes at equal duration and 0.9 confidence must NOT collapse
    notes = [
        RawNote(pitch=60, start_sec=0.00, end_sec=0.18, confidence=0.9),
        RawNote(pitch=61, start_sec=0.18, end_sec=0.36, confidence=0.9),
        RawNote(pitch=60, start_sec=0.36, end_sec=0.54, confidence=0.9),
        RawNote(pitch=61, start_sec=0.54, end_sec=0.72, confidence=0.9),
        RawNote(pitch=60, start_sec=0.72, end_sec=0.90, confidence=0.9),
    ]
    out = cleanup_notes(notes)
    assert [n.pitch for n in out] == [60, 61, 60, 61, 60]
