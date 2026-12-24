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


def test_cleanup_preserves_overlapping_legato_but_removes_buried_semitone():
    notes = [
        RawNote(59, 0, 0.112, 0.95),
        RawNote(60, 0.108, 0.235, 0.95),
        RawNote(61, 0.21, 0.55, 0.95),
        RawNote(62, 0.32, 0.41, 0.4),
    ]
    assert [n.pitch for n in cleanup_notes(notes)] == [59, 60, 61]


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


def test_cleanup_collapses_overlapping_wide_vibrato_preserving_preceding_note():
    notes = [
        RawNote(pitch=53, start_sec=10.269, end_sec=10.388, confidence=0.80),
        RawNote(pitch=52, start_sec=10.382, end_sec=10.470, confidence=0.79),
        RawNote(pitch=52, start_sec=10.476, end_sec=10.590, confidence=0.79),
        RawNote(pitch=52, start_sec=10.604, end_sec=10.686, confidence=0.80),
        RawNote(pitch=53, start_sec=10.695, end_sec=10.793, confidence=0.80),
        RawNote(pitch=52, start_sec=10.795, end_sec=10.922, confidence=0.80),
        RawNote(pitch=53, start_sec=10.915, end_sec=11.120, confidence=0.80),
        RawNote(pitch=52, start_sec=11.013, end_sec=11.210, confidence=0.80),
        RawNote(pitch=53, start_sec=11.131, end_sec=11.320, confidence=0.80),
        RawNote(pitch=52, start_sec=11.218, end_sec=11.338, confidence=0.80),
        RawNote(pitch=53, start_sec=11.334, end_sec=11.510, confidence=0.80),
        RawNote(pitch=52, start_sec=11.427, end_sec=11.590, confidence=0.80),
        RawNote(pitch=53, start_sec=11.516, end_sec=11.599, confidence=0.80),
        RawNote(pitch=52, start_sec=11.599, end_sec=13.030, confidence=0.80),
    ]
    out = cleanup_notes(notes)
    assert out == [
        RawNote(pitch=53, start_sec=10.269, end_sec=10.388, confidence=0.80),
        RawNote(pitch=52, start_sec=10.382, end_sec=13.030, confidence=0.80),
    ]


def test_cleanup_preserves_repeated_minor_second_dyad_and_concurrent_chord_vibrato():
    # (a) Repeated simultaneous (52, 53) dyads (dt_start=0.005 < 0.03) stay uncollapsed
    dyads = [
        RawNote(pitch=p, start_sec=i * 0.22 + (0.005 if p == 53 else 0.0), end_sec=i * 0.22 + 0.18, confidence=0.85)
        for i in range(4)
        for p in (52, 53)
    ]
    out_dyads = cleanup_notes(dyads)
    assert len(out_dyads) == 8

    # (b) Overlapping 52/53 chain with a concurrent bass note (pitch=45) stays uncollapsed
    bass = RawNote(pitch=45, start_sec=0.0, end_sec=1.5, confidence=0.90)
    vib = [
        RawNote(pitch=52, start_sec=0.10, end_sec=0.28, confidence=0.80),
        RawNote(pitch=53, start_sec=0.20, end_sec=0.39, confidence=0.80),
        RawNote(pitch=52, start_sec=0.30, end_sec=0.49, confidence=0.80),
        RawNote(pitch=53, start_sec=0.40, end_sec=0.59, confidence=0.80),
        RawNote(pitch=52, start_sec=0.50, end_sec=0.69, confidence=0.80),
        RawNote(pitch=53, start_sec=0.60, end_sec=0.79, confidence=0.80),
    ]
    out_chord = cleanup_notes([bass, *vib])
    assert bass in out_chord
    assert len(out_chord) > 2


def test_cleanup_vibrato_preserves_post_tail_attack_and_mild_legato_overlap():
    # Fresh low-pitch attack 25ms after a sustained vibrato tail stays separate
    post_attack = RawNote(pitch=52, start_sec=13.055, end_sec=13.300, confidence=0.80)
    notes = [
        RawNote(pitch=53, start_sec=10.269, end_sec=10.388, confidence=0.80),
        RawNote(pitch=52, start_sec=10.382, end_sec=10.470, confidence=0.79),
        RawNote(pitch=52, start_sec=10.476, end_sec=10.590, confidence=0.79),
        RawNote(pitch=52, start_sec=10.604, end_sec=10.686, confidence=0.80),
        RawNote(pitch=53, start_sec=10.695, end_sec=10.793, confidence=0.80),
        RawNote(pitch=52, start_sec=10.795, end_sec=10.922, confidence=0.80),
        RawNote(pitch=53, start_sec=10.915, end_sec=11.120, confidence=0.80),
        RawNote(pitch=52, start_sec=11.013, end_sec=11.210, confidence=0.80),
        RawNote(pitch=53, start_sec=11.131, end_sec=11.320, confidence=0.80),
        RawNote(pitch=52, start_sec=11.218, end_sec=11.338, confidence=0.80),
        RawNote(pitch=53, start_sec=11.334, end_sec=11.510, confidence=0.80),
        RawNote(pitch=52, start_sec=11.427, end_sec=11.590, confidence=0.80),
        RawNote(pitch=53, start_sec=11.516, end_sec=11.599, confidence=0.80),
        RawNote(pitch=52, start_sec=11.599, end_sec=13.030, confidence=0.80),
        post_attack,
    ]
    assert cleanup_notes(notes) == [
        RawNote(pitch=53, start_sec=10.269, end_sec=10.388, confidence=0.80),
        RawNote(pitch=52, start_sec=10.382, end_sec=13.030, confidence=0.80),
        post_attack,
    ]

    # 5 alternating semitone legato notes (100ms spacing, 140ms dur -> 28.6% overlap < 30%) stay uncollapsed
    legato = [
        RawNote(pitch=60 + (i % 2), start_sec=i * 0.10, end_sec=i * 0.10 + 0.14, confidence=0.90)
        for i in range(5)
    ]
    assert cleanup_notes(legato) == legato
