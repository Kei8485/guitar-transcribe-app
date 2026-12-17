from pipeline.modes import split_lead_rhythm
from pipeline.score import RawNote


def test_split_lead_and_rhythm_separates_solo_from_chords():
    notes: list[RawNote] = []
    # 4 beats of A5 power chord (45, 52) underneath high Lead melody (72, 74, 76, 79)
    lead_pitches = [72, 74, 76, 79]
    for i, lp in enumerate(lead_pitches):
        t = i * 0.5
        notes.append(RawNote(pitch=45, start_sec=t, end_sec=t + 0.4, confidence=0.8))
        notes.append(RawNote(pitch=52, start_sec=t, end_sec=t + 0.4, confidence=0.75))
        notes.append(RawNote(pitch=lp, start_sec=t, end_sec=t + 0.4, confidence=0.9))

    lead, rhythm = split_lead_rhythm(notes)
    assert [n.pitch for n in lead] == lead_pitches
    assert len(rhythm) == 8
    assert all(n.pitch in (45, 52) for n in rhythm)


def test_split_single_guitar_collapses_empty_rhythm():
    notes = [RawNote(pitch=60 + i, start_sec=i * 0.25, end_sec=i * 0.25 + 0.2, confidence=0.85) for i in range(6)]
    lead, rhythm = split_lead_rhythm(notes)
    assert len(lead) == 6
    assert rhythm == []


def test_split_solo_guitar_ignores_sparse_octave_echoes():
    # 30 solo notes with 3 accidental -12 octave echoes must NOT steal low solo notes into Rhythm
    notes = [
        RawNote(pitch=57 + (i % 7), start_sec=i * 0.25, end_sec=i * 0.25 + 0.22, confidence=0.9)
        for i in range(24)
    ]
    # Insert 3 pure -12 octave ghosts between existing steps + a low solo arpeggio root (47)
    notes.extend(
        [
            RawNote(pitch=52, start_sec=1.12, end_sec=1.22, confidence=0.8),
            RawNote(pitch=64, start_sec=1.13, end_sec=1.22, confidence=0.9),
            RawNote(pitch=50, start_sec=2.12, end_sec=2.22, confidence=0.8),
            RawNote(pitch=62, start_sec=2.13, end_sec=2.22, confidence=0.9),
            RawNote(pitch=48, start_sec=3.12, end_sec=3.22, confidence=0.8),
            RawNote(pitch=60, start_sec=3.13, end_sec=3.22, confidence=0.9),
            RawNote(pitch=47, start_sec=6.25, end_sec=6.45, confidence=0.9),
        ]
    )
    lead, rhythm = split_lead_rhythm(notes)
    assert rhythm == []
    assert any(n.pitch == 47 for n in lead)


def test_split_solo_guitar_preserves_double_stops():
    notes = [
        RawNote(pitch=60, start_sec=0.00, end_sec=0.30, confidence=0.9),
        RawNote(pitch=64, start_sec=0.03, end_sec=0.30, confidence=0.9),
        RawNote(pitch=67, start_sec=0.50, end_sec=0.80, confidence=0.9),
        RawNote(pitch=69, start_sec=1.00, end_sec=1.30, confidence=0.9),
        RawNote(pitch=72, start_sec=1.50, end_sec=1.80, confidence=0.9),
    ]
    lead, rhythm = split_lead_rhythm(notes)
    assert rhythm == []
    assert [n.pitch for n in lead] == [60, 64, 67, 69, 72]
