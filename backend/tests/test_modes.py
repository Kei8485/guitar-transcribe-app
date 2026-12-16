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
