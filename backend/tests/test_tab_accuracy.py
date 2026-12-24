from eval.tab_accuracy import Attack, compare, lead_attacks
from pipeline.score import Bar, Beat, Note, Score, TempoInfo, Track


def test_ties_are_not_attacks_and_repeated_notes_count_against_precision():
    n = Note(id="a", pitch=64, string=2, fret=5, confidence=1)
    bar = Bar(
        beats=[
            Beat(duration=4, dotted=True, notes=[n]),
            Beat(duration=8, notes=[n.model_copy(update={"tie": True})]),
            Beat(duration=8, tuplet=3, rest=True),
            Beat(duration=8, tuplet=3, notes=[n]),
        ]
    )
    score = Score(
        title="test",
        tuning=[40, 45, 50, 55, 59, 64],
        tuning_name="standard",
        tempo=TempoInfo(bpm=100),
        time_signature=(4, 4),
        tracks=[Track(name="Lead", bars=[bar])],
    )
    events = lead_attacks(score)
    assert [e.beat for e in events] == [0, 2 + 1 / 3]
    result = compare([Attack(beat=0, string=1, fret=0)], events)
    assert result["recall"] == 1 and result["precision"] == 0.5
    assert result["extra"] == 1 and result["exact_fingering"] == 0
    assert result["f1"] == 2 / 3


def test_match_is_one_to_one_and_a_32nd_late_is_a_miss():
    a = Attack(beat=0, string=2, fret=13, bend=4)
    b = a.model_copy(update={"beat": 0.125})
    assert compare([a], [b])["matches"] == 0
    result = compare([a, b], [a], tolerance=0.13)
    assert result["missed"] == result["matched_bends"] == 1
    assert compare([a], [a.model_copy(update={"bend": 2})])["matched_bends"] == 0
