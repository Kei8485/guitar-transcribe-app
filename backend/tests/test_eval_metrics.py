import json
from pathlib import Path

from eval.metrics import evaluate_notes, load_guitarset_jams
from pipeline.score import RawNote


def test_evaluate_notes_perfect_match():
    ref = [
        RawNote(pitch=57, start_sec=0.0, end_sec=0.4, confidence=1.0),
        RawNote(pitch=60, start_sec=0.5, end_sec=0.9, confidence=1.0),
        RawNote(pitch=64, start_sec=1.0, end_sec=1.4, confidence=1.0),
    ]
    est = [
        RawNote(pitch=57, start_sec=0.01, end_sec=0.41, confidence=0.9),
        RawNote(pitch=60, start_sec=0.51, end_sec=0.89, confidence=0.9),
        RawNote(pitch=64, start_sec=0.99, end_sec=1.41, confidence=0.9),
    ]
    m = evaluate_notes(ref, est)
    assert m.onset_f1 == 1.0
    assert m.onset_offset_f1 == 1.0
    assert m.onset_precision == 1.0
    assert m.onset_recall == 1.0


def test_evaluate_notes_handles_extra_false_positives():
    ref = [RawNote(pitch=64, start_sec=0.0, end_sec=0.5, confidence=1.0)]
    est = [
        RawNote(pitch=64, start_sec=0.01, end_sec=0.5, confidence=0.9),
        RawNote(pitch=76, start_sec=0.01, end_sec=0.1, confidence=0.4),  # octave ghost FP
    ]
    m = evaluate_notes(ref, est)
    assert m.onset_recall == 1.0
    assert m.onset_precision == 0.5
    assert abs(m.onset_f1 - (2 * 0.5 * 1.0 / 1.5)) < 1e-3


def test_load_guitarset_jams_parses_note_midi(tmp_path: Path):
    sample_jams = {
        "annotations": [
            {"namespace": "chord", "data": [{"time": 0.0, "duration": 2.0, "value": "A:min"}]},
            {
                "namespace": "note_midi",
                "data": [
                    {"time": 0.25, "duration": 0.5, "value": 57.1},
                    {"time": 0.75, "duration": 0.4, "value": 60.0},
                ],
            },
        ]
    }
    p = tmp_path / "sample.jams"
    p.write_text(json.dumps(sample_jams), encoding="utf-8")
    notes = load_guitarset_jams(p)
    assert len(notes) == 2
    assert notes[0].pitch == 57 and notes[0].start_sec == 0.25
    assert notes[1].pitch == 60 and notes[1].end_sec == 1.15
