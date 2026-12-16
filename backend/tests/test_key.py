from pipeline.key import detect_key
from pipeline.score import RawNote


def test_detect_key_a_minor_pentatonic():
    # A, C, D, E, G
    pitches = [57, 60, 62, 64, 67, 69, 64, 60, 57]
    notes = [RawNote(pitch=p, start_sec=i * 0.3, end_sec=i * 0.3 + 0.28, confidence=0.9) for i, p in enumerate(pitches)]
    key = detect_key(notes)
    assert key is not None
    assert key.tonic == "A"
    assert key.scale == "minorPent"


def test_detect_key_c_major():
    # Strong C major cadence: C, E, G, F, D, B, C
    pitches = [60, 64, 67, 65, 62, 71, 60, 64, 67, 60]
    notes = [RawNote(pitch=p, start_sec=i * 0.4, end_sec=i * 0.4 + 0.35, confidence=0.92) for i, p in enumerate(pitches)]
    key = detect_key(notes)
    assert key is not None
    assert key.tonic == "C"
    assert key.scale == "major"
