from pipeline.frets import DpFretAssigner, detect_tuning
from pipeline.quantize import quantize_to_bars
from pipeline.score import RawNote


def test_detect_tuning_identifies_drop_d_when_low_d_played():
    notes = [
        RawNote(pitch=38, start_sec=0.0, end_sec=0.5, confidence=0.9),  # Low D2
        RawNote(pitch=45, start_sec=0.5, end_sec=1.0, confidence=0.9),
        RawNote(pitch=50, start_sec=1.0, end_sec=1.5, confidence=0.9),
        RawNote(pitch=55, start_sec=1.5, end_sec=2.0, confidence=0.9),
    ]
    name, tuning = detect_tuning(notes)
    assert "Drop D" in name or "D Standard" in name
    assert tuning[0] == 38


def test_dp_fret_assigner_preserves_pitches_and_bounds():
    standard = [40, 45, 50, 55, 59, 64]
    # A minor pentatonic box 1 (A3=57, C4=60, D4=62, E4=64, G4=67, A4=69)
    pitches = [57, 60, 62, 64, 67, 69]
    notes = [
        RawNote(pitch=p, start_sec=i * 0.25, end_sec=i * 0.25 + 0.22, confidence=0.9)
        for i, p in enumerate(pitches)
    ]
    bars = quantize_to_bars(notes, bpm=120.0)
    assigned = DpFretAssigner().assign(bars, standard, capo=0)

    out_pitches: list[int] = []
    for bar in assigned:
        for beat in bar.beats:
            for n in beat.notes:
                assert 1 <= n.string <= 6
                assert 0 <= n.fret <= 24
                assert standard[6 - n.string] + n.fret == n.pitch
                out_pitches.append(n.pitch)

    assert out_pitches == pitches
