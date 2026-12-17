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


def test_dp_fret_assigner_handles_high_frets_23_24():
    standard = [40, 45, 50, 55, 59, 64]
    notes = [
        RawNote(pitch=87, start_sec=0.0, end_sec=0.25, confidence=0.9),  # e23
        RawNote(pitch=88, start_sec=0.25, end_sec=0.5, confidence=0.9),  # e24
    ]
    bars = quantize_to_bars(notes, bpm=120.0)
    assigned = DpFretAssigner().assign(bars, standard, capo=0)
    frets = [n.fret for bar in assigned for bt in bar.beats for n in bt.notes]
    assert frets == [23, 24]


def test_dp_fret_assigner_handles_same_string_chord_collision():
    standard = [40, 45, 50, 55, 59, 64]
    # Both 40 (E2) and 41 (F2) can ONLY be played on string 6
    notes = [
        RawNote(pitch=40, start_sec=0.0, end_sec=0.4, confidence=0.95),
        RawNote(pitch=41, start_sec=0.0, end_sec=0.4, confidence=0.60),
    ]
    bars = quantize_to_bars(notes, bpm=120.0)
    assigned = DpFretAssigner().assign(bars, standard, capo=0)
    kept = [n.pitch for bar in assigned for bt in bar.beats for n in bt.notes]
    assert kept == [40]


def test_dp_fret_assigner_avoids_open_string_teleport_in_high_position():
    standard = [40, 45, 50, 55, 59, 64]
    # Lick in 12-17 box: A4(69) -> E5(76) -> G4(67) -> A4(69)
    # Without fix, E5(76) and G4(67) could teleport to open strings (1, 0) / (3, 0)
    pitches = [69, 76, 67, 69]
    notes = [
        RawNote(pitch=p, start_sec=i * 0.25, end_sec=i * 0.25 + 0.22, confidence=0.9)
        for i, p in enumerate(pitches)
    ]
    bars = quantize_to_bars(notes, bpm=120.0)
    assigned = DpFretAssigner().assign(bars, standard, capo=0)
    frets = [n.fret for bar in assigned for bt in bar.beats for n in bt.notes]
    assert all(f >= 10 for f in frets), f"Expected all frets >= 10 (no open-string teleport), got {frets}"


def test_dp_fret_assigner_keeps_lead_arpeggio_out_of_open_strings():
    standard = [40, 45, 50, 55, 59, 64]
    # Am9 shape (57, 60, 64, 67, 55, 58, 62, 65) — should avoid open e-0 / G-0 on Lead
    pitches = [57, 60, 64, 67, 55, 58, 62, 65]
    notes = [
        RawNote(pitch=p, start_sec=i * 0.25, end_sec=i * 0.25 + 0.22, confidence=0.9)
        for i, p in enumerate(pitches)
    ]
    bars = quantize_to_bars(notes, bpm=120.0, is_lead=True)
    assigned = DpFretAssigner(prefer_closed_position=True).assign(bars, standard, capo=0)
    frets = [n.fret for bar in assigned for bt in bar.beats for n in bt.notes]
    assert all(f >= 1 for f in frets), f"Expected zero open strings in lead arpeggio, got {frets}"
    assert sum(1 for f in frets if f >= 5) >= 7, f"Expected mid-neck box (>=5), got {frets}"
