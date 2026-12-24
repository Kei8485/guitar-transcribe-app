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


def test_dp_fret_assigner_preserves_ties_and_supports_position_lock():
    standard = [40, 45, 50, 55, 59, 64]
    # Sustained 5-slot C3(48) followed by D3(50), E3(52)
    notes = [
        RawNote(pitch=48, start_sec=0.0, end_sec=0.625, confidence=0.9),
        RawNote(pitch=50, start_sec=0.625, end_sec=0.75, confidence=0.9),
        RawNote(pitch=52, start_sec=0.75, end_sec=0.875, confidence=0.9),
    ]
    bars = quantize_to_bars(notes, bpm=120.0, is_lead=True)
    assigned = DpFretAssigner(mode="position_lock", anchor_fret=8).assign(bars, standard, capo=0)
    note_beats = [b for b in assigned[0].beats if not b.rest and b.notes]
    # First two beats are tied C3; must share exact same (string, fret) and keep tie=True
    n0 = note_beats[0].notes[0]
    n1 = note_beats[1].notes[0]
    assert (n0.string, n0.fret) == (n1.string, n1.fret) == (6, 8)
    assert n1.tie is True
    assert [(b.notes[0].string, b.notes[0].fret) for b in note_beats[2:]] == [(6, 10), (6, 12)]


def test_dp_fret_assigner_preserves_partial_chord_tie_position():
    from pipeline.score import Bar, Beat, Note

    standard = [40, 45, 50, 55, 59, 64]
    # [46, 59] followed by [59 tied]: 59 must keep its exact (string, fret)
    bars = [
        Bar(
            beats=[
                Beat(
                    duration=2,
                    notes=[
                        Note(id="a", string=1, fret=0, pitch=46, confidence=0.9),
                        Note(id="b", string=1, fret=0, pitch=59, confidence=0.9),
                    ],
                ),
                Beat(
                    duration=2,
                    notes=[
                        Note(id="c", string=1, fret=0, pitch=59, confidence=0.9, tie=True),
                    ],
                ),
            ]
        )
    ]
    assigned = DpFretAssigner().assign(bars, standard, capo=0)
    b0_59 = next(n for n in assigned[0].beats[0].notes if n.pitch == 59)
    b1_59 = assigned[0].beats[1].notes[0]
    assert (b0_59.string, b0_59.fret) == (b1_59.string, b1_59.fret)


def test_dp_fret_assigner_supports_per_bar_anchors():
    standard = [40, 45, 50, 55, 59, 64]
    # Same Am9 arpeggio (57, 60, 64, 67) in Bar 0 (anchor fret 5) and Bar 1 (anchor fret 12)
    notes = [
        RawNote(pitch=p, start_sec=i * 0.25, end_sec=i * 0.25 + 0.2, confidence=0.9)
        for i, p in enumerate([57, 60, 64, 67])
    ] + [
        RawNote(pitch=p, start_sec=2.0 + i * 0.25, end_sec=2.0 + i * 0.25 + 0.2, confidence=0.9)
        for i, p in enumerate([57, 60, 64, 67])
    ]
    bars = quantize_to_bars(notes, bpm=120.0, is_lead=True)
    assigned = DpFretAssigner(bar_anchors={0: 5, 1: 12}).assign(bars, standard, capo=0)
    bar0_frets = [n.fret for b in assigned[0].beats for n in b.notes]
    bar1_frets = [n.fret for b in assigned[1].beats for n in b.notes]
    assert all(4 <= f <= 9 for f in bar0_frets), f"Bar 0 expected 5-box, got {bar0_frets}"
    assert all(11 <= f <= 16 for f in bar1_frets), f"Bar 1 expected 12-box, got {bar1_frets}"


def test_dp_fret_assigner_stationary_box_beats_diagonal_slide():
    standard = [40, 45, 50, 55, 59, 64]
    # Lick 01 Bars 1-2 pattern: Am7 (A3, C4, E4, G4) -> Gm7 (G3, Bb3, D4, F4)
    pitches = [57, 60, 64, 67, 55, 58, 62, 65]
    notes = [
        RawNote(pitch=p, start_sec=i * 0.25, end_sec=i * 0.25 + 0.22, confidence=0.9)
        for i, p in enumerate(pitches)
    ]
    bars = quantize_to_bars(notes, bpm=120.0, is_lead=True)
    assigned = DpFretAssigner(mode="adaptive").assign(bars, standard, capo=0)
    bar1_pairs = [(n.string, n.fret) for b in assigned[0].beats for n in b.notes][:4]
    assert bar1_pairs == [(4, 7), (3, 5), (2, 5), (2, 8)], (
        f"Expected Bar 1 inside 5-8 box [(4,7),(3,5),(2,5),(2,8)], got {bar1_pairs}"
    )


def test_dp_fret_assigner_beginner_mode_prefers_open_and_low_frets():
    standard = [40, 45, 50, 55, 59, 64]
    # Open E minor pentatonic pitches: E2(40), G2(43), A2(45), B2(47), D3(50), E3(52), G3(55)
    pitches = [40, 43, 45, 47, 50, 52, 55]
    notes = [
        RawNote(pitch=p, start_sec=i * 0.25, end_sec=i * 0.25 + 0.22, confidence=0.9)
        for i, p in enumerate(pitches)
    ]
    bars = quantize_to_bars(notes, bpm=120.0)
    assigned = DpFretAssigner(mode="beginner").assign(bars, standard, capo=0)
    frets = [n.fret for bar in assigned for bt in bar.beats for n in bt.notes]
    assert all(f <= 3 for f in frets), f"Expected low frets <= 3 in beginner mode, got {frets}"
    assert 0 in frets, f"Expected open strings in beginner mode, got {frets}"


def test_dp_fret_assigner_legato_mode_prefers_same_string_run():
    standard = [40, 45, 50, 55, 59, 64]
    # Ascending run: E4(64) -> F#4(66) -> G#4(68) fits on B string (7-9-11) or G string (9-11-13)
    pitches = [64, 66, 68, 66, 64]
    notes = [
        RawNote(pitch=p, start_sec=i * 0.25, end_sec=i * 0.25 + 0.22, confidence=0.9)
        for i, p in enumerate(pitches)
    ]
    bars = quantize_to_bars(notes, bpm=120.0, is_lead=True)
    assigned = DpFretAssigner(mode="legato").assign(bars, standard, capo=0)
    strings = [n.string for bar in assigned for bt in bar.beats for n in bt.notes]
    assert len(set(strings)) == 1, f"Expected legato run on single string, got strings={strings}"


def test_dp_fret_assigner_visual_hints_none_is_identical():
    standard = [40, 45, 50, 55, 59, 64]
    pitches = [67, 69, 72, 74, 76]
    notes = [
        RawNote(pitch=p, start_sec=i * 0.25, end_sec=i * 0.25 + 0.22, confidence=0.9)
        for i, p in enumerate(pitches)
    ]
    bars_a = quantize_to_bars(notes, bpm=120.0, is_lead=True)
    bars_b = quantize_to_bars(notes, bpm=120.0, is_lead=True)
    res_a = DpFretAssigner(mode="adaptive").assign(bars_a, standard, capo=0)
    res_b = DpFretAssigner(mode="adaptive").assign(bars_b, standard, capo=0, visual_hints=None)
    sf_a = [(n.string, n.fret) for b in res_a for bt in b.beats for n in bt.notes]
    sf_b = [(n.string, n.fret) for b in res_b for bt in b.beats for n in bt.notes]
    assert sf_a == sf_b


def test_dp_fret_assigner_visual_hints_pulls_into_12_15_box_and_respects_conf_gate():
    standard = [40, 45, 50, 55, 59, 64]
    # Lick 2 Bar 1 pitches: G4(67), A4(69), C5(72), D5(74), E5(76) -> G:12, G:14, B:13, B:15, e:12
    pitches = [67, 69, 72, 74, 76]
    notes = [
        RawNote(pitch=p, start_sec=i * 0.25, end_sec=i * 0.25 + 0.22, confidence=0.9)
        for i, p in enumerate(pitches)
    ]
    bars_hi = quantize_to_bars(notes, bpm=120.0, is_lead=True)
    bars_lo = quantize_to_bars(notes, bpm=120.0, is_lead=True)
    bars_none = quantize_to_bars(notes, bpm=120.0, is_lead=True)
    hi_hints = {(0, i): (12.0, 15.0, 0.85) for i in range(len(bars_hi[0].beats))}
    lo_hints = {(0, i): (12.0, 15.0, 0.40) for i in range(len(bars_lo[0].beats))}

    res_hi = DpFretAssigner(mode="adaptive").assign(bars_hi, standard, capo=0, visual_hints=hi_hints)
    res_lo = DpFretAssigner(mode="adaptive").assign(bars_lo, standard, capo=0, visual_hints=lo_hints)
    res_none = DpFretAssigner(mode="adaptive").assign(bars_none, standard, capo=0)

    sf_hi = [(n.string, n.fret) for b in res_hi for bt in b.beats for n in bt.notes]
    sf_lo = [(n.string, n.fret) for b in res_lo for bt in b.beats for n in bt.notes]
    sf_none = [(n.string, n.fret) for b in res_none for bt in b.beats for n in bt.notes]

    assert sf_hi == [(3, 12), (3, 14), (2, 13), (2, 15), (1, 12)], f"Got {sf_hi}"
    assert sf_lo == sf_none, "Low-confidence visual hints (<0.6) must have zero effect"
