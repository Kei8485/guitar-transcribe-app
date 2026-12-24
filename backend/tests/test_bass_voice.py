from pipeline.bass_voice import split_bass_voice
from pipeline.score import RawNote


def _note(pitch: int, beat: float, bpm: float = 120.0, dur_beats: float = 0.4) -> RawNote:
    beat_sec = 60.0 / bpm
    start = beat * beat_sec
    return RawNote(pitch=pitch, start_sec=start, end_sec=start + dur_beats * beat_sec, confidence=0.85)


def test_routes_recurrent_metrical_bass_under_high_melody():
    bpm = 120.0
    # 4 bars: downbeat low bass (A2=45, F2=41, C3=48, G2=43) surrounded by high melody (72-79)
    bass_notes = [
        _note(45, 0.0, bpm),
        _note(41, 4.0, bpm),
        _note(48, 8.0, bpm),
        _note(43, 12.0, bpm),
    ]
    melody_notes = [
        _note(72 + (i % 5), beat, bpm)
        for i, beat in enumerate([0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5, 8.5, 9.5, 10.5, 11.5, 12.5, 13.5])
    ]
    existing_rhythm = [_note(52, 2.0, bpm)]

    lead_in = [*bass_notes, *melody_notes]
    rhythm_in = list(existing_rhythm)

    new_lead, new_rhythm = split_bass_voice(lead_in, rhythm_in, bpm)

    assert len(new_lead) == len(melody_notes)
    assert all(n.pitch >= 72 for n in new_lead)
    assert len(new_rhythm) == len(existing_rhythm) + len(bass_notes)
    assert sorted(n.pitch for n in new_rhythm) == sorted([52, 45, 41, 48, 43])
    # Inputs must not be mutated
    assert len(lead_in) == len(bass_notes) + len(melody_notes)
    assert len(rhythm_in) == 1


def test_protects_descending_run_into_low_register():
    bpm = 120.0
    # Connected descending run from 72 down to 43, repeated 3 times
    pitches = [72, 69, 65, 62, 59, 55, 52, 48, 45, 43]
    lead = []
    for bar in range(3):
        for step, pitch in enumerate(pitches):
            lead.append(_note(pitch, bar * 4.0 + step * 0.35, bpm, dur_beats=0.3))

    new_lead, new_rhythm = split_bass_voice(lead, [], bpm)

    assert new_rhythm == []
    assert len(new_lead) == len(lead)


def test_protects_genuine_low_line_and_low_chords():
    bpm = 120.0
    # Pure low-register riff (no distant high melody)
    low_riff = [_note(45 + (i % 4) * 2, float(i), bpm) for i in range(8)]
    new_lead, new_rhythm = split_bass_voice(low_riff, [], bpm)
    assert new_rhythm == []
    assert len(new_lead) == len(low_riff)

    # Low power chords (45 + 52) on downbeats surrounded by high melody -> protected as chords
    chord_lead = []
    for bar in range(4):
        chord_lead.append(_note(45, bar * 4.0, bpm))
        chord_lead.append(_note(52, bar * 4.0 + 0.02, bpm))
        chord_lead.append(_note(74, bar * 4.0 + 1.0, bpm))
        chord_lead.append(_note(76, bar * 4.0 + 2.0, bpm))
    new_lead2, new_rhythm2 = split_bass_voice(chord_lead, [], bpm)
    assert new_rhythm2 == []
    assert len(new_lead2) == len(chord_lead)


def test_protects_isolated_and_irregular_low_leaps():
    bpm = 120.0
    melody = [_note(72 + (i % 4), float(i) + 0.5, bpm) for i in range(20)]
    # Three irregular low leaps that do not form a repeating metrical pattern
    leaps = [_note(45, 0.75, bpm), _note(43, 5.25, bpm), _note(41, 11.5, bpm)]
    lead = [*melody, *leaps]

    new_lead, new_rhythm = split_bass_voice(lead, [], bpm)

    assert new_rhythm == []
    assert len(new_lead) == len(lead)


def test_preserves_notes_on_empty_or_invalid_bpm():
    lead = [_note(45, 0.0, 120.0), _note(72, 1.0, 120.0)]
    rhythm = [_note(50, 0.5, 120.0)]

    out_lead, out_rhythm = split_bass_voice([], rhythm, 120.0)
    assert out_lead == []
    assert out_rhythm == rhythm
    assert out_rhythm is not rhythm

    out_lead2, out_rhythm2 = split_bass_voice(lead, rhythm, 0.0)
    assert out_lead2 == lead
    assert out_rhythm2 == rhythm
    assert out_lead2 is not lead
    assert out_rhythm2 is not rhythm


def test_routes_bass_followed_by_five_semitone_ascent_toward_high_context():
    bpm = 120.0
    # 4 bars: downbeat bass (45) followed by a 5-semitone ascent (50) then high melody (69) within 2.5 beats
    lead = []
    for bar in range(4):
        b = bar * 4.0
        lead.append(_note(45, b, bpm))
        lead.append(_note(50, b + 0.5, bpm))  # +5 semitones ascent
        lead.append(_note(69, b + 1.5, bpm))  # high melody >= 12 semitones above 45
        lead.append(_note(72, b + 3.0, bpm))  # high melody before next bar's bass

    new_lead, new_rhythm = split_bass_voice(lead, [], bpm)

    assert [n.pitch for n in new_rhythm] == [45, 45, 45, 45]
    assert all(n.pitch >= 50 for n in new_lead)


def test_protects_small_following_ascent_and_small_previous_leap():
    bpm = 120.0
    # Following note is only +4 semitones above bass -> protected
    small_ascent_lead = []
    for bar in range(4):
        b = bar * 4.0
        small_ascent_lead.append(_note(45, b, bpm))
        small_ascent_lead.append(_note(49, b + 0.5, bpm))  # +4 semitones (< 5)
        small_ascent_lead.append(_note(69, b + 1.5, bpm))
        small_ascent_lead.append(_note(72, b + 3.0, bpm))
    new_lead, new_rhythm = split_bass_voice(small_ascent_lead, [], bpm)
    assert new_rhythm == []
    assert len(new_lead) == len(small_ascent_lead)

    # Previous note within run_window is only +7 semitones above bass (< 12) -> protected
    small_prev_leap_lead = []
    for bar in range(4):
        b = bar * 4.0
        small_prev_leap_lead.append(_note(69, b + 1.0, bpm))
        small_prev_leap_lead.append(_note(52, b + 3.25, bpm))  # +7 above next bar's 45
        small_prev_leap_lead.append(_note(45, b + 4.0, bpm))
        small_prev_leap_lead.append(_note(72, b + 4.5, bpm))
    new_lead2, new_rhythm2 = split_bass_voice(small_prev_leap_lead, [], bpm)
    assert new_rhythm2 == []
    assert len(new_lead2) == len(small_prev_leap_lead)


def test_routes_eight_beat_period_with_2_5_beat_context_and_requires_three_hits():
    bpm = 120.0
    # 3 hits on an 8-beat period (beats 0, 8, 16) with high melody 2.25 beats away (within 2.5 beats)
    lead_3 = []
    for i in range(3):
        b = i * 8.0
        if i > 0:
            lead_3.append(_note(72, b - 2.25, bpm))
        lead_3.append(_note(45, b, bpm))
        lead_3.append(_note(74, b + 2.25, bpm))

    new_lead, new_rhythm = split_bass_voice(lead_3, [], bpm)
    assert [n.pitch for n in new_rhythm] == [45, 45, 45]
    assert all(n.pitch >= 72 for n in new_lead)

    # Only 2 hits -> protected
    lead_2 = [n for n in lead_3 if n.start_sec < 12.0 * (60.0 / bpm)]
    new_lead2, new_rhythm2 = split_bass_voice(lead_2, [], bpm)
    assert new_rhythm2 == []
    assert len(new_lead2) == len(lead_2)
