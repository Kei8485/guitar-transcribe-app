from pipeline.quantize import (
    DURATION_SPECS,
    estimate_bpm,
    extract_phrases,
    quantize_to_bars,
    refine_tempo_and_offset,
)
from pipeline.score import RawNote


def _beat_slots(dur: int, dotted: bool | None) -> int:
    for size, d, dt in DURATION_SPECS:
        if d == dur and dt == bool(dotted):
            return size
    raise AssertionError(f"Unknown duration: {dur}, dotted={dotted}")


def test_quantize_conserves_bar_duration_in_four_four():
    # 120 BPM => 1 quarter note = 0.5s, 1 bar = 2.0s
    notes = [
        RawNote(pitch=64, start_sec=0.01, end_sec=0.48, confidence=0.9),
        RawNote(pitch=67, start_sec=0.52, end_sec=0.95, confidence=0.9),
        RawNote(pitch=69, start_sec=1.50, end_sec=1.95, confidence=0.9),
    ]
    bars = quantize_to_bars(notes, bpm=120.0, time_signature=(4, 4))
    assert len(bars) >= 1
    for bar in bars:
        total_slots = sum(_beat_slots(b.duration, b.dotted) for b in bar.beats)
        assert total_slots == 16


def test_estimate_bpm_finds_reasonable_tempo():
    # Quarter notes every 0.5s => 120 BPM
    notes = [RawNote(pitch=60, start_sec=i * 0.5, end_sec=i * 0.5 + 0.3, confidence=0.9) for i in range(8)]
    bpm = estimate_bpm(notes)
    assert 115 <= bpm <= 125


def test_extract_phrases_groups_bars():
    notes = [RawNote(pitch=60, start_sec=i * 2.0, end_sec=i * 2.0 + 0.5, confidence=0.9) for i in range(8)]
    bars = quantize_to_bars(notes, bpm=120.0)
    phrases = extract_phrases(bars, bars_per_phrase=4)
    assert len(phrases) == 2
    assert phrases[0].start_bar == 0 and phrases[0].end_bar == 3
    assert phrases[1].start_bar == 4 and phrases[1].end_bar == 7


def test_quantize_detects_eighth_note_triplets_on_lead():
    # 120 BPM => 1 quarter = 0.5s; 8th-note triplet = 0.1667s spacing
    notes = [
        RawNote(pitch=64, start_sec=0.00, end_sec=0.15, confidence=0.9),
        RawNote(pitch=67, start_sec=0.166, end_sec=0.32, confidence=0.9),
        RawNote(pitch=69, start_sec=0.333, end_sec=0.49, confidence=0.9),
    ]
    bars = quantize_to_bars(notes, bpm=120.0, is_lead=True)
    triplet_beats = [b for b in bars[0].beats if b.tuplet == 3]
    assert len(triplet_beats) == 3
    assert [b.notes[0].pitch for b in triplet_beats] == [64, 67, 69]


def test_quantize_lead_prevents_fake_semitone_clash_chords():
    # Two notes landing in same 16th slot 1 semitone apart should NOT become a dissonant chord
    notes = [
        RawNote(pitch=64, start_sec=0.00, end_sec=0.20, confidence=0.9),
        RawNote(pitch=65, start_sec=0.01, end_sec=0.15, confidence=0.5),
    ]
    bars = quantize_to_bars(notes, bpm=120.0, is_lead=True)
    first_beat_notes = bars[0].beats[0].notes
    assert [n.pitch for n in first_beat_notes] == [64]


def test_refine_tempo_and_offset_recovers_16th_tempo_and_keeps_first_note():
    # 76 BPM => 16th note = 60 / 76 / 4 = 0.1974s, starting at t = 0.65s
    step = 60.0 / 76.0 / 4.0
    notes = [
        RawNote(pitch=57 + (i % 5), start_sec=0.65 + i * step, end_sec=0.65 + (i + 0.9) * step, confidence=0.85)
        for i in range(16)
    ]
    bpm, offset = refine_tempo_and_offset(notes, initial_bpm=96.5)
    assert 74.0 <= bpm <= 78.0
    assert offset <= 0.65 + step * 0.45
