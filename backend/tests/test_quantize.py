from pipeline.quantize import DURATION_SPECS, estimate_bpm, extract_phrases, quantize_to_bars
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
