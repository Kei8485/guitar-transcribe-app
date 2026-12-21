from pipeline.quantize import (
    DURATION_SPECS,
    align_notes_to_bar_sync_points,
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


def test_align_notes_to_bar_sync_points_tracks_tempo_drift():
    # 6 bars starting at 112 BPM and speeding up ~4% so final bar would lag constant-BPM grid
    notes: list[RawNote] = []
    t = 0.50
    bar_starts_expected: list[float] = []
    for b in range(6):
        bar_starts_expected.append(t)
        eighth = (60.0 / (112.0 + b * 1.4)) / 2.0
        for step_i in range(4):
            notes.append(
                RawNote(
                    pitch=57 + step_i * 2,
                    start_sec=t + step_i * eighth,
                    end_sec=t + step_i * eighth + eighth * 0.85,
                    confidence=0.9,
                )
            )
        t += eighth * 8.0

    bpm, off = refine_tempo_and_offset(notes, initial_bpm=112.0)
    warped, synced_off, sync_pts = align_notes_to_bar_sync_points(notes, bpm=bpm, offset_sec=off)
    bars = quantize_to_bars(warped, bpm=bpm, offset_sec=synced_off, is_lead=True)
    assert len(sync_pts) >= 5
    # Verify bar 1..5 onsets snap cleanly onto beat 0.0 of each bar
    dq = {1: 4.0, 2: 2.0, 4: 1.0, 8: 0.5, 16: 0.25, 32: 0.125}
    for bi in range(5):
        pos = 0.0
        first_note_beat = None
        for bt in bars[bi].beats:
            if bt.notes and first_note_beat is None:
                first_note_beat = pos
                break
            pos += dq[bt.duration] * (1.5 if bt.dotted else 1.0)
        assert first_note_beat is not None and abs(first_note_beat - 0.0) <= 0.01


def test_quantize_emits_tied_notes_for_compound_duration():
    # 120 BPM => 16th slot = 0.125s. 5 slots = 0.625s, 7 slots = 0.875s.
    notes = [
        RawNote(pitch=64, start_sec=0.0, end_sec=0.625, confidence=0.9),
        RawNote(pitch=67, start_sec=1.0, end_sec=1.875, confidence=0.9),
    ]
    bars = quantize_to_bars(notes, bpm=120.0, time_signature=(4, 4))
    assert len(bars) == 1
    note_beats = [b for b in bars[0].beats if not b.rest and b.notes]
    # 5 slots -> quarter(4) + 16th(1, tie=True); 7 slots -> dotted quarter(6) + 16th(1, tie=True)
    tied_beats = [b for b in note_beats if all(n.tie for n in b.notes)]
    assert len(tied_beats) == 2
    sounding_slots = sum(_beat_slots(b.duration, b.dotted) for b in note_beats)
    assert sounding_slots == 12


def test_quantize_carries_tied_sustain_across_barline():
    # 120 BPM => bar = 2.0s, slot 14 = 1.75s. 5 slots = 0.625s -> 2 slots in bar 0, 3 slots in bar 1.
    notes = [RawNote(pitch=64, start_sec=1.75, end_sec=2.375, confidence=0.9)]
    bars = quantize_to_bars(notes, bpm=120.0, time_signature=(4, 4))
    assert len(bars) == 2
    bar1_note_beats = [b for b in bars[1].beats if not b.rest and b.notes]
    assert len(bar1_note_beats) == 1
    assert _beat_slots(bar1_note_beats[0].duration, bar1_note_beats[0].dotted) == 3
    assert all(n.tie for n in bar1_note_beats[0].notes)


def test_quantize_tracks_per_pitch_sustain_in_mixed_chord_across_barline():
    # 120 BPM => bar 0 ends at 2.0s. C4(60) ends at 2.0s (2 slots), E4(64) sustains to 2.375s (5 slots -> 3 in bar 1).
    notes = [
        RawNote(pitch=60, start_sec=1.75, end_sec=2.00, confidence=0.9),
        RawNote(pitch=64, start_sec=1.75, end_sec=2.375, confidence=0.9),
    ]
    bars = quantize_to_bars(notes, bpm=120.0, time_signature=(4, 4))
    assert len(bars) == 2
    bar1_note_beats = [b for b in bars[1].beats if not b.rest and b.notes]
    assert len(bar1_note_beats) == 1
    assert [n.pitch for n in bar1_note_beats[0].notes] == [64]
    assert bar1_note_beats[0].notes[0].tie is True


def test_quantize_preserves_all_eight_32nd_notes_in_one_beat():
    # 120 BPM => 1 quarter = 0.5s, 32nd note = 0.0625s. All 8 notes must survive!
    pitches = [60, 62, 64, 65, 67, 69, 71, 72]
    notes = [
        RawNote(pitch=p, start_sec=i * 0.0625, end_sec=(i + 0.85) * 0.0625, confidence=0.9)
        for i, p in enumerate(pitches)
    ]
    bars = quantize_to_bars(notes, bpm=120.0, time_signature=(4, 4), is_lead=True)
    beat32 = [b for b in bars[0].beats if b.duration == 32 and not b.rest and b.notes]
    assert [b.notes[0].pitch for b in beat32] == pitches


def test_quantize_32nd_beat_preserves_order_on_collisions():
    # 6 ascending notes clustered near the end of beat 0 must stay strictly ascending
    pitches = [60, 61, 62, 63, 64, 65]
    notes = [
        RawNote(pitch=p, start_sec=0.18 + i * 0.045, end_sec=0.22 + i * 0.045, confidence=0.9)
        for i, p in enumerate(pitches)
    ]
    bars = quantize_to_bars(notes, bpm=120.0, time_signature=(4, 4), is_lead=True)
    beat32 = [b for b in bars[0].beats if b.duration == 32 and not b.rest and b.notes]
    assert [b.notes[0].pitch for b in beat32] == pitches
