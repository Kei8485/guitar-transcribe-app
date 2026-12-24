from pipeline.quantize import align_notes_to_bar_sync_points
from pipeline.score import RawNote


def _note(pitch: int, start: float, dur: float = 0.2, conf: float = 0.9) -> RawNote:
    return RawNote(pitch=pitch, start_sec=start, end_sec=start + dur, confidence=conf)


def test_sparse_to_fast_guards_abrupt_bar_stretch() -> None:
    """A sparse bar before an off-grid fast phrase should not stretch > ~1 sixteenth slot."""
    bpm = 120.0  # bar_sec = 2.0, slot_sec = 0.125
    bar_sec = 2.0
    slot_sec = 0.125

    notes: list[RawNote] = []
    # Bar 0: steady quarter notes on-grid
    for i in range(4):
        notes.append(_note(60 + i, i * 0.5, dur=0.4))

    # Bar 1: sparse single sustained note, then silence
    notes.append(_note(64, 2.0, dur=0.5))

    # Bar 2-3: fast 16th-note phrase entering 1.6 slots (0.20s) late
    shift = 0.20
    for k in range(12):
        t = 4.0 + shift + k * slot_sec
        notes.append(_note(67 + (k % 5), t, dur=0.10))
    for i in range(4):
        notes.append(_note(60 + i, 6.0 + shift + i * 0.5, dur=0.4))

    _, _, sync_points = align_notes_to_bar_sync_points(
        notes, bpm=bpm, offset_sec=0.0, time_signature=(4, 4)
    )

    assert len(sync_points) >= 4
    bar1_len = sync_points[2].time_sec - sync_points[1].time_sec
    assert abs(bar1_len - bar_sec) <= slot_sec * 1.2, (
        f"Expected sparse bar stretch to be guarded near <= 1 slot, got {bar1_len - bar_sec:.4f}s"
    )


def test_empty_bar_before_offgrid_opener_guards_stretch() -> None:
    """An empty bar before an off-grid phrase opener must not jump by ~1.6 slots in one bar."""
    bpm = 120.0
    bar_sec = 2.0
    slot_sec = 0.125

    notes: list[RawNote] = []
    # Bar 0: on-grid quarters
    for i in range(4):
        notes.append(_note(57 + i, i * 0.5, dur=0.35))

    # Bar 1: completely empty (rest)

    # Bar 2: sustained opener + fast 16ths shifted +0.20s (1.6 slots)
    shift = 0.20
    notes.append(_note(69, 4.0 + shift, dur=0.25))
    for k in range(1, 8):
        notes.append(_note(64 + (k % 4), 4.0 + shift + k * slot_sec, dur=0.10))

    _, _, sync_points = align_notes_to_bar_sync_points(
        notes, bpm=bpm, offset_sec=0.0, time_signature=(4, 4)
    )

    assert len(sync_points) >= 3
    bar1_len = sync_points[2].time_sec - sync_points[1].time_sec
    assert abs(bar1_len - bar_sec) <= slot_sec * 1.2, (
        f"Expected empty bar stretch to be guarded near <= 1 slot, got {bar1_len - bar_sec:.4f}s"
    )


def test_gentle_tempo_drift_preserved() -> None:
    """Gentle tempo drift (<= 1 sixteenth slot per bar) remains unpenalized and tracked."""
    bpm = 120.0  # bar_sec = 2.0, slot_sec = 0.125
    bar_sec = 2.0
    drift_per_bar = 0.04  # 0.32 slots per bar, well within 1 slot

    notes: list[RawNote] = []
    for b in range(5):
        bar_start = b * (bar_sec + drift_per_bar)
        # 4 quarter notes per bar with slight sustain on downbeat
        for q in range(4):
            t = bar_start + q * ((bar_sec + drift_per_bar) / 4.0)
            notes.append(_note(60 + q, t, dur=0.35))

    _, _, sync_points = align_notes_to_bar_sync_points(
        notes, bpm=bpm, offset_sec=0.0, time_signature=(4, 4)
    )

    assert len(sync_points) >= 5
    expected_bar4 = 4 * (bar_sec + drift_per_bar)
    assert abs(sync_points[4].time_sec - expected_bar4) <= 0.05, (
        f"Expected gentle drift to track ~{expected_bar4:.2f}s, got {sync_points[4].time_sec:.2f}s"
    )
