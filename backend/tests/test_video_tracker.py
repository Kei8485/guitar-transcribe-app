"""Unit tests for CPU-only fretboard geometry, sidecar querying, and pinch harmonic flagging."""

from __future__ import annotations

import pytest

from pipeline.score import Bar, Beat, Note, SyncPoint
from pipeline.video_tracker import (
    HandBoxObservation,
    NeckGeometry,
    VideoSidecar,
    build_visual_hints_for_bars,
    detect_pinch_harmonic_candidates,
    query_hand_box,
)

STD_TUNING = [40, 45, 50, 55, 59, 64]


def _make_note(pitch: int, string: int = 1, fret: int = 0) -> Note:
    return Note(id="n1", pitch=pitch, string=string, fret=fret, confidence=0.9)


def test_neck_geometry_12tet_roundtrip() -> None:
    geom = NeckGeometry(
        origin=(1000.0, 200.0),
        u_axis=(-1.0, 0.0),
        v_axis=(0.0, 1.0),
        half_width=25.0,
        proj=(800.0, 40.0, 0.02),
        u_min=0.0,
        u_max=700.0,
        confidence=0.9,
    )
    for fret in (0.0, 3.0, 5.0, 12.0, 15.0, 22.0):
        u = geom.fret_to_u(fret)
        recovered = geom.u_to_fret(u)
        assert recovered is not None
        assert recovered == pytest.approx(fret, abs=1e-4)


def test_query_hand_box_weighted_median_and_offset() -> None:
    sidecar = VideoSidecar(
        video_path="clip.mp4",
        fps=24.0,
        audio_offset_sec=4.5,
        ref_frame_idx=10,
        geometry_conf=0.9,
        observations=[
            HandBoxObservation(1.00, 11.6, 14.6, 0.9, 0.9, 1.0, [12.0, 14.0], [2.0, 3.0]),
            HandBoxObservation(1.04, 11.8, 14.8, 0.9, 0.9, 1.0, [12.0, 14.5], [2.0, 3.0]),
            HandBoxObservation(1.06, 5.0, 7.0, 0.1, 0.1, 1.0, [5.0], [2.0]),  # low-weight outlier
        ],
    )
    res = query_hand_box(sidecar, 1.03, window_sec=0.08, wire_to_fret_offset=0.4)
    assert res is not None
    lo, hi, q = res
    assert 12.0 <= lo <= 12.3
    assert 15.0 <= hi <= 15.3
    assert q == pytest.approx(0.9, abs=1e-3)
    assert query_hand_box(sidecar, 5.0, window_sec=0.08) is None


def test_build_visual_hints_ignores_clamped_zero_sync_point_on_negative_offset() -> None:
    # Pickup bar starts at offset_sec = -1.0s at 120 BPM (0.5s/quarter -> beat 2 is at t=0.0s, beat 3 at t=0.5s)
    bars = [
        Bar(
            index=0,
            beats=[
                Beat(duration=4, rest=True, notes=[]),
                Beat(duration=4, rest=True, notes=[]),
                Beat(duration=4, rest=False, notes=[_make_note(67)]),
                Beat(duration=4, rest=False, notes=[_make_note(69)]),
            ],
        )
    ]
    sidecar = VideoSidecar(
        video_path="clip.mp4",
        fps=24.0,
        audio_offset_sec=4.5,
        ref_frame_idx=1,
        geometry_conf=0.9,
        observations=[
            HandBoxObservation(0.0, 12.0, 15.0, 0.85, 0.9, 0.95, [12.0, 15.0], [2.0, 3.0]),
            HandBoxObservation(0.5, 12.0, 15.0, 0.85, 0.9, 0.95, [12.0, 15.0], [2.0, 3.0]),
        ],
    )
    clamped_sync = [SyncPoint(bar=0, timeSec=0.0), SyncPoint(bar=1, timeSec=2.0)]
    hints = build_visual_hints_for_bars(
        bars, sidecar, bpm=120.0, offset_sec=-1.0, sync_points=clamped_sync
    )
    assert (0, 2) in hints
    assert (0, 3) in hints


def test_detect_pinch_harmonic_candidates_flags_e5_and_ignores_normal_notes() -> None:
    bars = [
        Bar(
            index=0,
            beats=[
                Beat(duration=4, rest=False, notes=[_make_note(43, string=6, fret=3)]),
                # 5th harmonic of A2 (low E fret 5, MIDI 45): 45 + 28 = 73 (C#5)
                Beat(duration=4, rest=False, notes=[_make_note(73, string=1, fret=9)]),
                # Normal note inside the box should NOT be flagged
                Beat(duration=4, rest=False, notes=[_make_note(55, string=4, fret=5)]),
            ],
        )
    ]
    hints = {
        (0, 0): (2.8, 5.2, 0.85),
        (0, 1): (4.5, 5.8, 0.85),
        (0, 2): (4.5, 6.2, 0.85),
    }
    cands = detect_pinch_harmonic_candidates(bars, hints, STD_TUNING)
    assert len(cands) == 1
    c = cands[0]
    assert (c.bar_idx, c.beat_idx) == (0, 1)
    assert c.suggested_string == 6
    assert c.suggested_fret == 5
    assert c.fundamental_pitch == 45
    assert c.harmonic_offset == 28
