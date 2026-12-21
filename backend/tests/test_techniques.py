from __future__ import annotations

import math

from pipeline.techniques import _classify_pitch_contour


def test_classify_pitch_contour_detects_full_and_half_bends():
    # Full-step bend: rises +2.0 semitones from 64 -> 66 and holds
    full_curve = [64.0, 64.1, 64.5, 65.2, 65.8, 66.0, 66.0, 66.0, 65.9, 65.9, 65.8, 65.8]
    bend, vib = _classify_pitch_contour(full_curve, nominal_pitch=64)
    assert bend == 4 and vib is False

    # Half-step bend: rises +1.0 semitone from 64 -> 65 and holds
    half_curve = [64.0, 64.1, 64.4, 64.8, 65.0, 65.0, 65.0, 64.9, 64.9, 64.9, 64.8, 64.8]
    bend2, vib2 = _classify_pitch_contour(half_curve, nominal_pitch=64)
    assert bend2 == 2 and vib2 is False


def test_classify_pitch_contour_detects_vibrato_without_false_bend():
    # Smooth ±0.35 semitone vibrato around MIDI 69
    curve = [69.0 + 0.35 * math.sin(i * 0.8) for i in range(24)]
    bend, vib = _classify_pitch_contour(curve, nominal_pitch=69)
    assert bend is None and vib is True


def test_classify_pitch_contour_ignores_steady_note():
    steady = [64.0 + (0.03 if i % 2 == 0 else -0.03) for i in range(20)]
    bend, vib = _classify_pitch_contour(steady, nominal_pitch=64)
    assert bend is None and vib is False


def test_classify_pitch_contour_ignores_single_frame_spike():
    spiky = [64.0] * 19 + [66.0]
    bend, vib = _classify_pitch_contour(spiky, nominal_pitch=64)
    assert bend is None and vib is False
