from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import soundfile as sf

from pipeline.score import Bar, Beat, Note
from pipeline.techniques import (
    NoteSpan,
    _classify_pitch_contour,
    _has_split_bend_contour,
    _merge_span_as_tie,
    annotate_techniques_from_audio,
)


def _write_wav(path: Path, samples: np.ndarray, sr: int = 22050) -> Path:
    sf.write(str(path), samples.astype(np.float32), sr)
    return path


def _sine_segment(
    sr: int,
    duration_sec: float,
    freq_hz: float,
    amp: float = 0.3,
) -> np.ndarray:
    t = np.arange(int(round(sr * duration_sec)), dtype=np.float64) / sr
    return amp * np.sin(2.0 * np.pi * freq_hz * t)


def _sine_glide(
    sr: int,
    freq_curve_hz: np.ndarray,
    amp: float = 0.3,
) -> np.ndarray:
    phase = 2.0 * np.pi * np.cumsum(freq_curve_hz) / sr
    return amp * np.sin(phase)


def test_split_bend_needs_continuous_glide_across_attack():
    for target in (1, 2):
        base = [64.0] * 8
        hold = [64.0 + target] * (40 if target == 2 else 20)
        curve = base + [64 + i / 10 for i in range(1, target * 10)] + hold
        boundary = 7 + target * 5
        assert _has_split_bend_contour(curve, 64, target, boundary)
        assert not _has_split_bend_contour(base + hold, 64, target, 8)
        assert not _has_split_bend_contour(curve, 64, target, len(curve) - 10)
        curve[boundary] = math.nan
        assert not _has_split_bend_contour(curve, 64, target, boundary)


def test_classify_pitch_contour_detects_full_and_half_bends():
    # Full-step bend: rises +2.0 semitones from 64 -> 66 and holds
    full_curve = [64.0, 64.1, 64.5, 65.2, 65.8, 66.0, 66.0, 66.0, 65.9, 65.9, 65.8, 65.8]
    bend, vib = _classify_pitch_contour(full_curve, nominal_pitch=64)
    assert bend == 4 and vib is False

    # Half-step bend: rises +1.0 semitone smoothly across >= 2 crossing frames and holds >= 4 frames
    half_curve = [64.0, 64.1, 64.4, 64.7, 65.0, 65.0, 65.0, 64.9, 64.9, 64.9, 64.8, 64.8]
    bend2, vib2 = _classify_pitch_contour(half_curve, nominal_pitch=64)
    assert bend2 == 2 and vib2 is False


def test_classify_pitch_contour_detects_vibrato_without_false_bend():
    # Smooth ±0.35 semitone vibrato around MIDI 69
    curve = [69.0 + 0.35 * math.sin(i * 0.8) for i in range(24)]
    bend, vib = _classify_pitch_contour(curve, nominal_pitch=69)
    assert bend is None and vib is True


def test_vibrato_reaching_070_not_half_step_bend():
    # Guitar vibrato oscillating upward 0.0..+0.70 semitones must NOT be classified as a half-step bend
    curve = [64.35 + 0.35 * math.sin(i * 0.7) for i in range(28)]
    bend, vib = _classify_pitch_contour(curve, nominal_pitch=64)
    assert bend is None
    assert vib is True


def test_wide_oscillating_vibrato_not_half_step_bend():
    # Wide vibrato oscillating between 0.0 and +1.0 semitones
    curve = [64.5 + 0.50 * math.sin(i * 0.7) for i in range(32)]
    bend, vib = _classify_pitch_contour(curve, nominal_pitch=64)
    assert bend is None
    assert vib is True


def test_classify_pitch_contour_ignores_steady_note():
    steady = [64.0 + (0.03 if i % 2 == 0 else -0.03) for i in range(20)]
    bend, vib = _classify_pitch_contour(steady, nominal_pitch=64)
    assert bend is None and vib is False


def test_bend_merge_carries_pitch_and_position_through_existing_ties():
    base = Note(id="a", pitch=72, string=2, fret=13, confidence=1, bend=4)
    target = Note(id="b", pitch=74, string=1, fret=10, confidence=1, slide="legato")
    tail = target.model_copy(update={"id": "c", "tie": True, "vibrato": True})
    head = NoteSpan(0, 0, base, 0, 0.25)
    follower = NoteSpan(0, 1, target, 0.25, 1.25, tied_notes=[tail])
    _merge_span_as_tie(head, follower)
    assert head.end_sec == 1.25 and base.bend == 4
    assert head.tied_notes == [target, tail]
    for note in head.tied_notes:
        assert note.tie and (note.pitch, note.string, note.fret) == (72, 2, 13)
        assert not any((note.bend, note.vibrato, note.slide, note.hammer_on))


def test_bend_requires_a_continuous_rise_from_the_fretted_note():
    for curve in [
        [61.0] * 4 + [64.0] * 16,  # Previous note leaks into the onset
        [64.0] * 6 + [66.0] * 10,  # A step without intermediate pitch
        [64.0] * 6 + [64.5, 65.2, math.nan] + [66.0] * 10,
    ]:
        assert _classify_pitch_contour(curve, 64)[0] is None


def test_classify_pitch_contour_ignores_single_frame_spike():
    spiky = [64.0] * 19 + [66.0]
    bend, vib = _classify_pitch_contour(spiky, nominal_pitch=64)
    assert bend is None and vib is False


def test_isolated_short_note_before_rest_detects_full_step_bend(tmp_path: Path, monkeypatch):
    import librosa

    sr = 22050
    # BPM 120: 16th note = 0.125s, followed by 0.5s rest (quarter rest)
    bpm = 120.0
    total_sec = 0.70
    n_samples = int(sr * total_sec)
    t = np.arange(n_samples, dtype=np.float64) / sr
    # Pitch curve: steady at 64 for 0.06s, glide to 66 over 0.12s, hold 66
    midi_t = np.where(
        t < 0.06,
        64.0,
        np.where(t < 0.18, 64.0 + 2.0 * (t - 0.06) / 0.12, 66.0),
    )
    freq_t = 440.0 * (2.0 ** ((midi_t - 69.0) / 12.0))
    audio_path = _write_wav(tmp_path / "isolated_bend.wav", _sine_glide(sr, freq_t), sr=sr)

    def _fake_pyin(y, *, fmin, fmax, sr, hop_length):
        frame_t = np.arange(1 + len(y) // hop_length) * hop_length / sr
        f_midi = np.where(
            frame_t < 0.06,
            64.0,
            np.where(frame_t < 0.18, 64.0 + 2.0 * (frame_t - 0.06) / 0.12, 66.0),
        )
        f0 = 440.0 * (2.0 ** ((f_midi - 69.0) / 12.0))
        return f0, np.ones_like(f0, dtype=bool), np.ones_like(f0)

    monkeypatch.setattr(librosa, "pyin", _fake_pyin)

    n0 = Note(id="n0", pitch=64, string=3, fret=9, confidence=0.9)
    bars = [
        Bar(
            index=0,
            beats=[
                Beat(duration=16, notes=[n0]),
                Beat(duration=4, rest=True, notes=[]),
            ],
        )
    ]
    annotate_techniques_from_audio(audio_path, bars, bpm=bpm)
    assert n0.bend == 4


def test_split_full_step_bend_across_different_strings_merges(tmp_path: Path, monkeypatch):
    import librosa

    sr = 22050
    # BPM 120: head is 8th note (0.25s), follower is half note (1.0s)? No, 1 beat = 0.5s:
    # head = 16th (0.125s), follower = quarter (0.50s) -> total 0.625s (>= 0.40s, 0.50 >= 1.5*0.125)
    bpm = 120.0
    total_sec = 0.80
    n_samples = int(sr * total_sec)
    t = np.arange(n_samples, dtype=np.float64) / sr
    midi_t = np.where(
        t < 0.06,
        64.0,
        np.where(t < 0.20, 64.0 + 2.0 * (t - 0.06) / 0.14, 66.0),
    )
    freq_t = 440.0 * (2.0 ** ((midi_t - 69.0) / 12.0))
    # Continuous smooth glide with NO pick attack at 0.125s
    audio_path = _write_wav(tmp_path / "split_bend.wav", _sine_glide(sr, freq_t), sr=sr)

    def _fake_pyin(y, *, fmin, fmax, sr, hop_length):
        frame_t = np.arange(1 + len(y) // hop_length) * hop_length / sr
        f_midi = np.where(
            frame_t < 0.06,
            64.0,
            np.where(frame_t < 0.20, 64.0 + 2.0 * (frame_t - 0.06) / 0.14, 66.0),
        )
        f0 = 440.0 * (2.0 ** ((f_midi - 69.0) / 12.0))
        return f0, np.ones_like(f0, dtype=bool), np.ones_like(f0)

    monkeypatch.setattr(librosa, "pyin", _fake_pyin)

    # Deliberately assign follower to a DIFFERENT string (2 vs 3)
    head = Note(id="a", pitch=64, string=3, fret=9, confidence=0.9)
    follower = Note(id="b", pitch=66, string=2, fret=7, confidence=0.9)
    bars = [
        Bar(
            index=0,
            beats=[
                Beat(duration=16, notes=[head]),
                Beat(duration=4, notes=[follower]),
            ],
        )
    ]
    annotate_techniques_from_audio(audio_path, bars, bpm=bpm)
    assert head.bend == 4
    assert follower.tie is True
    assert (follower.pitch, follower.string, follower.fret) == (64, 3, 9)


def test_picked_scale_notes_not_merged_or_marked_slide_or_hp(tmp_path: Path, monkeypatch):
    import librosa

    sr = 22050
    bpm = 120.0
    # Two consecutive quarter notes (0.5s each) with a clear silence dip + pick attack between them
    s1 = _sine_segment(sr, 0.45, 329.63, amp=0.35)
    dip = np.zeros(int(sr * 0.05), dtype=np.float64)
    # Sharp HF burst + higher amplitude on note 2 to emulate a clear pick attack
    t2 = np.arange(int(sr * 0.50), dtype=np.float64) / sr
    s2 = 0.55 * np.sin(2.0 * np.pi * 369.99 * t2) + 0.25 * np.exp(-t2 * 80.0) * np.sin(2.0 * np.pi * 3500.0 * t2)
    audio_path = _write_wav(tmp_path / "picked_pair.wav", np.concatenate([s1, dip, s2]), sr=sr)

    def _fake_pyin(y, *, fmin, fmax, sr, hop_length):
        frame_t = np.arange(1 + len(y) // hop_length) * hop_length / sr
        # Even with pYIN smoothing across the transition (4 interpolated frames), attack must block slide/HP/merge
        f_midi = np.where(
            frame_t < 0.47,
            64.0,
            np.where(frame_t < 0.52, 64.0 + 2.0 * (frame_t - 0.47) / 0.05, 66.0),
        )
        f0 = 440.0 * (2.0 ** ((f_midi - 69.0) / 12.0))
        return f0, np.ones_like(f0, dtype=bool), np.ones_like(f0)

    monkeypatch.setattr(librosa, "pyin", _fake_pyin)

    n0 = Note(id="a", pitch=64, string=3, fret=9, confidence=0.9)
    n1 = Note(id="b", pitch=66, string=3, fret=11, confidence=0.9)
    bars = [
        Bar(
            index=0,
            beats=[
                Beat(duration=4, notes=[n0]),
                Beat(duration=4, notes=[n1]),
            ],
        )
    ]
    annotate_techniques_from_audio(audio_path, bars, bpm=bpm)
    assert n0.bend is None
    assert n0.slide is None
    assert n0.hammer_on is None
    assert n1.tie is not True
