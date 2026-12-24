from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from pipeline import sustain
from pipeline.score import RawNote
from pipeline.sustain import filter_sustain

SR = 22050


def _midi_to_hz(pitch: int) -> float:
    return 440.0 * (2.0 ** ((pitch - 69) / 12.0))


def _synth_plucked_note(
    pitch: int,
    duration_sec: float,
    *,
    sr: int = SR,
    amplitude: float = 0.7,
    decay_rate: float = 3.5,
    phase: float = 0.0,
    attack_sec: float = 0.005,
    pick_burst: float = 0.25,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Synthesize a guitar-like plucked tone with harmonic decay and pick transient."""
    n = int(round(duration_sec * sr))
    t = np.arange(n, dtype=np.float64) / sr
    f0 = _midi_to_hz(pitch)

    sig = (
        1.0 * np.sin(2.0 * np.pi * f0 * t + phase) * np.exp(-decay_rate * t)
        + 0.45 * np.sin(2.0 * np.pi * 2.0 * f0 * t + 2.0 * phase) * np.exp(-1.6 * decay_rate * t)
        + 0.20 * np.sin(2.0 * np.pi * 3.0 * f0 * t + 3.0 * phase) * np.exp(-2.4 * decay_rate * t)
        + 0.10 * np.sin(2.0 * np.pi * 4.0 * f0 * t + 4.0 * phase) * np.exp(-3.2 * decay_rate * t)
    )

    att_n = max(1, int(round(attack_sec * sr)))
    if att_n < n:
        sig[:att_n] *= np.linspace(0.0, 1.0, att_n)

    if pick_burst > 0.0:
        gen = rng if rng is not None else np.random.default_rng(42)
        burst_n = min(n, int(round(0.012 * sr)))
        burst_env = np.exp(-np.linspace(0.0, 6.0, burst_n))
        sig[:burst_n] += pick_burst * gen.standard_normal(burst_n) * burst_env

    peak = np.max(np.abs(sig))
    if peak > 0:
        sig = sig / peak * amplitude
    return sig.astype(np.float32)


def _write_wav(path: Path, samples: np.ndarray, sr: int = SR) -> Path:
    sf.write(str(path), samples.astype(np.float32), sr)
    return path


def test_merges_fragmented_sustained_note(tmp_path: Path) -> None:
    """A single continuously decaying note split into 2 fragments (gap <= 20ms, prev >= 200ms) merges."""
    pitch = 64  # E4
    audio = np.zeros(int(1.5 * SR), dtype=np.float32)
    tone = _synth_plucked_note(pitch, 1.0, decay_rate=2.0)
    start_idx = int(0.1 * SR)
    audio[start_idx : start_idx + len(tone)] = tone
    wav = _write_wav(tmp_path / "sustain.wav", audio)

    notes = [
        RawNote(pitch=pitch, start_sec=0.10, end_sec=0.485, confidence=0.85),
        RawNote(pitch=pitch, start_sec=0.50, end_sec=0.95, confidence=0.65),
    ]
    result = filter_sustain(notes, wav)

    assert len(result) == 1
    assert result[0].pitch == pitch
    assert result[0].start_sec == 0.10
    assert result[0].end_sec == 0.95
    assert result[0].confidence == 0.85


def test_merges_chained_sustain_fragments(tmp_path: Path) -> None:
    """Three contiguous fragments of one long sustained note merge into one."""
    pitch = 57  # A3
    audio = np.zeros(int(2.0 * SR), dtype=np.float32)
    tone = _synth_plucked_note(pitch, 1.4, decay_rate=1.5)
    s0 = int(0.1 * SR)
    audio[s0 : s0 + len(tone)] = tone
    wav = _write_wav(tmp_path / "chained.wav", audio)

    notes = [
        RawNote(pitch=pitch, start_sec=0.10, end_sec=0.45, confidence=0.9),
        RawNote(pitch=pitch, start_sec=0.465, end_sec=0.85, confidence=0.7),
        RawNote(pitch=pitch, start_sec=0.86, end_sec=1.35, confidence=0.55),
    ]
    result = filter_sustain(notes, wav)

    assert len(result) == 1
    assert result[0].start_sec == 0.10
    assert result[0].end_sec == 1.35


def test_protects_rapid_alternate_picking(tmp_path: Path) -> None:
    """Rapid 16th-note alternate picking (~120 ms IOI) must NOT be merged."""
    pitch = 52  # E3
    audio = np.zeros(int(1.2 * SR), dtype=np.float32)
    rng = np.random.default_rng(123)
    ioi = 0.12
    onsets = [0.10 + i * ioi for i in range(6)]
    notes: list[RawNote] = []

    for i, t0 in enumerate(onsets):
        tone = _synth_plucked_note(
            pitch,
            ioi - 0.008,
            decay_rate=8.0,
            phase=float(rng.uniform(0.0, 2.0 * np.pi)),
            pick_burst=0.30,
            rng=rng,
        )
        idx = int(round(t0 * SR))
        audio[idx : idx + len(tone)] += tone
        notes.append(
            RawNote(
                pitch=pitch,
                start_sec=t0,
                end_sec=t0 + ioi - 0.01,
                confidence=0.82 - (i % 2) * 0.05,
            )
        )

    wav = _write_wav(tmp_path / "rapid_picking.wav", audio)
    result = filter_sustain(notes, wav)

    assert len(result) == len(notes)


def test_protects_repicked_note_with_same_loudness(tmp_path: Path) -> None:
    """Two consecutive same-pitch notes re-picked with fresh attack stay separate."""
    pitch = 60  # C4
    audio = np.zeros(int(1.2 * SR), dtype=np.float32)
    t1 = _synth_plucked_note(pitch, 0.35, decay_rate=3.0, phase=0.0, pick_burst=0.25)
    t2 = _synth_plucked_note(pitch, 0.35, decay_rate=3.0, phase=2.1, pick_burst=0.25)

    s1 = int(0.10 * SR)
    s2 = int(0.46 * SR)
    audio[s1 : s1 + len(t1)] = t1
    audio[s2 : s2 + len(t2)] = t2
    wav = _write_wav(tmp_path / "repick.wav", audio)

    notes = [
        RawNote(pitch=pitch, start_sec=0.10, end_sec=0.45, confidence=0.85),
        RawNote(pitch=pitch, start_sec=0.46, end_sec=0.80, confidence=0.83),
    ]
    result = filter_sustain(notes, wav)

    assert len(result) == 2


def test_requires_adjacent_chronological_notes(tmp_path: Path) -> None:
    """An intervening note of another pitch prevents merging two same-pitch notes."""
    audio = np.zeros(int(1.5 * SR), dtype=np.float32)
    tone = _synth_plucked_note(64, 1.0, decay_rate=1.5)
    s0 = int(0.1 * SR)
    audio[s0 : s0 + len(tone)] = tone
    wav = _write_wav(tmp_path / "intervening.wav", audio)

    notes = [
        RawNote(pitch=64, start_sec=0.10, end_sec=0.40, confidence=0.8),
        RawNote(pitch=67, start_sec=0.405, end_sec=0.410, confidence=0.8),
        RawNote(pitch=64, start_sec=0.415, end_sec=0.80, confidence=0.8),
    ]
    result = filter_sustain(notes, wav)

    assert len(result) == 3


def test_respects_gap_bounds_and_min_prev_duration(tmp_path: Path) -> None:
    """Rejects gaps > 20ms, negative (overlapping) gaps, and predecessors < 200ms."""
    pitch = 64
    audio = np.zeros(int(1.5 * SR), dtype=np.float32)
    tone = _synth_plucked_note(pitch, 1.2, decay_rate=1.5)
    s0 = int(0.1 * SR)
    audio[s0 : s0 + len(tone)] = tone
    wav = _write_wav(tmp_path / "bounds.wav", audio)

    # Gap = 25ms > 20ms
    too_wide = [
        RawNote(pitch=pitch, start_sec=0.10, end_sec=0.40, confidence=0.8),
        RawNote(pitch=pitch, start_sec=0.425, end_sec=0.80, confidence=0.8),
    ]
    assert len(filter_sustain(too_wide, wav)) == 2

    # Negative gap (overlap)
    overlapping = [
        RawNote(pitch=pitch, start_sec=0.10, end_sec=0.42, confidence=0.8),
        RawNote(pitch=pitch, start_sec=0.40, end_sec=0.80, confidence=0.8),
    ]
    assert len(filter_sustain(overlapping, wav)) == 2

    # Predecessor duration = 150ms < 200ms
    short_prev = [
        RawNote(pitch=pitch, start_sec=0.10, end_sec=0.25, confidence=0.8),
        RawNote(pitch=pitch, start_sec=0.26, end_sec=0.70, confidence=0.8),
    ]
    assert len(filter_sustain(short_prev, wav)) == 2


def test_protects_when_concurrent_other_note_present(tmp_path: Path) -> None:
    """A concurrent ringing note on another pitch prevents merging."""
    audio = np.zeros(int(1.5 * SR), dtype=np.float32)
    tone = _synth_plucked_note(64, 1.0, decay_rate=1.5)
    s0 = int(0.1 * SR)
    audio[s0 : s0 + len(tone)] = tone
    wav = _write_wav(tmp_path / "concurrent.wav", audio)

    notes = [
        RawNote(pitch=52, start_sec=0.05, end_sec=0.90, confidence=0.9),
        RawNote(pitch=64, start_sec=0.10, end_sec=0.485, confidence=0.85),
        RawNote(pitch=64, start_sec=0.50, end_sec=0.85, confidence=0.65),
    ]
    result = filter_sustain(notes, wav)

    assert len(result) == 3


def test_skips_audio_load_when_no_candidate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Audio is not loaded at all when no adjacent pair qualifies as a candidate."""
    def _fail_load(_path: Path) -> tuple[np.ndarray, int]:
        raise AssertionError("_load_mono_audio should not be called")

    monkeypatch.setattr(sustain, "_load_mono_audio", _fail_load)

    notes = [
        RawNote(pitch=64, start_sec=0.10, end_sec=0.25, confidence=0.8),
        RawNote(pitch=64, start_sec=0.26, end_sec=0.50, confidence=0.8),
    ]
    result = filter_sustain(notes, tmp_path / "nonexistent.wav")

    assert result == notes


def test_preserves_on_weak_or_missing_phase_evidence(tmp_path: Path) -> None:
    """Silence/weak fundamental at boundary preserves notes instead of merging."""
    pitch = 64
    # Near-silent audio: RMS/flux may not spike, but phase evidence is weak/missing.
    audio = np.zeros(int(1.2 * SR), dtype=np.float32)
    wav = _write_wav(tmp_path / "silent.wav", audio)

    notes = [
        RawNote(pitch=pitch, start_sec=0.10, end_sec=0.485, confidence=0.85),
        RawNote(pitch=pitch, start_sec=0.50, end_sec=0.95, confidence=0.65),
    ]
    result = filter_sustain(notes, wav)

    assert len(result) == 2


def test_preserves_on_unsupported_audio_or_io_failure(tmp_path: Path) -> None:
    """Missing file or corrupt/unsupported audio returns notes unchanged."""
    notes = [
        RawNote(pitch=64, start_sec=0.10, end_sec=0.485, confidence=0.85),
        RawNote(pitch=64, start_sec=0.50, end_sec=0.95, confidence=0.65),
    ]

    # Missing file (IO failure)
    assert filter_sustain(notes, tmp_path / "missing.wav") == notes

    # Unsupported / corrupt audio payload
    bad_file = tmp_path / "corrupt.mp3"
    bad_file.write_bytes(b"not valid audio data")
    assert filter_sustain(notes, bad_file) == notes


def test_does_not_mutate_input_and_handles_empty(tmp_path: Path) -> None:
    """Empty list returns empty; non-empty input is not mutated."""
    wav = _write_wav(tmp_path / "empty.wav", np.zeros(SR, dtype=np.float32))
    assert filter_sustain([], wav) == []

    orig = [RawNote(pitch=64, start_sec=0.2, end_sec=0.5, confidence=0.7)]
    out = filter_sustain(orig, wav)
    assert out == orig
    assert out[0] is not orig[0]


def test_merges_short_pair_sustain_fragments(tmp_path: Path) -> None:
    """Two short fragments (< 200ms each) with sounding sum >= 200ms merge on smooth sustain."""
    pitch = 64  # E4
    audio = np.zeros(int(1.2 * SR), dtype=np.float32)
    tone = _synth_plucked_note(pitch, 0.8, decay_rate=2.0)
    s0 = int(0.1 * SR)
    audio[s0 : s0 + len(tone)] = tone
    wav = _write_wav(tmp_path / "short_pair_sustain.wav", audio)

    # Both < 200ms (120ms + 130ms = 250ms >= 200ms), gap = 10ms <= 20ms
    notes = [
        RawNote(pitch=pitch, start_sec=0.10, end_sec=0.22, confidence=0.80),
        RawNote(pitch=pitch, start_sec=0.23, end_sec=0.36, confidence=0.72),
    ]
    result = filter_sustain(notes, wav)

    assert len(result) == 1
    assert result[0].pitch == pitch
    assert result[0].start_sec == 0.10
    assert result[0].end_sec == 0.36
    assert result[0].confidence == 0.80


def test_rejects_short_pair_when_sum_below_min_duration(tmp_path: Path) -> None:
    """Two short fragments whose sounding duration sum < 200ms do NOT merge."""
    pitch = 64  # E4
    audio = np.zeros(int(1.2 * SR), dtype=np.float32)
    tone = _synth_plucked_note(pitch, 0.8, decay_rate=2.0)
    s0 = int(0.1 * SR)
    audio[s0 : s0 + len(tone)] = tone
    wav = _write_wav(tmp_path / "short_pair_too_short.wav", audio)

    # 90ms + 95ms = 185ms < 200ms
    notes = [
        RawNote(pitch=pitch, start_sec=0.10, end_sec=0.19, confidence=0.80),
        RawNote(pitch=pitch, start_sec=0.20, end_sec=0.295, confidence=0.75),
    ]
    result = filter_sustain(notes, wav)

    assert len(result) == 2


def test_protects_short_pair_real_reattack(tmp_path: Path) -> None:
    """Two short same-pitch notes (< 200ms each, sum >= 200ms) with a real re-attack stay separate."""
    pitch = 60  # C4
    audio = np.zeros(int(1.0 * SR), dtype=np.float32)
    t1 = _synth_plucked_note(pitch, 0.14, decay_rate=4.0, phase=0.0, pick_burst=0.28)
    t2 = _synth_plucked_note(pitch, 0.15, decay_rate=4.0, phase=2.2, pick_burst=0.28)

    s1 = int(0.10 * SR)
    s2 = int(0.24 * SR)
    audio[s1 : s1 + len(t1)] = t1
    audio[s2 : s2 + len(t2)] = t2
    wav = _write_wav(tmp_path / "short_pair_reattack.wav", audio)

    # 130ms + 140ms = 270ms >= 200ms, gap = 10ms
    notes = [
        RawNote(pitch=pitch, start_sec=0.10, end_sec=0.23, confidence=0.84),
        RawNote(pitch=pitch, start_sec=0.24, end_sec=0.38, confidence=0.82),
    ]
    result = filter_sustain(notes, wav)

    assert len(result) == 2


def test_short_pair_requires_stricter_phase_continuity(tmp_path: Path) -> None:
    """A moderate phase jump (~0.65 rad) passes standard sustain (< 1.0 rad) but blocks short-pair (>= 0.4 rad)."""
    pitch = 64  # E4
    f0 = _midi_to_hz(pitch)
    n = int(1.2 * SR)
    t = np.arange(n, dtype=np.float64) / SR

    def _make_phase_step_wav(name: str, t_boundary: float, phase_step_rad: float) -> Path:
        phase = np.where(t >= t_boundary, phase_step_rad, 0.0)
        # Pure decaying sine with a clean phase step at t_boundary (no energy rise, no pick burst).
        env = np.where(t >= 0.05, 0.6 * np.exp(-1.2 * np.maximum(t - 0.05, 0.0)), 0.0)
        sig = (env * np.sin(2.0 * np.pi * f0 * t + phase)).astype(np.float32)
        return _write_wav(tmp_path / name, sig)

    # Standard sustain (prev = 300ms >= 200ms): 0.65 rad < 1.0 rad -> merges
    wav_std = _make_phase_step_wav("phase_std.wav", t_boundary=0.41, phase_step_rad=0.65)
    std_notes = [
        RawNote(pitch=pitch, start_sec=0.10, end_sec=0.40, confidence=0.85),
        RawNote(pitch=pitch, start_sec=0.41, end_sec=0.70, confidence=0.75),
    ]
    assert len(filter_sustain(std_notes, wav_std)) == 1

    # Short pair (130ms + 140ms = 270ms >= 200ms): 0.65 rad >= 0.4 rad -> preserved
    wav_short = _make_phase_step_wav("phase_short.wav", t_boundary=0.24, phase_step_rad=0.65)
    short_notes = [
        RawNote(pitch=pitch, start_sec=0.10, end_sec=0.23, confidence=0.85),
        RawNote(pitch=pitch, start_sec=0.24, end_sec=0.38, confidence=0.75),
    ]
    assert len(filter_sustain(short_notes, wav_short)) == 2


def _synth_fm_vibrato(
    base_pitch: int,
    duration_sec: float,
    *,
    sr: int = SR,
    vibrato_hz: float = 5.5,
    depth_semitones: float = 0.65,
    decay_rate: float = 0.8,
    amplitude: float = 0.7,
    crescendo_db: float = 0.0,
) -> np.ndarray:
    """Synthesize a smooth decaying harmonic tone with continuous FM vibrato."""
    n = int(round(duration_sec * sr))
    t = np.arange(n, dtype=np.float64) / sr
    f0 = _midi_to_hz(base_pitch)
    # Continuous frequency modulation with no internal re-attacks.
    freq = f0 * (2.0 ** ((depth_semitones * np.sin(2.0 * np.pi * vibrato_hz * t)) / 12.0))
    phase = 2.0 * np.pi * np.cumsum(freq) / sr

    if crescendo_db != 0.0:
        gain = 10.0 ** ((crescendo_db * (t / max(duration_sec, 1e-6))) / 20.0)
        env = gain / max(float(np.max(gain)), 1e-6)
    else:
        env = np.exp(-decay_rate * t)

    att_n = max(1, int(round(0.010 * sr)))
    if att_n < n:
        env[:att_n] *= np.linspace(0.0, 1.0, att_n)

    sig = env * (
        1.0 * np.sin(phase)
        + 0.35 * np.sin(2.0 * phase)
        + 0.15 * np.sin(3.0 * phase)
    )
    peak = float(np.max(np.abs(sig)))
    if peak > 0:
        sig = sig / peak * amplitude
    return sig.astype(np.float32)


def test_merges_smooth_fm_vibrato_chain(tmp_path: Path) -> None:
    """A smooth FM vibrato note split into 7 alternating +-1 semitone fragments collapses to 1."""
    audio = np.zeros(int(1.6 * SR), dtype=np.float32)
    tone = _synth_fm_vibrato(62, 1.2, vibrato_hz=5.5, depth_semitones=0.65, decay_rate=0.7)
    s0 = int(0.10 * SR)
    audio[s0 : s0 + len(tone)] = tone
    wav = _write_wav(tmp_path / "vibrato.wav", audio)

    # 7 fragments, alternating {62, 63}, with tight gaps (including small overlap) and 5 pitch changes
    pitches = [62, 63, 62, 63, 62, 63, 62]
    notes = [
        RawNote(
            pitch=p,
            start_sec=0.18 + i * 0.12,
            end_sec=0.18 + (i + 1) * 0.12 - (0.005 if i % 2 == 0 else -0.005),
            confidence=0.60 + (0.25 if i == 3 else 0.0),
        )
        for i, p in enumerate(pitches)
    ]
    result = filter_sustain(notes, wav)

    assert len(result) == 1
    assert result[0].pitch == 62
    assert result[0].start_sec == notes[0].start_sec
    assert result[0].end_sec == max(n.end_sec for n in notes)
    assert result[0].confidence == pytest.approx(0.85)


def test_protects_picked_trill_with_attack_transients(tmp_path: Path) -> None:
    """A picked trill alternating {p, p+1} with fresh attacks preserves every note."""
    audio = np.zeros(int(1.4 * SR), dtype=np.float32)
    rng = np.random.default_rng(7)
    pitches = [62, 63, 62, 63, 62, 63]
    ioi = 0.13
    notes: list[RawNote] = []

    for i, p in enumerate(pitches):
        t0 = 0.12 + i * ioi
        tone = _synth_plucked_note(
            p,
            ioi - 0.006,
            decay_rate=6.0,
            phase=float(rng.uniform(0.0, 2.0 * np.pi)),
            pick_burst=0.30,
            rng=rng,
        )
        idx = int(round(t0 * SR))
        audio[idx : idx + len(tone)] += tone
        notes.append(RawNote(pitch=p, start_sec=t0, end_sec=t0 + ioi - 0.008, confidence=0.80))

    wav = _write_wav(tmp_path / "picked_trill.wav", audio)
    result = filter_sustain(notes, wav)

    assert len(result) == len(notes)


def test_preserves_short_or_low_oscillation_vibrato(tmp_path: Path) -> None:
    """Chains with < 5 notes or < 4 pitch changes are not merged."""
    audio = np.zeros(int(1.4 * SR), dtype=np.float32)
    tone = _synth_fm_vibrato(62, 1.0, vibrato_hz=5.0, depth_semitones=0.65, decay_rate=0.6)
    s0 = int(0.10 * SR)
    audio[s0 : s0 + len(tone)] = tone
    wav = _write_wav(tmp_path / "short_vibrato.wav", audio)

    # 4 notes (length < 5), 3 pitch changes
    four_notes = [
        RawNote(pitch=p, start_sec=0.18 + i * 0.12, end_sec=0.295 + i * 0.12, confidence=0.75)
        for i, p in enumerate([62, 63, 62, 63])
    ]
    assert len(filter_sustain(four_notes, wav)) == 4

    # 6 notes (length >= 5), only 3 pitch changes (< 4); 25ms gap avoids same-pitch pass 1
    low_osc = [
        RawNote(pitch=p, start_sec=0.18 + i * 0.125, end_sec=0.28 + i * 0.125, confidence=0.75)
        for i, p in enumerate([62, 62, 63, 62, 63, 63])
    ]
    assert len(filter_sustain(low_osc, wav)) == 6


def test_preserves_chromatic_run(tmp_path: Path) -> None:
    """A chromatic ascending run (60->61->62->63->64) must not be merged."""
    audio = np.zeros(int(1.4 * SR), dtype=np.float32)
    tone = _synth_fm_vibrato(62, 1.0, vibrato_hz=5.0, depth_semitones=0.65, decay_rate=0.6)
    s0 = int(0.10 * SR)
    audio[s0 : s0 + len(tone)] = tone
    wav = _write_wav(tmp_path / "chromatic.wav", audio)

    notes = [
        RawNote(pitch=60 + i, start_sec=0.18 + i * 0.12, end_sec=0.295 + i * 0.12, confidence=0.80)
        for i in range(5)
    ]
    assert len(filter_sustain(notes, wav)) == 5


def test_preserves_vibrato_chain_with_concurrent_chord_note(tmp_path: Path) -> None:
    """A concurrent ringing chord note overlapping the vibrato chain blocks merging."""
    audio = np.zeros(int(1.5 * SR), dtype=np.float32)
    tone = _synth_fm_vibrato(62, 1.1, vibrato_hz=5.5, depth_semitones=0.65, decay_rate=0.6)
    s0 = int(0.10 * SR)
    audio[s0 : s0 + len(tone)] = tone
    wav = _write_wav(tmp_path / "vibrato_chord.wav", audio)

    pitches = [62, 63, 62, 63, 62, 63]
    vibrato = [
        RawNote(pitch=p, start_sec=0.18 + i * 0.12, end_sec=0.295 + i * 0.12, confidence=0.75)
        for i, p in enumerate(pitches)
    ]
    chord_note = RawNote(pitch=50, start_sec=0.10, end_sec=1.00, confidence=0.90)
    notes = [chord_note, *vibrato]

    assert len(filter_sustain(notes, wav)) == len(notes)


def test_vibrato_envelope_rising_and_missing_audio_fallback(tmp_path: Path) -> None:
    """A rising crescendo envelope, silent audio, or missing file preserves vibrato notes."""
    pitches = [62, 63, 62, 63, 62, 63]
    notes = [
        RawNote(pitch=p, start_sec=0.18 + i * 0.12, end_sec=0.295 + i * 0.12, confidence=0.75)
        for i, p in enumerate(pitches)
    ]
    orig_snapshot = [
        (n.pitch, n.start_sec, n.end_sec, n.confidence) for n in notes
    ]

    # Missing audio fallback
    out_missing = filter_sustain(notes, tmp_path / "missing_vibrato.wav")
    assert out_missing == notes
    assert all(out_missing[i] is not notes[i] for i in range(len(notes)))

    # Silent audio fallback (weak/empty RMS evidence)
    silent_wav = _write_wav(tmp_path / "silent_vibrato.wav", np.zeros(int(1.4 * SR), dtype=np.float32))
    assert len(filter_sustain(notes, silent_wav)) == len(notes)

    # Strong crescendo (+12 dB over note span) blocks merging
    crescendo = np.zeros(int(1.5 * SR), dtype=np.float32)
    tone = _synth_fm_vibrato(62, 1.1, vibrato_hz=5.5, depth_semitones=0.65, crescendo_db=12.0)
    s0 = int(0.10 * SR)
    crescendo[s0 : s0 + len(tone)] = tone
    crescendo_wav = _write_wav(tmp_path / "crescendo_vibrato.wav", crescendo)
    assert len(filter_sustain(notes, crescendo_wav)) == len(notes)

    # Input notes were never mutated
    assert [(n.pitch, n.start_sec, n.end_sec, n.confidence) for n in notes] == orig_snapshot


def _synth_slide_out_note(
    start_pitch: int,
    sustain_sec: float,
    slide_sec: float,
    end_pitch: int,
    *,
    sr: int = SR,
    amplitude: float = 0.7,
    decay_rate: float = 1.2,
) -> np.ndarray:
    """Synthesize a smooth decaying tone that glides down continuously with no re-attack."""
    n_sus = int(round(sustain_sec * sr))
    n_sl = int(round(slide_sec * sr))
    n = n_sus + n_sl
    t = np.arange(n, dtype=np.float64) / sr

    f_start = _midi_to_hz(start_pitch)
    f_end = _midi_to_hz(end_pitch)
    freqs = np.empty(n, dtype=np.float64)
    freqs[:n_sus] = f_start
    if n_sl > 0:
        freqs[n_sus:] = np.geomspace(f_start, f_end, n_sl)

    phase = 2.0 * np.pi * np.cumsum(freqs) / sr
    env = np.exp(-decay_rate * t)
    att_n = max(1, int(round(0.008 * sr)))
    if att_n < n:
        env[:att_n] *= np.linspace(0.0, 1.0, att_n)

    sig = env * (
        1.0 * np.sin(phase)
        + 0.35 * np.sin(2.0 * phase)
        + 0.15 * np.sin(3.0 * phase)
    )
    peak = float(np.max(np.abs(sig)))
    if peak > 0:
        sig = sig / peak * amplitude
    return sig.astype(np.float32)


def test_drops_single_and_double_slide_out_tails(tmp_path: Path) -> None:
    """Sustained monophonic notes drop 1 or 2 overlapping descending no-flux slide-out tails."""
    # Single tail at end of phrase (e.g., 67 -> 66)
    audio_single = np.zeros(int(1.4 * SR), dtype=np.float32)
    tone_single = _synth_slide_out_note(67, sustain_sec=0.65, slide_sec=0.25, end_pitch=66)
    s0 = int(0.10 * SR)
    audio_single[s0 : s0 + len(tone_single)] = tone_single
    wav_single = _write_wav(tmp_path / "slide_out_single.wav", audio_single)

    single_notes = [
        RawNote(pitch=67, start_sec=0.10, end_sec=0.82, confidence=0.90),
        RawNote(pitch=66, start_sec=0.77, end_sec=0.95, confidence=0.55),
    ]
    out_single = filter_sustain(single_notes, wav_single)
    assert out_single == [single_notes[0]]
    assert out_single[0] is not single_notes[0]

    # Double tail before a rest (e.g., 64 -> 63 -> 62, then next phrase after >= 30ms)
    audio_double = np.zeros(int(1.6 * SR), dtype=np.float32)
    tone_double = _synth_slide_out_note(64, sustain_sec=0.60, slide_sec=0.40, end_pitch=62)
    audio_double[s0 : s0 + len(tone_double)] = tone_double
    wav_double = _write_wav(tmp_path / "slide_out_double.wav", audio_double)

    double_notes = [
        RawNote(pitch=64, start_sec=0.10, end_sec=0.75, confidence=0.92),
        RawNote(pitch=63, start_sec=0.70, end_sec=0.86, confidence=0.60),
        RawNote(pitch=62, start_sec=0.85, end_sec=1.02, confidence=0.45),
        RawNote(pitch=60, start_sec=1.12, end_sec=1.35, confidence=0.88),
    ]
    out_double = filter_sustain(double_notes, wav_double)
    assert out_double == [double_notes[0], double_notes[3]]


def test_preserves_descending_tail_with_pick_attack(tmp_path: Path) -> None:
    """Overlapping descending notes WITH a sharp pick attack (flux spike) are preserved."""
    audio = np.zeros(int(1.4 * SR), dtype=np.float32)
    rng = np.random.default_rng(99)
    n1 = _synth_plucked_note(67, 0.72, decay_rate=2.0, phase=0.0, pick_burst=0.25, rng=rng)
    n2 = _synth_plucked_note(66, 0.22, decay_rate=3.0, phase=1.8, pick_burst=0.40, rng=rng)
    s1 = int(0.10 * SR)
    s2 = int(0.75 * SR)
    audio[s1 : s1 + len(n1)] += n1
    audio[s2 : s2 + len(n2)] += n2
    wav = _write_wav(tmp_path / "slide_out_picked.wav", audio)

    notes = [
        RawNote(pitch=67, start_sec=0.10, end_sec=0.82, confidence=0.90),
        RawNote(pitch=66, start_sec=0.75, end_sec=0.95, confidence=0.82),
    ]
    assert filter_sustain(notes, wav) == notes


def test_preserves_slide_out_on_chord_or_short_note(tmp_path: Path) -> None:
    """Chord/comping overlap in body or short anchor (< 0.45s) preserves trailing descending note."""
    audio = np.zeros(int(1.4 * SR), dtype=np.float32)
    tone = _synth_slide_out_note(67, sustain_sec=0.65, slide_sec=0.25, end_pitch=66)
    s0 = int(0.10 * SR)
    audio[s0 : s0 + len(tone)] = tone
    wav = _write_wav(tmp_path / "slide_out_protected.wav", audio)

    # Chord/comping note overlaps body (0.12..0.70)
    chord_notes = [
        RawNote(pitch=67, start_sec=0.10, end_sec=0.82, confidence=0.90),
        RawNote(pitch=55, start_sec=0.12, end_sec=0.55, confidence=0.88),
        RawNote(pitch=66, start_sec=0.77, end_sec=0.95, confidence=0.55),
    ]
    assert filter_sustain(chord_notes, wav) == chord_notes

    # Short note (0.35s < 0.45s) followed by overlapping descending note
    short_notes = [
        RawNote(pitch=67, start_sec=0.10, end_sec=0.45, confidence=0.90),
        RawNote(pitch=66, start_sec=0.40, end_sec=0.58, confidence=0.65),
    ]
    assert filter_sustain(short_notes, wav) == short_notes


def _synth_rising_swell(
    pitch: int,
    duration_sec: float,
    *,
    sr: int = SR,
    start_amp: float = 0.012,
    end_amp: float = 0.09,
) -> np.ndarray:
    """Synthesize a quiet harmonic tone that rises steadily in amplitude."""
    n = int(round(duration_sec * sr))
    t = np.arange(n, dtype=np.float64) / sr
    f0 = _midi_to_hz(pitch)
    env = np.geomspace(start_amp, end_amp, n)
    sig = env * (np.sin(2.0 * np.pi * f0 * t) + 0.3 * np.sin(4.0 * np.pi * f0 * t))
    return sig.astype(np.float32)


def test_drops_leading_quiet_rising_pre_swell(tmp_path: Path) -> None:
    """A quiet rising leading pre-swell right before a loud same-pitch attack is dropped."""
    pitch = 55  # G3
    audio = np.zeros(int(1.2 * SR), dtype=np.float32)
    swell = _synth_rising_swell(pitch, 0.40, start_amp=0.01, end_amp=0.08)
    attack = _synth_plucked_note(pitch, 0.30, amplitude=0.80, decay_rate=3.0, pick_burst=0.25)

    s0 = int(0.10 * SR)
    s1 = int(0.514 * SR)
    audio[s0 : s0 + len(swell)] = swell
    audio[s1 : s1 + len(attack)] = attack
    wav = _write_wav(tmp_path / "leading_pre_swell.wav", audio)

    pre = RawNote(pitch=pitch, start_sec=0.10, end_sec=0.50, confidence=0.81)
    real = RawNote(pitch=pitch, start_sec=0.514, end_sec=0.80, confidence=0.80)
    out = filter_sustain([pre, real], wav)

    assert out == [real]


def test_preserves_quiet_decaying_soft_pluck_before_accent(tmp_path: Path) -> None:
    """A quiet decaying soft pluck followed by a loud accented same-pitch pluck stays."""
    pitch = 55
    audio = np.zeros(int(1.2 * SR), dtype=np.float32)
    soft = _synth_plucked_note(pitch, 0.35, amplitude=0.05, decay_rate=4.0, pick_burst=0.10)
    loud = _synth_plucked_note(pitch, 0.30, amplitude=0.80, decay_rate=3.0, phase=1.8, pick_burst=0.25)

    s0 = int(0.10 * SR)
    s1 = int(0.464 * SR)
    audio[s0 : s0 + len(soft)] = soft
    audio[s1 : s1 + len(loud)] = loud
    wav = _write_wav(tmp_path / "soft_before_accent.wav", audio)

    notes = [
        RawNote(pitch=pitch, start_sec=0.10, end_sec=0.45, confidence=0.78),
        RawNote(pitch=pitch, start_sec=0.464, end_sec=0.75, confidence=0.82),
    ]
    assert filter_sustain(notes, wav) == notes


def test_preserves_non_leading_quiet_swell(tmp_path: Path) -> None:
    """A quiet rising swell after an earlier note is not dropped as a leading artifact."""
    audio = np.zeros(int(1.6 * SR), dtype=np.float32)
    opener = _synth_plucked_note(52, 0.20, amplitude=0.70, decay_rate=4.0)
    swell = _synth_rising_swell(55, 0.40, start_amp=0.01, end_amp=0.08)
    attack = _synth_plucked_note(55, 0.30, amplitude=0.80, decay_rate=3.0, pick_burst=0.25)

    audio[int(0.05 * SR) : int(0.05 * SR) + len(opener)] = opener
    audio[int(0.40 * SR) : int(0.40 * SR) + len(swell)] = swell
    audio[int(0.814 * SR) : int(0.814 * SR) + len(attack)] = attack
    wav = _write_wav(tmp_path / "non_leading_swell.wav", audio)

    notes = [
        RawNote(pitch=52, start_sec=0.05, end_sec=0.25, confidence=0.85),
        RawNote(pitch=55, start_sec=0.40, end_sec=0.80, confidence=0.81),
        RawNote(pitch=55, start_sec=0.814, end_sec=1.10, confidence=0.80),
    ]
    assert filter_sustain(notes, wav) == notes


def test_merges_three_short_same_pitch_sustain_fragments(tmp_path: Path) -> None:
    """Three+ contiguous short same-pitch fragments (<200ms each, sum>=200ms) merge on smooth sustain."""
    pitch = 55  # G3
    audio = np.zeros(int(1.0 * SR), dtype=np.float32)
    tone = _synth_plucked_note(pitch, 0.65, decay_rate=1.8)
    s0 = int(0.10 * SR)
    audio[s0 : s0 + len(tone)] = tone
    wav = _write_wav(tmp_path / "short_chain.wav", audio)

    # Adjacent pairs each sum < 200ms (95+89=184ms, 89+86=175ms), full chain = 355ms >= 200ms
    notes = [
        RawNote(pitch=pitch, start_sec=0.100, end_sec=0.195, confidence=0.81),
        RawNote(pitch=pitch, start_sec=0.206, end_sec=0.295, confidence=0.82),
        RawNote(pitch=pitch, start_sec=0.309, end_sec=0.395, confidence=0.82),
        RawNote(pitch=pitch, start_sec=0.402, end_sec=0.555, confidence=0.82),
    ]
    out = filter_sustain(notes, wav)
    assert len(out) == 1
    assert out[0].pitch == pitch
    assert out[0].start_sec == 0.100
    assert out[0].end_sec == 0.555
