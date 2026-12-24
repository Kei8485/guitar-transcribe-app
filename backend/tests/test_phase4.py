from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from pipeline.beats import BeatTrackResult, track_beats, warp_notes_to_downbeats
from pipeline.cli import transcribe_file_to_score
from pipeline.quantize import _estimate_fast_run_bpm, _infer_pickup_bar_offset, quantize_to_bars
from pipeline.score import RawNote
from pipeline.separate import NoGuitarDetectedError, SeparationResult, separate_guitar_stem


def test_fast_run_tempo_requires_consistent_opening_and_later_runs():
    opening = [RawNote(60 + i, i * 0.15, (i + 1) * 0.15, 1) for i in range(5)]

    def later(step):
        return [RawNote(60 + i, 2 + i * step, 2 + (i + 1) * step, 1) for i in range(10)]

    assert _estimate_fast_run_bpm(opening + later(0.15), 0, 105) == 100
    assert _estimate_fast_run_bpm(opening + later(0.132), 0, 105) is None


def test_pickup_landing_respects_phrase_and_chord_evidence():
    starts = [0, 0.125, 0.25, 0.375, 0.5, 0.75, 1.5]
    notes = [RawNote(60 + i, s, e, 1.0) for i, (s, e) in enumerate(zip(starts, starts[1:]))]
    assert _infer_pickup_bar_offset(notes, 0, 120, 0, openers=[2.75]) == -1.25
    assert _infer_pickup_bar_offset(notes, 0, 120, 0, openers=[2.0]) == 0
    chord = [RawNote(60 + i, i * 0.005, 0.125, 1.0) for i in range(4)]
    assert _infer_pickup_bar_offset(chord + [RawNote(67, 0.25, 1, 1.0)], 0, 120, 0) == 0


def _write_wav(path: Path, samples: np.ndarray, sr: int = 16000) -> Path:
    sf.write(str(path), samples.astype(np.float32), sr)
    return path


def test_separate_guitar_stem_detects_silence_and_allows_override(tmp_path: Path):
    silent_stem = _write_wav(tmp_path / "silent.wav", np.zeros(16000, dtype=np.float32))
    dummy_mix = tmp_path / "mix.wav"
    dummy_mix.write_bytes(b"")

    with pytest.raises(NoGuitarDetectedError):
        separate_guitar_stem(
            dummy_mix,
            tmp_path,
            separator_fn=lambda _a, _d, _m: silent_stem,
        )

    res = separate_guitar_stem(
        dummy_mix,
        tmp_path,
        allow_no_guitar=True,
        separator_fn=lambda _a, _d, _m: silent_stem,
    )
    assert res.guitar_stem == silent_stem


def test_separate_guitar_stem_falls_back_on_primary_error(tmp_path: Path):
    t = np.linspace(0, 1.0, 16000, endpoint=False)
    tone = 0.25 * np.sin(2.0 * math.pi * 220.0 * t)
    active_stem = _write_wav(tmp_path / "guitar.wav", tone)
    dummy_mix = tmp_path / "mix.wav"
    dummy_mix.write_bytes(b"")

    def _flaky_sep(_a: Path, _d: Path, model: str) -> Path:
        if "Roformer" in model:
            raise RuntimeError("CUDA OOM")
        return active_stem

    res = separate_guitar_stem(dummy_mix, tmp_path, separator_fn=_flaky_sep)
    assert res.model_used == "htdemucs_6s.yaml"
    assert res.rms_db > -30.0
    assert res.active_ratio >= 0.9


def test_track_beats_infers_bpm_and_meter(tmp_path: Path):
    # 3/4 waltz at 120 BPM (0.5s per beat, 1.5s per bar)
    beats = [0.5 + i * 0.5 for i in range(12)]
    downbeats = [0.5 + i * 1.5 for i in range(4)]
    res = track_beats(tmp_path / "waltz.wav", tracker_fn=lambda _p: (beats, downbeats))
    assert 119.0 <= res.bpm <= 121.0
    assert res.time_signature == (3, 4)


def test_track_beats_rebuilds_bars_from_beats_when_downbeats_halve(tmp_path: Path):
    # 125 BPM (0.48s/beat, 1.92s/bar), but downbeats switch to half-bars (0.96s) after bar 1
    beats = [0.24 + i * 0.48 for i in range(16)]
    downbeats = [0.24, 2.16, 3.12, 4.08, 5.04, 6.00]
    res = track_beats(tmp_path / "halfbar.wav", tracker_fn=lambda _p: (beats, downbeats))
    assert 124.0 <= res.bpm <= 126.0
    assert res.downbeats == [pytest.approx(0.24), pytest.approx(2.16), pytest.approx(4.08), pytest.approx(6.00)]


def test_half_bars_do_not_invent_a_waltz(tmp_path: Path):
    beats = [i * 0.5 for i in range(25)]
    downbeats = [0, 2, 4, 6, 8, 9, 10, 11, 12]
    result = track_beats(tmp_path / "mixed.wav", tracker_fn=lambda _: (beats, downbeats))
    assert result.time_signature == (4, 4)
    assert result.downbeats == [0, 2, 4, 6, 8, 10, 12]


def test_short_pickup_keeps_spacing_and_round_trips_to_audio():
    from pipeline.techniques import _score_time_to_audio_sec

    notes = [RawNote(60 + i, t, t + 0.1, 1) for i, t in enumerate([0.25, 0.375, 0.5, 1])]
    warped, off, points = warp_notes_to_downbeats(notes, [1, 3, 5], bpm=120)
    assert off == -1
    assert [p.time_sec for p in points] == [0, 2, 4, 6]
    assert [(n.start_sec - off) * 2 for n in warped] == [2.5, 2.75, 3, 4]
    for actual, original in zip(warped, notes, strict=True):
        assert _score_time_to_audio_sec(actual.start_sec - off, 2, off, points) == original.start_sec


@pytest.mark.parametrize("accent", [True, False])
def test_downbeat_phase_preserves_first_bar_and_requires_evidence(tmp_path, monkeypatch, accent):
    sr = 16000
    beats = [0.5 * i for i in range(32)]
    reported = beats[3::4]
    expected = beats[1::4]
    samples = np.zeros(16 * sr, dtype=np.float32)
    if accent:
        t = np.arange(sr // 4) / sr
        kick = 0.8 * np.exp(-18 * t) * np.sin(2 * np.pi * 80 * t)
        for onset in expected:
            start = int(onset * sr)
            samples[start:start + len(t)] = kick
    path = _write_wav(tmp_path / "phase.wav", samples, sr)
    monkeypatch.setattr("pipeline.beats._run_beat_this", lambda _: (beats, reported))
    assert track_beats(path).downbeats == (expected if accent else reported)
    assert track_beats(path, tracker_fn=lambda _: (beats, reported)).downbeats == reported


def test_warp_notes_to_downbeats_handles_variable_tempo():
    # Bar 0: 0.5s -> 2.9s (2.4s bar = 100 BPM); Bar 1: 2.9s -> 4.7s (1.8s bar = 133.3 BPM)
    downbeats = [0.5, 2.9, 4.7]
    notes = [
        RawNote(pitch=60, start_sec=0.50, end_sec=1.00, confidence=0.9),
        RawNote(pitch=64, start_sec=2.90, end_sec=3.30, confidence=0.9),
        RawNote(pitch=67, start_sec=3.80, end_sec=4.20, confidence=0.9),
    ]
    warped, off, sync_pts = warp_notes_to_downbeats(notes, downbeats, bpm=120.0, time_signature=(4, 4))
    assert off == 0.0
    assert [sp.time_sec for sp in sync_pts] == [0.5, 2.9, 4.7]
    bars = quantize_to_bars(warped, bpm=120.0, offset_sec=off, is_lead=True)
    assert bars[0].beats[0].notes[0].pitch == 60
    assert bars[1].beats[0].notes[0].pitch == 64


def test_transcribe_file_to_score_runs_phase4_stages(tmp_path: Path):
    mix = tmp_path / "song.wav"
    stem = tmp_path / "guitar_stem.wav"
    mix.write_bytes(b"mix")
    stem.write_bytes(b"stem")

    seen: dict[str, Path] = {}

    def _sep(audio: Path, _out: Path) -> SeparationResult:
        seen["sep_in"] = audio
        return SeparationResult(guitar_stem=stem, rms_db=-18.0, active_ratio=0.8, model_used="BS-Roformer-SW.ckpt")

    def _beats(audio: Path) -> BeatTrackResult:
        seen["beats_in"] = audio
        return BeatTrackResult(
            beats=[0.2 + i * 0.5 for i in range(8)],
            downbeats=[0.2, 2.2, 4.2],
            bpm=120.0,
            time_signature=(4, 4),
        )

    def _tx(audio: Path) -> list[RawNote]:
        seen["tx_in"] = audio
        return [
            RawNote(pitch=57 + i * 2, start_sec=0.2 + i * 0.5, end_sec=0.6 + i * 0.5, confidence=0.9)
            for i in range(6)
        ]

    score = transcribe_file_to_score(mix, separator=_sep, beat_tracker=_beats, transcriber=_tx)
    assert seen["sep_in"] == mix
    assert seen["beats_in"] == mix
    assert seen["tx_in"] == stem
    assert score.sync_points[0].time_sec == 0.2
    assert score.sync_points[1].time_sec == 2.2


def test_match_guitar_stem_ignores_input_filename_containing_guitar(tmp_path: Path):
    from pipeline.separate import _match_guitar_stem

    vocals = tmp_path / "guitar_song_(Vocals).wav"
    guitar = tmp_path / "guitar_song_(guitar).wav"
    vocals.write_bytes(b"v")
    guitar.write_bytes(b"g")
    assert _match_guitar_stem([vocals, guitar]) == guitar


def test_check_guitar_presence_handles_opposite_phase_stereo(tmp_path: Path):
    from pipeline.separate import check_guitar_presence

    t = np.linspace(0, 1.0, 16000, endpoint=False)
    mono = 0.25 * np.sin(2.0 * math.pi * 220.0 * t)
    stereo = np.stack([mono, -mono], axis=1)
    stem = _write_wav(tmp_path / "anti_phase.wav", stereo)
    has_guitar, rms_db, active_ratio = check_guitar_presence(stem)
    assert has_guitar is True
    assert rms_db > -30.0
    assert active_ratio >= 0.9


def test_warp_notes_to_downbeats_preserves_pickup_notes():
    downbeats = [2.0, 4.0]
    notes = [
        RawNote(pitch=60, start_sec=1.5, end_sec=1.9, confidence=0.9),  # pickup before bar 1
        RawNote(pitch=64, start_sec=2.0, end_sec=2.5, confidence=0.9),  # downbeat
    ]
    warped, _off, sync_pts = warp_notes_to_downbeats(notes, downbeats, bpm=120.0, time_signature=(4, 4))
    assert len(warped) == 2
    assert warped[0].start_sec < warped[1].start_sec
    assert len(sync_pts) == 3


def test_transcribe_file_to_score_fallback_tempo_runs_before_temp_cleanup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    mix = tmp_path / "song.wav"
    mix.write_bytes(b"mix")

    def _sep(_audio: Path, out_dir: Path) -> SeparationResult:
        t = np.linspace(0, 1.0, 16000, endpoint=False)
        stem = _write_wav(out_dir / "song_(guitar).wav", 0.25 * np.sin(2.0 * math.pi * 220.0 * t))
        return SeparationResult(guitar_stem=stem, rms_db=-18.0, active_ratio=0.9, model_used="BS-Roformer-SW.ckpt")

    def _check_exists(p: Path) -> float | None:
        assert p.exists(), "Temp stem was deleted before estimate_audio_tempo!"
        return 120.0

    monkeypatch.setattr("pipeline.cli.estimate_audio_tempo", _check_exists)
    score = transcribe_file_to_score(
        mix,
        use_beat_this=False,
        separator=_sep,
        transcriber=lambda _p: [
            RawNote(pitch=60 + i, start_sec=i * 0.25, end_sec=i * 0.25 + 0.2, confidence=0.9)
            for i in range(6)
        ],
    )
    assert score.tempo.bpm > 0
