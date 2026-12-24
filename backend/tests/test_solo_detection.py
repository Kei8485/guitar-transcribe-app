from __future__ import annotations

from pathlib import Path

from pipeline import cli, separate
from pipeline.beats import BeatTrackResult
from pipeline.score import RawNote
from pipeline.separate import SeparationResult, separate_guitar_stem


def _sample_notes() -> list[RawNote]:
    return [
        RawNote(start_sec=0.0, end_sec=0.5, pitch=64, confidence=0.9),
        RawNote(start_sec=0.5, end_sec=1.0, pitch=67, confidence=0.9),
        RawNote(start_sec=1.0, end_sec=1.5, pitch=69, confidence=0.9),
        RawNote(start_sec=1.5, end_sec=2.0, pitch=71, confidence=0.9),
        RawNote(start_sec=2.0, end_sec=2.5, pitch=72, confidence=0.9),
    ]


def test_separation_result_defaults_backward_compatible() -> None:
    res = SeparationResult(
        guitar_stem=Path("guitar.wav"),
        rms_db=-10.5,
        active_ratio=0.9,
        model_used="BS-Roformer-SW.ckpt",
    )
    assert res.is_solo_guitar is False
    assert res.non_guitar_rms_db is None


def test_separate_guitar_stem_solo_and_mix_thresholds(monkeypatch, tmp_path: Path) -> None:
    audio = tmp_path / "in.wav"
    stem = tmp_path / "guitar.wav"
    audio.write_bytes(b"RIFF")
    stem.write_bytes(b"RIFF")

    monkeypatch.setattr(separate, "check_guitar_presence", lambda _p: (True, -10.0, 0.9))

    # Solo guitar: non-guitar stems silent
    monkeypatch.setattr(
        separate,
        "_run_audio_separator_with_stats",
        lambda _a, _d, _m: (stem, -80.0, 0.0),
    )
    solo_res = separate_guitar_stem(audio, tmp_path)
    assert solo_res.is_solo_guitar is True
    assert solo_res.non_guitar_rms_db == -80.0

    # Full band mix: non-guitar stems loud and active
    monkeypatch.setattr(
        separate,
        "_run_audio_separator_with_stats",
        lambda _a, _d, _m: (stem, -18.0, 0.85),
    )
    mix_res = separate_guitar_stem(audio, tmp_path)
    assert mix_res.is_solo_guitar is False
    assert mix_res.non_guitar_rms_db == -18.0


def test_transcribe_file_to_score_solo_skips_beat_tracker_and_uses_original_audio(
    monkeypatch, tmp_path: Path
) -> None:
    audio = tmp_path / "solo.wav"
    stem = tmp_path / "guitar_stem.wav"
    audio.write_bytes(b"orig")
    stem.write_bytes(b"stem")

    transcribed_paths: list[Path] = []
    beat_tracker_called = False
    captured_separated_mix: list[bool] = []

    orig_build = cli.build_score_from_notes

    def spy_build(*args, **kwargs):
        captured_separated_mix.append(kwargs.get("separated_mix", False))
        return orig_build(*args, **kwargs)

    monkeypatch.setattr(cli, "build_score_from_notes", spy_build)
    monkeypatch.setattr(cli, "estimate_audio_tempo", lambda _p: 120.0)

    def fake_sep(_a: Path, _d: Path) -> SeparationResult:
        return SeparationResult(
            guitar_stem=stem,
            rms_db=-9.9,
            active_ratio=0.95,
            model_used="BS-Roformer-SW.ckpt",
            is_solo_guitar=True,
            non_guitar_rms_db=-93.1,
        )

    def fake_beat_tracker(_p: Path) -> BeatTrackResult:
        nonlocal beat_tracker_called
        beat_tracker_called = True
        return BeatTrackResult(bpm=120.0, beats=[0.0, 0.5], downbeats=[0.0], time_signature=(4, 4))

    def fake_transcriber(p: Path) -> list[RawNote]:
        transcribed_paths.append(p)
        return _sample_notes()

    cli.transcribe_file_to_score(
        audio,
        separator=fake_sep,
        beat_tracker=fake_beat_tracker,
        transcriber=fake_transcriber,
        detect_techniques=False,
    )

    assert beat_tracker_called is False
    assert transcribed_paths == [audio]
    assert captured_separated_mix == [False]


def test_transcribe_file_to_score_mix_runs_beat_tracker_and_uses_guitar_stem(
    monkeypatch, tmp_path: Path
) -> None:
    audio = tmp_path / "mix.wav"
    stem = tmp_path / "guitar_stem.wav"
    audio.write_bytes(b"orig")
    stem.write_bytes(b"stem")

    transcribed_paths: list[Path] = []
    beat_tracker_called = False
    captured_separated_mix: list[bool] = []

    orig_build = cli.build_score_from_notes

    def spy_build(*args, **kwargs):
        captured_separated_mix.append(kwargs.get("separated_mix", False))
        return orig_build(*args, **kwargs)

    monkeypatch.setattr(cli, "build_score_from_notes", spy_build)
    monkeypatch.setattr(cli, "estimate_audio_tempo", lambda _p: 120.0)

    def fake_sep(_a: Path, _d: Path) -> SeparationResult:
        return SeparationResult(
            guitar_stem=stem,
            rms_db=-11.2,
            active_ratio=0.92,
            model_used="BS-Roformer-SW.ckpt",
            is_solo_guitar=False,
            non_guitar_rms_db=-16.6,
        )

    def fake_beat_tracker(_p: Path) -> BeatTrackResult:
        nonlocal beat_tracker_called
        beat_tracker_called = True
        return BeatTrackResult(bpm=120.0, beats=[0.0, 0.5], downbeats=[0.0], time_signature=(4, 4))

    def fake_transcriber(p: Path) -> list[RawNote]:
        transcribed_paths.append(p)
        return _sample_notes()

    cli.transcribe_file_to_score(
        audio,
        separator=fake_sep,
        beat_tracker=fake_beat_tracker,
        transcriber=fake_transcriber,
        detect_techniques=False,
    )

    assert beat_tracker_called is True
    assert transcribed_paths == [stem]
    assert captured_separated_mix == [True]
