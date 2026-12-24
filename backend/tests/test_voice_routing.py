from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

from pipeline.beats import BeatTrackResult
from pipeline.cli import build_score_from_notes, transcribe_file_to_score
from pipeline.score import RawNote
from pipeline.separate import SeparationResult


def _sample_notes() -> list[RawNote]:
    return [
        RawNote(pitch=64, start_sec=0.0 + i * 0.25, end_sec=0.20 + i * 0.25, confidence=0.9)
        for i in range(8)
    ]


def _beat_track(time_signature: tuple[int, int] = (4, 4), downbeats: list[float] | None = None) -> BeatTrackResult:
    return BeatTrackResult(
        beats=[0.0, 0.5, 1.0, 1.5, 2.0],
        downbeats=[0.0, 2.0] if downbeats is None else downbeats,
        bpm=120.0,
        time_signature=time_signature,
    )


def test_align_subdivision_runs_only_for_auto_synced_solo_4_4(tmp_path: Path) -> None:
    audio = tmp_path / "solo.wav"
    audio.write_bytes(b"")
    call_order: list[str] = []

    def fake_filter_sustain(notes: list[RawNote], _audio: Path) -> list[RawNote]:
        return notes

    def fake_align_bars(
        notes: list[RawNote], *, bpm: float, offset_sec: float, time_signature: tuple[int, int]
    ):
        call_order.append("bar_warp")
        return notes, offset_sec, None

    def fake_subdivision(notes: list[RawNote], bpm: float, offset_sec: float) -> list[RawNote]:
        call_order.append("subdivision")
        return notes

    def fake_split(notes: list[RawNote]):
        call_order.append("split_lead_rhythm")
        return notes, []

    with (
        patch("pipeline.cli.filter_sustain", side_effect=fake_filter_sustain),
        patch("pipeline.cli.align_notes_to_bar_sync_points", side_effect=fake_align_bars),
        patch("pipeline.cli.align_subdivision_runs", side_effect=fake_subdivision) as mock_sub,
        patch("pipeline.cli.split_lead_rhythm", side_effect=fake_split),
        patch("pipeline.cli.split_bass_voice") as mock_bass,
    ):
        build_score_from_notes(
            _sample_notes(),
            title="Solo",
            bpm=120.0,
            offset_sec=0.0,
            sync_bars=True,
            sustain_audio=audio,
            separated_mix=False,
        )

    assert mock_sub.call_count == 1
    assert mock_bass.call_count == 0
    assert call_order == ["bar_warp", "subdivision", "split_lead_rhythm"]


def test_align_subdivision_skipped_when_conditions_not_met(tmp_path: Path) -> None:
    audio = tmp_path / "solo.wav"
    audio.write_bytes(b"")

    cases = [
        # Manual BPM (sync_bars=False)
        dict(bpm=120.0, sync_bars=False, sustain_audio=audio, separated_mix=False, time_signature=(4, 4)),
        # Separated mix
        dict(bpm=120.0, sync_bars=True, sustain_audio=audio, separated_mix=True, time_signature=(4, 4)),
        # No sustain audio
        dict(bpm=120.0, sync_bars=True, sustain_audio=None, separated_mix=False, time_signature=(4, 4)),
        # Non-4/4 time signature
        dict(bpm=120.0, sync_bars=True, sustain_audio=audio, separated_mix=False, time_signature=(3, 4)),
    ]

    for kwargs in cases:
        with (
            patch("pipeline.cli.filter_sustain", side_effect=lambda notes, _a: notes),
            patch("pipeline.cli.align_subdivision_runs", side_effect=lambda n, _b, _o: n) as mock_sub,
        ):
            build_score_from_notes(_sample_notes(), title="SkipCase", **kwargs)
        assert mock_sub.call_count == 0, f"Expected skip for {kwargs}"


def test_split_bass_voice_only_for_separated_mix_with_neural_downbeats_4_4(tmp_path: Path) -> None:
    audio = tmp_path / "stem.wav"
    audio.write_bytes(b"")
    call_order: list[str] = []

    def fake_split(notes: list[RawNote]):
        call_order.append("split_lead_rhythm")
        return notes, []

    def fake_bass(lead: list[RawNote], rhythm: list[RawNote], bpm: float):
        call_order.append("split_bass_voice")
        assert bpm == 120.0
        return lead, rhythm

    with (
        patch("pipeline.cli.filter_sustain", side_effect=lambda notes, _a: notes),
        patch("pipeline.cli.split_lead_rhythm", side_effect=fake_split),
        patch("pipeline.cli.split_bass_voice", side_effect=fake_bass) as mock_bass,
        patch("pipeline.cli.align_subdivision_runs") as mock_sub,
    ):
        build_score_from_notes(
            _sample_notes(),
            title="Mix",
            beat_track=_beat_track(),
            sustain_audio=audio,
            separated_mix=True,
        )

    assert mock_bass.call_count == 1
    assert mock_sub.call_count == 0
    assert call_order == ["split_lead_rhythm", "split_bass_voice"]


def test_split_bass_voice_skipped_when_conditions_not_met(tmp_path: Path) -> None:
    audio = tmp_path / "stem.wav"
    audio.write_bytes(b"")

    cases = [
        # Solo (not separated_mix)
        dict(bpm=None, beat_track=_beat_track(), sustain_audio=audio, separated_mix=False),
        # Manual BPM overrides neural downbeats
        dict(bpm=120.0, beat_track=_beat_track(), sustain_audio=audio, separated_mix=True),
        # No neural downbeats
        dict(bpm=None, beat_track=_beat_track(downbeats=[]), sustain_audio=audio, separated_mix=True),
        # No beat_track
        dict(bpm=None, beat_track=None, sustain_audio=audio, separated_mix=True),
        # No sustain audio
        dict(bpm=None, beat_track=_beat_track(), sustain_audio=None, separated_mix=True),
        # Non-4/4 neural downbeats
        dict(bpm=None, beat_track=_beat_track(time_signature=(3, 4)), sustain_audio=audio, separated_mix=True),
    ]

    for kwargs in cases:
        with (
            patch("pipeline.cli.filter_sustain", side_effect=lambda notes, _a: notes),
            patch("pipeline.cli.split_bass_voice", side_effect=lambda lead, r, _b: (lead, r)) as mock_bass,
        ):
            build_score_from_notes(_sample_notes(), title="SkipBass", **kwargs)
        assert mock_bass.call_count == 0, f"Expected skip for {kwargs}"


def test_transcribe_file_to_score_routes_solo_vs_separated_and_manual_bpm(tmp_path: Path) -> None:
    audio = tmp_path / "track.wav"
    stem = tmp_path / "guitar_stem.wav"
    audio.write_bytes(b"")
    stem.write_bytes(b"")

    def fake_sep(_src: Path, _out: Path) -> SeparationResult:
        return SeparationResult(
            guitar_stem=stem, rms_db=-12.0, active_ratio=0.9, model_used="test"
        )

    # 1. Auto synced solo audio -> align_subdivision_runs yes, split_bass_voice no
    with (
        patch("pipeline.cli.transcribe_audio", return_value=_sample_notes()),
        patch("pipeline.cli.estimate_audio_tempo", return_value=120.0),
        patch("pipeline.cli.filter_sustain", side_effect=lambda notes, _a: notes),
        patch("pipeline.cli.align_subdivision_runs", side_effect=lambda n, _b, _o: n) as mock_sub,
        patch("pipeline.cli.split_bass_voice", side_effect=lambda lead, r, _b: (lead, r)) as mock_bass,
    ):
        transcribe_file_to_score(
            audio,
            skip_separation=True,
            backend="auto",
            detect_techniques=False,
        )
    assert mock_sub.call_count == 1
    assert mock_bass.call_count == 0

    # 2. Separated mix with neural downbeats -> split_bass_voice yes, align_subdivision_runs no
    with (
        patch("pipeline.cli.transcribe_audio", return_value=_sample_notes()),
        patch("pipeline.cli.filter_sustain", side_effect=lambda notes, _a: notes),
        patch("pipeline.cli.align_subdivision_runs", side_effect=lambda n, _b, _o: n) as mock_sub,
        patch("pipeline.cli.split_bass_voice", side_effect=lambda lead, r, _b: (lead, r)) as mock_bass,
    ):
        transcribe_file_to_score(
            audio,
            skip_separation=False,
            backend="auto",
            detect_techniques=False,
            separator=fake_sep,
            beat_tracker=lambda _p: _beat_track(),
        )
    assert mock_sub.call_count == 0
    assert mock_bass.call_count == 1

    # 3. Manual BPM on both solo and separated mix -> neither runs
    for skip_sep in (True, False):
        with (
            patch("pipeline.cli.transcribe_audio", return_value=_sample_notes()),
            patch("pipeline.cli.filter_sustain", side_effect=lambda notes, _a: notes),
            patch("pipeline.cli.align_subdivision_runs", side_effect=lambda n, _b, _o: n) as mock_sub,
            patch("pipeline.cli.split_bass_voice", side_effect=lambda lead, r, _b: (lead, r)) as mock_bass,
        ):
            transcribe_file_to_score(
                audio,
                bpm=120.0,
                skip_separation=skip_sep,
                backend="auto",
                detect_techniques=False,
                separator=fake_sep,
                beat_tracker=lambda _p: _beat_track(),
            )
        assert mock_sub.call_count == 0
        assert mock_bass.call_count == 0
