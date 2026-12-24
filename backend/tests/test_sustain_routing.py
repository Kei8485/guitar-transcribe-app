from __future__ import annotations

from pathlib import Path

import pytest

from pipeline import cli
from pipeline.beats import BeatTrackResult
from pipeline.score import RawNote


def _sample_notes(count: int = 6) -> list[RawNote]:
    return [
        RawNote(pitch=52 + (i % 4), start_sec=i * 0.5, end_sec=i * 0.5 + 0.4, confidence=0.9)
        for i in range(count)
    ]


def test_build_score_from_notes_skips_sustain_when_audio_none(monkeypatch: pytest.MonkeyPatch) -> None:
    def _fail(*args, **kwargs):
        raise AssertionError("filter_sustain should not be called when sustain_audio is None")

    monkeypatch.setattr(cli, "filter_sustain", _fail)

    score = cli.build_score_from_notes(
        _sample_notes(),
        title="No Sustain",
        bpm=120.0,
        tuning_preset="standard",
    )
    assert score.title == "No Sustain"


def test_build_score_from_notes_runs_sustain_after_cleanup_and_before_warp(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[str] = []
    real_cleanup = cli.cleanup_notes
    real_warp = cli.warp_notes_to_downbeats
    fake_audio = Path("fake_stem.wav")

    def _spy_cleanup(notes, **kwargs):
        events.append("cleanup")
        return real_cleanup(notes, **kwargs)

    def _spy_sustain(notes, audio_path):
        events.append("sustain")
        assert audio_path == fake_audio
        return list(notes)

    def _spy_warp(notes, downbeats, bpm, **kwargs):
        events.append("warp")
        return real_warp(notes, downbeats, bpm, **kwargs)

    monkeypatch.setattr(cli, "cleanup_notes", _spy_cleanup)
    monkeypatch.setattr(cli, "filter_sustain", _spy_sustain)
    monkeypatch.setattr(cli, "warp_notes_to_downbeats", _spy_warp)

    beat_track = BeatTrackResult(
        beats=[0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0],
        downbeats=[0.0, 2.0, 4.0],
        bpm=120.0,
        time_signature=(4, 4),
    )
    cli.build_score_from_notes(
        _sample_notes(),
        title="Order Check",
        tuning_preset="auto",
        beat_track=beat_track,
        sustain_audio=fake_audio,
    )

    # auto tuning runs pre-cleanup, then final cleanup, then sustain, then warp
    assert events == ["cleanup", "cleanup", "sustain", "warp"]


def test_build_score_from_notes_preserves_cleaned_when_merge_drops_below_5(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    notes = _sample_notes(5)
    seen_split_counts: list[int] = []
    real_split = cli.split_lead_rhythm

    def _over_merge(cleaned, audio_path):
        return cleaned[:2]

    def _spy_split(cleaned):
        seen_split_counts.append(len(cleaned))
        return real_split(cleaned)

    monkeypatch.setattr(cli, "filter_sustain", _over_merge)
    monkeypatch.setattr(cli, "split_lead_rhythm", _spy_split)

    score = cli.build_score_from_notes(
        notes,
        title="Preserve Cleaned",
        bpm=120.0,
        tuning_preset="standard",
        sustain_audio=Path("fake_stem.wav"),
    )
    assert score.title == "Preserve Cleaned"
    assert seen_split_counts == [5]


@pytest.mark.parametrize(
    ("backend", "use_custom_transcriber", "expect_sustain"),
    [
        ("auto", False, True),
        ("guitar_fl", False, True),
        ("yourmt3", False, False),
        ("guitar_gaps", False, False),
        ("basic_pitch", False, False),
        ("auto", True, False),
        ("guitar_fl", True, False),
    ],
)
def test_transcribe_file_to_score_sustain_routing(
    monkeypatch: pytest.MonkeyPatch,
    backend: str,
    use_custom_transcriber: bool,
    expect_sustain: bool,
) -> None:
    audio_path = Path("fake_input.wav")
    captured: list[Path | None] = []
    real_build = cli.build_score_from_notes

    def _spy_build(*args, **kwargs):
        captured.append(kwargs.get("sustain_audio"))
        kwargs["sustain_audio"] = None
        return real_build(*args, **kwargs)

    monkeypatch.setattr(cli, "build_score_from_notes", _spy_build)
    monkeypatch.setattr(cli, "transcribe_audio", lambda *args, **kwargs: _sample_notes())

    custom_transcriber = (lambda _p: _sample_notes()) if use_custom_transcriber else None

    cli.transcribe_file_to_score(
        audio_path,
        bpm=120.0,
        tuning_preset="standard",
        backend=backend,  # type: ignore[arg-type]
        skip_separation=True,
        use_beat_this=False,
        detect_techniques=False,
        transcriber=custom_transcriber,
    )

    assert len(captured) == 1
    if expect_sustain:
        assert captured[0] == audio_path
    else:
        assert captured[0] is None
