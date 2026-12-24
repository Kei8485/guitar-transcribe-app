from __future__ import annotations

from pathlib import Path
import sys
import types

import pytest

try:
    import pipeline.cadence  # noqa: F401
except ModuleNotFoundError:
    _stub = types.ModuleType("pipeline.cadence")
    _stub.refine_cadence = lambda notes, bpm, offset_sec: (bpm, offset_sec)  # type: ignore[attr-defined]
    sys.modules["pipeline.cadence"] = _stub

from pipeline import cli
from pipeline.score import RawNote


def _sample_notes() -> list[RawNote]:
    return [
        RawNote(
            pitch=52 + (i % 5),
            start_sec=0.1 + i * 0.5,
            end_sec=0.5 + i * 0.5,
            confidence=0.9,
        )
        for i in range(8)
    ]


def test_cadence_called_before_bar_sync_on_solo_4_4(monkeypatch: pytest.MonkeyPatch) -> None:
    call_order: list[str] = []
    cadence_args: list[tuple[list[RawNote], float, float]] = []
    sync_kwargs: list[dict[str, object]] = []

    monkeypatch.setattr(cli, "filter_sustain", lambda notes, _audio: notes)
    monkeypatch.setattr(cli, "align_subdivision_runs", lambda notes, _bpm, _off: notes)

    def fake_refine_cadence(
        notes: list[RawNote], bpm: float, offset_sec: float
    ) -> tuple[float, float]:
        call_order.append("refine_cadence")
        cadence_args.append((notes, bpm, offset_sec))
        return 124.0, 0.25

    def fake_align_bars(
        notes: list[RawNote],
        *,
        bpm: float,
        offset_sec: float,
        time_signature: tuple[int, int] = (4, 4),
    ) -> tuple[list[RawNote], float, None]:
        call_order.append("align_notes_to_bar_sync_points")
        sync_kwargs.append(
            {"bpm": bpm, "offset_sec": offset_sec, "time_signature": time_signature}
        )
        return notes, offset_sec, None

    monkeypatch.setattr(cli, "refine_cadence", fake_refine_cadence)
    monkeypatch.setattr(cli, "align_notes_to_bar_sync_points", fake_align_bars)

    score = cli.build_score_from_notes(
        _sample_notes(),
        title="Cadence Solo",
        bpm=120.0,
        offset_sec=0.1,
        time_signature=(4, 4),
        sync_bars=True,
        sustain_audio=Path("fake.wav"),
        separated_mix=False,
    )

    assert call_order == ["refine_cadence", "align_notes_to_bar_sync_points"]
    assert len(cadence_args) == 1
    assert cadence_args[0][1] == 120.0
    assert cadence_args[0][2] == 0.1
    assert sync_kwargs == [{"bpm": 124.0, "offset_sec": 0.25, "time_signature": (4, 4)}]
    assert score.tempo.bpm == 124.0
    assert score.tempo.offset_sec == 0.25


@pytest.mark.parametrize(
    ("label", "kwargs"),
    [
        (
            "manual_bpm_sync_bars_false",
            {
                "bpm": 120.0,
                "offset_sec": 0.1,
                "sync_bars": False,
                "separated_mix": False,
                "sustain_audio": Path("fake.wav"),
                "time_signature": (4, 4),
            },
        ),
        (
            "offset_sec_none",
            {
                "bpm": 120.0,
                "offset_sec": None,
                "sync_bars": True,
                "separated_mix": False,
                "sustain_audio": Path("fake.wav"),
                "time_signature": (4, 4),
            },
        ),
        (
            "separated_mix_true",
            {
                "bpm": 120.0,
                "offset_sec": 0.1,
                "sync_bars": True,
                "separated_mix": True,
                "sustain_audio": Path("fake.wav"),
                "time_signature": (4, 4),
            },
        ),
        (
            "sustain_audio_none",
            {
                "bpm": 120.0,
                "offset_sec": 0.1,
                "sync_bars": True,
                "separated_mix": False,
                "sustain_audio": None,
                "time_signature": (4, 4),
            },
        ),
        (
            "non_4_4_time_signature",
            {
                "bpm": 120.0,
                "offset_sec": 0.1,
                "sync_bars": True,
                "separated_mix": False,
                "sustain_audio": Path("fake.wav"),
                "time_signature": (3, 4),
            },
        ),
        (
            "bpm_none_else_branch",
            {
                "bpm": None,
                "offset_sec": 0.1,
                "sync_bars": True,
                "separated_mix": False,
                "sustain_audio": Path("fake.wav"),
                "time_signature": (4, 4),
            },
        ),
    ],
)
def test_cadence_skipped_for_non_matching_routes(
    monkeypatch: pytest.MonkeyPatch,
    label: str,
    kwargs: dict[str, object],
) -> None:
    called = False

    def fake_refine_cadence(
        notes: list[RawNote], bpm: float, offset_sec: float
    ) -> tuple[float, float]:
        nonlocal called
        called = True
        return bpm, offset_sec

    monkeypatch.setattr(cli, "filter_sustain", lambda notes, _audio: notes)
    monkeypatch.setattr(cli, "align_subdivision_runs", lambda notes, _bpm, _off: notes)
    monkeypatch.setattr(cli, "refine_cadence", fake_refine_cadence)

    cli.build_score_from_notes(_sample_notes(), title=label, **kwargs)
    assert not called, f"refine_cadence should not be called for {label}"
