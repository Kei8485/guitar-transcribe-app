"""Synthetic unit tests for eval.jtc_suite CLI, lick normalization, and preflight."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from eval import jtc_suite


class _FakeScore:
    def __init__(self, label: str) -> None:
        self._label = label

    def model_dump_json(self, *, by_alias: bool = True, exclude_none: bool = True) -> str:
        return json.dumps({"label": self._label, "by_alias": by_alias, "exclude_none": exclude_none})


def _make_synthetic_dataset(tmp_path: Path, licks: tuple[str, ...]) -> tuple[Path, Path, Path]:
    recordings = tmp_path / "recordings"
    references = tmp_path / "references"
    output = tmp_path / "output"
    references.mkdir()
    for lick in licks:
        (references / f"{lick}.ref.json").write_text(json.dumps({"lick": lick}), encoding="utf-8")
        lick_dir = recordings / f"Lick {lick}"
        lick_dir.mkdir(parents=True)
        (lick_dir / f"demo_lick{lick}.mp3").write_bytes(b"synthetic")
        (lick_dir / f"demo_lick{lick}_slow.mp3").write_bytes(b"synthetic")
    return recordings, references, output


def test_normalize_licks_accepts_and_pads_1_to_20() -> None:
    assert jtc_suite.normalize_licks(["1", "02", "20", "14"]) == ("01", "02", "20", "14")


@pytest.mark.parametrize(
    "bad_licks",
    [
        [],
        ["0"],
        ["21"],
        ["-1"],
        ["abc"],
        ["1", "01"],
        ["02", "02"],
    ],
)
def test_normalize_licks_rejects_invalid_and_duplicates(bad_licks: list[str]) -> None:
    with pytest.raises(ValueError):
        jtc_suite.normalize_licks(bad_licks)


def test_default_licks_preserves_old_four_and_result_format(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recordings, references, output = _make_synthetic_dataset(tmp_path, ("01", "02", "03", "14"))

    transcribe_mock = MagicMock(side_effect=lambda path, **kwargs: _FakeScore(path.name))
    release_mock = MagicMock()
    monkeypatch.setattr(jtc_suite, "read_reference", lambda path: {"ref": path.name})
    monkeypatch.setattr(jtc_suite, "transcribe_file_to_score", transcribe_mock)
    monkeypatch.setattr(jtc_suite, "release_transcriber_vram", release_mock)
    monkeypatch.setattr(jtc_suite, "lead_attacks", lambda score: [score._label])
    monkeypatch.setattr(
        jtc_suite,
        "compare",
        lambda ref, attacks: {"f1": 0.75, "extra": 1, "differences": ["diff-item"]},
    )

    jtc_suite.main([str(recordings), "--references", str(references), "--output", str(output)])

    assert transcribe_mock.call_count == 8
    assert release_mock.call_count == 8

    run_dir = output / "auto-default"
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    expected_keys = ["01", "01_slow", "02", "02_slow", "03", "03_slow", "14", "14_slow"]
    assert summary["mean_f1"] == pytest.approx(0.75)
    assert list(summary["recordings"].keys()) == expected_keys
    for key in expected_keys:
        assert summary["recordings"][key] == {"f1": 0.75, "extra": 1}
        assert (run_dir / f"{key}.score.json").is_file()
        diff_data = json.loads((run_dir / f"{key}.diff.json").read_text(encoding="utf-8"))
        assert diff_data == {"f1": 0.75, "extra": 1, "differences": ["diff-item"]}


def test_selectable_licks_subset_normalizes_and_runs_only_selected(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recordings, references, output = _make_synthetic_dataset(tmp_path, ("01", "05", "20"))

    transcribe_mock = MagicMock(side_effect=lambda path, **kwargs: _FakeScore(path.name))
    monkeypatch.setattr(jtc_suite, "read_reference", lambda path: {"ref": path.name})
    monkeypatch.setattr(jtc_suite, "transcribe_file_to_score", transcribe_mock)
    monkeypatch.setattr(jtc_suite, "release_transcriber_vram", MagicMock())
    monkeypatch.setattr(jtc_suite, "lead_attacks", lambda score: [score._label])
    monkeypatch.setattr(
        jtc_suite,
        "compare",
        lambda ref, attacks: {"f1": 0.5, "extra": 0, "differences": []},
    )

    jtc_suite.main(
        [
            str(recordings),
            "--references",
            str(references),
            "--output",
            str(output),
            "--licks",
            "5",
            "20",
        ]
    )

    assert transcribe_mock.call_count == 4
    summary = json.loads((output / "auto-default" / "summary.json").read_text(encoding="utf-8"))
    assert list(summary["recordings"].keys()) == ["05", "05_slow", "20", "20_slow"]


def test_cli_rejects_duplicate_licks_before_inference(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recordings, references, output = _make_synthetic_dataset(tmp_path, ("01",))
    transcribe_mock = MagicMock()
    monkeypatch.setattr(jtc_suite, "transcribe_file_to_score", transcribe_mock)

    with pytest.raises(SystemExit) as exc_info:
        jtc_suite.main(
            [
                str(recordings),
                "--references",
                str(references),
                "--output",
                str(output),
                "--licks",
                "1",
                "01",
            ]
        )
    assert exc_info.value.code == 2
    transcribe_mock.assert_not_called()


def test_preflight_missing_reference_aborts_before_inference(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recordings, references, output = _make_synthetic_dataset(tmp_path, ("01", "02"))
    (references / "02.ref.json").unlink()

    transcribe_mock = MagicMock()
    monkeypatch.setattr(jtc_suite, "read_reference", lambda path: {"ref": path.name})
    monkeypatch.setattr(jtc_suite, "transcribe_file_to_score", transcribe_mock)

    with pytest.raises(FileNotFoundError, match="02"):
        jtc_suite.main(
            [
                str(recordings),
                "--references",
                str(references),
                "--output",
                str(output),
                "--licks",
                "01",
                "02",
            ]
        )
    transcribe_mock.assert_not_called()


def test_preflight_duplicate_recording_aborts_before_inference(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recordings, references, output = _make_synthetic_dataset(tmp_path, ("01", "02"))
    extra_dir = recordings / "Lick 02 copy"
    extra_dir.mkdir(parents=True)
    (extra_dir / "alt_lick02_slow.mp3").write_bytes(b"synthetic")

    transcribe_mock = MagicMock()
    monkeypatch.setattr(jtc_suite, "read_reference", lambda path: {"ref": path.name})
    monkeypatch.setattr(jtc_suite, "transcribe_file_to_score", transcribe_mock)

    with pytest.raises(ValueError, match="02_slow"):
        jtc_suite.main(
            [
                str(recordings),
                "--references",
                str(references),
                "--output",
                str(output),
                "--licks",
                "01",
                "02",
            ]
        )
    transcribe_mock.assert_not_called()
