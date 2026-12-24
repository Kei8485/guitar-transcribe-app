import json
from pathlib import Path

import pytest

from eval.attack_diagnostics import count_timing_shifts, diagnose_suite, main
from eval.tab_accuracy import Attack, compare


def _write_suite(folder: Path, cases: dict[str, tuple[list[Attack], list[Attack]]]) -> None:
    rows = {}
    for name, (ref, pred) in cases.items():
        result = compare(ref, pred)
        (folder / f"{name}.diff.json").write_text(json.dumps(result), encoding="utf-8")
        summary_row = dict(result)
        summary_row.pop("differences")
        rows[name] = summary_row
    summary = {
        "mean_f1": sum(r["f1"] for r in rows.values()) / len(rows),
        "recordings": rows,
    }
    (folder / "summary.json").write_text(json.dumps(summary), encoding="utf-8")


def test_timing_shifts_use_only_remaining_missed_and_extra_one_to_one():
    # Already-matched note with different fingering must not be reused for shift matching.
    differences = [
        {
            "expected": Attack(beat=0.0, string=1, fret=0).model_dump(),
            "actual": Attack(beat=0.0, string=2, fret=5).model_dump(),
        },
        # Same pitch (MIDI 64 via different string/fret) shifted by 0.5 beat -> valid shift.
        {"expected": Attack(beat=1.0, string=1, fret=0).model_dump(), "actual": None},
        {"expected": None, "actual": Attack(beat=1.5, string=2, fret=5).model_dump()},
        # Second extra at same pitch within window cannot reuse the already-matched missed note.
        {"expected": None, "actual": Attack(beat=1.25, string=1, fret=0).model_dump()},
        # Different pitch within 0.5 beat -> not a shift.
        {"expected": Attack(beat=2.0, string=1, fret=1).model_dump(), "actual": None},
        {"expected": None, "actual": Attack(beat=2.2, string=1, fret=2).model_dump()},
        # Same pitch but > 0.5 beat away -> not a shift.
        {"expected": Attack(beat=4.0, string=1, fret=3).model_dump(), "actual": None},
        {"expected": None, "actual": Attack(beat=4.51, string=1, fret=3).model_dump()},
    ]
    assert count_timing_shifts(differences) == 1


def test_timing_shifts_maximal_matching_prefers_earliest_feasible():
    # Missed at 1.0 and 1.4; extras at 0.8 and 1.3 (all same pitch, max_shift=0.5).
    # Matching 1.0->0.8 leaves 1.3 for 1.4, yielding 2 matches instead of 1.
    differences = [
        {"expected": Attack(beat=1.0, string=1, fret=0).model_dump(), "actual": None},
        {"expected": Attack(beat=1.4, string=1, fret=0).model_dump(), "actual": None},
        {"expected": None, "actual": Attack(beat=0.8, string=1, fret=0).model_dump()},
        {"expected": None, "actual": Attack(beat=1.3, string=1, fret=0).model_dump()},
    ]
    assert count_timing_shifts(differences, max_shift=0.5) == 2


def test_diagnose_suite_and_cli_report(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    # Take 01: 2 refs, 1 exact hit, 1 shifted by 0.25 beat, 1 residual extra.
    ref1 = [Attack(beat=0.0, string=1, fret=0), Attack(beat=1.0, string=1, fret=2)]
    pred1 = [
        Attack(beat=0.0, string=1, fret=0),
        Attack(beat=1.25, string=1, fret=2),
        Attack(beat=2.0, string=1, fret=5),
    ]
    # Take 01_slow: 2 refs, 2 exact hits, 0 extra.
    ref2 = [Attack(beat=0.0, string=2, fret=3), Attack(beat=1.0, string=2, fret=5)]
    pred2 = [Attack(beat=0.0, string=2, fret=3), Attack(beat=1.0, string=2, fret=5)]

    _write_suite(tmp_path, {"01": (ref1, pred1), "01_slow": (ref2, pred2)})

    report = diagnose_suite(tmp_path)
    t1 = report["takes"]["01"]
    assert t1["reference"] == 2
    assert t1["matches"] == 1
    assert t1["missed"] == 1
    assert t1["extra"] == 2
    assert t1["timing_shifts"] == 1
    assert t1["residual_extra"] == 1
    assert t1["extra_rate"] == pytest.approx(1.0)
    assert t1["missed_rate"] == pytest.approx(0.5)
    assert t1["f1"] == pytest.approx(2 / 5)

    totals = report["totals"]
    assert totals["reference"] == 4
    assert totals["matches"] == 3
    assert totals["missed"] == 1
    assert totals["extra"] == 2
    assert totals["timing_shifts"] == 1
    assert totals["residual_extra"] == 1
    assert totals["extra_rate"] == pytest.approx(0.5)
    assert totals["missed_rate"] == pytest.approx(0.25)
    assert totals["macro_f1"] == pytest.approx((2 / 5 + 1.0) / 2)

    main([str(tmp_path)])
    out = capsys.readouterr().out
    assert "01" in out
    assert "01_slow" in out
    assert "TOTAL" in out
    assert "0.700" in out

    main([str(tmp_path), "--json"])
    parsed = json.loads(capsys.readouterr().out)
    assert parsed["totals"]["macro_f1"] == pytest.approx(0.7)
