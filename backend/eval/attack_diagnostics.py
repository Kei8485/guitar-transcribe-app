"""Diagnose extra and missed Lead attacks from a jtc_suite result folder."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean

from eval.tab_accuracy import Attack


def count_timing_shifts(differences: list[dict], max_shift: float = 0.5) -> int:
    """Maximum one-to-one same-pitch matches between remaining missed and extra attacks."""
    if not 0 <= max_shift < float("inf"):
        raise ValueError("Expected a finite nonnegative max_shift")
    missed = sorted(
        (
            Attack.model_validate(d["expected"])
            for d in differences
            if d.get("expected") is not None and d.get("actual") is None
        ),
        key=lambda a: a.beat,
    )
    remaining_extra = sorted(
        (
            Attack.model_validate(d["actual"])
            for d in differences
            if d.get("expected") is None and d.get("actual") is not None
        ),
        key=lambda a: a.beat,
    )
    shifts = 0
    for ref in missed:
        for idx, cand in enumerate(remaining_extra):
            if cand.midi == ref.midi and abs(cand.beat - ref.beat) <= max_shift + 1e-9:
                remaining_extra.pop(idx)
                shifts += 1
                break
    return shifts


def diagnose_suite(folder: Path, max_shift: float = 0.5) -> dict:
    """Compute per-take and total attack diagnostics from summary.json and *.diff.json."""
    summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    recordings: dict[str, dict] = summary.get("recordings", {})
    if not recordings:
        raise ValueError("No recordings found in summary.json")

    takes: dict[str, dict] = {}
    for name, row in recordings.items():
        diff = json.loads((folder / f"{name}.diff.json").read_text(encoding="utf-8"))
        shifts = count_timing_shifts(diff.get("differences", []), max_shift=max_shift)
        ref = row["reference"]
        missed = row["missed"]
        extra = row["extra"]
        residual_extra = extra - shifts
        takes[name] = {
            "reference": ref,
            "attacks": row["attacks"],
            "matches": row["matches"],
            "missed": missed,
            "extra": extra,
            "timing_shifts": shifts,
            "residual_extra": residual_extra,
            "extra_rate": extra / ref if ref else 0.0,
            "missed_rate": missed / ref if ref else 0.0,
            "f1": row["f1"],
        }

    total_ref = sum(t["reference"] for t in takes.values())
    total_missed = sum(t["missed"] for t in takes.values())
    total_extra = sum(t["extra"] for t in takes.values())
    total_shifts = sum(t["timing_shifts"] for t in takes.values())
    totals = {
        "reference": total_ref,
        "attacks": sum(t["attacks"] for t in takes.values()),
        "matches": sum(t["matches"] for t in takes.values()),
        "missed": total_missed,
        "extra": total_extra,
        "timing_shifts": total_shifts,
        "residual_extra": total_extra - total_shifts,
        "extra_rate": total_extra / total_ref if total_ref else 0.0,
        "missed_rate": total_missed / total_ref if total_ref else 0.0,
        "macro_f1": mean(t["f1"] for t in takes.values()),
    }
    return {"max_shift": max_shift, "takes": takes, "totals": totals}


def format_report(report: dict) -> str:
    """Format diagnostics as a compact aligned table."""
    header = (
        f"{'take':<10} {'ref':>4} {'hit':>4} {'miss':>4} {'ext':>4} "
        f"{'shift':>5} {'r_ext':>5} {'ext/r':>6} {'mis/r':>6} {'f1':>6}"
    )
    lines = [header, "-" * len(header)]
    for name, row in report["takes"].items():
        lines.append(
            f"{name:<10} {row['reference']:>4} {row['matches']:>4} {row['missed']:>4} "
            f"{row['extra']:>4} {row['timing_shifts']:>5} {row['residual_extra']:>5} "
            f"{row['extra_rate']:>6.3f} {row['missed_rate']:>6.3f} {row['f1']:>6.3f}"
        )
    tot = report["totals"]
    lines.append("-" * len(header))
    lines.append(
        f"{'TOTAL':<10} {tot['reference']:>4} {tot['matches']:>4} {tot['missed']:>4} "
        f"{tot['extra']:>4} {tot['timing_shifts']:>5} {tot['residual_extra']:>5} "
        f"{tot['extra_rate']:>6.3f} {tot['missed_rate']:>6.3f} {tot['macro_f1']:>6.3f}"
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Folder of jtc_suite results")
    parser.add_argument("--max-shift", type=float, default=0.5)
    parser.add_argument("--json", action="store_true", dest="as_json")
    args = parser.parse_args(argv)
    report = diagnose_suite(args.folder, max_shift=args.max_shift)
    if args.as_json:
        print(json.dumps(report, indent=2))
    else:
        print(format_report(report))


if __name__ == "__main__":
    main()
