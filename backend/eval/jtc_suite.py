"""Run selected private JTC references against both recordings of each lick."""

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from statistics import mean
from typing import Any

from eval.tab_accuracy import compare, lead_attacks, read_reference
from pipeline.cli import transcribe_file_to_score
from pipeline.transcribe import release_transcriber_vram

DEFAULT_LICKS: tuple[str, ...] = ("01", "02", "03", "14")
MIN_LICK = 1
MAX_LICK = 20


def normalize_licks(raw_licks: Sequence[str]) -> tuple[str, ...]:
    """Validate lick numbers (1-20), normalize to two digits, and reject duplicates."""
    if not raw_licks:
        raise ValueError("At least one lick number must be specified")
    normalized: list[str] = []
    seen: set[str] = set()
    for raw in raw_licks:
        token = raw.strip()
        if not token.isascii() or not token.isdigit():
            raise ValueError(f"Invalid lick number {raw!r}: expected an integer between {MIN_LICK} and {MAX_LICK}")
        value = int(token)
        if not (MIN_LICK <= value <= MAX_LICK):
            raise ValueError(f"Lick number {raw!r} out of range: expected {MIN_LICK}..{MAX_LICK}")
        lick = f"{value:02d}"
        if lick in seen:
            raise ValueError(f"Duplicate lick number: {lick}")
        seen.add(lick)
        normalized.append(lick)
    return tuple(normalized)


def preflight_licks(
    recordings_dir: Path,
    references_dir: Path,
    licks: Sequence[str],
) -> list[tuple[str, Any, list[tuple[str, str, Path]]]]:
    """Verify all reference files and unique recording files exist before inference."""
    plan: list[tuple[str, Any, list[tuple[str, str, Path]]]] = []
    for number in licks:
        ref_path = references_dir / f"{number}.ref.json"
        if not ref_path.is_file():
            raise FileNotFoundError(f"Missing reference file for lick {number}: {ref_path}")
        reference = read_reference(ref_path)
        entries: list[tuple[str, str, Path]] = []
        for suffix in ("", "_slow"):
            name = number + suffix
            sources = sorted(recordings_dir.glob(f"*/*lick{name}.mp3"))
            if len(sources) != 1:
                raise ValueError(f"Expected exactly one recording for {name}, found {len(sources)}")
            entries.append((name, suffix, sources[0].resolve()))
        plan.append((number, reference, entries))
    return plan


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recordings", type=Path, help="Folder containing the Lick subdirectories")
    parser.add_argument("--references", type=Path, default=Path("eval/data/jtc_check"))
    parser.add_argument("--output", type=Path, default=Path("eval/data/jtc_runs"))
    parser.add_argument("--model", choices=["auto", "yourmt3", "guitar_fl"], default="auto")
    parser.add_argument("--speed", type=float, choices=[0.75, 1.0])
    parser.add_argument(
        "--licks",
        nargs="+",
        default=list(DEFAULT_LICKS),
        help="Subset of lick numbers (1-20) to evaluate; defaults to 01 02 03 14",
    )
    args = parser.parse_args(argv)
    try:
        licks = normalize_licks(args.licks)
    except ValueError as exc:
        parser.error(str(exc))

    plan = preflight_licks(args.recordings, args.references, licks)

    label = f"{args.model}-{args.speed or 'default'}"
    folder = args.output / label
    folder.mkdir(parents=True, exist_ok=True)
    rows = {}
    for _number, reference, entries in plan:
        for name, suffix, source_path in entries:
            try:
                score = transcribe_file_to_score(
                    source_path,
                    backend=args.model,
                    skip_separation=bool(suffix),
                    slow_mo_factor=args.speed,
                )
            finally:
                release_transcriber_vram()
            (folder / f"{name}.score.json").write_text(
                score.model_dump_json(by_alias=True, exclude_none=True), encoding="utf-8"
            )
            result = compare(reference, lead_attacks(score))
            (folder / f"{name}.diff.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
            result.pop("differences")
            rows[name] = result
            print(name, f"F1 {result['f1']:.3f}", f"extra {result['extra']}", flush=True)
    summary = {"mean_f1": mean(r["f1"] for r in rows.values()), "recordings": rows}
    (folder / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Mean F1 {summary['mean_f1']:.3f}")


if __name__ == "__main__":
    main()
