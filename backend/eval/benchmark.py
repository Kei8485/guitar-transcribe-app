from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import time

from eval.metrics import EvalMetrics, evaluate_notes, load_guitarset_jams, load_midi_notes
from pipeline.cleanup import cleanup_notes
from pipeline.score import RawNote
from pipeline.transcribe import TranscriberBackend, release_transcriber_vram, transcribe_audio


@dataclass(slots=True)
class ClipResult:
    clip_name: str
    backend: str
    raw_metrics: EvalMetrics
    cleaned_metrics: EvalMetrics
    elapsed_sec: float


def _load_reference(ref_path: Path) -> list[RawNote]:
    if ref_path.suffix.lower() == ".jams":
        return load_guitarset_jams(ref_path)
    return load_midi_notes(ref_path)


def discover_pairs(audio_dir: Path, ref_dir: Path, limit: int | None = None) -> list[tuple[Path, Path]]:
    """Match audio files (.wav/.mp3/.flac) with GuitarSet .jams or .mid reference files."""
    ref_map: dict[str, Path] = {}
    for ext in ("*.jams", "*.mid", "*.midi"):
        for p in sorted(ref_dir.rglob(ext)):
            ref_map[p.stem] = p

    pairs: list[tuple[Path, Path]] = []
    for ext in ("*.wav", "*.mp3", "*.flac"):
        for audio_p in sorted(audio_dir.rglob(ext)):
            stem = audio_p.stem
            # GuitarSet audio often ends with _mic or _hex_cln while .jams drops that suffix
            candidates = [
                stem,
                stem.removesuffix("_mic"),
                stem.removesuffix("_mix"),
                stem.removesuffix("_hex_cln"),
                stem.removesuffix("_hex"),
            ]
            for c in candidates:
                if c in ref_map:
                    pairs.append((audio_p, ref_map[c]))
                    break

    if limit is not None:
        return pairs[:limit]
    return pairs


def benchmark_backend(
    pairs: list[tuple[Path, Path]],
    backend: TranscriberBackend,
    *,
    onset_tolerance: float = 0.05,
) -> list[ClipResult]:
    results: list[ClipResult] = []
    for audio_p, ref_p in pairs:
        ref_notes = _load_reference(ref_p)
        t0 = time.perf_counter()
        raw_est = transcribe_audio(audio_p, backend=backend)
        elapsed = time.perf_counter() - t0
        cleaned_est = cleanup_notes(raw_est)

        raw_m = evaluate_notes(ref_notes, raw_est, onset_tolerance=onset_tolerance)
        clean_m = evaluate_notes(ref_notes, cleaned_est, onset_tolerance=onset_tolerance)
        results.append(
            ClipResult(
                clip_name=audio_p.stem,
                backend=backend,
                raw_metrics=raw_m,
                cleaned_metrics=clean_m,
                elapsed_sec=round(elapsed, 2),
            )
        )
    return results


def summarize_markdown(all_results: dict[str, list[ClipResult]]) -> str:
    lines = [
        "| Model | Clips | Raw Onset F1 | Cleaned Onset F1 | Cleaned Precision | Cleaned Recall | Onset+Offset F1 | Avg Time (s) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for backend, rows in all_results.items():
        if not rows:
            continue
        n = len(rows)
        raw_f1 = sum(r.raw_metrics.onset_f1 for r in rows) / n
        cln_f1 = sum(r.cleaned_metrics.onset_f1 for r in rows) / n
        cln_p = sum(r.cleaned_metrics.onset_precision for r in rows) / n
        cln_r = sum(r.cleaned_metrics.onset_recall for r in rows) / n
        off_f1 = sum(r.cleaned_metrics.onset_offset_f1 for r in rows) / n
        avg_t = sum(r.elapsed_sec for r in rows) / n
        lines.append(
            f"| `{backend}` | {n} | {raw_f1:.3f} | **{cln_f1:.3f}** | {cln_p:.3f} | {cln_r:.3f} | {off_f1:.3f} | {avg_t:.2f} |"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark guitar transcription backends using mir_eval")
    parser.add_argument("--audio-dir", type=Path, required=True, help="Directory with audio files")
    parser.add_argument("--ref-dir", type=Path, required=True, help="Directory with .jams or .mid ground truth")
    parser.add_argument(
        "--models",
        nargs="+",
        default=["basic_pitch", "guitar_gaps", "guitar_fl"],
        help="Backends to compare",
    )
    parser.add_argument("--limit", type=int, default=10, help="Max clips to evaluate (default: 10)")
    parser.add_argument("--tolerance", type=float, default=0.05, help="Onset tolerance in seconds (default: 0.05)")
    args = parser.parse_args()

    pairs = discover_pairs(args.audio_dir, args.ref_dir, limit=args.limit)
    if not pairs:
        raise SystemExit(f"No matched audio + reference pairs found in {args.audio_dir} / {args.ref_dir}")

    print(f"Found {len(pairs)} matched clip(s). Evaluating {args.models}...\n")
    all_results: dict[str, list[ClipResult]] = {}
    for model_name in args.models:
        print(f"--- Running {model_name} ---")
        try:
            rows = benchmark_backend(pairs, model_name, onset_tolerance=args.tolerance)
            all_results[model_name] = rows
            for r in rows:
                print(
                    f"  {r.clip_name}: raw_F1={r.raw_metrics.onset_f1:.3f} -> "
                    f"clean_F1={r.cleaned_metrics.onset_f1:.3f} "
                    f"(P={r.cleaned_metrics.onset_precision:.3f}, R={r.cleaned_metrics.onset_recall:.3f}, {r.elapsed_sec:.2f}s)"
                )
        finally:
            release_transcriber_vram()

    print("\n### Summary\n")
    print(summarize_markdown(all_results))


if __name__ == "__main__":
    main()
