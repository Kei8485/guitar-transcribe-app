from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

from pipeline.score import RawNote


@dataclass(frozen=True, slots=True)
class EvalMetrics:
    onset_precision: float
    onset_recall: float
    onset_f1: float
    onset_offset_f1: float
    ref_count: int
    est_count: int


def midi_to_hz(midi_pitch: float) -> float:
    return 440.0 * (2.0 ** ((midi_pitch - 69.0) / 12.0))


def _fallback_evaluate(
    ref_notes: list[RawNote],
    est_notes: list[RawNote],
    onset_tolerance: float,
) -> EvalMetrics:
    """Pure-Python onset-matching fallback when mir_eval is not installed (e.g., lightweight CI)."""
    used_est: set[int] = set()
    onset_matches = 0
    offset_matches = 0
    for r in ref_notes:
        best_idx = -1
        best_dt = onset_tolerance + 1.0
        for j, e in enumerate(est_notes):
            if j in used_est or e.pitch != r.pitch:
                continue
            dt = abs(e.start_sec - r.start_sec)
            if dt <= onset_tolerance and dt < best_dt:
                best_dt = dt
                best_idx = j
        if best_idx >= 0:
            used_est.add(best_idx)
            onset_matches += 1
            e = est_notes[best_idx]
            offset_tol = max(0.05, 0.2 * r.duration_sec)
            if abs(e.end_sec - r.end_sec) <= offset_tol:
                offset_matches += 1

    prec = onset_matches / len(est_notes) if est_notes else 0.0
    rec = onset_matches / len(ref_notes) if ref_notes else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

    off_prec = offset_matches / len(est_notes) if est_notes else 0.0
    off_rec = offset_matches / len(ref_notes) if ref_notes else 0.0
    off_f1 = (2 * off_prec * off_rec / (off_prec + off_rec)) if (off_prec + off_rec) > 0 else 0.0

    return EvalMetrics(
        onset_precision=round(prec, 4),
        onset_recall=round(rec, 4),
        onset_f1=round(f1, 4),
        onset_offset_f1=round(off_f1, 4),
        ref_count=len(ref_notes),
        est_count=len(est_notes),
    )


def evaluate_notes(
    ref_notes: list[RawNote],
    est_notes: list[RawNote],
    *,
    onset_tolerance: float = 0.05,
) -> EvalMetrics:
    """Compute Note Onset F1 and Onset+Offset F1 using mir_eval (standard MIREX metric)."""
    if not ref_notes or not est_notes:
        return EvalMetrics(
            onset_precision=0.0,
            onset_recall=0.0,
            onset_f1=0.0,
            onset_offset_f1=0.0,
            ref_count=len(ref_notes),
            est_count=len(est_notes),
        )

    try:
        import mir_eval
        import numpy as np
    except ImportError:
        return _fallback_evaluate(ref_notes, est_notes, onset_tolerance=onset_tolerance)

    ref_intervals = np.array(
        [[n.start_sec, max(n.start_sec + 1e-3, n.end_sec)] for n in ref_notes],
        dtype=float,
    )
    ref_pitches = np.array([midi_to_hz(n.pitch) for n in ref_notes], dtype=float)

    est_intervals = np.array(
        [[n.start_sec, max(n.start_sec + 1e-3, n.end_sec)] for n in est_notes],
        dtype=float,
    )
    est_pitches = np.array([midi_to_hz(n.pitch) for n in est_notes], dtype=float)

    scores = mir_eval.transcription.evaluate(
        ref_intervals,
        ref_pitches,
        est_intervals,
        est_pitches,
        onset_tolerance=onset_tolerance,
    )

    return EvalMetrics(
        onset_precision=round(float(scores["Precision_no_offset"]), 4),
        onset_recall=round(float(scores["Recall_no_offset"]), 4),
        onset_f1=round(float(scores["F-measure_no_offset"]), 4),
        onset_offset_f1=round(float(scores["F-measure"]), 4),
        ref_count=len(ref_notes),
        est_count=len(est_notes),
    )


def load_guitarset_jams(jams_path: Path) -> list[RawNote]:
    """Parse note_midi annotations from a GuitarSet .jams file (plain JSON)."""
    data = json.loads(jams_path.read_text(encoding="utf-8"))
    notes: list[RawNote] = []
    for ann in data.get("annotations", []):
        if ann.get("namespace") != "note_midi":
            continue
        for obs in ann.get("data", []):
            start = float(obs["time"])
            dur = max(0.01, float(obs["duration"]))
            pitch = int(round(float(obs["value"])))
            notes.append(
                RawNote(
                    pitch=pitch,
                    start_sec=start,
                    end_sec=start + dur,
                    confidence=1.0,
                )
            )
    notes.sort(key=lambda n: (n.start_sec, n.pitch))
    return notes


def load_midi_notes(midi_path: Path) -> list[RawNote]:
    """Load reference notes from a standard .mid/.midi file via pretty_midi."""
    import pretty_midi

    pm = pretty_midi.PrettyMIDI(str(midi_path))
    notes: list[RawNote] = []
    for inst in pm.instruments:
        if inst.is_drum:
            continue
        for n in inst.notes:
            notes.append(
                RawNote(
                    pitch=int(n.pitch),
                    start_sec=float(n.start),
                    end_sec=float(n.end),
                    confidence=min(1.0, max(0.0, float(n.velocity) / 127.0)),
                )
            )
    notes.sort(key=lambda n: (n.start_sec, n.pitch))
    return notes
