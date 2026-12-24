"""Compare Lead attacks to a private, standard-tuning reference in quarter beats."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from pydantic import BaseModel, Field, TypeAdapter

from pipeline.score import Score


class Attack(BaseModel):
    beat: float = Field(ge=0, allow_inf_nan=False)
    string: int = Field(ge=1, le=6)
    fret: int = Field(ge=0, le=24)
    bend: int = Field(default=0, ge=0)  # Peak displacement in quarter tones
    pitch: int | None = Field(default=None, ge=0, le=127)

    @property
    def midi(self) -> int:
        if self.pitch is not None:
            return self.pitch
        return (64, 59, 55, 50, 45, 40)[self.string - 1] + self.fret


def lead_attacks(score: Score) -> list[Attack]:
    lead = next(track for track in score.tracks if track.name == "Lead")
    num, den = score.time_signature
    attacks = []
    for i, bar in enumerate(lead.bars):
        pos = i * num * 4 / den
        for beat in bar.beats:
            for note in beat.notes:
                if not note.tie:
                    attacks.append(
                        Attack(
                            beat=pos,
                            pitch=note.pitch,
                            string=note.string,
                            fret=note.fret,
                            bend=note.bend or 0,
                        )
                    )
            pos += 4 / beat.duration * (1.5 if beat.dotted else 1) * (2 / 3 if beat.tuplet else 1)
    return attacks


def compare(reference: list[Attack], predicted: list[Attack], tolerance: float = 0.06) -> dict:
    """One-to-one matching without fitting a tempo, bar shift or fret anchor to the answer."""
    if not reference or not 0 <= tolerance < float("inf"):
        raise ValueError("Expected reference attacks and a finite nonnegative tolerance")
    # For a fixed pitch and tolerance, earliest feasible pairing maximizes the hit count.
    # Prefer the correct fingering for simultaneous unisons.
    remaining = sorted(predicted, key=lambda a: a.beat)
    hits = exact = bends = 0
    differences = []
    for ref in sorted(reference, key=lambda a: a.beat):
        candidates = [
            a
            for a in remaining
            if a.midi == ref.midi and abs(a.beat - ref.beat) <= tolerance + 1e-9
        ]
        actual = min(candidates, key=lambda a: (a.beat, a.string != ref.string), default=None)
        if actual is not None:
            remaining.remove(actual)
            hits += 1
            exact += (ref.string, ref.fret) == (actual.string, actual.fret)
            bends += ref.bend > 0 and actual.bend == ref.bend
        if actual is None or (ref.string, ref.fret, ref.bend) != (
            actual.string,
            actual.fret,
            actual.bend,
        ):
            differences.append(
                {"expected": ref.model_dump(), "actual": actual.model_dump() if actual else None}
            )
    differences.extend({"expected": None, "actual": a.model_dump()} for a in remaining)
    n, m = len(reference), len(predicted)
    return {
        "reference": n,
        "attacks": m,
        "matches": hits,
        "missed": n - hits,
        "extra": m - hits,
        "precision": hits / m if m else 0,
        "recall": hits / n,
        "f1": 2 * hits / (n + m),
        "exact_fingering": exact,
        "fingering_f1": 2 * exact / (n + m),
        "expected_bends": sum(a.bend > 0 for a in reference),
        "predicted_bends": sum(a.bend > 0 for a in predicted),
        "matched_bends": bends,
        "differences": differences,
    }


def read_reference(path: Path) -> list[Attack]:
    return TypeAdapter(list[Attack]).validate_json(path.read_bytes())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("score", type=Path)
    parser.add_argument("--tolerance", type=float, default=0.06)
    args = parser.parse_args()
    score = Score.model_validate_json(args.score.read_bytes())
    print(
        json.dumps(
            compare(read_reference(args.reference), lead_attacks(score), args.tolerance), indent=2
        )
    )
