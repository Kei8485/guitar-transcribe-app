"""Ground truth for JTC Sunny Lick 1 (1-3-5-7 Exercise), transcribed from the official PDF.

Each entry: (onset in quarter-note beats from bar 1 beat 1, MIDI pitch, string 1-6, fret).
Used to split transcription errors into: AI note detection vs. our rhythm grid vs. fret choice.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

from pipeline.score import RawNote

# fmt: off
LICK01_REF: list[tuple[float, int, int, int]] = [
    # Bar 1 Am9
    (0.0, 57, 4, 7), (0.5, 60, 3, 5), (1.0, 64, 2, 5), (1.5, 67, 2, 8),
    # Bar 2 Gm9 -> C7
    (4.0, 55, 4, 5), (4.5, 58, 4, 8), (5.0, 62, 3, 7), (5.5, 65, 2, 6),
    (6.0, 60, 3, 5), (6.5, 64, 2, 5), (7.0, 67, 2, 8), (7.5, 70, 1, 6),
    # Bar 3 Fmaj7
    (8.0, 53, 5, 8), (8.5, 57, 4, 7), (9.0, 60, 3, 5), (9.5, 64, 2, 5),
    # Bar 4 Bm7b5 -> E7
    (12.0, 47, 6, 7), (12.5, 50, 5, 5), (13.0, 53, 5, 8), (13.5, 57, 4, 7),
    (14.0, 52, 5, 7), (14.5, 56, 4, 6), (15.0, 59, 3, 4), (15.5, 62, 3, 7),
    # Bar 5 Am9 (same pitches as bar 1, 12th position)
    (16.0, 57, 5, 12), (16.5, 60, 5, 15), (17.0, 64, 4, 14), (17.5, 67, 3, 12),
    # Bar 6
    (20.0, 55, 6, 15), (20.5, 58, 5, 13), (21.0, 62, 4, 12), (21.5, 65, 4, 15),
    (22.0, 60, 5, 15), (22.5, 64, 4, 14), (23.0, 67, 3, 12), (23.5, 70, 3, 15),
    # Bar 7 Fmaj7
    (24.0, 65, 4, 15), (24.5, 69, 3, 14), (25.0, 72, 2, 13), (25.5, 76, 1, 12),
    # Bar 8 Bm7b5 -> E7
    (28.0, 59, 5, 14), (28.5, 62, 4, 12), (29.0, 65, 4, 15), (29.5, 69, 3, 14),
    (30.0, 64, 4, 14), (30.5, 68, 3, 13), (31.0, 71, 2, 12), (31.5, 74, 2, 15),
    # Bar 9 Am9
    (32.0, 57, 5, 12),
]
# fmt: on


@dataclass(slots=True)
class AlignResult:
    bpm: float
    offset_sec: float
    matched: int
    ref_count: int
    est_count: int

    @property
    def precision(self) -> float:
        return self.matched / self.est_count if self.est_count else 0.0

    @property
    def recall(self) -> float:
        return self.matched / self.ref_count if self.ref_count else 0.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if (p + r) else 0.0


def _count_matches(est: list[RawNote], bpm: float, offset: float, tol: float) -> int:
    beat_sec = 60.0 / bpm
    used: set[int] = set()
    matched = 0
    for beat, pitch, _s, _f in LICK01_REF:
        t_ref = offset + beat * beat_sec
        best_j, best_dt = -1, tol + 1.0
        for j, e in enumerate(est):
            if j in used or e.pitch != pitch:
                continue
            dt = abs(e.start_sec - t_ref)
            if dt <= tol and dt < best_dt:
                best_j, best_dt = j, dt
        if best_j >= 0:
            used.add(best_j)
            matched += 1
    return matched


def align_and_score(est: list[RawNote], *, tol: float = 0.08) -> AlignResult:
    """Fit the best constant tempo + offset (2 params) and count pitch+onset matches."""
    best = AlignResult(bpm=0.0, offset_sec=0.0, matched=-1, ref_count=len(LICK01_REF), est_count=len(est))
    first_onsets = sorted({round(n.start_sec, 3) for n in est})[:8]
    bpm = 95.0
    while bpm <= 125.0:
        for anchor in first_onsets:
            for shift in (-0.04, -0.02, 0.0, 0.02, 0.04):
                m = _count_matches(est, bpm, anchor + shift, tol)
                if m > best.matched:
                    best = AlignResult(bpm, anchor + shift, m, len(LICK01_REF), len(est))
        bpm = round(bpm + 0.25, 2)
    return best


def pitch_sequence_accuracy(est: list[RawNote]) -> float:
    """Order-only accuracy: 1 - edit_distance(ref_pitches, est_pitches) / len(ref)."""
    ref = [p for _b, p, _s, _f in LICK01_REF]
    hyp = [n.pitch for n in sorted(est, key=lambda n: (n.start_sec, n.pitch))]
    prev = list(range(len(hyp) + 1))
    for i in range(1, len(ref) + 1):
        cur = [i] + [0] * len(hyp)
        for j in range(1, len(hyp) + 1):
            cost = 0 if ref[i - 1] == hyp[j - 1] else 1
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
        prev = cur
    return max(0.0, 1.0 - prev[-1] / len(ref))


def score_tab_json(score_path: Path) -> dict[str, float]:
    """Compare a generated .score.json (Lead track) to the PDF: rhythm position, pitch, and fret."""
    data = json.loads(score_path.read_text(encoding="utf-8"))
    durations_q = {1: 4.0, 2: 2.0, 4: 1.0, 8: 0.5, 16: 0.25, 32: 0.125}
    beats_per_bar = data["timeSignature"][0] * 4.0 / data["timeSignature"][1]
    out: list[tuple[float, int, int, int]] = []
    for bar_idx, bar in enumerate(data["tracks"][0]["bars"]):
        pos = bar_idx * beats_per_bar
        for bt in bar["beats"]:
            d = durations_q[bt["duration"]]
            if bt.get("dotted"):
                d *= 1.5
            if bt.get("tuplet") == 3:
                d *= 2.0 / 3.0
            for n in bt.get("notes", []):
                out.append((round(pos, 3), n["pitch"], n["string"], n["fret"]))
            pos += d

    used: set[int] = set()
    rhythm_pitch_hits = 0
    fret_hits = 0
    for beat, pitch, s, f in LICK01_REF:
        for j, (b2, p2, s2, f2) in enumerate(out):
            if j in used or p2 != pitch or abs(b2 - beat) > 0.13:
                continue
            used.add(j)
            rhythm_pitch_hits += 1
            if (s2, f2) == (s, f):
                fret_hits += 1
            break
    n_ref = len(LICK01_REF)
    return {
        "notes_in_tab": float(len(out)),
        "right_pitch_on_right_beat": round(rhythm_pitch_hits / n_ref, 3),
        "same_string_and_fret_as_pdf": round(fret_hits / n_ref, 3),
    }
