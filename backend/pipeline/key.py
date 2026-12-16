from __future__ import annotations

import math

from pipeline.score import KeyInfo, RawNote, ScaleType

NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]

# Krumhansl-Schmuckler pitch-class key profiles
MAJOR_PROFILE = [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88]
MINOR_PROFILE = [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17]

SCALE_INTERVALS: dict[ScaleType, set[int]] = {
    "major": {0, 2, 4, 5, 7, 9, 11},
    "minor": {0, 2, 3, 5, 7, 8, 10},
    "majorPent": {0, 2, 4, 7, 9},
    "minorPent": {0, 3, 5, 7, 10},
    "blues": {0, 3, 5, 6, 7, 10},
}


def _pearson(x: list[float], y: list[float]) -> float:
    n = len(x)
    mx = sum(x) / n
    my = sum(y) / n
    num = sum((a - mx) * (b - my) for a, b in zip(x, y, strict=True))
    den_x = math.sqrt(sum((a - mx) ** 2 for a in x))
    den_y = math.sqrt(sum((b - my) ** 2 for b in y))
    if den_x == 0 or den_y == 0:
        return 0.0
    return num / (den_x * den_y)


def detect_key(notes: list[RawNote]) -> KeyInfo | None:
    """Detect musical key & best-fitting guitar scale (major/minor/pentatonic/blues)."""
    if len(notes) < 4:
        return None

    hist = [0.0] * 12
    for n in notes:
        weight = max(0.05, n.duration_sec) * (0.5 + 0.5 * n.confidence)
        hist[n.pitch % 12] += weight

    total_weight = sum(hist)
    if total_weight <= 0:
        return None

    best_tonic = 0
    best_mode: ScaleType = "minor"
    best_corr = -1.0

    for root in range(12):
        rotated = [hist[(root + i) % 12] for i in range(12)]
        maj_c = _pearson(rotated, MAJOR_PROFILE)
        min_c = _pearson(rotated, MINOR_PROFILE)
        if maj_c > best_corr:
            best_corr = maj_c
            best_tonic = root
            best_mode = "major"
        if min_c > best_corr:
            best_corr = min_c
            best_tonic = root
            best_mode = "minor"

    confidence = round(max(0.0, min(1.0, (best_corr + 1.0) / 2.0)), 3)
    if confidence < 0.55:
        return None

    # Refine to pentatonic or blues if >= 85% of duration stays inside those intervals
    rel_hist = [hist[(best_tonic + i) % 12] for i in range(12)]

    def coverage(scale: ScaleType) -> float:
        allowed = SCALE_INTERVALS[scale]
        return sum(rel_hist[i] for i in allowed) / total_weight

    if best_mode == "minor":
        pent_cov = coverage("minorPent")
        blues_cov = coverage("blues")
        if pent_cov >= 0.88:
            best_mode = "minorPent"
        elif blues_cov >= 0.88 and rel_hist[6] > 0:
            best_mode = "blues"
    elif best_mode == "major":
        if coverage("majorPent") >= 0.90:
            best_mode = "majorPent"

    return KeyInfo(tonic=NOTE_NAMES[best_tonic], scale=best_mode, confidence=confidence)
