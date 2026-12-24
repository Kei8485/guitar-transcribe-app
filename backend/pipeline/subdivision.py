from __future__ import annotations

from dataclasses import replace
from statistics import median

from pipeline.score import RawNote

_MIN_STRAIGHT_INTERVALS = 4
_MIN_SEXTUPLET_INTERVALS = 10

_STRAIGHT_MIN = 0.200
_STRAIGHT_MAX = 0.320
_STRAIGHT_MEDIAN_MIN = 0.225
_STRAIGHT_MEDIAN_MAX = 0.275

_SEXTUPLET_MIN = 0.140
_SEXTUPLET_MAX = 0.200
_SEXTUPLET_MEDIAN_MIN = 0.150
_SEXTUPLET_MEDIAN_MAX = 0.195

_MIN_MEDIAN_DROP = 0.050
_MAX_START_SHIFT_BEATS = 0.30
_MAX_END_ERROR_BEATS = 0.20
_MAX_NOTE_SHIFT_BEATS = 0.35
_EPS = 1e-9
_MIN_GAP_SEC = 1e-4
_CHORD_ONSET_TOLERANCE_SEC = 0.045


def _is_straight_interval(ioi_beats: float) -> bool:
    return (_STRAIGHT_MIN - _EPS) <= ioi_beats <= (_STRAIGHT_MAX + _EPS)


def _is_sextuplet_interval(ioi_beats: float) -> bool:
    return (_SEXTUPLET_MIN - _EPS) <= ioi_beats < (_SEXTUPLET_MAX - _EPS)


def _is_gradual_accelerando(iois: list[float], t: int) -> bool:
    window = iois[t - _MIN_STRAIGHT_INTERVALS : t + 2]
    return all(window[i] > window[i + 1] + _EPS for i in range(len(window) - 1))


def align_subdivision_runs(
    notes: list[RawNote],
    bpm: float,
    offset_sec: float,
) -> list[RawNote]:
    """Align contiguous straight-16th -> sextuplet transitions in sorted solo notes.

    Expects `notes` to be already time-warped and sorted by `start_sec`.
    Preserves all notes outside detected transitions and guarantees no crossing
    or dropped attacks.
    """
    n = len(notes)
    if bpm <= 0.0 or n < _MIN_STRAIGHT_INTERVALS + _MIN_SEXTUPLET_INTERVALS + 1:
        return [replace(note) for note in notes]

    sec_per_beat = 60.0 / bpm
    beats = [(note.start_sec - offset_sec) / sec_per_beat for note in notes]
    iois = [beats[i + 1] - beats[i] for i in range(n - 1)]

    result = [replace(note) for note in notes]
    min_start_idx = 0
    t = _MIN_STRAIGHT_INTERVALS

    while t <= n - 1 - _MIN_SEXTUPLET_INTERVALS:
        # Transition index `t` must sit directly between a straight-16th interval
        # and a sextuplet interval.
        if not (_is_straight_interval(iois[t - 1]) and _is_sextuplet_interval(iois[t])):
            t += 1
            continue

        # Extend contiguous straight-16th run backwards from `t`.
        s = t - 1
        while s > min_start_idx and _is_straight_interval(iois[s - 1]):
            s -= 1

        # Extend contiguous sextuplet run forwards from `t`.
        e = t + 1
        while e < n - 1 and _is_sextuplet_interval(iois[e]):
            e += 1

        n_straight = t - s
        n_sext = e - t
        if n_straight < _MIN_STRAIGHT_INTERVALS or n_sext < _MIN_SEXTUPLET_INTERVALS:
            t = e
            continue

        straight_med = median(iois[s:t])
        sext_med = median(iois[t:e])
        if not (
            (_STRAIGHT_MEDIAN_MIN - _EPS) <= straight_med <= (_STRAIGHT_MEDIAN_MAX + _EPS)
            and (_SEXTUPLET_MEDIAN_MIN - _EPS) <= sext_med <= (_SEXTUPLET_MEDIAN_MAX + _EPS)
            and (straight_med - sext_med) >= (_MIN_MEDIAN_DROP - _EPS)
        ):
            t = e
            continue

        if _is_gradual_accelerando(iois, t):
            t = e
            continue

        # Fit sextuplet start to the closest whole beat.
        target_start = float(round(beats[t]))
        if abs(target_start - beats[t]) > _MAX_START_SHIFT_BEATS + _EPS:
            t = e
            continue

        fitted_end = target_start + (n_sext / 6.0)
        if abs(fitted_end - beats[e]) > _MAX_END_ERROR_BEATS + _EPS:
            t = e
            continue

        # Reject if either run boundary is within the chord onset tolerance of an outside neighbor
        # (would split a simultaneous or strummed chord).
        if (
            s > 0
            and (notes[s].start_sec - notes[s - 1].start_sec) <= _CHORD_ONSET_TOLERANCE_SEC + _EPS
        ):
            t = e
            continue
        if (
            e < n - 1
            and (notes[e + 1].start_sec - notes[e].start_sec) <= _CHORD_ONSET_TOLERANCE_SEC + _EPS
        ):
            t = e
            continue

        # Compute candidate timestamps for [s, e] and verify displacement cap and boundaries.
        fitted_starts_sec: list[float] = []
        exceeded_shift = False
        for idx in range(s, e + 1):
            if idx <= t:
                beat_pos = target_start - (t - idx) * 0.25
            else:
                beat_pos = target_start + (idx - t) / 6.0
            if abs(beat_pos - beats[idx]) > _MAX_NOTE_SHIFT_BEATS + _EPS:
                exceeded_shift = True
                break
            fitted_starts_sec.append(offset_sec + beat_pos * sec_per_beat)

        if exceeded_shift or fitted_starts_sec[0] < 0.0:
            t = e
            continue
        if (
            s > 0
            and fitted_starts_sec[0]
            <= result[s - 1].start_sec + _CHORD_ONSET_TOLERANCE_SEC + _EPS
        ):
            t = e
            continue
        if (
            e < n - 1
            and fitted_starts_sec[-1]
            >= result[e + 1].start_sec - _CHORD_ONSET_TOLERANCE_SEC - _EPS
        ):
            t = e
            continue

        # Apply alignment while preserving each note's original duration.
        for offset, idx in enumerate(range(s, e + 1)):
            orig = notes[idx]
            new_start = fitted_starts_sec[offset]
            new_end = max(new_start + _MIN_GAP_SEC, new_start + orig.duration_sec)
            result[idx] = RawNote(
                pitch=orig.pitch,
                start_sec=new_start,
                end_sec=new_end,
                confidence=orig.confidence,
            )

        min_start_idx = e + 1
        t = e + 1 + _MIN_STRAIGHT_INTERVALS

    return result
