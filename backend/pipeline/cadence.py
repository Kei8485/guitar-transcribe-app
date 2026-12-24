from __future__ import annotations

from dataclasses import dataclass
import math
from statistics import median

from pipeline.score import RawNote

_BEAT_ZERO_TOLERANCE_BEATS = 0.1
_MIN_LEADING_SILENCE_BEATS = 0.4
_MIN_FINAL_RESOLUTION_BEATS = 1.75
_RUN_INTERVALS = 4
_MIN_TOTAL_SIXTEENTH_INTERVALS = 8
_MIN_SIXTEENTH_IOI_RATIO = 0.5
_MAX_SPAN_BEATS = 32
_SIXTEENTH_RATIO_MIN = 0.75
_SIXTEENTH_RATIO_MAX = 1.25
_MAX_RUN_SPREAD_RATIO = 1.5
_MAX_OPEN_CLOSE_DRIFT = 0.06
_MAX_SIXTEENTH_REL_MAD = 0.08
_MAX_BPM_DIFF_RATIO = 0.05
_MAX_DERIVED_EST_DIFF_RATIO = 0.025
_MAX_WHOLE_BEAT_ERROR = 0.15
_MAX_GRID_MEDIAN_ERR = 0.18
_MIN_GRID_INLIER_RATIO = 0.75
_GRID_INLIER_TOL_SIXTEENTHS = 0.25

_LAGGING_MIN_EVENTS = 17
_LAGGING_MIN_OFFSET_SIXTEENTHS = 0.35
_LAGGING_MAX_OFFSET_SIXTEENTHS = 1.0
_LAGGING_MIN_FIRST_DUR_SIXTEENTHS = 0.70
_LAGGING_OPEN_WINDOW = 24
_LAGGING_OPEN_INLIER_TOL = 0.25
_LAGGING_MIN_OPEN_INLIER_RATIO = 0.75
_LAGGING_SPAN_LEN = 8
_LAGGING_SPAN_INLIER_TOL = 0.30
_LAGGING_MIN_SPANS = 4
_LAGGING_MAX_BPM_DIFF_RATIO = 0.06
_LAGGING_GRID_EVENTS = 16
_LAGGING_ERR_IMPROVEMENT_FACTOR = 0.75


@dataclass(slots=True)
class _OnsetEvent:
    start_sec: float
    end_sec: float

    @property
    def duration_sec(self) -> float:
        return max(0.0, self.end_sec - self.start_sec)


def _group_onsets(notes: list[RawNote], merge_window_sec: float) -> list[_OnsetEvent]:
    ordered = sorted(notes, key=lambda n: (n.start_sec, n.pitch))
    events: list[_OnsetEvent] = []
    for note in ordered:
        if not events or (note.start_sec - events[-1].start_sec) > merge_window_sec:
            events.append(_OnsetEvent(start_sec=float(note.start_sec), end_sec=float(note.end_sec)))
        else:
            if note.end_sec > events[-1].end_sec:
                events[-1].end_sec = float(note.end_sec)
    return events


def _is_regular_sixteenth_run(intervals: list[float], sixteenth_sec: float) -> bool:
    if len(intervals) < _RUN_INTERVALS:
        return False
    lo = sixteenth_sec * _SIXTEENTH_RATIO_MIN
    hi = sixteenth_sec * _SIXTEENTH_RATIO_MAX
    if any(dt < lo or dt > hi for dt in intervals):
        return False
    min_dt = min(intervals)
    max_dt = max(intervals)
    return min_dt > 0.0 and (max_dt / min_dt) <= _MAX_RUN_SPREAD_RATIO


def _grid_median_error(events: list[_OnsetEvent], bpm: float, offset_sec: float) -> float:
    step = (60.0 / bpm) / 4.0
    return median(
        abs(((e.start_sec - offset_sec) / step) - round((e.start_sec - offset_sec) / step))
        for e in events
    )


def _refine_lagging_opening_pulse(
    events: list[_OnsetEvent],
    bpm: float,
    offset_sec: float,
) -> tuple[float, float]:
    """Recover tempo and beat-zero when offset lags slightly behind a steady 16th opening."""
    if len(events) < _LAGGING_MIN_EVENTS:
        return bpm, offset_sec

    beat_sec = 60.0 / bpm
    sixteenth_sec = beat_sec / 4.0
    first_onset = events[0].start_sec
    lag = offset_sec - first_onset
    if lag < (_LAGGING_MIN_OFFSET_SIXTEENTHS * sixteenth_sec) or lag > (_LAGGING_MAX_OFFSET_SIXTEENTHS * sixteenth_sec):
        return bpm, offset_sec

    if events[0].duration_sec < (_LAGGING_MIN_FIRST_DUR_SIXTEENTHS * sixteenth_sec):
        return bpm, offset_sec

    gaps = [events[i + 1].start_sec - events[i].start_sec for i in range(len(events) - 1)]
    open_n = min(_LAGGING_OPEN_WINDOW, len(gaps))
    open_gaps = gaps[:open_n]
    med_o = median(open_gaps)
    if med_o < (_SIXTEENTH_RATIO_MIN * sixteenth_sec) or med_o > (_SIXTEENTH_RATIO_MAX * sixteenth_sec):
        return bpm, offset_sec

    inliers = sum(1 for g in open_gaps if abs(g - med_o) <= (_LAGGING_OPEN_INLIER_TOL * med_o))
    if (inliers / open_n) < _LAGGING_MIN_OPEN_INLIER_RATIO:
        return bpm, offset_sec

    open_spans: list[float] = []
    for i in range(min(_LAGGING_OPEN_WINDOW, len(events) - _LAGGING_SPAN_LEN)):
        if all(abs(gaps[i + j] - med_o) <= (_LAGGING_SPAN_INLIER_TOL * med_o) for j in range(_LAGGING_SPAN_LEN)):
            open_spans.append((events[i + _LAGGING_SPAN_LEN].start_sec - events[i].start_sec) / float(_LAGGING_SPAN_LEN))
    if len(open_spans) < _LAGGING_MIN_SPANS:
        return bpm, offset_sec

    span_step = median(open_spans)
    if span_step <= 0.0:
        return bpm, offset_sec

    derived_bpm = 60.0 / (span_step * 4.0)
    if abs(derived_bpm - bpm) / bpm > _LAGGING_MAX_BPM_DIFF_RATIO:
        return bpm, offset_sec

    opening_events = events[:_LAGGING_GRID_EVENTS]
    err_old = _grid_median_error(opening_events, bpm, offset_sec)
    err_new = _grid_median_error(opening_events, derived_bpm, first_onset)
    if not (err_new < err_old * _LAGGING_ERR_IMPROVEMENT_FACTOR):
        return bpm, offset_sec

    return float(derived_bpm), float(first_onset)


def _refine_opening_rest(
    events: list[_OnsetEvent],
    bpm: float,
    offset_sec: float,
) -> tuple[float, float]:
    beat_sec = 60.0 / bpm
    sixteenth_sec = beat_sec / 4.0
    first_onset = events[0].start_sec
    last_event = events[-1]

    # Require first attack within 0.1 beat of existing beat zero, no existing pickup,
    # and enough leading silence (>= 0.4 beat) to justify inferring an opening rest.
    if abs(first_onset - offset_sec) > (_BEAT_ZERO_TOLERANCE_BEATS * beat_sec):
        return bpm, offset_sec
    if offset_sec < -(_BEAT_ZERO_TOLERANCE_BEATS * beat_sec):
        return bpm, offset_sec
    if first_onset < (_MIN_LEADING_SILENCE_BEATS * beat_sec):
        return bpm, offset_sec

    # Require a clearly isolated long final resolution (>= 1.75 beats).
    if last_event.duration_sec < (_MIN_FINAL_RESOLUTION_BEATS * beat_sec):
        return bpm, offset_sec

    iois = [events[i + 1].start_sec - events[i].start_sec for i in range(len(events) - 1)]
    opening_iois = iois[:_RUN_INTERVALS]
    closing_iois = iois[-_RUN_INTERVALS:]

    if not _is_regular_sixteenth_run(opening_iois, sixteenth_sec):
        return bpm, offset_sec
    if not _is_regular_sixteenth_run(closing_iois, sixteenth_sec):
        return bpm, offset_sec

    # Reject clips with tempo drift between opening and closing runs.
    med_open = median(opening_iois)
    med_close = median(closing_iois)
    if abs(med_open - med_close) / min(med_open, med_close) > _MAX_OPEN_CLOSE_DRIFT:
        return bpm, offset_sec

    lo = sixteenth_sec * _SIXTEENTH_RATIO_MIN
    hi = sixteenth_sec * _SIXTEENTH_RATIO_MAX
    sixteenth_iois = [dt for dt in iois if lo <= dt <= hi]
    if (
        len(sixteenth_iois) < _MIN_TOTAL_SIXTEENTH_INTERVALS
        or (len(sixteenth_iois) / len(iois)) < _MIN_SIXTEENTH_IOI_RATIO
    ):
        return bpm, offset_sec

    med_16th = median(sixteenth_iois)
    if med_16th <= 0.0:
        return bpm, offset_sec

    rel_mad = median(abs(dt - med_16th) for dt in sixteenth_iois) / med_16th
    if rel_mad > _MAX_SIXTEENTH_REL_MAD:
        return bpm, offset_sec

    pulse_16th = (med_open + med_close + med_16th) / 3.0
    est_beat_sec = 4.0 * pulse_16th
    est_bpm = 60.0 / est_beat_sec
    if abs(est_bpm - bpm) / bpm > _MAX_BPM_DIFF_RATIO:
        return bpm, offset_sec

    span_sec = last_event.start_sec - first_onset
    if span_sec <= 0.0:
        return bpm, offset_sec

    raw_beats = span_sec / est_beat_sec
    whole_beats = round(raw_beats)
    if whole_beats < 2 or whole_beats > _MAX_SPAN_BEATS:
        return bpm, offset_sec
    if abs(raw_beats - whole_beats) > _MAX_WHOLE_BEAT_ERROR:
        return bpm, offset_sec

    # Ordinary on-beat opening (span is a whole multiple of 4 beats): leave untouched.
    rem = whole_beats % 4
    if rem == 0:
        return bpm, offset_sec

    rest_beats = 4 - rem  # 1, 2, or 3 beats of opening rest
    derived_beat_sec = span_sec / whole_beats
    derived_bpm = 60.0 / derived_beat_sec

    if abs(derived_bpm - bpm) / bpm > _MAX_BPM_DIFF_RATIO:
        return bpm, offset_sec
    if abs(derived_bpm - est_bpm) / est_bpm > _MAX_DERIVED_EST_DIFF_RATIO:
        return bpm, offset_sec
    if last_event.duration_sec < (_MIN_FINAL_RESOLUTION_BEATS * derived_beat_sec):
        return bpm, offset_sec

    # Verify 16th-grid alignment on the opening and closing boundary runs so
    # expressive mid-phrase rubato does not defeat a clean cadence.
    derived_16th = derived_beat_sec / 4.0
    boundary_count = _RUN_INTERVALS + 1
    boundary_events = events[:boundary_count] + events[max(boundary_count, len(events) - boundary_count) :]
    grid_errors = [
        abs(((e.start_sec - first_onset) / derived_16th) - round((e.start_sec - first_onset) / derived_16th))
        for e in boundary_events
    ]
    inliers = sum(1 for err in grid_errors if err <= _GRID_INLIER_TOL_SIXTEENTHS)
    if median(grid_errors) > _MAX_GRID_MEDIAN_ERR or (inliers / len(boundary_events)) < _MIN_GRID_INLIER_RATIO:
        return bpm, offset_sec

    new_offset = first_onset - (rest_beats * derived_beat_sec)
    return float(derived_bpm), float(new_offset)


def refine_cadence(
    notes: list[RawNote],
    bpm: float,
    offset_sec: float,
) -> tuple[float, float]:
    """Conservatively refine tempo and beat-zero offset for solo 4/4 recordings.

    Intended as a fallback for cleaned, sustain-merged auto-tempo recordings where
    either:
    - beat zero was anchored on the first attack, opening and closing runs are fast
      regular 16ths, and the phrase resolves onto a clearly isolated long final note
      (>= 1.75 beats) that lands on a downbeat after 1-3 beats of opening rest, or
    - beat zero lags slightly behind a steady opening 16th-note run (0.35-1.0 16th)
      with a slightly drifted tempo.

    Returns ``(bpm, offset_sec)`` unchanged whenever evidence is weak or ambiguous.
    """
    if not notes or not math.isfinite(bpm) or not math.isfinite(offset_sec) or bpm <= 0.0:
        return bpm, offset_sec

    beat_sec = 60.0 / bpm
    sixteenth_sec = beat_sec / 4.0
    merge_window_sec = min(0.03, sixteenth_sec * 0.25)
    events = _group_onsets(notes, merge_window_sec=merge_window_sec)

    if len(events) < (_RUN_INTERVALS * 2 + 1):
        return bpm, offset_sec

    refined_bpm, refined_offset = _refine_opening_rest(events, bpm, offset_sec)
    if (refined_bpm, refined_offset) != (bpm, offset_sec):
        return refined_bpm, refined_offset

    if offset_sec > events[0].start_sec:
        return _refine_lagging_opening_pulse(events, bpm, offset_sec)

    return bpm, offset_sec
