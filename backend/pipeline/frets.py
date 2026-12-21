from __future__ import annotations

from itertools import product
from typing import Literal, Protocol

from pipeline.score import Bar, Note, RawNote

FretMode = Literal["adaptive", "legato", "beginner", "position_lock"]

COMMON_TUNINGS: list[tuple[str, list[int]]] = [
    ("Standard (E A D G B E)", [40, 45, 50, 55, 59, 64]),
    ("Drop D (D A D G B E)", [38, 45, 50, 55, 59, 64]),
    ("Eb Standard (Eb Ab Db Gb Bb Eb)", [39, 44, 49, 54, 58, 63]),
    ("D Standard (D G C F A D)", [38, 43, 48, 53, 57, 62]),
    ("Drop C (C G C F A D)", [36, 43, 48, 53, 57, 62]),
]


class FretAssigner(Protocol):
    def assign(self, bars: list[Bar], tuning: list[int], capo: int = 0) -> list[Bar]: ...


def detect_tuning(notes: list[RawNote], capo: int = 0) -> tuple[str, list[int]]:
    """Best-effort tuning detection based on lowest reliable pitch and open-string fit."""
    if not notes:
        return COMMON_TUNINGS[0]

    reliable = [n for n in notes if n.confidence >= 0.35] or notes
    std_low = COMMON_TUNINGS[0][1][0] + capo
    below_std = [n for n in reliable if n.pitch < std_low and n.duration_sec >= 0.10]

    # Only leave Standard E if a substantial share of sustained notes (>= 8% and >= 0.5s total) are below E2
    if not below_std or (len(below_std) / len(reliable)) < 0.08 or sum(n.duration_sec for n in below_std) < 0.50:
        return COMMON_TUNINGS[0][0], list(COMMON_TUNINGS[0][1])

    sorted_pitches = sorted(n.pitch for n in below_std)
    low_anchor = sorted_pitches[len(sorted_pitches) // 10]

    best_name, best_tuning = COMMON_TUNINGS[0]
    best_score = float("-inf")

    for name, tuning in COMMON_TUNINGS:
        lowest_open = tuning[0] + capo
        if low_anchor < lowest_open:
            score = -1000.0 - (lowest_open - low_anchor) * 20.0
        else:
            open_set = {p + capo for p in tuning}
            open_hits = sum(1 for n in reliable if n.pitch in open_set)
            score = open_hits * 1.5 - (40 - tuning[0]) * 0.5

        if score > best_score:
            best_score = score
            best_name, best_tuning = name, tuning

    return best_name, list(best_tuning)


def _candidate_positions(
    pitch: int, tuning: list[int], capo: int = 0, max_fret: int = 24
) -> list[tuple[int, int]]:
    """Return all valid (string 1..6, fret 0..24) pairs for `pitch`."""
    candidates: list[tuple[int, int]] = []
    for string_num in range(1, 7):
        open_midi = tuning[6 - string_num] + capo
        fret = pitch - open_midi
        if 0 <= fret <= max_fret:
            candidates.append((string_num, fret))
    return candidates


def _chord_candidates(
    pitches: list[int], tuning: list[int], capo: int = 0, max_fret: int = 24
) -> list[tuple[tuple[int, int], ...]]:
    """Return playable string-distinct chord fingerings for a simultaneous set of pitches."""
    per_note = [_candidate_positions(p, tuning, capo, max_fret=max_fret) for p in pitches]
    if any(not c for c in per_note):
        return []

    if len(pitches) == 1:
        return [((s, f),) for s, f in per_note[0]]

    valid: list[tuple[tuple[int, int], ...]] = []
    for combo in product(*per_note):
        strings = [s for s, _ in combo]
        if len(set(strings)) != len(strings):
            continue
        frets = [f for _, f in combo if f > 0]
        if frets and (max(frets) - min(frets)) > 4:
            continue
        valid.append(combo)

    if valid:
        # Cap combinations for speed, keeping lowest-span options
        valid.sort(key=lambda c: (max((f for _, f in c), default=0) - min((f for _, f in c if f > 0), default=0)))
        return valid[:24]

    # Relaxed fallback if strict 4-fret span fails (e.g. wide chord or noisy overlap)
    relaxed: list[tuple[tuple[int, int], ...]] = []
    for combo in product(*per_note):
        strings = [s for s, _ in combo]
        if len(set(strings)) == len(strings):
            relaxed.append(combo)
            if len(relaxed) >= 16:
                break
    return relaxed


def _fingering_center(combo: tuple[tuple[int, int], ...]) -> float:
    fretted = [f for _, f in combo if f > 0]
    if not fretted:
        return 0.0
    return sum(fretted) / len(fretted)


def _local_cost(
    combo: tuple[tuple[int, int], ...],
    *,
    prefer_closed_position: bool = True,
    mode: FretMode = "adaptive",
    anchor_fret: int | None = None,
) -> float:
    frets = [f for _, f in combo]
    fretted = [f for f in frets if f > 0]
    span = (max(fretted) - min(fretted)) if len(fretted) >= 2 else 0

    if mode == "beginner" or not prefer_closed_position:
        open_pen = 0.0
        zone_pen = (sum(fretted) / len(fretted)) * (0.12 if mode == "beginner" else 0.06) if fretted else 0.0
    elif mode == "position_lock" and anchor_fret is not None:
        open_pen = sum(1.8 for f in frets if f == 0)
        hi = anchor_fret + 4
        zone_pen = (
            sum((anchor_fret - f) * 1.1 for f in fretted if f < anchor_fret)
            + sum((f - hi) * 1.1 for f in fretted if f > hi)
        ) / max(1, len(fretted))
    else:
        # adaptive / legato: avoid open-string teleports and 1-3 cowboy frets on Lead,
        # with ZERO penalty against upper-neck positions (frets >= 4)
        open_pen = sum(1.8 for f in frets if f == 0)
        zone_pen = sum((4 - f) * 0.14 for f in fretted if f < 4) / max(1, len(fretted))

    # Gentle preference against extreme frets > 19 when lower options exist
    high_fret_pen = sum(max(0, f - 19) * 0.35 for f in fretted)
    # Discourage high frets on thick wound strings (E/A > 12, D > 14) when thinner strings exist
    wound_pen = 0.0
    for s, f in combo:
        if s == 6 and f > 12:
            wound_pen += (f - 12) * 0.9
        elif s == 5 and f > 12:
            wound_pen += (f - 12) * 0.7
        elif s == 4 and f > 14:
            wound_pen += (f - 14) * 0.5
    return span * 1.5 + open_pen + zone_pen + high_fret_pen + wound_pen


class DpFretAssigner:
    """Viterbi / Dynamic Programming solver for ergonomic guitar string/fret assignment."""

    def __init__(
        self,
        *,
        prefer_closed_position: bool = True,
        mode: FretMode = "adaptive",
        anchor_fret: int | None = None,
        bar_anchors: dict[int, int] | None = None,
    ) -> None:
        self.prefer_closed_position = prefer_closed_position
        self.mode: FretMode = mode
        self.anchor_fret = anchor_fret
        self.bar_anchors = bar_anchors

    def assign(
        self,
        bars: list[Bar],
        tuning: list[int],
        capo: int = 0,
        *,
        prefer_closed_position: bool | None = None,
        mode: FretMode | None = None,
        anchor_fret: int | None = None,
        bar_anchors: dict[int, int] | None = None,
    ) -> list[Bar]:
        closed_pos = self.prefer_closed_position if prefer_closed_position is None else prefer_closed_position
        active_mode = self.mode if mode is None else mode
        lock_fret = self.anchor_fret if anchor_fret is None else anchor_fret
        per_bar_anchors = self.bar_anchors if bar_anchors is None else bar_anchors
        beat_refs: list[tuple[int, int, list[Note]]] = []
        beat_options: list[list[tuple[tuple[int, int], ...]]] = []

        for b_idx, bar in enumerate(bars):
            for bt_idx, beat in enumerate(bar.beats):
                if beat.rest or not beat.notes:
                    continue
                pitches = [n.pitch for n in beat.notes]
                opts = _chord_candidates(pitches, tuning, capo)
                if not opts:
                    # Drop unplayable notes or same-string collisions (keep highest confidence)
                    playable_notes = [
                        n for n in sorted(beat.notes, key=lambda x: -x.confidence)
                        if _candidate_positions(n.pitch, tuning, capo)
                    ]
                    chosen_notes: list[Note] = []
                    for note in playable_notes:
                        trial = [*chosen_notes, note]
                        if _chord_candidates([n.pitch for n in trial], tuning, capo):
                            chosen_notes = trial
                    beat.notes = chosen_notes
                    if not beat.notes:
                        beat.rest = True
                        continue
                    opts = _chord_candidates([n.pitch for n in beat.notes], tuning, capo)
                    if not opts:
                        beat.rest = True
                        beat.notes = []
                        continue
                beat_refs.append((b_idx, bt_idx, beat.notes))
                beat_options.append(opts)

        if not beat_refs:
            return bars

        def _step_mode_and_anchor(step_idx: int) -> tuple[FretMode, int | None]:
            bar_i = beat_refs[step_idx][0]
            if per_bar_anchors and bar_i in per_bar_anchors:
                return "position_lock", per_bar_anchors[bar_i]
            return active_mode, lock_fret

        # Forward DP pass
        m0, a0 = _step_mode_and_anchor(0)
        dp_costs: list[list[float]] = [
            [
                _local_cost(c, prefer_closed_position=closed_pos, mode=m0, anchor_fret=a0)
                for c in beat_options[0]
            ]
        ]
        backptr: list[list[int]] = [[-1] * len(beat_options[0])]

        for t in range(1, len(beat_options)):
            prev_opts = beat_options[t - 1]
            curr_opts = beat_options[t]
            step_mode, step_anchor = _step_mode_and_anchor(t)
            _, prev_anchor = _step_mode_and_anchor(t - 1)
            anchor_changed = step_anchor is not None and prev_anchor is not None and step_anchor != prev_anchor
            curr_notes = beat_refs[t][2]
            prev_notes = beat_refs[t - 1][2]
            prev_pitch_idx = {n.pitch: idx for idx, n in enumerate(prev_notes)}
            tied_pairs = [
                (c_n_idx, prev_pitch_idx[n.pitch])
                for c_n_idx, n in enumerate(curr_notes)
                if n.tie and n.pitch in prev_pitch_idx
            ]
            all_notes_tied = bool(tied_pairs) and len(tied_pairs) == len(curr_notes)
            cur_costs: list[float] = []
            cur_prev: list[int] = []

            for c_idx, c in enumerate(curr_opts):
                c_center = _fingering_center(c)
                loc = _local_cost(
                    c, prefer_closed_position=closed_pos, mode=step_mode, anchor_fret=step_anchor
                )
                best_val = float("inf")
                best_p = 0
                for p_idx, p in enumerate(prev_opts):
                    tie_pen = 0.0
                    if tied_pairs:
                        if any(c[ci] != p[pi] for ci, pi in tied_pairs):
                            tie_pen = 1e6
                        if all_notes_tied:
                            val = dp_costs[t - 1][p_idx] + tie_pen
                            if val < best_val:
                                best_val = val
                                best_p = p_idx
                            continue

                    p_center = _fingering_center(p)
                    # Open strings are natural in low positions (<= 5) but penalize high-fret -> open teleports
                    if c_center == 0.0 and p_center == 0.0:
                        shift = 0.0
                    elif c_center == 0.0:
                        shift = p_center * 0.35 if (p_center <= 5.0 and not closed_pos) else p_center * 0.75
                    elif p_center == 0.0:
                        shift = c_center * 0.35 if (c_center <= 5.0 and not closed_pos) else c_center * 0.75
                    else:
                        dist = abs(c_center - p_center)
                        if anchor_changed:
                            shift = dist * 0.10
                        elif closed_pos:
                            shift = dist * 0.35 if dist <= 3.0 else 1.05 + (dist - 3.0) * 1.8
                        else:
                            shift = dist * 0.45 if dist <= 3.0 else 1.35 + (dist - 3.0) * 2.2

                    # Discourage horizontal leaps (>=5 frets, outside a 4-fret box) on the SAME string
                    same_string_leap = 0.0
                    legato_bonus = 0.0
                    if len(c) == 1 and len(p) == 1:
                        same_str = c[0][0] == p[0][0]
                        fret_jump = abs(c[0][1] - p[0][1])
                        if same_str and fret_jump >= 5 and c[0][1] > 0 and p[0][1] > 0:
                            same_string_leap = fret_jump * 0.85
                        elif active_mode == "legato":
                            if same_str and 1 <= fret_jump <= 4 and c[0][1] > 0 and p[0][1] > 0:
                                # Reward same-string hammer-on / pull-off runs (e.g. 8-10-12)
                                legato_bonus = -0.75
                            elif not same_str and abs(curr_notes[0].pitch - prev_notes[0].pitch) <= 4:
                                legato_bonus = 0.45

                    val = dp_costs[t - 1][p_idx] + tie_pen + shift + same_string_leap + legato_bonus + loc
                    if val < best_val:
                        best_val = val
                        best_p = p_idx
                cur_costs.append(best_val)
                cur_prev.append(best_p)

            dp_costs.append(cur_costs)
            backptr.append(cur_prev)

        # Backtrack optimal path
        chosen_indices = [0] * len(beat_options)
        chosen_indices[-1] = min(range(len(dp_costs[-1])), key=lambda k: dp_costs[-1][k])
        for t in range(len(beat_options) - 1, 0, -1):
            chosen_indices[t - 1] = backptr[t][chosen_indices[t]]

        # Apply assigned (string, fret) back onto Beat notes
        note_counter = 1
        for t, (b_idx, bt_idx, notes) in enumerate(beat_refs):
            combo = beat_options[t][chosen_indices[t]]
            assigned: list[Note] = []
            for note, (s, f) in zip(notes, combo, strict=True):
                assigned.append(
                    note.model_copy(
                        update={
                            "id": f"n-{note_counter}",
                            "string": s,
                            "fret": f,
                        }
                    )
                )
                note_counter += 1
            # Sort notes high->low string or low->high string consistently
            assigned.sort(key=lambda x: x.string)
            bars[b_idx].beats[bt_idx].notes = assigned

        return bars
