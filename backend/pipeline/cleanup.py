from __future__ import annotations

from dataclasses import replace

from pipeline.score import RawNote


def cleanup_notes(
    notes: list[RawNote],
    *,
    min_pitch: int = 36,
    max_pitch: int = 88,
    min_duration_sec: float = 0.05,
    min_confidence: float = 0.28,
    merge_gap_sec: float = 0.0,
    overtone_overlap_ratio: float = 0.4,
    max_polyphony: int = 6,
) -> list[RawNote]:
    """Clean raw transcribed MIDI notes for guitar playback & quantization.

    Steps:
    1. Filter to guitar pitch range, minimum duration, and confidence.
    2. Merge same-pitch fragments separated by gaps shorter than `merge_gap_sec`.
    3. Drop octave (+12) and octave+fifth (+19) harmonic ghosts when a louder
       fundamental overlaps significantly.
    4. Cap simultaneous notes at `max_polyphony` (6 strings), keeping loudest.
    """
    filtered = [
        RawNote(
            pitch=n.pitch,
            start_sec=max(0.0, n.start_sec),
            end_sec=max(n.start_sec, n.end_sec),
            confidence=max(0.0, min(1.0, n.confidence)),
        )
        for n in notes
        if min_pitch <= n.pitch <= max_pitch
        and (n.end_sec - n.start_sec) >= min_duration_sec
        and not (n.pitch < 40 and (n.end_sec - n.start_sec) < 0.10)
        and n.confidence >= min_confidence
    ]
    if not filtered:
        return []

    # Step 2: Merge fragmented same-pitch detections
    filtered.sort(key=lambda n: (n.pitch, n.start_sec))
    merged: list[RawNote] = []
    for note in filtered:
        if (
            merged
            and merged[-1].pitch == note.pitch
            and (note.start_sec - merged[-1].end_sec) <= merge_gap_sec
        ):
            prev = merged[-1]
            merged[-1] = replace(
                prev,
                end_sec=max(prev.end_sec, note.end_sec),
                confidence=max(prev.confidence, note.confidence),
            )
        else:
            merged.append(note)

    # Step 3: Remove +12 (octave) and +19 (12th harmonic) ghosts
    merged.sort(key=lambda n: (n.start_sec, -n.confidence))
    keep = [True] * len(merged)
    for i, upper in enumerate(merged):
        upper_dur = max(1e-6, upper.duration_sec)
        for j, fund in enumerate(merged):
            if i == j or not keep[j]:
                continue
            if fund.pitch not in (upper.pitch - 12, upper.pitch - 19):
                continue
            overlap = min(upper.end_sec, fund.end_sec) - max(upper.start_sec, fund.start_sec)
            is_pick_squeak = (
                upper_dur <= 0.11
                and upper.confidence < 0.45
                and fund.confidence >= upper.confidence * 1.1
                and abs(upper.start_sec - fund.start_sec) <= 0.08
            )
            if (
                overlap > 0
                and (overlap / upper_dur) >= overtone_overlap_ratio
                and fund.confidence >= upper.confidence * 1.25
            ) or is_pick_squeak:
                keep[i] = False
                break

    no_ghosts = [n for n, k in zip(merged, keep, strict=True) if k]

    # Step 3b: Drop simultaneous/near-simultaneous 1-semitone clash smears (slide-off / fret buzz)
    no_ghosts.sort(key=lambda n: (n.start_sec, -n.confidence, -n.duration_sec))
    clash_keep = [True] * len(no_ghosts)
    for i, a in enumerate(no_ghosts):
        if not clash_keep[i]:
            continue
        for j in range(i + 1, len(no_ghosts)):
            if not clash_keep[j]:
                continue
            b = no_ghosts[j]
            if b.start_sec - a.end_sec > 0.02:
                break
            overlap = min(a.end_sec, b.end_sec) - max(a.start_sec, b.start_sec)
            if abs(a.pitch - b.pitch) == 1 and overlap > 0 and abs(a.start_sec - b.start_sec) >= 0.02:
                # Keep the stronger / earlier-sustained note, drop the 1-semitone smear
                score_a = a.confidence + min(0.3, a.duration_sec * 0.5)
                score_b = b.confidence + min(0.3, b.duration_sec * 0.5)
                if score_a >= score_b:
                    clash_keep[j] = False
                else:
                    clash_keep[i] = False
                    break
    no_ghosts = [n for n, k in zip(no_ghosts, clash_keep, strict=True) if k]

    # Step 3c: Collapse rapid ±1 semitone vibrato oscillations (4+ alternating notes, e.g. A-B-A-B)
    no_ghosts.sort(key=lambda n: (n.start_sec, n.pitch))
    collapsed: list[RawNote] = []
    idx = 0
    while idx < len(no_ghosts):
        start_n = no_ghosts[idx]
        # Only try collapsing if this note is relatively short
        if start_n.duration_sec <= 0.28:
            run = [start_n]
            j = idx + 1
            while j < len(no_ghosts):
                nxt = no_ghosts[j]
                gap = nxt.start_sec - run[-1].end_sec
                if (
                    gap <= 0.015
                    and nxt.duration_sec <= 0.28
                    and abs(nxt.pitch - start_n.pitch) <= 1
                    and nxt.pitch != run[-1].pitch
                ):
                    run.append(nxt)
                    j += 1
                else:
                    break
            pitches_in_run = {r.pitch for r in run}
            if len(run) >= 4 and len(pitches_in_run) == 2:
                dur_by_pitch: dict[int, float] = {}
                count_by_pitch: dict[int, int] = {}
                conf_by_pitch: dict[int, float] = {}
                for r in run:
                    dur_by_pitch[r.pitch] = dur_by_pitch.get(r.pitch, 0.0) + r.duration_sec
                    count_by_pitch[r.pitch] = count_by_pitch.get(r.pitch, 0) + 1
                    conf_by_pitch[r.pitch] = max(conf_by_pitch.get(r.pitch, 0.0), r.confidence)
                avg_durs = sorted(dur_by_pitch[p] / count_by_pitch[p] for p in pitches_in_run)
                confs = sorted(conf_by_pitch.values())
                # Only collapse when one pitch is clearly secondary (vibrato wobble), not deliberate equal trills
                is_vibrato_wobble = (avg_durs[1] >= avg_durs[0] * 1.25) or (confs[1] - confs[0] >= 0.08)
                if is_vibrato_wobble:
                    main_pitch = max(dur_by_pitch, key=lambda p: (dur_by_pitch[p], p == start_n.pitch))
                    collapsed.append(
                        RawNote(
                            pitch=main_pitch,
                            start_sec=run[0].start_sec,
                            end_sec=max(r.end_sec for r in run),
                            confidence=max(r.confidence for r in run),
                        )
                    )
                else:
                    collapsed.extend(run)
                idx = j
                continue
        collapsed.append(start_n)
        idx += 1

    # Step 4: Cap polyphony at 6 simultaneous notes (keep highest confidence)
    collapsed.sort(key=lambda n: (n.start_sec, -n.confidence))
    active: list[RawNote] = []
    result: list[RawNote] = []
    for note in collapsed:
        active = [a for a in active if a.end_sec > note.start_sec + 0.015]
        if len(active) < max_polyphony:
            active.append(note)
            result.append(note)
        else:
            weakest_idx = min(range(len(active)), key=lambda k: active[k].confidence)
            if note.confidence > active[weakest_idx].confidence:
                replaced = active[weakest_idx]
                active[weakest_idx] = note
                if replaced in result:
                    result.remove(replaced)
                result.append(note)

    result.sort(key=lambda n: (n.start_sec, n.pitch))
    return result
