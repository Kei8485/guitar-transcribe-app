from __future__ import annotations

from pipeline.score import RawNote


def split_lead_rhythm(
    notes: list[RawNote],
    *,
    chord_onset_window_sec: float = 0.045,
    min_rhythm_notes: int = 4,
) -> tuple[list[RawNote], list[RawNote]]:
    """Assign cleaned notes into Lead (melody) and Rhythm (chords/backing) voices.

    Rule:
    - Group notes into onset clusters (`chord_onset_window_sec`).
    - When a cluster is chordal (2+ notes) and another cluster nearby has melody or
      notes span a wide register (> 7 semitones), keep the top melodic note for Lead
      (if within melodic continuity or high register) and route lower chordal notes to Rhythm.
    - Purely power-chord / strumming clusters with no melodic upper voice go to Rhythm,
      unless the entire clip is a single-guitar part with fewer than `min_rhythm_notes`
      separated Rhythm notes (in which case Rhythm is left empty so the UI hides it).
    """
    if not notes:
        return [], []

    ordered = sorted(notes, key=lambda n: (n.start_sec, n.pitch))
    clusters: list[list[RawNote]] = []
    for note in ordered:
        if clusters and (note.start_sec - clusters[-1][0].start_sec) <= chord_onset_window_sec:
            clusters[-1].append(note)
        else:
            clusters.append([note])

    chord_clusters = [c for c in clusters if len(c) >= 2]
    # Count genuinely harmonic (non-octave) chordal clusters to distinguish chords from solo-lead echoes
    harmonic_clusters = [c for c in chord_clusters if len({n.pitch % 12 for n in c}) >= 2]
    min_harmonic = max(3, int(len(clusters) * 0.12))
    has_real_chords = len(harmonic_clusters) >= min_harmonic

    lead_notes: list[RawNote] = []
    rhythm_notes: list[RawNote] = []
    last_lead_pitch: int | None = None

    for cluster in clusters:
        if len(cluster) == 1:
            n = cluster[0]
            # Low power-chord root/single bassy hit far below recent lead melody -> Rhythm (only if real chords exist)
            if (
                has_real_chords
                and last_lead_pitch is not None
                and n.pitch < 52
                and (last_lead_pitch - n.pitch) >= 12
            ):
                rhythm_notes.append(n)
            else:
                lead_notes.append(n)
                last_lead_pitch = n.pitch
            continue

        # Multi-note cluster: sort low -> high
        cluster.sort(key=lambda x: x.pitch)
        span = cluster[-1].pitch - cluster[0].pitch
        top = cluster[-1]

        if not has_real_chords:
            # Solo guitar piece: keep melodic top voice plus any non-octave-ghost double-stop/chord notes
            for rn in cluster[:-1]:
                if rn.pitch not in (top.pitch - 12, top.pitch - 19):
                    lead_notes.append(rn)
            lead_notes.append(top)
            last_lead_pitch = top.pitch
            continue

        # Wide span (e.g. bass/rhythm chord + high solo note) or continuing high melody
        has_high_melody = (
            span >= 8
            or (last_lead_pitch is not None and abs(top.pitch - last_lead_pitch) <= 7 and top.pitch >= 57)
        )
        if has_high_melody:
            lead_notes.append(top)
            last_lead_pitch = top.pitch
            rhythm_notes.extend(cluster[:-1])
        else:
            # Compact chord / power chord -> Rhythm
            rhythm_notes.extend(cluster)

    # Single-guitar fallback: if Lead is empty (pure rhythm strumming), swap to Lead?
    # Better: keep Lead populated so primary tab is always playable, and drop tiny stray Rhythm.
    if not lead_notes and rhythm_notes:
        return rhythm_notes, []

    if len(rhythm_notes) < min_rhythm_notes:
        # Essentially a solo guitar piece; keep everything together on Lead
        combined = sorted([*lead_notes, *rhythm_notes], key=lambda n: (n.start_sec, n.pitch))
        return combined, []

    lead_notes.sort(key=lambda n: (n.start_sec, n.pitch))
    rhythm_notes.sort(key=lambda n: (n.start_sec, n.pitch))
    return lead_notes, rhythm_notes
