import type { Beat, Score, Track, TrackViewMode } from '../types/score';

function formatBeat(beat: Beat): string {
  const mods: string[] = [];
  if (beat.dotted) mods.push('d');
  if (beat.tuplet === 3) mods.push('tu 3');
  const modSuffix = mods.length > 0 ? `{${mods.join(' ')}}` : '';

  if (beat.rest || beat.notes.length === 0) {
    return `r.${beat.duration}${modSuffix}`;
  }

  if (beat.notes.length === 1) {
    const n = beat.notes[0];
    // AlphaTex: fret.string.duration (string 1 = high e, 6 = low E)
    return `${n.fret}.${n.string}.${beat.duration}${modSuffix}`;
  }

  const chordNotes = beat.notes.map((n) => `${n.fret}.${n.string}`).join(' ');
  return `(${chordNotes}).${beat.duration}${modSuffix}`;
}

function formatTrack(track: Track, score: Score): string {
  const lines: string[] = [];
  const program = track.instrument ?? (track.name === 'Lead' ? 29 : 30);
  lines.push(`\\track "${track.name} Guitar"`);
  lines.push(`\\instrument ${program}`);
  if (score.capo > 0) {
    lines.push(`\\capo ${score.capo}`);
  }
  lines.push(`\\ts ${score.timeSignature[0]} ${score.timeSignature[1]}`);

  const barStrings = track.bars.map((bar) => bar.beats.map(formatBeat).join(' '));
  lines.push(barStrings.join(' | '));
  return lines.join('\n');
}

export function toAlphaTex(score: Score, viewMode: TrackViewMode = 'lead'): string {
  // Omit \title so alphaTab does not render a redundant serif header above the tab
  const header = [`\\tempo ${Math.round(score.tempo.bpm)}`, '.'].join('\n');

  const lead = score.tracks.find((t) => t.name === 'Lead');
  const rhythm = score.tracks.find((t) => t.name === 'Rhythm');

  let selectedTracks: Track[] = [];
  if (viewMode === 'both') {
    selectedTracks = [lead, rhythm].filter((t): t is Track => Boolean(t));
  } else if (viewMode === 'rhythm') {
    selectedTracks = rhythm ? [rhythm] : lead ? [lead] : [];
  } else {
    selectedTracks = lead ? [lead] : rhythm ? [rhythm] : [];
  }

  const trackBlocks = selectedTracks.map((t) => formatTrack(t, score));
  return [header, ...trackBlocks].join('\n');
}
