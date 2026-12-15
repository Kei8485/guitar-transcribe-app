import type { Beat, Note, Score, Track, TrackViewMode } from '../types/score';

function formatNoteEffects(n: Note): string {
  const fx: string[] = [];
  if (n.hammerOn) fx.push('h');
  if (n.slide === 'legato') fx.push('sl');
  if (n.slide === 'shift') fx.push('ss');
  if (n.bend) fx.push(`b (0 ${n.bend})`);
  if (n.harmonic === 'pinch') fx.push('ph');
  if (n.harmonic === 'natural') fx.push('nh');
  return fx.length > 0 ? `{${fx.join(' ')}}` : '';
}

function formatBeatEffects(beat: Beat): string {
  const mods: string[] = [];
  if (beat.dotted) mods.push('d');
  if (beat.tuplet === 3) mods.push('tu 3');
  if (beat.notes.some((n) => n.vibrato)) mods.push('v');
  if (beat.notes.some((n) => n.palmMute)) mods.push('pm');
  return mods.length > 0 ? `{${mods.join(' ')}}` : '';
}

function formatBeat(beat: Beat): string {
  const beatFx = formatBeatEffects(beat);

  if (beat.rest || beat.notes.length === 0) {
    return `r.${beat.duration}${beatFx}`;
  }

  if (beat.notes.length === 1) {
    const n = beat.notes[0];
    // AlphaTex: fret.string{noteEffects}.duration{beatEffects} (string 1 = high e, 6 = low E)
    return `${n.fret}.${n.string}${formatNoteEffects(n)}.${beat.duration}${beatFx}`;
  }

  const chordNotes = beat.notes
    .map((n) => `${n.fret}.${n.string}${formatNoteEffects(n)}`)
    .join(' ');
  return `(${chordNotes}).${beat.duration}${beatFx}`;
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
