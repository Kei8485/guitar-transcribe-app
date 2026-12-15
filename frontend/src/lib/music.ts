import type { Bar, KeyInfo, ScaleType } from '../types/score';

const NOTE_NAMES = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B'] as const;

const INTERVAL_NAMES = [
  'R',
  'b2',
  '2',
  'b3',
  '3',
  '4',
  'b5',
  '5',
  'b6',
  '6',
  'b7',
  '7',
] as const;

const SCALE_INTERVALS: Record<ScaleType, number[]> = {
  major: [0, 2, 4, 5, 7, 9, 11],
  minor: [0, 2, 3, 5, 7, 8, 10],
  majorPent: [0, 2, 4, 7, 9],
  minorPent: [0, 3, 5, 7, 10],
  blues: [0, 3, 5, 6, 7, 10],
};

export const SCALE_LABELS: Record<ScaleType, string> = {
  major: 'Major',
  minor: 'Natural Minor',
  majorPent: 'Major Pentatonic',
  minorPent: 'Minor Pentatonic',
  blues: 'Blues',
};

export function midiToNoteName(midi: number): string {
  return NOTE_NAMES[((midi % 12) + 12) % 12];
}

export function noteNameToPitchClass(name: string): number {
  const normalized = name
    .trim()
    .toUpperCase()
    .replace('DB', 'C#')
    .replace('EB', 'D#')
    .replace('GB', 'F#')
    .replace('AB', 'G#')
    .replace('BB', 'A#');
  const idx = NOTE_NAMES.indexOf(normalized as (typeof NOTE_NAMES)[number]);
  return idx === -1 ? 9 : idx; // default A
}

/**
 * Returns the scale interval degree relative to key.tonic (e.g., 'R', 'b3', '4', '5', 'b7').
 */
export function midiToIntervalLabel(midi: number, key?: KeyInfo): string {
  const tonicPc = key ? noteNameToPitchClass(key.tonic) : 9;
  const pc = ((midi % 12) + 12) % 12;
  const semitones = (pc - tonicPc + 12) % 12;
  return INTERVAL_NAMES[semitones];
}

/**
 * Given tuning [low E .. high e] and string 1..6 (1 = high e, 6 = low E),
 * returns the MIDI pitch at the given fret + capo.
 */
export function getMidiPitch(tuning: number[], stringNum: number, fret: number, capo = 0): number {
  const tuningIndex = 6 - stringNum; // string 6 -> index 0, string 1 -> index 5
  const openMidi = tuning[tuningIndex] ?? 40;
  return openMidi + capo + fret;
}

export function isPitchInScale(midi: number, key?: KeyInfo): boolean {
  if (!key) return true;
  const tonicPc = noteNameToPitchClass(key.tonic);
  const pc = ((midi % 12) + 12) % 12;
  const interval = (pc - tonicPc + 12) % 12;
  return SCALE_INTERVALS[key.scale].includes(interval);
}

export function isRootPitch(midi: number, key?: KeyInfo): boolean {
  if (!key) return false;
  const tonicPc = noteNameToPitchClass(key.tonic);
  return ((midi % 12) + 12) % 12 === tonicPc;
}

/**
 * Computes the active fret box [minFret, maxFret] for the current bar,
 * padded to at least 4 frets wide so the position box looks natural on the fretboard.
 */
export function getActiveFretBox(bars: Bar[], barIndex: number): [number, number] {
  const bar = bars[barIndex];
  if (!bar) return [5, 8];

  const frets: number[] = [];
  for (const beat of bar.beats) {
    for (const note of beat.notes) {
      if (note.fret > 0) frets.push(note.fret);
    }
  }

  if (frets.length === 0) return [1, 4];
  let min = Math.min(...frets);
  let max = Math.max(...frets);

  if (max - min < 3) {
    max = Math.min(22, min + 3);
    if (max - min < 3) {
      min = Math.max(1, max - 3);
    }
  }
  return [min, max];
}

export function getNeckRangeSummary(bars: Bar[]): string {
  const frets: number[] = [];
  for (const bar of bars) {
    for (const beat of bar.beats) {
      for (const note of beat.notes) {
        if (note.fret > 0) frets.push(note.fret);
      }
    }
  }
  if (frets.length === 0) return 'Open position';
  return `Frets ${Math.min(...frets)}–${Math.max(...frets)}`;
}
