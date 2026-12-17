export type ScaleType = 'major' | 'minor' | 'majorPent' | 'minorPent' | 'blues';

export type TrackName = 'Lead' | 'Rhythm';
export type TrackViewMode = 'lead' | 'rhythm' | 'both';
export type FretLabelMode = 'fret' | 'note' | 'interval';

export type Note = {
  id: string;
  /** 1 = high e, 6 = low E (matches AlphaTex & standard tab) */
  string: 1 | 2 | 3 | 4 | 5 | 6;
  fret: number;
  pitch: number;
  confidence: number;
  /** Optional guitar articulations rendered by alphaTab */
  tie?: boolean;
  hammerOn?: boolean; // AlphaTex 'h' (renders H or P automatically based on next note)
  slide?: 'legato' | 'shift';
  bend?: 2 | 4; // 2 = 1/2 step, 4 = full step
  harmonic?: 'pinch' | 'natural';
  vibrato?: boolean;
  palmMute?: boolean;
};

export type Beat = {
  duration: 1 | 2 | 4 | 8 | 16 | 32;
  dotted?: boolean;
  tuplet?: 3;
  rest?: boolean;
  notes: Note[];
};

export type Bar = {
  beats: Beat[];
};

export type Track = {
  name: TrackName;
  /** General MIDI instrument program (e.g. 27 = Clean Electric, 29 = Overdriven, 30 = Distortion) */
  instrument?: number;
  bars: Bar[];
};

export type KeyInfo = {
  tonic: string;
  scale: ScaleType;
  confidence: number;
};

export type Phrase = {
  index: number;
  startBar: number;
  endBar: number;
};

export type Score = {
  version: 1;
  title: string;
  /** MIDI pitches from low string (6) to high string (1), e.g. [40, 45, 50, 55, 59, 64] for Standard E */
  tuning: number[];
  tuningName: string;
  capo: number;
  key?: KeyInfo;
  tempo: { bpm: number; offsetSec: number };
  timeSignature: [number, number];
  syncPoints: { bar: number; timeSec: number }[];
  phrases: Phrase[];
  tracks: Track[];
};
