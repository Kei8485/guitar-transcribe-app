import { getMidiPitch } from '../lib/music';
import type { Beat, Note, Score } from '../types/score';

const STANDARD_TUNING = [40, 45, 50, 55, 59, 64]; // E2 A2 D3 G3 B3 E4

type NoteExtras = Partial<
  Pick<Note, 'confidence' | 'hammerOn' | 'slide' | 'bend' | 'harmonic' | 'vibrato' | 'palmMute'>
>;

let noteSeq = 1;
function n(string: 1 | 2 | 3 | 4 | 5 | 6, fret: number, extras?: NoteExtras): Note {
  return {
    id: `demo-${noteSeq++}`,
    string,
    fret,
    pitch: getMidiPitch(STANDARD_TUNING, string, fret),
    confidence: extras?.confidence ?? 0.96,
    ...extras,
  };
}

function b(
  duration: Beat['duration'],
  notes: Note[],
  opts?: { dotted?: boolean; tuplet?: 3; rest?: boolean }
): Beat {
  return { duration, notes, ...opts };
}

export const DEMO_SCORE: Score = {
  version: 1,
  title: 'Midnight Blues Jam (Demo)',
  tuning: STANDARD_TUNING,
  tuningName: 'Standard (E A D G B E)',
  capo: 0,
  key: {
    tonic: 'A',
    scale: 'minorPent',
    confidence: 0.92,
  },
  tempo: { bpm: 104, offsetSec: 0 },
  timeSignature: [4, 4],
  syncPoints: Array.from({ length: 8 }, (_, bar) => ({
    bar,
    timeSec: bar * (60 / 104) * 4,
  })),
  phrases: [
    { index: 1, startBar: 0, endBar: 3 },
    { index: 2, startBar: 4, endBar: 7 },
  ],
  tracks: [
    {
      name: 'Lead',
      instrument: 29, // Overdriven Guitar
      bars: [
        // Bar 1: Hammer-on 5h7, slide 7/8, pull-off 8p7p5, vibrato on 7
        {
          beats: [
            b(8, [n(4, 7)]),
            b(8, [n(3, 5, { hammerOn: true })]),
            b(8, [n(3, 7, { slide: 'legato' })]),
            b(8, [n(3, 8, { confidence: 0.85, hammerOn: true })]),
            b(8, [n(3, 7, { hammerOn: true })]),
            b(8, [n(3, 5)]),
            b(4, [n(4, 7, { vibrato: true })]),
          ],
        },
        // Bar 2: Hammer-ons & pull-offs across B & high e
        {
          beats: [
            b(8, [n(2, 5, { hammerOn: true })]),
            b(8, [n(2, 8)]),
            b(8, [n(1, 5, { hammerOn: true })]),
            b(8, [n(1, 8, { hammerOn: true })]),
            b(8, [n(1, 5)]),
            b(8, [n(2, 8, { hammerOn: true })]),
            b(4, [n(2, 5, { vibrato: true })]),
          ],
        },
        // Bar 3: Pull-off run back down
        {
          beats: [
            b(8, [n(3, 7, { bend: 4 })]),
            b(8, [n(2, 5, { hammerOn: true })]),
            b(8, [n(2, 8, { hammerOn: true })]),
            b(8, [n(2, 5)]),
            b(8, [n(3, 7, { hammerOn: true })]),
            b(8, [n(3, 5)]),
            b(4, [n(4, 7)]),
          ],
        },
        // Bar 4: Turnaround with pinch harmonic + vibrato
        {
          beats: [
            b(4, [n(4, 5, { hammerOn: true })]),
            b(8, [n(4, 7)]),
            b(8, [n(3, 5)]),
            b(2, [n(4, 7, { harmonic: 'pinch', vibrato: true })]),
          ],
        },
        // Bar 5: Shifts up neck to frets 10-13 with slide & hammer-on
        {
          beats: [
            b(8, [n(2, 10, { hammerOn: true })]),
            b(8, [n(2, 13)]),
            b(8, [n(1, 10, { slide: 'legato' })]),
            b(8, [n(1, 12, { hammerOn: true })]),
            b(8, [n(1, 10)]),
            b(8, [n(2, 13, { hammerOn: true })]),
            b(4, [n(2, 10, { vibrato: true })]),
          ],
        },
        // Bar 6: High register frets 12-15 with full bend & passing F#
        {
          beats: [
            b(8, [n(1, 12, { hammerOn: true })]),
            b(8, [n(1, 15, { bend: 4 })]),
            b(8, [n(1, 14, { confidence: 0.72, hammerOn: true })]),
            b(8, [n(1, 12)]),
            b(8, [n(2, 15, { hammerOn: true })]),
            b(8, [n(2, 13, { hammerOn: true })]),
            b(4, [n(2, 10)]),
          ],
        },
        // Bar 7: Legato climb
        {
          beats: [
            b(8, [n(3, 12)]),
            b(8, [n(2, 10, { hammerOn: true })]),
            b(8, [n(2, 13)]),
            b(8, [n(1, 12, { hammerOn: true })]),
            b(8, [n(1, 15, { hammerOn: true })]),
            b(8, [n(1, 12)]),
            b(4, [n(2, 13, { vibrato: true })]),
          ],
        },
        // Bar 8: Resolve on high A with bend + vibrato
        {
          beats: [
            b(4, [n(2, 10, { slide: 'shift' })]),
            b(4, [n(3, 12)]),
            b(2, [n(1, 17, { vibrato: true })]),
          ],
        },
      ],
    },
    {
      name: 'Rhythm',
      instrument: 30, // Distortion Guitar
      bars: [
        // Bar 1: A5 (palm muted pulse)
        {
          beats: [
            b(4, [n(6, 5), n(5, 7), n(4, 7)]),
            b(4, [n(6, 5, { palmMute: true }), n(5, 7, { palmMute: true })]),
            b(4, [n(6, 5), n(5, 7), n(4, 7)]),
            b(4, [n(6, 5, { palmMute: true }), n(5, 7, { palmMute: true })]),
          ],
        },
        // Bar 2: A5
        {
          beats: [
            b(4, [n(6, 5), n(5, 7), n(4, 7)]),
            b(4, [n(6, 5, { palmMute: true }), n(5, 7, { palmMute: true })]),
            b(4, [n(6, 5), n(5, 7), n(4, 7)]),
            b(4, [n(6, 5, { palmMute: true }), n(5, 7, { palmMute: true })]),
          ],
        },
        // Bar 3: D5
        {
          beats: [
            b(4, [n(5, 5), n(4, 7), n(3, 7)]),
            b(4, [n(5, 5, { palmMute: true }), n(4, 7, { palmMute: true })]),
            b(4, [n(5, 5), n(4, 7), n(3, 7)]),
            b(4, [n(5, 5, { palmMute: true }), n(4, 7, { palmMute: true })]),
          ],
        },
        // Bar 4: A5 -> G5
        {
          beats: [
            b(2, [n(6, 5), n(5, 7), n(4, 7)]),
            b(2, [n(6, 3), n(5, 5), n(4, 5)]),
          ],
        },
        // Bar 5: F5
        {
          beats: [
            b(4, [n(6, 1), n(5, 3), n(4, 3)]),
            b(4, [n(6, 1, { palmMute: true }), n(5, 3, { palmMute: true })]),
            b(4, [n(6, 1), n(5, 3), n(4, 3)]),
            b(4, [n(6, 1, { palmMute: true }), n(5, 3, { palmMute: true })]),
          ],
        },
        // Bar 6: G5
        {
          beats: [
            b(4, [n(6, 3), n(5, 5), n(4, 5)]),
            b(4, [n(6, 3, { palmMute: true }), n(5, 5, { palmMute: true })]),
            b(4, [n(6, 3), n(5, 5), n(4, 5)]),
            b(4, [n(6, 3, { palmMute: true }), n(5, 5, { palmMute: true })]),
          ],
        },
        // Bar 7: E5
        {
          beats: [
            b(4, [n(6, 0), n(5, 2), n(4, 2)]),
            b(4, [n(6, 0, { palmMute: true }), n(5, 2, { palmMute: true })]),
            b(4, [n(6, 0), n(5, 2), n(4, 2)]),
            b(4, [n(6, 0, { palmMute: true }), n(5, 2, { palmMute: true })]),
          ],
        },
        // Bar 8: A5
        {
          beats: [
            b(2, [n(6, 5), n(5, 7), n(4, 7)]),
            b(2, [n(6, 5), n(5, 7), n(4, 7)]),
          ],
        },
      ],
    },
  ],
};
