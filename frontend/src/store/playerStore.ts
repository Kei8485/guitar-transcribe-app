import { create } from 'zustand';
import { DEMO_SCORE } from '../data/demoScore';
import type { MetronomeSoundMode } from '../lib/metronome';
import type { FretLabelMode, ScaleType, Score, TrackViewMode } from '../types/score';

export type FretNoteMarker = {
  string: number; // 1 = high e, 6 = low E
  fret: number;
  track?: 'Lead' | 'Rhythm';
};

export type AudioSource = 'synth' | 'original' | 'guitar';
export type AudioUrls = { original?: string; guitar?: string };

type PlayerState = {
  score: Score;
  trackView: TrackViewMode;
  isPlaying: boolean;
  isPlayerReady: boolean;
  isScoreRendering: boolean;
  soundFontProgress: number; // 0..100
  currentTimeMs: number;
  durationMs: number;
  speed: number;
  synthVolume: number; // 0..1
  audioSource: AudioSource;
  audioUrls: AudioUrls;
  isLooping: boolean;
  hasCustomLoopRange: boolean;
  currentBarIndex: number;
  activePhraseIndex: number;
  activeNotes: FretNoteMarker[];
  nextNotes: FretNoteMarker[];
  selectedNotes: FretNoteMarker[];

  showFretboard: boolean;
  showScale: boolean;
  scaleOverride: ScaleType | null;
  fretLabelMode: FretLabelMode;
  fretboardView: 'box' | 'full';
  fretboardTrack: 'lead' | 'rhythm';
  fretboardHeight: number;

  metronomeEnabled: boolean;
  metronomeVolume: number; // 0..1
  metronomeMode: MetronomeSoundMode;
  countInEnabled: boolean;
  countInBeat: number | null; // 1..4 while counting in
  currentBeatInBar: number; // 1..4 for visual indicator

  setTrackView: (view: TrackViewMode) => void;
  setIsPlaying: (playing: boolean) => void;
  setIsPlayerReady: (ready: boolean) => void;
  setIsScoreRendering: (rendering: boolean) => void;
  setSoundFontProgress: (progress: number) => void;
  setTime: (currentMs: number, durationMs: number) => void;
  setSpeed: (speed: number) => void;
  setSynthVolume: (volume: number) => void;
  setAudioSource: (source: AudioSource) => void;
  setAudioUrls: (urls: AudioUrls) => void;
  setIsLooping: (looping: boolean) => void;
  setHasCustomLoopRange: (has: boolean) => void;
  setCurrentBarIndex: (barIndex: number) => void;
  setActivePhraseIndex: (phraseIndex: number) => void;
  setBeatMarkers: (active: FretNoteMarker[], next: FretNoteMarker[]) => void;
  setSelectedNotes: (notes: FretNoteMarker[]) => void;
  toggleFretboard: () => void;
  toggleScale: () => void;
  setScaleOverride: (scale: ScaleType | null) => void;
  setFretLabelMode: (mode: FretLabelMode) => void;
  setFretboardView: (view: 'box' | 'full') => void;
  setFretboardTrack: (track: 'lead' | 'rhythm') => void;
  setFretboardHeight: (height: number) => void;

  setMetronomeEnabled: (enabled: boolean) => void;
  setMetronomeVolume: (volume: number) => void;
  setMetronomeMode: (mode: MetronomeSoundMode) => void;
  setCountInEnabled: (enabled: boolean) => void;
  setCountInBeat: (beat: number | null) => void;
  setCurrentBeatInBar: (beat: number) => void;
  loadScore: (score: Score, audioUrls?: AudioUrls) => void;
  resetDemoScore: () => void;
};

export const usePlayerStore = create<PlayerState>((set) => ({
  score: DEMO_SCORE,
  trackView: 'lead',
  isPlaying: false,
  isPlayerReady: false,
  isScoreRendering: true,
  soundFontProgress: 0,
  currentTimeMs: 0,
  durationMs: 0,
  speed: 1,
  synthVolume: 0.75,
  audioSource: 'synth',
  audioUrls: {},
  isLooping: false,
  hasCustomLoopRange: false,
  currentBarIndex: 0,
  activePhraseIndex: 0,
  activeNotes: [],
  nextNotes: [],
  selectedNotes: [],

  showFretboard: true,
  showScale: true,
  scaleOverride: null,
  fretLabelMode: 'fret',
  fretboardView: 'full',
  fretboardTrack: 'lead',
  fretboardHeight: 205,

  metronomeEnabled: false,
  metronomeVolume: 0.75,
  metronomeMode: 'click',
  countInEnabled: false,
  countInBeat: null,
  currentBeatInBar: 1,

  setTrackView: (trackView) => set({ trackView }),
  setIsPlaying: (isPlaying) => set({ isPlaying }),
  setIsPlayerReady: (isPlayerReady) => set({ isPlayerReady }),
  setIsScoreRendering: (isScoreRendering) => set({ isScoreRendering }),
  setSoundFontProgress: (soundFontProgress) =>
    set({ soundFontProgress: Math.max(0, Math.min(100, Math.round(soundFontProgress))) }),
  setTime: (currentTimeMs, durationMs) => set({ currentTimeMs, durationMs }),
  setSpeed: (speed) => set({ speed: Math.max(0.25, Math.min(1.5, Number(speed.toFixed(2)))) }),
  setSynthVolume: (synthVolume) => set({ synthVolume: Math.max(0, Math.min(1, synthVolume)) }),
  setAudioSource: (audioSource) => set({ audioSource }),
  setAudioUrls: (audioUrls) =>
    set((state) => ({
      audioUrls,
      audioSource:
        state.audioSource === 'original' && !audioUrls.original
          ? 'synth'
          : state.audioSource === 'guitar' && !audioUrls.guitar
            ? 'synth'
            : state.audioSource,
    })),
  setIsLooping: (isLooping) => set({ isLooping }),
  setHasCustomLoopRange: (hasCustomLoopRange) => set({ hasCustomLoopRange }),
  setCurrentBarIndex: (currentBarIndex) =>
    set((state) => {
      const phraseIdx = state.score.phrases.findIndex(
        (p) => currentBarIndex >= p.startBar && currentBarIndex <= p.endBar
      );
      return {
        currentBarIndex,
        activePhraseIndex: phraseIdx === -1 ? state.activePhraseIndex : phraseIdx,
      };
    }),
  setActivePhraseIndex: (activePhraseIndex) => set({ activePhraseIndex }),
  setBeatMarkers: (activeNotes, nextNotes) => set({ activeNotes, nextNotes }),
  setSelectedNotes: (selectedNotes) => set({ selectedNotes }),
  toggleFretboard: () => set((s) => ({ showFretboard: !s.showFretboard })),
  toggleScale: () => set((s) => ({ showScale: !s.showScale })),
  setScaleOverride: (scaleOverride) => set({ scaleOverride }),
  setFretLabelMode: (fretLabelMode) => set({ fretLabelMode }),
  setFretboardView: (fretboardView) => set({ fretboardView }),
  setFretboardTrack: (fretboardTrack) => set({ fretboardTrack }),
  setFretboardHeight: (fretboardHeight) =>
    set({ fretboardHeight: Math.max(150, Math.min(320, fretboardHeight)) }),

  setMetronomeEnabled: (metronomeEnabled) => set({ metronomeEnabled }),
  setMetronomeVolume: (metronomeVolume) =>
    set({ metronomeVolume: Math.max(0, Math.min(1, metronomeVolume)) }),
  setMetronomeMode: (metronomeMode) => set({ metronomeMode }),
  setCountInEnabled: (countInEnabled) => set({ countInEnabled }),
  setCountInBeat: (countInBeat) => set({ countInBeat }),
  setCurrentBeatInBar: (currentBeatInBar) => set({ currentBeatInBar }),
  loadScore: (score, audioUrls = {}) =>
    set((state) => {
      const hasRhythm = score.tracks.some((t) => t.name === 'Rhythm');
      return {
        score,
        audioUrls,
        audioSource: 'synth',
        trackView: hasRhythm ? state.trackView : 'lead',
        fretboardTrack: hasRhythm ? state.fretboardTrack : 'lead',
        isPlaying: false,
        currentTimeMs: 0,
        durationMs: 0,
        currentBarIndex: 0,
        activePhraseIndex: 0,
        activeNotes: [],
        nextNotes: [],
        selectedNotes: [],
        scaleOverride: null,
        hasCustomLoopRange: false,
        isLooping: false,
      };
    }),
  resetDemoScore: () =>
    set({
      score: DEMO_SCORE,
      audioUrls: {},
      audioSource: 'synth',
      isPlaying: false,
      currentTimeMs: 0,
      durationMs: 0,
      currentBarIndex: 0,
      activePhraseIndex: 0,
      activeNotes: [],
      nextNotes: [],
      selectedNotes: [],
      scaleOverride: null,
      hasCustomLoopRange: false,
      isLooping: false,
    }),
}));
