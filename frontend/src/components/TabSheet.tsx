import * as alphaTab from '@coderline/alphatab';
import { useEffect, useImperativeHandle, useRef, useState } from 'react';
import { metronome } from '../lib/metronome';
import { toAlphaTex } from '../lib/toAlphaTex';
import { usePlayerStore, type FretNoteMarker } from '../store/playerStore';

export type TabSheetHandle = {
  playPause: () => void;
  stop: () => void;
  seekToBar: (barIndex: number) => void;
  loopPhrase: (startBar: number, endBar: number) => void;
  clearLoopRange: () => void;
};

type TabSheetProps = {
  apiHandleRef: React.RefObject<TabSheetHandle | null>;
};

function samePlaybackRange(
  a: alphaTab.synth.PlaybackRange | null | undefined,
  b: alphaTab.synth.PlaybackRange | null | undefined
): boolean {
  if (!a && !b) return true;
  if (!a || !b) return false;
  return a.startTick === b.startTick && a.endTick === b.endTick;
}

function findBeatAtTick(
  track: alphaTab.model.Track | undefined,
  tick: number
): alphaTab.model.Beat | null {
  if (!track?.staves?.[0]?.bars) return null;
  for (const bar of track.staves[0].bars) {
    const start = bar.masterBar.start;
    const end = start + bar.masterBar.calculateDuration();
    if (tick >= start && tick < end) {
      const voice = bar.voices?.[0];
      if (!voice?.beats?.length) return null;
      for (const beat of voice.beats) {
        const bStart = beat.absolutePlaybackStart;
        const bEnd = bStart + beat.playbackDuration;
        if (tick >= bStart && tick < bEnd) return beat;
      }
      return voice.beats[0];
    }
  }
  return null;
}

function mapAlphaTabBeatNotes(beat: alphaTab.model.Beat | null | undefined): FretNoteMarker[] {
  if (!beat || !beat.notes) return [];
  const trackName = beat.voice?.bar?.staff?.track?.name ?? '';
  const track: 'Lead' | 'Rhythm' | undefined = trackName.includes('Rhythm')
    ? 'Rhythm'
    : trackName.includes('Lead')
      ? 'Lead'
      : undefined;

  return beat.notes.map((n) => ({
    // In alphaTab.model.Note, string 1 = low E (bottom line), 6 = high e (top line).
    // Our UI/Score model uses string 1 = high e, 6 = low E.
    string: 7 - n.string,
    fret: n.fret,
    track,
  }));
}

function createStudioSettings(opts: {
  enablePlayer: boolean;
  scrollEl: HTMLDivElement | null;
  barsPerRow: number;
}): alphaTab.Settings {
  const settings = new alphaTab.Settings();
  settings.core.fontDirectory = '/alphatab/font/';
  settings.core.useWorkers = false;

  settings.display.layoutMode = alphaTab.LayoutMode.Page;
  settings.display.staveProfile = alphaTab.StaveProfile.Tab;
  settings.display.barsPerRow = opts.barsPerRow;
  settings.display.scale = 1.05;
  settings.display.stretchForce = 1.35;

  // Hide redundant inline tempo/tuning/dynamics (already shown in header) so bar 1 stays clean
  settings.notation.elements.set(alphaTab.NotationElement.EffectTempo, false);
  settings.notation.elements.set(alphaTab.NotationElement.GuitarTuning, false);
  settings.notation.elements.set(alphaTab.NotationElement.EffectDynamics, false);

  // Typography: Inter + JetBrains Mono for crisp fret numbers
  settings.display.resources.tablatureFont = new alphaTab.model.Font('JetBrains Mono', 13, alphaTab.model.FontStyle.Plain, alphaTab.model.FontWeight.Bold);
  settings.display.resources.barNumberFont = new alphaTab.model.Font('JetBrains Mono', 11, alphaTab.model.FontStyle.Plain);
  settings.display.resources.effectFont = new alphaTab.model.Font('Inter', 11, alphaTab.model.FontStyle.Plain);
  settings.display.resources.wordsFont = new alphaTab.model.Font('Inter', 12, alphaTab.model.FontStyle.Plain);

  // High-contrast studio graphite glyph palette
  settings.display.resources.mainGlyphColor = alphaTab.model.Color.fromJson('#f3f4f6')!;
  settings.display.resources.secondaryGlyphColor = alphaTab.model.Color.fromJson('#cbd5e1')!;
  settings.display.resources.staffLineColor = alphaTab.model.Color.fromJson('#353c49')!;
  settings.display.resources.barSeparatorColor = alphaTab.model.Color.fromJson('#4b5565')!;
  settings.display.resources.barNumberColor = alphaTab.model.Color.fromJson('#94a3b8')!;
  settings.display.resources.scoreInfoColor = alphaTab.model.Color.fromJson('#cbd5e1')!;

  settings.player.enablePlayer = opts.enablePlayer;
  settings.player.enableCursor = opts.enablePlayer;
  settings.player.enableUserInteraction = opts.enablePlayer;
  if (opts.enablePlayer) {
    settings.player.soundFont = '/alphatab/soundfont/sonivox.sf3';
    settings.player.bufferTimeInMilliseconds = 2000;
    settings.player.positionUpdateIntervalInMilliseconds = 40;
    if (opts.scrollEl) {
      settings.player.scrollElement = opts.scrollEl;
    }
    settings.player.scrollMode = alphaTab.ScrollMode.Continuous;
    settings.player.scrollOffsetY = -80;
  }

  return settings;
}

function TabSkeleton() {
  return (
    <div
      className="space-y-8 py-4 px-2"
      aria-busy="true"
      aria-hidden="true"
    >
      {[0, 1].map((row) => (
        <div key={row} className="space-y-2.5">
          <div className="flex items-center gap-3">
            <div className="skeleton-bar h-3 w-12" />
            <div className="skeleton-bar h-3 w-20" />
          </div>
          <div className="border border-[#222229] bg-[#131316] rounded-md p-4 space-y-2.5">
            {[0, 1, 2, 3, 4, 5].map((line) => (
              <div key={line} className="flex items-center gap-4">
                <div className="skeleton-bar h-[2px] flex-1" />
                <div className="skeleton-bar h-3 w-6" />
                <div className="skeleton-bar h-[2px] flex-1" />
                <div className="skeleton-bar h-3 w-6" />
                <div className="skeleton-bar h-[2px] flex-1" />
              </div>
            ))}
          </div>
        </div>
      ))}
    </div>
  );
}

export function TabSheet({ apiHandleRef }: TabSheetProps) {
  const primaryContainerRef = useRef<HTMLDivElement | null>(null);
  const secondaryContainerRef = useRef<HTMLDivElement | null>(null);
  const scrollRef = useRef<HTMLDivElement | null>(null);

  const primaryApiRef = useRef<alphaTab.AlphaTabApi | null>(null);
  const secondaryApiRef = useRef<alphaTab.AlphaTabApi | null>(null);
  const isSyncingRangeRef = useRef<boolean>(false);
  const lastFiredBeatRef = useRef<number>(-1);
  const lastRawTickRef = useRef<number>(0);
  const lastSyncWallMsRef = useRef<number>(0);
  const pendingHardSeekRef = useRef<boolean>(true);
  const prevPlayingRef = useRef<boolean>(false);
  const audioElRef = useRef<HTMLAudioElement | null>(null);
  const countInTimerRef = useRef<number | null>(null);
  const [secondaryReady, setSecondaryReady] = useState(false);

  const {
    score,
    trackView,
    fretboardTrack,
    speed,
    synthVolume,
    audioSource,
    audioUrls,
    currentTimeMs,
    isPlaying,
    isLooping,
    isScoreRendering,
    currentBarIndex,
    countInBeat,
    setIsPlaying,
    setIsPlayerReady,
    setIsScoreRendering,
    setSoundFontProgress,
    setTime,
    setCurrentBarIndex,
    setBeatMarkers,
    setSelectedNotes,
    setHasCustomLoopRange,
  } = usePlayerStore();

  // Primary alphaTab instance (drives audio + primary tab column)
  useEffect(() => {
    const el = primaryContainerRef.current;
    const scrollEl = scrollRef.current;
    if (!el || !scrollEl) return;

    const settings = createStudioSettings({
      enablePlayer: true,
      scrollEl,
      barsPerRow: usePlayerStore.getState().trackView === 'both' ? 2 : 3,
    });

    const api = new alphaTab.AlphaTabApi(el, settings);
    primaryApiRef.current = api;

    api.soundFontLoad.on((e) => {
      if (e.total > 0) {
        setSoundFontProgress((e.loaded / e.total) * 100);
      }
    });

    api.playerReady.on(() => {
      api.masterVolume = usePlayerStore.getState().synthVolume;
      setSoundFontProgress(100);
      setIsPlayerReady(true);
    });

    api.renderStarted.on(() => {
      setIsScoreRendering(true);
    });

    api.renderFinished.on(() => {
      setIsScoreRendering(false);
    });

    api.playerStateChanged.on((e) => {
      const playing = e.state === alphaTab.synth.PlayerState.Playing;
      setIsPlaying(playing);
      if (!playing) {
        lastFiredBeatRef.current = -1;
        metronome.stopVoice();
      } else {
        lastSyncWallMsRef.current = performance.now();
        void metronome.preload();
      }
    });

    api.playerPositionChanged.on((e) => {
      // Update tick/wall refs BEFORE setTime() so audio-sync useEffect always reads the current tick
      const prevTick = lastRawTickRef.current;
      const isLoopWrap = e.currentTick < prevTick - 480;
      const isTickJump = Math.abs(e.currentTick - prevTick) > 480;
      if (isLoopWrap) {
        lastFiredBeatRef.current = Math.floor(e.currentTick / 960) - 1;
      }
      if (isLoopWrap || ((e as { isSeek?: boolean }).isSeek && isTickJump)) {
        pendingHardSeekRef.current = true;
      }
      lastRawTickRef.current = e.currentTick;
      lastSyncWallMsRef.current = performance.now();

      setTime(e.currentTime, e.endTime);

      // Keep secondary (Rhythm) cursor visually locked to primary's exact tick (zero drift)
      const sec = secondaryApiRef.current;
      if (sec && sec.isReadyForPlayback) {
        sec.tickPosition = e.currentTick;
      }
    });

    api.playedBeatChanged.on((beat) => {
      const st = usePlayerStore.getState();
      if (!beat) {
        setBeatMarkers([], []);
        return;
      }
      const barIdx = beat.voice?.bar?.index ?? 0;
      setCurrentBarIndex(barIdx);

      // In 'both' mode, look up the exact beat from the chosen track (Lead or Rhythm)
      if (st.trackView === 'both' && api.score?.tracks) {
        const targetTrack =
          st.fretboardTrack === 'rhythm' ? api.score.tracks[1] : api.score.tracks[0];
        const targetBeat = findBeatAtTick(targetTrack, beat.absolutePlaybackStart) ?? beat;
        setBeatMarkers(
          mapAlphaTabBeatNotes(targetBeat),
          mapAlphaTabBeatNotes(targetBeat.nextBeat)
        );
        return;
      }

      const active = mapAlphaTabBeatNotes(beat);
      const next = mapAlphaTabBeatNotes(beat.nextBeat);
      setBeatMarkers(active, next);
    });

    api.beatMouseDown.on((beat) => {
      if (!beat) return;
      const tick = beat.absolutePlaybackStart;
      lastRawTickRef.current = tick;
      lastFiredBeatRef.current = Math.floor(tick / 960) - 1;
      lastSyncWallMsRef.current = performance.now();
      pendingHardSeekRef.current = true;
      if (secondaryApiRef.current) {
        secondaryApiRef.current.tickPosition = tick;
      }
    });

    api.noteMouseDown.on((note) => {
      if (!note) return;
      setSelectedNotes([{ string: 7 - note.string, fret: note.fret }]);
    });

    api.scoreLoaded.on((loadedScore) => {
      // Ensure every track loaded into primaryApi (both Lead & Rhythm in Split mode) is audible
      if (loadedScore?.tracks?.length) {
        api.changeTrackMute(loadedScore.tracks, false);
        if (loadedScore.tracks.length > 1) {
          // Slightly boost Rhythm track so power chords sit clearly beneath Lead
          api.changeTrackVolume([loadedScore.tracks[1]], 1.35);
        }
      }
    });

    api.playbackRangeChanged.on((e) => {
      setHasCustomLoopRange(Boolean(e.playbackRange));
      if (isSyncingRangeRef.current) return;
      const sec = secondaryApiRef.current;
      if (sec && !samePlaybackRange(sec.playbackRange, e.playbackRange)) {
        isSyncingRangeRef.current = true;
        sec.playbackRange = e.playbackRange
          ? { startTick: e.playbackRange.startTick, endTick: e.playbackRange.endTick }
          : null;
        isSyncingRangeRef.current = false;
      }
    });

    // Load initial score (in 'both' mode, primary loads both tracks into ONE synth for 0ms drift)
    const initState = usePlayerStore.getState();
    api.tex(toAlphaTex(initState.score, initState.trackView));

    return () => {
      if (countInTimerRef.current !== null) {
        window.clearTimeout(countInTimerRef.current);
        countInTimerRef.current = null;
      }
      metronome.stopVoice();
      api.destroy();
      primaryApiRef.current = null;
      setIsPlayerReady(false);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // Re-render primary column when score or trackView changes
  useEffect(() => {
    const api = primaryApiRef.current;
    if (!api) return;
    if (countInTimerRef.current !== null) {
      window.clearTimeout(countInTimerRef.current);
      countInTimerRef.current = null;
      usePlayerStore.getState().setCountInBeat(null);
    }
    metronome.stopVoice();
    lastFiredBeatRef.current = -1;
    lastRawTickRef.current = 0;
    setSelectedNotes([]);
    api.settings.display.barsPerRow = trackView === 'both' ? 2 : 3;
    api.updateSettings();
    // In 'both' mode, primary loads BOTH tracks into ONE synth (0ms drift, renders track 0 = Lead)
    api.tex(toAlphaTex(score, trackView));
  }, [score, trackView, setSelectedNotes]);

  // Secondary alphaTab instance (Rhythm column when trackView === 'both')
  useEffect(() => {
    if (trackView !== 'both') {
      if (secondaryApiRef.current) {
        secondaryApiRef.current.destroy();
        secondaryApiRef.current = null;
      }
      return;
    }

    const el = secondaryContainerRef.current;
    if (!el) return;

    const settings = createStudioSettings({
      enablePlayer: true,
      scrollEl: null,
      barsPerRow: 2,
    });

    const api = new alphaTab.AlphaTabApi(el, settings);
    secondaryApiRef.current = api;

    api.playerReady.on(() => {
      api.masterVolume = 0; // Visual-only follower: primaryApi plays BOTH Lead & Rhythm with 0ms drift
      const pri = primaryApiRef.current;
      const st = usePlayerStore.getState();
      api.playbackSpeed = st.speed;
      api.isLooping = st.isLooping;
      if (pri) {
        api.playbackRange = pri.playbackRange;
        api.tickPosition = pri.tickPosition;
      }
    });

    api.renderStarted.on(() => {
      setSecondaryReady(false);
    });

    api.renderFinished.on(() => {
      setSecondaryReady(true);
    });

    api.beatMouseDown.on((beat) => {
      if (!beat) return;
      const tick = beat.absolutePlaybackStart;
      lastRawTickRef.current = tick;
      lastFiredBeatRef.current = Math.floor(tick / 960) - 1;
      lastSyncWallMsRef.current = performance.now();
      pendingHardSeekRef.current = true;
      if (primaryApiRef.current) {
        primaryApiRef.current.tickPosition = tick;
      }
    });

    api.noteMouseDown.on((note) => {
      if (!note) return;
      setSelectedNotes([{ string: 7 - note.string, fret: note.fret, track: 'Rhythm' }]);
    });

    api.playbackRangeChanged.on((e) => {
      setHasCustomLoopRange(Boolean(e.playbackRange));
      if (isSyncingRangeRef.current) return;
      const pri = primaryApiRef.current;
      if (pri && !samePlaybackRange(pri.playbackRange, e.playbackRange)) {
        isSyncingRangeRef.current = true;
        pri.playbackRange = e.playbackRange
          ? { startTick: e.playbackRange.startTick, endTick: e.playbackRange.endTick }
          : null;
        isSyncingRangeRef.current = false;
      }
    });

    api.tex(toAlphaTex(score, 'rhythm'));

    return () => {
      api.destroy();
      secondaryApiRef.current = null;
      setSecondaryReady(false);
    };
  }, [trackView, score, setSelectedNotes, setHasCustomLoopRange]);

  // Update fretboard markers immediately when switching Lead/Rhythm on the fretboard (even if paused)
  useEffect(() => {
    const api = primaryApiRef.current;
    if (!api?.score?.tracks?.length) return;
    const targetTrack =
      trackView === 'both'
        ? fretboardTrack === 'rhythm'
          ? api.score.tracks[1]
          : api.score.tracks[0]
        : api.score.tracks[0];
    const beat = findBeatAtTick(targetTrack, api.tickPosition ?? 0);
    if (beat) {
      setBeatMarkers(mapAlphaTabBeatNotes(beat), mapAlphaTabBeatNotes(beat.nextBeat));
    }
  }, [fretboardTrack, trackView, setBeatMarkers]);

  // Sync speed, synthVolume & loop state across both instances
  useEffect(() => {
    if (primaryApiRef.current) primaryApiRef.current.playbackSpeed = speed;
    if (secondaryApiRef.current) secondaryApiRef.current.playbackSpeed = speed;
  }, [speed]);

  useEffect(() => {
    if (primaryApiRef.current) {
      primaryApiRef.current.masterVolume = audioSource === 'synth' ? synthVolume : 0;
    }
  }, [synthVolume, audioSource]);

  // Sync HTML5 <audio> playback for Original / Guitar Only stem modes using score.syncPoints
  useEffect(() => {
    const activeUrl =
      audioSource === 'original'
        ? audioUrls.original
        : audioSource === 'guitar'
          ? audioUrls.guitar
          : undefined;

    if (!activeUrl) {
      if (audioElRef.current) {
        audioElRef.current.pause();
      }
      pendingHardSeekRef.current = true;
      prevPlayingRef.current = false;
      return;
    }

    if (!audioElRef.current) {
      const el = new Audio();
      el.preload = 'auto';
      audioElRef.current = el;
    }
    const audio = audioElRef.current;
    const resolvedSrc = new URL(activeUrl, window.location.href).href;
    if (audio.src !== resolvedSrc) {
      audio.src = activeUrl;
      audio.load();
      pendingHardSeekRef.current = true;
    }
    audio.volume = synthVolume;

    const wasPlaying = prevPlayingRef.current;
    prevPlayingRef.current = isPlaying;
    if (isPlaying && !wasPlaying) {
      pendingHardSeekRef.current = true;
    }

    // AlphaTex exports rounded integer tempo; scale audio rate by effectiveBpm/scoreBpm to avoid fractional-BPM drift
    const scoreBpm = Math.max(20, score.tempo.bpm);
    const effectiveBpm = Math.max(20, Math.round(scoreBpm));
    const tempoRatio = effectiveBpm / scoreBpm;
    const barSec =
      (60 / scoreBpm) *
      score.timeSignature[0] *
      (4 / Math.max(1, score.timeSignature[1]));
    const elapsedMs =
      isPlaying && lastSyncWallMsRef.current > 0
        ? Math.max(0, Math.min(250, performance.now() - lastSyncWallMsRef.current))
        : 0;
    const extrapolatedTick = lastRawTickRef.current + (960 * effectiveBpm * speed * elapsedMs) / 60000;
    const scoreSec = (extrapolatedTick / 960) * (60 / scoreBpm);
    const pts = score.syncPoints;
    const baseOffset = pts.length > 0 && pts[0].timeSec === 0 ? score.tempo.offsetSec : 0;
    let targetSec = scoreSec + score.tempo.offsetSec;
    let localRateScale = tempoRatio;
    if (pts.length >= 2) {
      const barFloat = scoreSec / Math.max(0.05, barSec);
      const idx = Math.min(pts.length - 2, Math.max(0, Math.floor(barFloat)));
      const frac = barFloat - idx;
      const segDur = Math.max(0.05, pts[idx + 1].timeSec - pts[idx].timeSec);
      targetSec = baseOffset + pts[idx].timeSec + frac * segDur;
      localRateScale = Math.max(0.5, Math.min(2.0, (segDur / Math.max(0.05, barSec)) * tempoRatio));
    } else if (pts.length === 1) {
      targetSec = baseOffset + pts[0].timeSec + scoreSec;
    }

    // A pickup bar can start before the recording. Wait through the written rest.
    if (targetSec < 0) {
      audio.pause();
      if (audio.currentTime !== 0) audio.currentTime = 0;
      pendingHardSeekRef.current = true;
      return;
    }

    // Hard-seek ONLY on initial alignment, explicit seeks, loop wraps, source changes, or play/restart
    if (pendingHardSeekRef.current) {
      if (audio.readyState >= 1) {
        audio.currentTime = Math.max(0, targetSec);
        pendingHardSeekRef.current = false;
      }
      const baseRate = Math.max(0.25, Math.min(2.5, speed * localRateScale));
      if (Math.abs(audio.playbackRate - baseRate) > 0.015) {
        audio.playbackRate = baseRate;
      }
    } else {
      // Continuous playback: bounded proportional rate correction (zero unintended backward seeks)
      const drift = targetSec - audio.currentTime;
      const corr = Math.abs(drift) > 0.03 ? Math.max(-0.08, Math.min(0.08, drift * 0.45)) : 0;
      const desiredRate = Math.max(0.25, Math.min(2.5, speed * localRateScale * (1 + corr)));
      if (Math.abs(audio.playbackRate - desiredRate) > 0.015) {
        audio.playbackRate = desiredRate;
      }
    }

    const pastAudioEnd =
      Number.isFinite(audio.duration) && audio.duration > 0 && targetSec >= audio.duration - 0.05;
    if (isPlaying && audio.paused && !pastAudioEnd && !audio.ended) {
      void audio.play().catch(() => {});
    } else if ((!isPlaying || pastAudioEnd) && !audio.paused) {
      audio.pause();
    }
  }, [audioSource, audioUrls, isPlaying, speed, synthVolume, currentTimeMs, score]);

  useEffect(() => {
    return () => {
      audioElRef.current?.pause();
    };
  }, []);

  useEffect(() => {
    if (primaryApiRef.current) primaryApiRef.current.isLooping = isLooping;
    if (secondaryApiRef.current) secondaryApiRef.current.isLooping = isLooping;
  }, [isLooping]);

  // High-precision MIDI-tick metronome clock (960 ticks = 1 quarter beat at ANY speed/BPM)
  // Uses a strict monotonic guard (beatIndex > lastFiredBeat) so beats NEVER double-fire.
  useEffect(() => {
    if (!isPlaying) return;
    let rafId = 0;
    const TICKS_PER_BEAT = 960;

    const tick = () => {
      const st = usePlayerStore.getState();
      if (!st.isPlaying) return;

      const bpm = Math.max(20, st.score.tempo.bpm);
      const ticksPerMs = (TICKS_PER_BEAT * bpm * st.speed) / 60000;
      const elapsedWall = Math.min(80, Math.max(0, performance.now() - lastSyncWallMsRef.current));
      const estimatedTick = lastRawTickRef.current + elapsedWall * ticksPerMs;

      const beatsPerBar = Math.max(1, st.score.timeSignature[0] || 4);
      const beatIndex = Math.floor(Math.max(0, estimatedTick) / TICKS_PER_BEAT);

      if (beatIndex > lastFiredBeatRef.current) {
        lastFiredBeatRef.current = beatIndex;
        const beatInBar = (beatIndex % beatsPerBar) + 1;
        st.setCurrentBeatInBar(beatInBar);
        if (st.metronomeEnabled) {
          metronome.triggerBeat(beatInBar, st.metronomeMode, st.metronomeVolume);
        }
      }

      rafId = window.requestAnimationFrame(tick);
    };

    rafId = window.requestAnimationFrame(tick);
    return () => window.cancelAnimationFrame(rafId);
  }, [isPlaying]);

  useImperativeHandle(
    apiHandleRef,
    () => ({
      playPause: () => {
        const api = primaryApiRef.current;
        if (!api) return;
        const st = usePlayerStore.getState();

        // Cancel ongoing count-in if user presses Play/Space again
        if (countInTimerRef.current !== null) {
          window.clearTimeout(countInTimerRef.current);
          countInTimerRef.current = null;
          st.setCountInBeat(null);
          metronome.stopVoice();
          return;
        }

        if (!st.isPlaying && st.countInEnabled) {
          void metronome.preload();
          const beatsPerBar = Math.max(1, st.score.timeSignature[0] || 4);
          const intervalMs = 60000 / Math.max(20, st.score.tempo.bpm * st.speed);
          let step = 1;

          const tick = () => {
            const cur = usePlayerStore.getState();
            if (!cur.countInEnabled) {
              cur.setCountInBeat(null);
              countInTimerRef.current = null;
              return;
            }
            if (step <= beatsPerBar) {
              cur.setCountInBeat(step);
              cur.setCurrentBeatInBar(step);
              metronome.triggerBeat(step, cur.metronomeMode, cur.metronomeVolume);
              step += 1;
              countInTimerRef.current = window.setTimeout(tick, intervalMs);
            } else {
              cur.setCountInBeat(null);
              countInTimerRef.current = null;
              lastFiredBeatRef.current = -1;
              lastRawTickRef.current = api.tickPosition ?? 0;
              lastSyncWallMsRef.current = performance.now();
              api.playPause();
            }
          };

          tick();
          return;
        }

        api.playPause();
      },
      stop: () => {
        if (countInTimerRef.current !== null) {
          window.clearTimeout(countInTimerRef.current);
          countInTimerRef.current = null;
          usePlayerStore.getState().setCountInBeat(null);
        }
        metronome.stopVoice();
        lastFiredBeatRef.current = -1;
        lastRawTickRef.current = 0;
        primaryApiRef.current?.stop();
        if (secondaryApiRef.current) {
          secondaryApiRef.current.tickPosition = 0;
        }
        setBeatMarkers([], []);
        setCurrentBarIndex(0);
      },
      seekToBar: (barIndex: number) => {
        const api = primaryApiRef.current;
        if (!api?.score) return;
        const masterBar = api.score.masterBars[barIndex];
        if (!masterBar) return;
        api.tickPosition = masterBar.start;
        if (secondaryApiRef.current) {
          secondaryApiRef.current.tickPosition = masterBar.start;
        }
        lastRawTickRef.current = masterBar.start;
        lastFiredBeatRef.current = Math.floor(masterBar.start / 960) - 1;
        lastSyncWallMsRef.current = performance.now();
        setCurrentBarIndex(barIndex);
      },
      loopPhrase: (startBar: number, endBar: number) => {
        const api = primaryApiRef.current;
        if (!api?.score) return;
        const startMaster = api.score.masterBars[startBar];
        const endMaster = api.score.masterBars[endBar];
        if (!startMaster || !endMaster) return;

        const startTick = startMaster.start;
        const endTick = endMaster.start + endMaster.calculateDuration();
        const range = { startTick, endTick };
        api.playbackRange = range;
        api.tickPosition = startTick;
        api.isLooping = true;
        if (secondaryApiRef.current) {
          secondaryApiRef.current.playbackRange = range;
          secondaryApiRef.current.tickPosition = startTick;
          secondaryApiRef.current.isLooping = true;
        }
        lastRawTickRef.current = startTick;
        lastFiredBeatRef.current = Math.floor(startTick / 960) - 1;
        lastSyncWallMsRef.current = performance.now();
        usePlayerStore.getState().setIsLooping(true);
        setCurrentBarIndex(startBar);
      },
      clearLoopRange: () => {
        const api = primaryApiRef.current;
        if (!api) return;
        api.playbackRange = null;
        api.isLooping = false;
        if (secondaryApiRef.current) {
          secondaryApiRef.current.playbackRange = null;
          secondaryApiRef.current.isLooping = false;
        }
        usePlayerStore.getState().setIsLooping(false);
      },
    }),
    [setBeatMarkers, setCurrentBarIndex]
  );

  const isSplit = trackView === 'both';

  return (
    <div
      ref={scrollRef}
      className="flex-1 min-h-0 overflow-y-auto overflow-x-hidden bg-[#121417] px-4 py-4 relative"
    >
      {/* Noticeable Count-in HUD overlay while counting 1-2-3-4 */}
      {countInBeat !== null && (
        <div className="sticky top-2 z-30 flex justify-center pointer-events-none">
          <div className="flex items-center gap-3 px-4 py-2 rounded-lg border border-[#f59e0b]/60 bg-[#191c21]/95 shadow-xl">
            <span className="text-[11px] font-medium uppercase tracking-wider text-[#fbbf24]">
              Count-in
            </span>
            <div className="flex items-center gap-1.5 font-mono tabular-nums">
              {Array.from({ length: Math.max(1, score.timeSignature[0] || 4) }, (_, i) => {
                const beatNum = i + 1;
                const isCurrent = countInBeat === beatNum;
                const isPast = beatNum < countInBeat;
                return (
                  <span
                    key={beatNum}
                    className={`w-7 h-7 rounded-md flex items-center justify-center text-sm font-bold transition-all duration-100 ${
                      isCurrent
                        ? 'bg-[#f59e0b] text-[#121417] scale-110'
                        : isPast
                          ? 'bg-[#f59e0b]/20 text-[#fbbf24]'
                          : 'bg-[#22262e] text-[#64748b]'
                    }`}
                  >
                    {beatNum}
                  </span>
                );
              })}
            </div>
          </div>
        </div>
      )}

      <p className="sr-only" role="status">
        {isScoreRendering ? 'Rendering tablature' : ''}
      </p>

      <div className={isSplit ? 'max-w-[1440px] mx-auto' : 'max-w-7xl mx-auto'}>
        {isScoreRendering && <TabSkeleton />}

        <div
          className={`transition-opacity duration-200 ${
            isScoreRendering ? 'opacity-0 h-0 overflow-hidden' : 'opacity-100'
          } ${isSplit ? 'grid grid-cols-1 lg:grid-cols-2 gap-5 items-start' : ''}`}
        >
          {/* Primary Column (Lead / Rhythm / or Lead in Split view) */}
          <div
            className={
              isSplit
                ? 'rounded-lg border border-[#2b303a] bg-[#16191e] overflow-hidden'
                : ''
            }
          >
            {isSplit && (
              <div className="h-9 px-3.5 border-b border-[#2b303a] bg-[#191c21] flex items-center justify-between text-xs">
                <div className="flex items-center gap-2">
                  <span className="w-2 h-2 rounded-full bg-[#3b82f6]" />
                  <span className="font-semibold text-[#f3f4f6]">Lead Guitar</span>
                </div>
                <span className="font-mono text-[11px] text-[#94a3b8] tabular-nums">
                  Bar {currentBarIndex + 1}
                </span>
              </div>
            )}
            <div className={isSplit ? 'p-3' : ''}>
              <div ref={primaryContainerRef} className="at-wrap" />
            </div>
          </div>

          {/* Secondary Column (Rhythm Guitar side-by-side when trackView === 'both') */}
          {isSplit && (
            <div className="rounded-lg border border-[#2b303a] bg-[#16191e] overflow-hidden">
              <div className="h-9 px-3.5 border-b border-[#2b303a] bg-[#191c21] flex items-center justify-between text-xs">
                <div className="flex items-center gap-2">
                  <span className="w-2 h-2 rounded-full bg-[#10b981]" />
                  <span className="font-semibold text-[#f3f4f6]">Rhythm Guitar</span>
                </div>
                <span className="font-mono text-[11px] text-[#94a3b8] tabular-nums">
                  Synced · Bar {currentBarIndex + 1}
                </span>
              </div>
              <div className="p-3">
                {!secondaryReady && <TabSkeleton />}
                <div
                  ref={secondaryContainerRef}
                  className={`at-wrap transition-opacity duration-200 ${
                    secondaryReady ? 'opacity-100' : 'opacity-0 h-0 overflow-hidden'
                  }`}
                />
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
