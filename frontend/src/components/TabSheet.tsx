import * as alphaTab from '@coderline/alphatab';
import { useEffect, useImperativeHandle, useRef } from 'react';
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

export function TabSheet({ apiHandleRef }: TabSheetProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const scrollRef = useRef<HTMLDivElement | null>(null);
  const apiRef = useRef<alphaTab.AlphaTabApi | null>(null);

  const {
    score,
    trackView,
    speed,
    isLooping,
    setIsPlaying,
    setIsPlayerReady,
    setTime,
    setCurrentBarIndex,
    setBeatMarkers,
    setSelectedNotes,
    setHasCustomLoopRange,
  } = usePlayerStore();

  useEffect(() => {
    const el = containerRef.current;
    const scrollEl = scrollRef.current;
    if (!el || !scrollEl) return;

    const settings = new alphaTab.Settings();
    settings.core.fontDirectory = '/alphatab/font/';
    settings.core.useWorkers = false;

    settings.display.layoutMode = alphaTab.LayoutMode.Page;
    settings.display.barsPerRow = 4;
    settings.display.scale = 1.0;

    // Dark studio theme colors for alphaTab SVG
    settings.display.resources.mainGlyphColor = alphaTab.model.Color.fromJson('#e4e4e7')!;
    settings.display.resources.secondaryGlyphColor = alphaTab.model.Color.fromJson('#a1a1aa')!;
    settings.display.resources.staffLineColor = alphaTab.model.Color.fromJson('#30343d')!;
    settings.display.resources.barSeparatorColor = alphaTab.model.Color.fromJson('#3f4451')!;
    settings.display.resources.barNumberColor = alphaTab.model.Color.fromJson('#71717a')!;
    settings.display.resources.scoreInfoColor = alphaTab.model.Color.fromJson('#d4d4d8')!;

    settings.player.enablePlayer = true;
    settings.player.enableCursor = true;
    settings.player.enableUserInteraction = true;
    settings.player.soundFont = '/alphatab/soundfont/sonivox.sf3';
    settings.player.scrollElement = scrollEl;
    settings.player.scrollMode = alphaTab.ScrollMode.Continuous;
    settings.player.scrollOffsetY = -80;

    const api = new alphaTab.AlphaTabApi(el, settings);
    apiRef.current = api;

    api.playerReady.on(() => {
      setIsPlayerReady(true);
    });

    api.playerStateChanged.on((e) => {
      setIsPlaying(e.state === alphaTab.synth.PlayerState.Playing);
    });

    api.playerPositionChanged.on((e) => {
      setTime(e.currentTime, e.endTime);
    });

    api.playedBeatChanged.on((beat) => {
      if (!beat) {
        setBeatMarkers([], []);
        return;
      }
      const barIdx = beat.voice?.bar?.index ?? 0;
      setCurrentBarIndex(barIdx);

      const active = mapAlphaTabBeatNotes(beat);
      const next = mapAlphaTabBeatNotes(beat.nextBeat);
      setBeatMarkers(active, next);
    });

    api.noteMouseDown.on((note) => {
      if (!note) return;
      setSelectedNotes([{ string: 7 - note.string, fret: note.fret }]);
    });

    api.playbackRangeChanged.on((e) => {
      setHasCustomLoopRange(Boolean(e.playbackRange));
    });

    // Load initial score
    api.tex(toAlphaTex(usePlayerStore.getState().score, usePlayerStore.getState().trackView));

    return () => {
      api.destroy();
      apiRef.current = null;
      setIsPlayerReady(false);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // Re-render AlphaTex when score or trackView changes
  useEffect(() => {
    const api = apiRef.current;
    if (!api) return;
    api.tex(toAlphaTex(score, trackView));
  }, [score, trackView]);

  // Sync speed & loop state
  useEffect(() => {
    const api = apiRef.current;
    if (!api) return;
    api.playbackSpeed = speed;
  }, [speed]);

  useEffect(() => {
    const api = apiRef.current;
    if (!api) return;
    api.isLooping = isLooping;
  }, [isLooping]);

  useImperativeHandle(
    apiHandleRef,
    () => ({
      playPause: () => {
        apiRef.current?.playPause();
      },
      stop: () => {
        apiRef.current?.stop();
        setBeatMarkers([], []);
        setCurrentBarIndex(0);
      },
      seekToBar: (barIndex: number) => {
        const api = apiRef.current;
        if (!api?.score) return;
        const masterBar = api.score.masterBars[barIndex];
        if (!masterBar) return;
        api.tickPosition = masterBar.start;
        setCurrentBarIndex(barIndex);
      },
      loopPhrase: (startBar: number, endBar: number) => {
        const api = apiRef.current;
        if (!api?.score) return;
        const startMaster = api.score.masterBars[startBar];
        const endMaster = api.score.masterBars[endBar];
        if (!startMaster || !endMaster) return;

        const startTick = startMaster.start;
        const endTick = endMaster.start + endMaster.calculateDuration();
        api.playbackRange = { startTick, endTick };
        api.tickPosition = startTick;
        api.isLooping = true;
        usePlayerStore.getState().setIsLooping(true);
        setCurrentBarIndex(startBar);
      },
      clearLoopRange: () => {
        const api = apiRef.current;
        if (!api) return;
        api.playbackRange = null;
        api.isLooping = false;
        usePlayerStore.getState().setIsLooping(false);
      },
    }),
    [setBeatMarkers, setCurrentBarIndex]
  );

  return (
    <div
      ref={scrollRef}
      className="flex-1 min-h-0 overflow-y-auto overflow-x-hidden bg-[#111214] px-4 py-3"
    >
      <div className="max-w-6xl mx-auto">
        <div ref={containerRef} className="at-wrap" />
      </div>
    </div>
  );
}
