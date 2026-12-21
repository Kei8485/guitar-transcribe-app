import { useEffect, useRef } from 'react';
import { useSearchParams } from 'react-router-dom';
import { Fretboard } from './components/Fretboard';
import { PlayerHeader } from './components/PlayerHeader';
import { TabSheet, type TabSheetHandle } from './components/TabSheet';
import { TransportBar } from './components/TransportBar';
import { getJob, getJobScore, resolveApiUrl } from './lib/api';
import { getActiveFretBox } from './lib/music';
import { usePlayerStore } from './store/playerStore';

export default function App() {
  const tabRef = useRef<TabSheetHandle | null>(null);
  const [searchParams] = useSearchParams();
  const jobId = searchParams.get('job');

  useEffect(() => {
    if (!jobId) return;
    let cancelled = false;
    (async () => {
      try {
        const [job, loadedScore] = await Promise.all([getJob(jobId), getJobScore(jobId)]);
        if (cancelled || job.status !== 'ready') return;
        usePlayerStore.getState().loadScore(loadedScore, {
          original: resolveApiUrl(job.originalAudioUrl),
          guitar: resolveApiUrl(job.guitarAudioUrl),
        });
      } catch {
        // Ignore stale or missing job IDs on initial load
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [jobId]);

  const {
    score,
    trackView,
    currentBarIndex,
    activePhraseIndex,
    activeNotes,
    nextNotes,
    selectedNotes,
    showFretboard,
    showScale,
    scaleOverride,
    fretLabelMode,
    fretboardView,
    fretboardTrack,
    fretboardHeight,
    setFretLabelMode,
    setFretboardView,
    setFretboardTrack,
  } = usePlayerStore();

  // Compute active fret box from the active track (or selected fretboardTrack in Both mode)
  const targetTrackName =
    trackView === 'rhythm' || (trackView === 'both' && fretboardTrack === 'rhythm')
      ? 'rhythm'
      : 'lead';
  const displayTrack =
    score.tracks.find((t) => t.name.toLowerCase() === targetTrackName) ?? score.tracks[0];
  const activeBox = getActiveFretBox(displayTrack?.bars ?? [], currentBarIndex);

  const effectiveKey = score.key
    ? { ...score.key, scale: scaleOverride ?? score.key.scale }
    : undefined;

  const handleLoopPhrase = () => {
    const phrase = score.phrases[activePhraseIndex];
    if (!phrase) return;
    tabRef.current?.loopPhrase(phrase.startBar, phrase.endBar);
  };

  const handleToggleLoop = () => {
    const st = usePlayerStore.getState();
    if (st.isLooping) {
      tabRef.current?.clearLoopRange();
    } else if (st.hasCustomLoopRange) {
      st.setIsLooping(true);
    } else {
      handleLoopPhrase();
    }
  };

  // Global keyboard shortcuts: Space (play/pause), L (loop), F (fretboard), [ / ] (speed)
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null;
      if (
        target &&
        (target.tagName === 'INPUT' ||
          target.tagName === 'TEXTAREA' ||
          target.tagName === 'SELECT' ||
          target.isContentEditable)
      ) {
        return;
      }

      if (e.code === 'Space') {
        e.preventDefault();
        tabRef.current?.playPause();
      } else if (e.key === 'l' || e.key === 'L') {
        e.preventDefault();
        const st = usePlayerStore.getState();
        if (st.isLooping) {
          tabRef.current?.clearLoopRange();
        } else if (st.hasCustomLoopRange) {
          st.setIsLooping(true);
        } else {
          const phrase = st.score.phrases[st.activePhraseIndex];
          if (phrase) tabRef.current?.loopPhrase(phrase.startBar, phrase.endBar);
        }
      } else if (e.key === 'f' || e.key === 'F') {
        e.preventDefault();
        usePlayerStore.getState().toggleFretboard();
      } else if (e.key === '[') {
        e.preventDefault();
        const st = usePlayerStore.getState();
        st.setSpeed(st.speed - 0.1);
      } else if (e.key === ']') {
        e.preventDefault();
        const st = usePlayerStore.getState();
        st.setSpeed(st.speed + 0.1);
      }
    };

    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, []);

  const handleSelectPhrase = (phraseIdx: number) => {
    const phrase = score.phrases[phraseIdx];
    if (!phrase) return;
    usePlayerStore.getState().setActivePhraseIndex(phraseIdx);
    tabRef.current?.seekToBar(phrase.startBar);
  };

  return (
    <div className="h-screen w-screen flex flex-col bg-[#121417] text-[#f3f4f6] overflow-hidden">
      <PlayerHeader onSelectPhrase={handleSelectPhrase} />

      <TabSheet apiHandleRef={tabRef} />

      <TransportBar
        onPlayPause={() => tabRef.current?.playPause()}
        onStop={() => tabRef.current?.stop()}
        onToggleLoop={handleToggleLoop}
      />

      <div
        className={`shrink-0 grid transition-[grid-template-rows,opacity] duration-200 ease-out ${
          showFretboard ? 'grid-rows-[1fr] opacity-100' : 'grid-rows-[0fr] opacity-0'
        }`}
      >
        <div className="overflow-hidden">
          <div style={{ height: `${fretboardHeight}px` }}>
            <Fretboard
              tuning={score.tuning}
              capo={score.capo}
              activeNotes={activeNotes}
              nextNotes={nextNotes}
              selectedNotes={selectedNotes}
              activeBox={activeBox}
              keyInfo={effectiveKey}
              showScale={showScale}
              labelMode={fretLabelMode}
              viewMode={fretboardView}
              showTrackToggle={trackView === 'both'}
              fretboardTrack={fretboardTrack}
              onChangeFretboardTrack={setFretboardTrack}
              onChangeLabelMode={setFretLabelMode}
              onChangeViewMode={setFretboardView}
            />
          </div>
        </div>
      </div>
    </div>
  );
}
