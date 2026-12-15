import { useEffect, useRef } from 'react';
import { Fretboard } from './components/Fretboard';
import { PlayerHeader } from './components/PlayerHeader';
import { TabSheet, type TabSheetHandle } from './components/TabSheet';
import { TransportBar } from './components/TransportBar';
import { getActiveFretBox } from './lib/music';
import { usePlayerStore } from './store/playerStore';

export default function App() {
  const tabRef = useRef<TabSheetHandle | null>(null);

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
    fretboardHeight,
    toggleFretLabelMode,
    setFretboardView,
  } = usePlayerStore();

  // Compute active fret box from the currently visible track (prefer Lead when Both)
  const displayTrack =
    score.tracks.find((t) => t.name.toLowerCase() === (trackView === 'rhythm' ? 'rhythm' : 'lead')) ??
    score.tracks[0];
  const activeBox = getActiveFretBox(displayTrack?.bars ?? [], currentBarIndex);

  const effectiveKey = score.key
    ? { ...score.key, scale: scaleOverride ?? score.key.scale }
    : undefined;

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
        st.setIsLooping(!st.isLooping);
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

  const handleLoopPhrase = () => {
    const phrase = score.phrases[activePhraseIndex];
    if (!phrase) return;
    tabRef.current?.loopPhrase(phrase.startBar, phrase.endBar);
  };

  return (
    <div className="h-screen w-screen flex flex-col bg-[#0e0e10] text-[#ececef] overflow-hidden">
      <PlayerHeader onSelectPhrase={handleSelectPhrase} />

      <TabSheet apiHandleRef={tabRef} />

      <TransportBar
        onPlayPause={() => tabRef.current?.playPause()}
        onStop={() => tabRef.current?.stop()}
        onLoopPhrase={handleLoopPhrase}
        onClearLoop={() => tabRef.current?.clearLoopRange()}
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
              onToggleLabelMode={toggleFretLabelMode}
              onChangeViewMode={setFretboardView}
            />
          </div>
        </div>
      </div>
    </div>
  );
}
