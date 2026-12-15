import { GripHorizontal, PanelBottom, Pause, Play, Repeat, RotateCcw, Volume2 } from 'lucide-react';
import { useRef } from 'react';
import { usePlayerStore } from '../store/playerStore';

type TransportBarProps = {
  onPlayPause: () => void;
  onStop: () => void;
  onLoopPhrase: () => void;
  onClearLoop: () => void;
};

function formatTime(ms: number): string {
  const totalSec = Math.max(0, Math.floor(ms / 1000));
  const m = Math.floor(totalSec / 60);
  const s = totalSec % 60;
  return `${m}:${s.toString().padStart(2, '0')}`;
}

const SPEED_OPTIONS = [0.25, 0.5, 0.75, 0.9, 1];

export function TransportBar({
  onPlayPause,
  onStop,
  onLoopPhrase,
  onClearLoop,
}: TransportBarProps) {
  const {
    isPlaying,
    isPlayerReady,
    currentTimeMs,
    durationMs,
    speed,
    setSpeed,
    isLooping,
    setIsLooping,
    hasCustomLoopRange,
    showScale,
    toggleScale,
    showFretboard,
    toggleFretboard,
    fretboardHeight,
    setFretboardHeight,
  } = usePlayerStore();

  const dragStartY = useRef<number | null>(null);
  const dragStartHeight = useRef<number>(fretboardHeight);

  const handleResizePointerDown = (e: React.PointerEvent) => {
    if (!showFretboard) return;
    e.currentTarget.setPointerCapture(e.pointerId);
    dragStartY.current = e.clientY;
    dragStartHeight.current = fretboardHeight;
  };

  const handleResizePointerMove = (e: React.PointerEvent) => {
    if (dragStartY.current === null) return;
    const delta = dragStartY.current - e.clientY;
    setFretboardHeight(dragStartHeight.current + delta);
  };

  const handleResizePointerUp = () => {
    dragStartY.current = null;
  };

  return (
    <div className="shrink-0 bg-[#181a1d] border-y border-[#272a30] select-none">
      {/* Subtle resize handle for fretboard dock */}
      {showFretboard && (
        <div
          onPointerDown={handleResizePointerDown}
          onPointerMove={handleResizePointerMove}
          onPointerUp={handleResizePointerUp}
          onPointerCancel={handleResizePointerUp}
          className="h-2 flex items-center justify-center cursor-ns-resize hover:bg-cyan-500/15 transition-colors border-b border-[#22252b]"
          title="Drag to resize fretboard height"
        >
          <GripHorizontal className="w-3.5 h-3.5 text-zinc-600" />
        </div>
      )}

      <div className="h-11 px-4 flex items-center justify-between gap-3">
        {/* Left: Play / Stop / Timecode */}
        <div className="flex items-center gap-2.5">
          <button
            type="button"
            disabled={!isPlayerReady}
            onClick={onPlayPause}
            className="w-8 h-8 rounded flex items-center justify-center bg-cyan-500 hover:bg-cyan-400 text-zinc-950 disabled:opacity-40 disabled:cursor-not-allowed transition-colors cursor-pointer"
            title="Play / Pause (Space)"
          >
            {isPlaying ? <Pause className="w-4 h-4 fill-current" /> : <Play className="w-4 h-4 fill-current ml-0.5" />}
          </button>

          <button
            type="button"
            disabled={!isPlayerReady}
            onClick={onStop}
            className="w-7 h-7 rounded border border-[#272a30] bg-[#111214] flex items-center justify-center text-zinc-400 hover:text-zinc-100 disabled:opacity-40 cursor-pointer"
            title="Reset to start"
          >
            <RotateCcw className="w-3.5 h-3.5" />
          </button>

          <span className="text-xs font-mono tabular-nums text-zinc-300 ml-1">
            {formatTime(currentTimeMs)}{' '}
            <span className="text-zinc-600">/</span>{' '}
            <span className="text-zinc-400">{formatTime(durationMs)}</span>
          </span>
        </div>

        {/* Center: Loop + Speed */}
        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={() => {
              if (isLooping) {
                setIsLooping(false);
              } else {
                setIsLooping(true);
              }
            }}
            className={`px-2.5 py-1 rounded border text-xs font-medium flex items-center gap-1.5 transition-colors cursor-pointer ${
              isLooping
                ? 'bg-cyan-500/15 border-cyan-500/40 text-cyan-300'
                : 'bg-[#111214] border-[#272a30] text-zinc-300 hover:text-white'
            }`}
            title="Toggle loop (L)"
          >
            <Repeat className="w-3.5 h-3.5" />
            Loop
          </button>

          <button
            type="button"
            onClick={onLoopPhrase}
            className="px-2.5 py-1 rounded border border-[#272a30] bg-[#111214] text-xs text-zinc-300 hover:text-white transition-colors cursor-pointer"
            title="Loop current phrase"
          >
            Loop phrase
          </button>

          {hasCustomLoopRange && (
            <button
              type="button"
              onClick={onClearLoop}
              className="px-2 py-1 rounded text-[11px] text-zinc-400 hover:text-zinc-200 cursor-pointer"
              title="Clear selected loop range"
            >
              Clear range
            </button>
          )}

          <div className="flex items-center gap-1.5 ml-1">
            <span className="text-xs text-zinc-500 hidden sm:inline">Speed</span>
            <select
              aria-label="Playback speed"
              value={speed}
              onChange={(e) => setSpeed(Number(e.target.value))}
              className="bg-[#111214] border border-[#272a30] rounded px-2 py-1 text-xs font-mono tabular-nums text-zinc-200 focus:outline-none focus:border-cyan-500 cursor-pointer"
            >
              {SPEED_OPTIONS.map((sp) => (
                <option key={sp} value={sp}>
                  {Math.round(sp * 100)}%
                </option>
              ))}
            </select>
          </div>
        </div>

        {/* Right: Audio source + Scale + Fretboard */}
        <div className="flex items-center gap-2">
          <div
            className="hidden md:flex items-center bg-[#111214] border border-[#272a30] rounded p-0.5 text-xs"
            title="Original & Guitar-only audio sync arrives in Phase 4"
          >
            <span className="px-2 py-0.5 text-zinc-600 cursor-not-allowed">Original</span>
            <span className="px-2 py-0.5 text-zinc-600 cursor-not-allowed">Guitar</span>
            <span className="px-2 py-0.5 rounded-sm bg-zinc-700/60 text-zinc-100 flex items-center gap-1">
              <Volume2 className="w-3 h-3 text-cyan-400" />
              Synth
            </span>
          </div>

          <button
            type="button"
            onClick={toggleScale}
            className={`px-2.5 py-1 rounded border text-xs font-medium transition-colors cursor-pointer ${
              showScale
                ? 'bg-emerald-500/15 border-emerald-500/40 text-emerald-300'
                : 'bg-[#111214] border-[#272a30] text-zinc-400 hover:text-zinc-200'
            }`}
            title="Toggle scale shape overlay"
          >
            Scale
          </button>

          <button
            type="button"
            onClick={toggleFretboard}
            className={`px-2.5 py-1 rounded border text-xs font-medium flex items-center gap-1.5 transition-colors cursor-pointer ${
              showFretboard
                ? 'bg-zinc-800 border-zinc-600 text-zinc-100'
                : 'bg-[#111214] border-[#272a30] text-zinc-400 hover:text-zinc-200'
            }`}
            title="Show / Hide fretboard (F)"
          >
            <PanelBottom className="w-3.5 h-3.5" />
            <span className="hidden sm:inline">Fretboard</span>
          </button>
        </div>
      </div>
    </div>
  );
}
