import {
  GripHorizontal,
  Loader2,
  PanelBottom,
  Pause,
  Play,
  Repeat,
  RotateCcw,
  Volume2,
} from 'lucide-react';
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
    soundFontProgress,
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
    <div className="shrink-0 bg-[#151518] border-y border-[#25252c] select-none">
      {/* Subtle resize handle for fretboard dock */}
      {showFretboard && (
        <div
          onPointerDown={handleResizePointerDown}
          onPointerMove={handleResizePointerMove}
          onPointerUp={handleResizePointerUp}
          onPointerCancel={handleResizePointerUp}
          className="h-2.5 flex items-center justify-center cursor-ns-resize hover:bg-[#e5a044]/10 transition-colors border-b border-[#1e1e24]"
          title="Drag to resize fretboard height"
        >
          <GripHorizontal className="w-3.5 h-3.5 text-[#52525e]" />
        </div>
      )}

      <div className="h-12 px-4 flex items-center justify-between gap-3">
        {/* Left: Honest Synth Loading Progress OR Play / Stop / Timecode */}
        <div className="flex items-center gap-2.5">
          {!isPlayerReady ? (
            <div
              className="flex items-center gap-2.5 px-2.5 py-1.5 rounded-md border border-[#25252c] bg-[#0e0e10]"
              role="status"
            >
              <Loader2 className="w-3.5 h-3.5 text-[#e5a044] studio-spinner shrink-0" />
              <div className="flex flex-col gap-1 min-w-[116px]">
                <div className="flex items-center justify-between text-[11px] leading-none">
                  <span className="text-[#9898a6]">Loading synth</span>
                  <span className="font-mono tabular-nums text-[#ececef]">
                    {soundFontProgress}%
                  </span>
                </div>
                <div className="h-1 w-full rounded-full bg-[#25252c] overflow-hidden">
                  <div
                    className="h-full bg-[#e5a044] transition-all duration-200 ease-out"
                    style={{ width: `${Math.max(8, soundFontProgress)}%` }}
                  />
                </div>
              </div>
            </div>
          ) : (
            <button
              type="button"
              onClick={onPlayPause}
              className="w-8 h-8 rounded-md flex items-center justify-center bg-[#e5a044] hover:bg-[#f2b45e] active:scale-95 text-[#0e0e10] transition-all duration-150 cursor-pointer"
              title="Play / Pause (Space)"
            >
              {isPlaying ? (
                <Pause className="w-4 h-4 fill-current" />
              ) : (
                <Play className="w-4 h-4 fill-current ml-0.5" />
              )}
            </button>
          )}

          <button
            type="button"
            disabled={!isPlayerReady}
            onClick={onStop}
            className="w-7 h-7 rounded-md border border-[#25252c] bg-[#0e0e10] flex items-center justify-center text-[#9898a6] hover:text-[#ececef] hover:border-[#34343e] disabled:opacity-35 transition-colors cursor-pointer"
            title="Reset to start"
          >
            <RotateCcw className="w-3.5 h-3.5" />
          </button>

          <span className="text-xs font-mono tabular-nums text-[#d4d4dc] ml-1">
            {formatTime(currentTimeMs)}{' '}
            <span className="text-[#52525e]">/</span>{' '}
            <span className="text-[#71717e]">{formatTime(durationMs)}</span>
          </span>
        </div>

        {/* Center: Loop + Speed */}
        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={() => setIsLooping(!isLooping)}
            className={`px-2.5 py-1 rounded-md border text-xs font-medium flex items-center gap-1.5 transition-all duration-150 cursor-pointer ${
              isLooping
                ? 'bg-[#60a5fa]/15 border-[#60a5fa]/45 text-[#93c5fd]'
                : 'bg-[#0e0e10] border-[#25252c] text-[#9898a6] hover:text-[#ececef] hover:border-[#34343e]'
            }`}
            title="Toggle loop (L)"
          >
            <Repeat className="w-3.5 h-3.5" />
            Loop
          </button>

          <button
            type="button"
            onClick={onLoopPhrase}
            className="px-2.5 py-1 rounded-md border border-[#25252c] bg-[#0e0e10] text-xs text-[#9898a6] hover:text-[#ececef] hover:border-[#34343e] transition-colors cursor-pointer"
            title="Loop current phrase"
          >
            Loop phrase
          </button>

          {hasCustomLoopRange && (
            <button
              type="button"
              onClick={onClearLoop}
              className="px-2 py-1 rounded-md text-[11px] text-[#93c5fd] hover:text-[#bfdbfe] hover:bg-[#60a5fa]/10 transition-colors cursor-pointer"
              title="Clear selected loop range"
            >
              Clear range
            </button>
          )}

          <div className="flex items-center gap-1.5 ml-1">
            <label htmlFor="speed-select" className="text-xs text-[#636370] hidden sm:inline">
              Speed
            </label>
            <select
              id="speed-select"
              name="speed"
              value={speed}
              onChange={(e) => setSpeed(Number(e.target.value))}
              className="studio-select font-mono tabular-nums min-w-[70px]"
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
            className="hidden md:flex items-center bg-[#0e0e10] border border-[#25252c] rounded-md p-0.5 text-xs"
            title="Original & Guitar-only audio sync arrives in Phase 4"
          >
            <span className="px-2 py-0.5 text-[#52525e] cursor-not-allowed">Original</span>
            <span className="px-2 py-0.5 text-[#52525e] cursor-not-allowed">Guitar</span>
            <span className="px-2 py-0.5 rounded-[4px] bg-[#1e1e24] text-[#ececef] flex items-center gap-1 border border-[#2f2f38]">
              <Volume2 className="w-3 h-3 text-[#e5a044]" />
              Synth
            </span>
          </div>

          <button
            type="button"
            onClick={toggleScale}
            className={`px-2.5 py-1 rounded-md border text-xs font-medium transition-all duration-150 cursor-pointer ${
              showScale
                ? 'bg-[#1e1e24] border-[#3d3d4a] text-[#ececef]'
                : 'bg-[#0e0e10] border-[#25252c] text-[#71717e] hover:text-[#d4d4dc]'
            }`}
            title="Toggle scale shape overlay"
          >
            Scale
          </button>

          <button
            type="button"
            onClick={toggleFretboard}
            className={`px-2.5 py-1 rounded-md border text-xs font-medium flex items-center gap-1.5 transition-all duration-150 cursor-pointer ${
              showFretboard
                ? 'bg-[#1e1e24] border-[#3d3d4a] text-[#ececef]'
                : 'bg-[#0e0e10] border-[#25252c] text-[#71717e] hover:text-[#d4d4dc]'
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
