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
    <div className="shrink-0 bg-[#191c21] border-y border-[#2b303a] select-none">
      {/* Subtle resize handle for fretboard dock */}
      {showFretboard && (
        <div
          onPointerDown={handleResizePointerDown}
          onPointerMove={handleResizePointerMove}
          onPointerUp={handleResizePointerUp}
          onPointerCancel={handleResizePointerUp}
          className="h-2.5 flex items-center justify-center cursor-ns-resize hover:bg-[#3b82f6]/15 transition-colors border-b border-[#242832]"
          title="Drag to resize fretboard height"
        >
          <GripHorizontal className="w-3.5 h-3.5 text-[#64748b]" />
        </div>
      )}

      <div className="h-12 px-4 flex items-center justify-between gap-3">
        {/* Left: Honest Synth Loading Progress OR Play / Stop / Timecode */}
        <div className="flex items-center gap-2.5">
          {!isPlayerReady ? (
            <div
              className="flex items-center gap-2.5 px-2.5 py-1.5 rounded-md border border-[#3c4352] bg-[#121417]"
              role="status"
            >
              <Loader2 className="w-3.5 h-3.5 text-[#60a5fa] studio-spinner shrink-0" />
              <div className="flex flex-col gap-1 min-w-[116px]">
                <div className="flex items-center justify-between text-[11px] leading-none">
                  <span className="text-[#cbd5e1]">Loading synth</span>
                  <span className="font-mono tabular-nums text-[#f3f4f6]">
                    {soundFontProgress}%
                  </span>
                </div>
                <div className="h-1 w-full rounded-full bg-[#2b303a] overflow-hidden">
                  <div
                    className="h-full bg-[#3b82f6] transition-all duration-200 ease-out"
                    style={{ width: `${Math.max(8, soundFontProgress)}%` }}
                  />
                </div>
              </div>
            </div>
          ) : (
            <button
              type="button"
              onClick={onPlayPause}
              className="h-8 px-3 rounded-md flex items-center justify-center gap-1.5 bg-[#3b82f6] hover:bg-[#2563eb] active:scale-95 text-white text-xs font-semibold transition-all duration-150 cursor-pointer"
              title="Play / Pause (Space)"
            >
              {isPlaying ? (
                <>
                  <Pause className="w-3.5 h-3.5 fill-current" />
                  <span>Pause</span>
                </>
              ) : (
                <>
                  <Play className="w-3.5 h-3.5 fill-current" />
                  <span>Play</span>
                </>
              )}
            </button>
          )}

          <button
            type="button"
            disabled={!isPlayerReady}
            onClick={onStop}
            className="w-8 h-8 rounded-md border border-[#3c4352] bg-[#22262e] flex items-center justify-center text-[#cbd5e1] hover:text-white hover:bg-[#2a303a] disabled:opacity-35 transition-colors cursor-pointer"
            title="Reset to start"
          >
            <RotateCcw className="w-3.5 h-3.5" />
          </button>

          <span className="text-xs font-mono tabular-nums text-[#f3f4f6] ml-1">
            {formatTime(currentTimeMs)}{' '}
            <span className="text-[#64748b]">/</span>{' '}
            <span className="text-[#94a3b8]">{formatTime(durationMs)}</span>
          </span>
        </div>

        {/* Center: Loop + Speed */}
        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={() => setIsLooping(!isLooping)}
            className={`px-2.5 py-1.5 rounded-md border text-xs font-medium flex items-center gap-1.5 transition-all duration-150 cursor-pointer ${
              isLooping
                ? 'bg-[#f59e0b]/20 border-[#f59e0b]/60 text-[#fde68a]'
                : 'bg-[#22262e] border-[#3c4352] text-[#e2e8f0] hover:text-white hover:bg-[#2a303a]'
            }`}
            title="Toggle loop (L)"
          >
            <Repeat className="w-3.5 h-3.5" />
            Loop
          </button>

          <button
            type="button"
            onClick={onLoopPhrase}
            className="px-2.5 py-1.5 rounded-md border border-[#3c4352] bg-[#22262e] text-xs font-medium text-[#e2e8f0] hover:text-white hover:bg-[#2a303a] transition-colors cursor-pointer"
            title="Loop current phrase"
          >
            Loop phrase
          </button>

          {hasCustomLoopRange && (
            <button
              type="button"
              onClick={onClearLoop}
              className="px-2 py-1 rounded-md text-xs font-medium text-[#fbbf24] hover:text-[#fde68a] hover:bg-[#f59e0b]/15 transition-colors cursor-pointer"
              title="Clear selected loop range"
            >
              Clear range
            </button>
          )}

          <div className="flex items-center gap-1.5 ml-1">
            <label htmlFor="speed-select" className="text-xs font-medium text-[#94a3b8] hidden sm:inline">
              Speed
            </label>
            <select
              id="speed-select"
              name="speed"
              value={speed}
              onChange={(e) => setSpeed(Number(e.target.value))}
              className="studio-select font-mono tabular-nums min-w-[74px]"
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
            className="hidden md:flex items-center bg-[#121417] border border-[#323845] rounded-md p-0.5 text-xs"
            title="Original & Guitar-only audio sync arrives in Phase 4"
          >
            <span className="px-2 py-0.5 text-[#64748b] cursor-not-allowed">Original</span>
            <span className="px-2 py-0.5 text-[#64748b] cursor-not-allowed">Guitar</span>
            <span className="px-2.5 py-0.5 rounded-[4px] bg-[#22262e] text-[#f3f4f6] font-medium flex items-center gap-1.5 border border-[#3c4352]">
              <Volume2 className="w-3.5 h-3.5 text-[#60a5fa]" />
              Synth
            </span>
          </div>

          <button
            type="button"
            onClick={toggleScale}
            className={`px-2.5 py-1.5 rounded-md border text-xs font-medium transition-all duration-150 cursor-pointer ${
              showScale
                ? 'bg-[#3b82f6]/18 border-[#60a5fa]/55 text-[#bfdbfe]'
                : 'bg-[#22262e] border-[#3c4352] text-[#cbd5e1] hover:text-white hover:bg-[#2a303a]'
            }`}
            title="Toggle scale shape overlay"
          >
            Scale
          </button>

          <button
            type="button"
            onClick={toggleFretboard}
            className={`px-2.5 py-1.5 rounded-md border text-xs font-medium flex items-center gap-1.5 transition-all duration-150 cursor-pointer ${
              showFretboard
                ? 'bg-[#3b82f6]/18 border-[#60a5fa]/55 text-[#bfdbfe]'
                : 'bg-[#22262e] border-[#3c4352] text-[#cbd5e1] hover:text-white hover:bg-[#2a303a]'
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
