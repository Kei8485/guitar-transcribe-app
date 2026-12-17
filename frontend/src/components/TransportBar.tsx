import {
  ChevronUp,
  Gauge,
  GripHorizontal,
  ListOrdered,
  Loader2,
  PanelBottom,
  Pause,
  Play,
  Repeat,
  RotateCcw,
  Timer,
  Volume2,
  VolumeX,
} from 'lucide-react';
import { useEffect, useRef, useState } from 'react';
import { metronome, type MetronomeSoundMode } from '../lib/metronome';
import { usePlayerStore } from '../store/playerStore';

type TransportBarProps = {
  onPlayPause: () => void;
  onStop: () => void;
  onToggleLoop: () => void;
};

function formatTime(ms: number): string {
  const totalSec = Math.max(0, Math.floor(ms / 1000));
  const m = Math.floor(totalSec / 60);
  const s = totalSec % 60;
  return `${m}:${s.toString().padStart(2, '0')}`;
}

const SPEED_PRESETS = [0.5, 0.75, 1, 1.25];

export function TransportBar({ onPlayPause, onStop, onToggleLoop }: TransportBarProps) {
  const {
    isPlaying,
    isPlayerReady,
    soundFontProgress,
    currentTimeMs,
    durationMs,
    speed,
    setSpeed,
    synthVolume,
    setSynthVolume,
    audioSource,
    audioUrls,
    setAudioSource,
    isLooping,
    hasCustomLoopRange,
    showScale,
    toggleScale,
    showFretboard,
    toggleFretboard,
    fretboardHeight,
    setFretboardHeight,
    metronomeEnabled,
    metronomeVolume,
    metronomeMode,
    countInEnabled,
    countInBeat,
    currentBeatInBar,
    setMetronomeEnabled,
    setMetronomeVolume,
    setMetronomeMode,
    setCountInEnabled,
  } = usePlayerStore();

  const [metroOpen, setMetroOpen] = useState(false);
  const [synthOpen, setSynthOpen] = useState(false);
  const [speedOpen, setSpeedOpen] = useState(false);
  const metroMenuRef = useRef<HTMLDivElement | null>(null);
  const synthMenuRef = useRef<HTMLDivElement | null>(null);
  const speedMenuRef = useRef<HTMLDivElement | null>(null);

  const dragStartY = useRef<number | null>(null);
  const dragStartHeight = useRef<number>(fretboardHeight);

  // Close popovers when clicking outside
  useEffect(() => {
    if (!metroOpen && !synthOpen && !speedOpen) return;
    const onPointerDown = (e: PointerEvent) => {
      if (metroMenuRef.current && !metroMenuRef.current.contains(e.target as Node)) {
        setMetroOpen(false);
      }
      if (synthMenuRef.current && !synthMenuRef.current.contains(e.target as Node)) {
        setSynthOpen(false);
      }
      if (speedMenuRef.current && !speedMenuRef.current.contains(e.target as Node)) {
        setSpeedOpen(false);
      }
    };
    window.addEventListener('pointerdown', onPointerDown);
    return () => window.removeEventListener('pointerdown', onPointerDown);
  }, [metroOpen, synthOpen, speedOpen]);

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

  const handleToggleMetronome = () => {
    const next = !metronomeEnabled;
    if (next) void metronome.preload();
    else metronome.stopVoice();
    setMetronomeEnabled(next);
  };

  return (
    <div className="shrink-0 bg-[#191c21] border-y border-[#2b303a] select-none relative z-20">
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
              className={`h-8 px-3.5 rounded-md flex items-center justify-center gap-1.5 active:scale-95 text-xs font-semibold transition-all duration-150 cursor-pointer ${
                countInBeat !== null
                  ? 'bg-[#f59e0b] hover:bg-[#d97706] text-[#121417]'
                  : isPlaying
                    ? 'bg-[#10b981] hover:bg-[#059669] text-[#052e16]'
                    : 'bg-[#3b82f6] hover:bg-[#2563eb] text-white'
              }`}
              title="Play / Pause (Space)"
            >
              {countInBeat !== null ? (
                <span className="font-mono tabular-nums px-0.5">Count {countInBeat}</span>
              ) : isPlaying ? (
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

        {/* Center: Loop + Speed + Count-in + Metronome */}
        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={onToggleLoop}
            className={`h-8 px-3 rounded-md border text-xs font-medium flex items-center gap-1.5 transition-all duration-150 cursor-pointer ${
              isLooping
                ? 'bg-[#f59e0b]/20 border-[#f59e0b]/60 text-[#fde68a]'
                : 'bg-[#22262e] border-[#3c4352] text-[#e2e8f0] hover:text-white hover:bg-[#2a303a]'
            }`}
            title={
              isLooping
                ? 'Turn off loop (L)'
                : hasCustomLoopRange
                  ? 'Loop selected bars (L)'
                  : 'Loop current phrase (L)'
            }
          >
            <Repeat className="w-3.5 h-3.5" />
            <span>Loop</span>
          </button>

          {/* Speed Slider Popover (matches Synth Volume layout) */}
          <div className="relative" ref={speedMenuRef}>
            <button
              type="button"
              onClick={() => setSpeedOpen((o) => !o)}
              aria-expanded={speedOpen}
              className={`h-8 px-2.5 rounded-md border text-xs font-medium flex items-center gap-1.5 transition-colors cursor-pointer ${
                speed !== 1
                  ? 'bg-[#3b82f6]/18 border-[#60a5fa]/55 text-[#bfdbfe]'
                  : 'bg-[#22262e] border-[#3c4352] text-[#e2e8f0] hover:text-white hover:bg-[#2a303a]'
              }`}
              title="Adjust playback speed ( [ / ] )"
            >
              <Gauge className="w-3.5 h-3.5 text-[#94a3b8]" />
              <span className="font-mono tabular-nums">{Math.round(speed * 100)}%</span>
            </button>

            {speedOpen && (
              <div className="absolute bottom-full mb-2 left-1/2 -translate-x-1/2 w-60 rounded-lg border border-[#3c4352] bg-[#191c21] p-3.5 shadow-xl space-y-2.5 z-30">
                <div className="flex items-center justify-between text-xs">
                  <span className="font-semibold text-[#f3f4f6]">Speed</span>
                  <div className="flex items-center gap-2.5">
                    <span className="font-mono tabular-nums text-[#f3f4f6]">
                      {Math.round(speed * 100)}%
                    </span>
                    <button
                      type="button"
                      onClick={() => setSpeed(1)}
                      className="text-[11px] text-[#94a3b8] hover:text-[#f3f4f6] cursor-pointer"
                    >
                      Reset
                    </button>
                  </div>
                </div>

                <div className="flex items-center gap-2">
                  <Gauge className="w-3.5 h-3.5 text-[#94a3b8] shrink-0" />
                  <input
                    type="range"
                    aria-label="Playback speed"
                    min={25}
                    max={150}
                    step={1}
                    value={Math.round(speed * 100)}
                    onChange={(e) => setSpeed(Number(e.target.value) / 100)}
                    className="flex-1 cursor-pointer"
                  />
                </div>

                <div className="grid grid-cols-4 gap-1 pt-0.5">
                  {SPEED_PRESETS.map((preset) => (
                    <button
                      key={preset}
                      type="button"
                      onClick={() => setSpeed(preset)}
                      className={`py-1 rounded text-[11px] font-mono tabular-nums transition-colors cursor-pointer ${
                        Math.round(speed * 100) === Math.round(preset * 100)
                          ? 'bg-[#3b82f6]/25 text-[#bfdbfe] border border-[#60a5fa]/45'
                          : 'bg-[#121417] text-[#94a3b8] hover:text-[#f3f4f6] border border-[#2b303a]'
                      }`}
                    >
                      {Math.round(preset * 100)}%
                    </button>
                  ))}
                </div>
              </div>
            )}
          </div>

          {/* Separate Count-in (1 bar roll-in) toggle */}
          <button
            type="button"
            onClick={() => {
              const next = !countInEnabled;
              if (next) void metronome.preload();
              setCountInEnabled(next);
            }}
            className={`h-8 px-2.5 rounded-md border text-xs font-medium flex items-center gap-1.5 transition-all duration-150 cursor-pointer ${
              countInEnabled
                ? 'bg-[#f59e0b]/20 border-[#f59e0b]/60 text-[#fde68a]'
                : 'bg-[#22262e] border-[#3c4352] text-[#cbd5e1] hover:text-white hover:bg-[#2a303a]'
            }`}
            title="Count-in 1 bar (1·2·3·4) before playback starts"
          >
            <ListOrdered className="w-3.5 h-3.5" />
            <span className="hidden md:inline">Count-in</span>
          </button>

          {/* Metronome Split Toggle + Settings Popover */}
          <div className="relative" ref={metroMenuRef}>
            <div className="flex items-center">
              <button
                type="button"
                onClick={handleToggleMetronome}
                className={`h-8 px-2.5 rounded-l-md border text-xs font-medium flex items-center gap-1.5 transition-all duration-150 cursor-pointer ${
                  metronomeEnabled
                    ? 'bg-[#3b82f6]/20 border-[#60a5fa]/55 text-[#bfdbfe]'
                    : 'bg-[#22262e] border-[#3c4352] text-[#cbd5e1] hover:text-white hover:bg-[#2a303a]'
                }`}
                title="Toggle Metronome"
              >
                <Timer className="w-3.5 h-3.5" />
                <span className="hidden md:inline">Metronome</span>
                {(metronomeEnabled || countInBeat !== null) && (
                  <span
                    className={`w-1.5 h-1.5 rounded-full ${
                      currentBeatInBar === 1 ? 'bg-[#fbbf24]' : 'bg-[#60a5fa]'
                    }`}
                  />
                )}
              </button>
              <button
                type="button"
                onClick={() => setMetroOpen((o) => !o)}
                aria-expanded={metroOpen}
                aria-label="Metronome settings"
                className={`h-8 px-1.5 rounded-r-md border-y border-r text-xs flex items-center transition-colors cursor-pointer ${
                  metronomeEnabled
                    ? 'bg-[#3b82f6]/20 border-[#60a5fa]/55 text-[#bfdbfe] hover:bg-[#3b82f6]/30'
                    : 'bg-[#22262e] border-[#3c4352] text-[#94a3b8] hover:text-white hover:bg-[#2a303a]'
                }`}
                title="Metronome volume, voice & count-in"
              >
                <ChevronUp
                  className={`w-3.5 h-3.5 transition-transform duration-150 ${
                    metroOpen ? 'rotate-180' : ''
                  }`}
                />
              </button>
            </div>

            {metroOpen && (
              <div className="absolute bottom-full mb-2 right-0 w-64 rounded-lg border border-[#3c4352] bg-[#191c21] p-3.5 shadow-xl space-y-3 z-30">
                <div className="flex items-center justify-between">
                  <span className="text-xs font-semibold text-[#f3f4f6]">Metronome</span>
                  <button
                    type="button"
                    onClick={() => {
                      setMetronomeEnabled(false);
                      setMetronomeVolume(0.75);
                      setMetronomeMode('click');
                    }}
                    className="text-[11px] text-[#94a3b8] hover:text-[#f3f4f6] cursor-pointer"
                  >
                    Reset
                  </button>
                </div>

                {/* Sound Mode: Click / Voice 1-2-3-4 / Both */}
                <div className="space-y-1.5">
                  <span className="text-[11px] text-[#94a3b8] block">Sound</span>
                  <div className="grid grid-cols-3 bg-[#121417] border border-[#2b303a] rounded-md p-0.5 text-[11px]">
                    {(
                      [
                        { id: 'click', label: 'Click' },
                        { id: 'voice', label: 'Voice 1-4' },
                        { id: 'both', label: 'Both' },
                      ] as { id: MetronomeSoundMode; label: string }[]
                    ).map((m) => (
                      <button
                        key={m.id}
                        type="button"
                        onClick={() => {
                          void metronome.preload();
                          setMetronomeMode(m.id);
                        }}
                        className={`py-1 rounded-[4px] font-medium transition-colors cursor-pointer ${
                          metronomeMode === m.id
                            ? 'bg-[#2a303a] text-[#f3f4f6]'
                            : 'text-[#94a3b8] hover:text-[#f3f4f6]'
                        }`}
                      >
                        {m.label}
                      </button>
                    ))}
                  </div>
                </div>

                {/* Volume Slider */}
                <div className="space-y-1.5">
                  <div className="flex items-center justify-between text-[11px]">
                    <span className="text-[#94a3b8]">Volume</span>
                    <span className="font-mono tabular-nums text-[#f3f4f6]">
                      {Math.round(metronomeVolume * 100)}%
                    </span>
                  </div>
                  <div className="flex items-center gap-2">
                    <button
                      type="button"
                      onClick={() => setMetronomeVolume(metronomeVolume > 0 ? 0 : 0.75)}
                      className="text-[#94a3b8] hover:text-[#f3f4f6] cursor-pointer"
                      title={metronomeVolume > 0 ? 'Mute' : 'Unmute'}
                    >
                      {metronomeVolume === 0 ? (
                        <VolumeX className="w-3.5 h-3.5" />
                      ) : (
                        <Volume2 className="w-3.5 h-3.5" />
                      )}
                    </button>
                    <input
                      type="range"
                      aria-label="Metronome volume"
                      min={0}
                      max={100}
                      value={Math.round(metronomeVolume * 100)}
                      onChange={(e) => setMetronomeVolume(Number(e.target.value) / 100)}
                      className="flex-1 cursor-pointer"
                    />
                  </div>
                </div>

              </div>
            )}
          </div>
        </div>

        {/* Right: Audio source + Synth Volume + Scale + Fretboard */}
        <div className="flex items-center gap-2">
          <div className="relative" ref={synthMenuRef}>
            <div className="hidden lg:flex items-center bg-[#121417] border border-[#323845] rounded-md p-0.5 text-xs">
              <button
                type="button"
                disabled={!audioUrls.original}
                onClick={() => setAudioSource('original')}
                title={audioUrls.original ? 'Play original mix synced to tab' : 'Available for uploaded songs'}
                className={`px-2 py-0.5 rounded-[4px] transition-colors ${
                  !audioUrls.original
                    ? 'text-[#64748b] cursor-not-allowed'
                    : audioSource === 'original'
                      ? 'bg-[#22262e] text-[#f3f4f6] font-medium border border-[#3c4352] cursor-pointer'
                      : 'text-[#94a3b8] hover:text-[#f3f4f6] cursor-pointer'
                }`}
              >
                Original
              </button>
              <button
                type="button"
                disabled={!audioUrls.guitar}
                onClick={() => setAudioSource('guitar')}
                title={audioUrls.guitar ? 'Play isolated guitar stem synced to tab' : 'Available for uploaded songs'}
                className={`px-2 py-0.5 rounded-[4px] transition-colors ${
                  !audioUrls.guitar
                    ? 'text-[#64748b] cursor-not-allowed'
                    : audioSource === 'guitar'
                      ? 'bg-[#22262e] text-[#f3f4f6] font-medium border border-[#3c4352] cursor-pointer'
                      : 'text-[#94a3b8] hover:text-[#f3f4f6] cursor-pointer'
                }`}
              >
                Guitar
              </button>
              <button
                type="button"
                onClick={() => {
                  if (audioSource !== 'synth') {
                    setAudioSource('synth');
                  } else {
                    setSynthOpen((o) => !o);
                  }
                }}
                className={`px-2.5 py-0.5 rounded-[4px] flex items-center gap-1.5 cursor-pointer transition-colors ${
                  audioSource === 'synth'
                    ? 'bg-[#22262e] hover:bg-[#2a303a] text-[#f3f4f6] font-medium border border-[#3c4352]'
                    : 'text-[#94a3b8] hover:text-[#f3f4f6]'
                }`}
                title="Switch to Synth or adjust Synth volume"
              >
                {synthVolume === 0 ? (
                  <VolumeX className="w-3.5 h-3.5 text-[#94a3b8]" />
                ) : (
                  <Volume2 className="w-3.5 h-3.5 text-[#60a5fa]" />
                )}
                <span>Synth</span>
                <span className="font-mono text-[10px] text-[#94a3b8] tabular-nums">
                  {Math.round(synthVolume * 100)}%
                </span>
              </button>
            </div>

            {synthOpen && (
              <div className="absolute bottom-full mb-2 right-0 w-56 rounded-lg border border-[#3c4352] bg-[#191c21] p-3.5 shadow-xl space-y-2.5 z-30">
                <div className="flex items-center justify-between text-xs">
                  <span className="font-semibold text-[#f3f4f6]">Synth Volume</span>
                  <div className="flex items-center gap-2.5">
                    <span className="font-mono tabular-nums text-[#f3f4f6]">
                      {Math.round(synthVolume * 100)}%
                    </span>
                    <button
                      type="button"
                      onClick={() => setSynthVolume(0.75)}
                      className="text-[11px] text-[#94a3b8] hover:text-[#f3f4f6] cursor-pointer"
                    >
                      Reset
                    </button>
                  </div>
                </div>
                <div className="flex items-center gap-2">
                  <button
                    type="button"
                    onClick={() => setSynthVolume(synthVolume > 0 ? 0 : 0.75)}
                    className="text-[#94a3b8] hover:text-[#f3f4f6] cursor-pointer"
                    title={synthVolume > 0 ? 'Mute synth' : 'Unmute synth'}
                  >
                    {synthVolume === 0 ? (
                      <VolumeX className="w-3.5 h-3.5" />
                    ) : (
                      <Volume2 className="w-3.5 h-3.5" />
                    )}
                  </button>
                  <input
                    type="range"
                    aria-label="Synth volume"
                    min={0}
                    max={100}
                    value={Math.round(synthVolume * 100)}
                    onChange={(e) => setSynthVolume(Number(e.target.value) / 100)}
                    className="flex-1 cursor-pointer"
                  />
                </div>
              </div>
            )}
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
