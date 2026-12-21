import { useRef, useState } from 'react';
import { Link } from 'react-router-dom';
import { ChevronLeft, ChevronRight, FolderOpen, RotateCcw, Upload } from 'lucide-react';
import { DEMO_SCORE } from '../data/demoScore';
import { getNeckRangeSummary, SCALE_LABELS } from '../lib/music';
import { usePlayerStore } from '../store/playerStore';
import type { ScaleType, Score, TrackViewMode } from '../types/score';

type PlayerHeaderProps = {
  onSelectPhrase: (phraseIndex: number) => void;
};

const MINOR_SCALES: ScaleType[] = ['minorPent', 'minor', 'blues'];
const MAJOR_SCALES: ScaleType[] = ['majorPent', 'major'];

export function PlayerHeader({ onSelectPhrase }: PlayerHeaderProps) {
  const {
    score,
    trackView,
    setTrackView,
    activePhraseIndex,
    scaleOverride,
    setScaleOverride,
    loadScore,
    resetDemoScore,
  } = usePlayerStore();

  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const [loadError, setLoadError] = useState<string | null>(null);

  const hasRhythmTrack = score.tracks.some((t) => t.name === 'Rhythm');
  const isCustomScore = score !== DEMO_SCORE;

  const handleFileChange = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    e.target.value = '';
    if (!file) return;
    try {
      const text = await file.text();
      const parsed = JSON.parse(text) as Partial<Score>;
      if (
        parsed?.version !== 1 ||
        !Array.isArray(parsed.tuning) ||
        parsed.tuning.length !== 6 ||
        !Array.isArray(parsed.tracks) ||
        parsed.tracks.length === 0 ||
        !parsed.tempo?.bpm
      ) {
        setLoadError('Invalid .score.json file');
        return;
      }
      setLoadError(null);
      loadScore(parsed as Score);
    } catch {
      setLoadError('Could not parse JSON');
    }
  };

  const activeTrack =
    score.tracks.find((t) => t.name.toLowerCase() === (trackView === 'rhythm' ? 'rhythm' : 'lead')) ??
    score.tracks[0];

  const neckSummary = activeTrack ? getNeckRangeSummary(activeTrack.bars) : 'Open position';
  const detectedScale = score.key?.scale ?? 'minorPent';
  const isMajorKey = detectedScale === 'major' || detectedScale === 'majorPent';
  const scaleOptions = isMajorKey ? MAJOR_SCALES : MINOR_SCALES;
  const currentScale: ScaleType =
    scaleOverride && scaleOptions.includes(scaleOverride) ? scaleOverride : detectedScale;
  const tonic = score.key?.tonic ?? 'A';
  const phraseCount = score.phrases.length;

  const trackButtons: { id: TrackViewMode; label: string }[] = [
    { id: 'lead', label: 'Lead' },
    { id: 'rhythm', label: 'Rhythm' },
    { id: 'both', label: 'Both (Split)' },
  ];

  return (
    <header className="shrink-0 bg-[#191c21] border-b border-[#2b303a]">
      {/* Top row: Title, Track Switcher, Phrase Nav */}
      <div className="h-12 px-4 flex items-center justify-between gap-4">
        <div className="flex items-center gap-3 min-w-0">
          <h1 className="text-sm font-semibold tracking-tight text-[#f3f4f6] truncate">
            {score.title}
          </h1>
          <span className="text-xs font-mono text-[#94a3b8] tabular-nums shrink-0 px-2 py-0.5 rounded bg-[#121417] border border-[#2b303a]">
            {score.tempo.bpm} BPM · {score.timeSignature[0]}/{score.timeSignature[1]}
          </span>
        </div>

        {/* Track Switcher (Hardware segmented control with track status dots) */}
        <div className="flex items-center bg-[#121417] border border-[#2b303a] rounded-lg p-1 gap-0.5 select-none">
          {trackButtons.map((btn) => {
            const active = trackView === btn.id;
            const disabled = !hasRhythmTrack && (btn.id === 'rhythm' || btn.id === 'both');
            return (
              <button
                key={btn.id}
                type="button"
                disabled={disabled}
                onClick={() => setTrackView(btn.id)}
                title={disabled ? 'No Rhythm track in this score' : undefined}
                className={`px-3 py-1 text-xs font-medium rounded-md flex items-center gap-1.5 transition-all duration-150 ${
                  disabled
                    ? 'text-[#475569] opacity-45 cursor-not-allowed border border-transparent'
                    : active
                      ? 'bg-[#252b36] text-[#f3f4f6] border border-[#475569]/70 shadow-sm cursor-pointer'
                      : 'text-[#94a3b8] hover:text-[#f3f4f6] hover:bg-[#1c2028] border border-transparent cursor-pointer'
                }`}
              >
                {btn.id === 'lead' && (
                  <span
                    className={`w-1.5 h-1.5 rounded-full transition-colors ${
                      active ? 'bg-[#60a5fa]' : 'bg-[#475569]'
                    }`}
                  />
                )}
                {btn.id === 'rhythm' && (
                  <span
                    className={`w-1.5 h-1.5 rounded-full transition-colors ${
                      active ? 'bg-[#10b981]' : 'bg-[#475569]'
                    }`}
                  />
                )}
                {btn.id === 'both' && (
                  <span className="flex items-center -space-x-0.5">
                    <span
                      className={`w-1.5 h-1.5 rounded-full ${
                        active ? 'bg-[#60a5fa]' : 'bg-[#475569]'
                      }`}
                    />
                    <span
                      className={`w-1.5 h-1.5 rounded-full ${
                        active ? 'bg-[#10b981]' : 'bg-[#64748b]'
                      }`}
                    />
                  </span>
                )}
                <span>{btn.label}</span>
              </button>
            );
          })}
        </div>

        {/* Right controls: Load JSON + Phrase Navigator */}
        <div className="flex items-center gap-2.5 text-xs select-none shrink-0">
          <input
            ref={fileInputRef}
            type="file"
            accept=".json,application/json"
            onChange={handleFileChange}
            className="hidden"
          />
          {loadError && (
            <span className="text-[#f87171] font-medium">{loadError}</span>
          )}
          <Link
            to="/upload"
            className="px-2.5 py-1.5 rounded-md border border-[#3b82f6]/50 bg-[#2563eb]/20 text-[#bfdbfe] hover:bg-[#2563eb]/35 hover:text-white flex items-center gap-1.5 transition-colors"
            title="Upload audio or video to transcribe"
          >
            <Upload className="w-3.5 h-3.5 text-[#60a5fa]" />
            <span>Upload</span>
          </Link>
          <button
            type="button"
            onClick={() => fileInputRef.current?.click()}
            className="px-2.5 py-1.5 rounded-md border border-[#3c4352] bg-[#22262e] text-[#e2e8f0] hover:bg-[#2a303a] hover:text-white flex items-center gap-1.5 transition-colors cursor-pointer"
            title="Preview a local .score.json file"
          >
            <FolderOpen className="w-3.5 h-3.5 text-[#60a5fa]" />
            <span>Load JSON</span>
          </button>
          {isCustomScore && (
            <button
              type="button"
              onClick={() => {
                setLoadError(null);
                resetDemoScore();
              }}
              className="p-1.5 rounded-md border border-[#3c4352] bg-[#22262e] text-[#cbd5e1] hover:bg-[#2a303a] hover:text-white transition-colors cursor-pointer"
              title="Reset to built-in demo"
            >
              <RotateCcw className="w-3.5 h-3.5" />
            </button>
          )}

          {phraseCount > 0 && (
            <div className="flex items-center gap-1.5">
              <button
                type="button"
                disabled={activePhraseIndex <= 0}
                onClick={() => onSelectPhrase(Math.max(0, activePhraseIndex - 1))}
                className="p-1.5 rounded-md border border-[#3c4352] bg-[#22262e] text-[#f3f4f6] hover:bg-[#2a303a] disabled:opacity-35 disabled:cursor-not-allowed transition-colors cursor-pointer"
                title="Previous phrase"
              >
                <ChevronLeft className="w-3.5 h-3.5" />
              </button>
              <span className="font-mono tabular-nums text-[#f3f4f6] font-medium px-2">
                Phrase {activePhraseIndex + 1}/{phraseCount}
              </span>
              <button
                type="button"
                disabled={activePhraseIndex >= phraseCount - 1}
                onClick={() => onSelectPhrase(Math.min(phraseCount - 1, activePhraseIndex + 1))}
                className="p-1.5 rounded-md border border-[#3c4352] bg-[#22262e] text-[#f3f4f6] hover:bg-[#2a303a] disabled:opacity-35 disabled:cursor-not-allowed transition-colors cursor-pointer"
                title="Next phrase"
              >
                <ChevronRight className="w-3.5 h-3.5" />
              </button>
            </div>
          )}
        </div>
      </div>

      {/* Compact info strip */}
      <div className="h-9 px-4 border-t border-[#242832] bg-[#15181d] flex items-center gap-4 text-xs text-[#cbd5e1] overflow-x-auto">
        <div className="flex items-center gap-2 shrink-0">
          <label htmlFor="scale-select" className="text-[#94a3b8] font-medium">
            Key
          </label>
          <span className="text-[#fbbf24] font-semibold font-mono">
            {tonic} {isMajorKey ? 'maj' : 'min'}
          </span>
          <select
            id="scale-select"
            name="scale"
            value={currentScale}
            onChange={(e) => setScaleOverride(e.target.value as ScaleType)}
            className="studio-select min-w-[144px]"
          >
            {scaleOptions.map((sc) => (
              <option key={sc} value={sc}>
                {SCALE_LABELS[sc]}
              </option>
            ))}
          </select>
        </div>

        <span className="text-[#323845]" aria-hidden="true">|</span>

        <div className="shrink-0">
          <span className="text-[#94a3b8]">Tuning: </span>
          <span className="text-[#f3f4f6] font-mono">{score.tuningName}</span>
        </div>

        <span className="text-[#323845]" aria-hidden="true">|</span>

        <div className="shrink-0">
          <span className="text-[#94a3b8]">Neck: </span>
          <span className="text-[#f3f4f6] font-mono tabular-nums">{neckSummary}</span>
        </div>
      </div>
    </header>
  );
}
