import { ChevronLeft, ChevronRight } from 'lucide-react';
import { getNeckRangeSummary, SCALE_LABELS } from '../lib/music';
import { usePlayerStore } from '../store/playerStore';
import type { ScaleType, TrackViewMode } from '../types/score';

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
  } = usePlayerStore();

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
            return (
              <button
                key={btn.id}
                type="button"
                onClick={() => setTrackView(btn.id)}
                className={`px-3 py-1 text-xs font-medium rounded-md flex items-center gap-1.5 transition-all duration-150 cursor-pointer ${
                  active
                    ? 'bg-[#252b36] text-[#f3f4f6] border border-[#475569]/70 shadow-sm'
                    : 'text-[#94a3b8] hover:text-[#f3f4f6] hover:bg-[#1c2028] border border-transparent'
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

        {/* Phrase Navigator */}
        {phraseCount > 0 && (
          <div className="flex items-center gap-1.5 text-xs select-none">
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
