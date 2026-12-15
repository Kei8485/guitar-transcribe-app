import { ChevronLeft, ChevronRight } from 'lucide-react';
import { getNeckRangeSummary, SCALE_LABELS } from '../lib/music';
import { usePlayerStore } from '../store/playerStore';
import type { ScaleType, TrackViewMode } from '../types/score';

type PlayerHeaderProps = {
  onSelectPhrase: (phraseIndex: number) => void;
};

const SCALE_OPTIONS: ScaleType[] = ['minorPent', 'minor', 'blues', 'major', 'majorPent'];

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
  const currentScale: ScaleType = scaleOverride ?? score.key?.scale ?? 'minorPent';
  const tonic = score.key?.tonic ?? 'A';
  const phraseCount = score.phrases.length;

  const trackButtons: { id: TrackViewMode; label: string }[] = [
    { id: 'lead', label: 'Lead' },
    { id: 'rhythm', label: 'Rhythm' },
    { id: 'both', label: 'Both' },
  ];

  return (
    <header className="shrink-0 bg-[#181a1d] border-b border-[#272a30] select-none">
      {/* Top row: Title, Track Switcher, Phrase Nav */}
      <div className="h-10 px-4 flex items-center justify-between gap-4">
        <div className="flex items-center gap-3 min-w-0">
          <span className="text-sm font-semibold text-zinc-100 truncate">
            {score.title}
          </span>
          <span className="text-xs font-mono text-zinc-500 tabular-nums shrink-0">
            {score.tempo.bpm} BPM · {score.timeSignature[0]}/{score.timeSignature[1]}
          </span>
        </div>

        {/* Track Switcher */}
        <div className="flex items-center bg-[#111214] border border-[#272a30] rounded p-0.5">
          {trackButtons.map((btn) => {
            const active = trackView === btn.id;
            return (
              <button
                key={btn.id}
                type="button"
                onClick={() => setTrackView(btn.id)}
                className={`px-2.5 py-0.5 text-xs font-medium rounded-sm transition-colors cursor-pointer ${
                  active
                    ? 'bg-cyan-500/20 text-cyan-300 border border-cyan-500/40'
                    : 'text-zinc-400 hover:text-zinc-200 border border-transparent'
                }`}
              >
                {btn.label}
              </button>
            );
          })}
        </div>

        {/* Phrase Navigator */}
        {phraseCount > 0 && (
          <div className="flex items-center gap-1.5 text-xs">
            <button
              type="button"
              disabled={activePhraseIndex <= 0}
              onClick={() => onSelectPhrase(Math.max(0, activePhraseIndex - 1))}
              className="p-1 rounded border border-[#272a30] bg-[#111214] text-zinc-300 hover:text-white disabled:opacity-35 disabled:cursor-not-allowed cursor-pointer"
              title="Previous phrase"
            >
              <ChevronLeft className="w-3.5 h-3.5" />
            </button>
            <span className="font-mono tabular-nums text-zinc-300 px-1">
              Phrase {activePhraseIndex + 1}/{phraseCount}
            </span>
            <button
              type="button"
              disabled={activePhraseIndex >= phraseCount - 1}
              onClick={() => onSelectPhrase(Math.min(phraseCount - 1, activePhraseIndex + 1))}
              className="p-1 rounded border border-[#272a30] bg-[#111214] text-zinc-300 hover:text-white disabled:opacity-35 disabled:cursor-not-allowed cursor-pointer"
              title="Next phrase"
            >
              <ChevronRight className="w-3.5 h-3.5" />
            </button>
          </div>
        )}
      </div>

      {/* Compact info strip */}
      <div className="h-8 px-4 border-t border-[#22252b] bg-[#141619] flex items-center gap-4 text-xs text-zinc-400 overflow-x-auto">
        <div className="flex items-center gap-1.5 shrink-0">
          <span className="text-zinc-500">Key:</span>
          <span className="text-zinc-200 font-medium">{tonic}</span>
          <select
            aria-label="Scale overlay"
            value={currentScale}
            onChange={(e) => setScaleOverride(e.target.value as ScaleType)}
            className="bg-[#111214] border border-[#272a30] rounded px-1.5 py-0.5 text-xs text-zinc-200 focus:outline-none focus:border-cyan-500 cursor-pointer"
          >
            {SCALE_OPTIONS.map((sc) => (
              <option key={sc} value={sc}>
                {SCALE_LABELS[sc]}
              </option>
            ))}
          </select>
        </div>

        <span className="text-zinc-700">|</span>

        <div className="shrink-0">
          <span className="text-zinc-500">Tuning: </span>
          <span className="text-zinc-200 font-mono">{score.tuningName}</span>
        </div>

        <span className="text-zinc-700">|</span>

        <div className="shrink-0">
          <span className="text-zinc-500">Neck: </span>
          <span className="text-zinc-200 font-mono tabular-nums">{neckSummary}</span>
        </div>
      </div>
    </header>
  );
}
