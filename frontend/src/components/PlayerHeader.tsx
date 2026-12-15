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
    { id: 'both', label: 'Both (Split)' },
  ];

  return (
    <header className="shrink-0 bg-[#151518] border-b border-[#25252c]">
      {/* Top row: Title, Track Switcher, Phrase Nav */}
      <div className="h-11 px-4 flex items-center justify-between gap-4">
        <div className="flex items-center gap-3 min-w-0">
          <h1 className="text-sm font-semibold tracking-tight text-[#ececef] truncate">
            {score.title}
          </h1>
          <span className="text-xs font-mono text-[#71717e] tabular-nums shrink-0">
            {score.tempo.bpm} BPM · {score.timeSignature[0]}/{score.timeSignature[1]}
          </span>
        </div>

        {/* Track Switcher */}
        <div className="flex items-center bg-[#0e0e10] border border-[#25252c] rounded-md p-0.5 select-none">
          {trackButtons.map((btn) => {
            const active = trackView === btn.id;
            return (
              <button
                key={btn.id}
                type="button"
                onClick={() => setTrackView(btn.id)}
                className={`px-3 py-1 text-xs font-medium rounded-[5px] transition-all duration-150 cursor-pointer ${
                  active
                    ? 'bg-[#e5a044]/15 text-[#f2b45e] border border-[#e5a044]/40'
                    : 'text-[#9898a6] hover:text-[#ececef] border border-transparent'
                }`}
              >
                {btn.label}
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
              className="p-1 rounded-md border border-[#25252c] bg-[#0e0e10] text-[#9898a6] hover:text-[#ececef] hover:border-[#34343e] disabled:opacity-35 disabled:cursor-not-allowed transition-colors cursor-pointer"
              title="Previous phrase"
            >
              <ChevronLeft className="w-3.5 h-3.5" />
            </button>
            <span className="font-mono tabular-nums text-[#d4d4dc] px-1.5">
              Phrase {activePhraseIndex + 1}/{phraseCount}
            </span>
            <button
              type="button"
              disabled={activePhraseIndex >= phraseCount - 1}
              onClick={() => onSelectPhrase(Math.min(phraseCount - 1, activePhraseIndex + 1))}
              className="p-1 rounded-md border border-[#25252c] bg-[#0e0e10] text-[#9898a6] hover:text-[#ececef] hover:border-[#34343e] disabled:opacity-35 disabled:cursor-not-allowed transition-colors cursor-pointer"
              title="Next phrase"
            >
              <ChevronRight className="w-3.5 h-3.5" />
            </button>
          </div>
        )}
      </div>

      {/* Compact info strip */}
      <div className="h-9 px-4 border-t border-[#1e1e24] bg-[#121215] flex items-center gap-4 text-xs text-[#9898a6] overflow-x-auto">
        <div className="flex items-center gap-2 shrink-0">
          <label htmlFor="scale-select" className="text-[#636370]">
            Key
          </label>
          <span className="text-[#ececef] font-semibold font-mono">{tonic}</span>
          <select
            id="scale-select"
            name="scale"
            value={currentScale}
            onChange={(e) => setScaleOverride(e.target.value as ScaleType)}
            className="studio-select min-w-[136px]"
          >
            {SCALE_OPTIONS.map((sc) => (
              <option key={sc} value={sc}>
                {SCALE_LABELS[sc]}
              </option>
            ))}
          </select>
        </div>

        <span className="text-[#2b2b34]" aria-hidden="true">|</span>

        <div className="shrink-0">
          <span className="text-[#636370]">Tuning </span>
          <span className="text-[#d4d4dc] font-mono">{score.tuningName}</span>
        </div>

        <span className="text-[#2b2b34]" aria-hidden="true">|</span>

        <div className="shrink-0">
          <span className="text-[#636370]">Neck </span>
          <span className="text-[#d4d4dc] font-mono tabular-nums">{neckSummary}</span>
        </div>
      </div>
    </header>
  );
}
