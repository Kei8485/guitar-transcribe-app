import {
  getMidiPitch,
  isPitchInScale,
  isRootPitch,
  midiToNoteName,
  SCALE_LABELS,
} from '../lib/music';
import type { FretNoteMarker } from '../store/playerStore';
import type { KeyInfo } from '../types/score';

type FretboardProps = {
  tuning: number[];
  capo?: number;
  activeNotes: FretNoteMarker[];
  nextNotes: FretNoteMarker[];
  selectedNotes: FretNoteMarker[];
  activeBox: [number, number];
  keyInfo?: KeyInfo;
  showScale: boolean;
  labelMode: 'fret' | 'note';
  viewMode: 'box' | 'full';
  onToggleLabelMode: () => void;
  onChangeViewMode: (mode: 'box' | 'full') => void;
};

const STRING_LABELS = ['e', 'B', 'G', 'D', 'A', 'E'] as const; // string 1 -> 6
const INLAY_FRETS = new Set([3, 5, 7, 9, 12, 15, 17, 19, 21]);

export function Fretboard({
  tuning,
  capo = 0,
  activeNotes,
  nextNotes,
  selectedNotes,
  activeBox,
  keyInfo,
  showScale,
  labelMode,
  viewMode,
  onToggleLabelMode,
  onChangeViewMode,
}: FretboardProps) {
  const [boxMin, boxMax] = activeBox;

  // In 'box' mode, show a focused window around the active hand box (plus open nut if close)
  const startFret = viewMode === 'box' ? Math.max(0, boxMin - 2) : 0;
  const endFret = viewMode === 'box' ? Math.min(22, Math.max(boxMax + 2, startFret + 8)) : 22;

  const fretCount = endFret - startFret;
  const leftPad = 42;
  const rightPad = 18;
  const topPad = 24;
  const bottomPad = 16;
  const stringSpacing = 22;
  const boardHeight = stringSpacing * 5;
  const svgHeight = topPad + boardHeight + bottomPad;

  // Fixed logical width; SVG scales responsively to 100% container width
  const svgWidth = 1080;
  const nutWidth = startFret === 0 ? 34 : 0;
  const neckWidth = svgWidth - leftPad - rightPad - nutWidth;
  const fretWidth = neckWidth / Math.max(1, fretCount);

  const getFretCenterX = (fret: number): number => {
    if (fret === 0 && startFret === 0) {
      return leftPad + nutWidth / 2;
    }
    const rel = fret - Math.max(1, startFret) + 0.5;
    return leftPad + nutWidth + rel * fretWidth;
  };

  const getFretLineX = (fret: number): number => {
    const rel = fret - Math.max(1, startFret) + 1;
    return leftPad + nutWidth + rel * fretWidth;
  };

  const getStringY = (stringNum: number): number => topPad + (stringNum - 1) * stringSpacing;

  const isMarkerMatch = (list: FretNoteMarker[], s: number, f: number) =>
    list.find((m) => m.string === s && m.fret === f);

  // Active box rectangle bounds
  const clampedBoxMin = Math.max(Math.max(1, startFret), boxMin);
  const clampedBoxMax = Math.min(endFret, boxMax);
  const showBoxRect = clampedBoxMax >= clampedBoxMin;
  const boxX = leftPad + nutWidth + (clampedBoxMin - Math.max(1, startFret)) * fretWidth + 3;
  const boxW = (clampedBoxMax - clampedBoxMin + 1) * fretWidth - 6;

  return (
    <div className="h-full flex flex-col bg-[#141619] select-none">
      {/* Fretboard Header */}
      <div className="h-8 px-4 border-b border-[#22252b] flex items-center justify-between text-xs shrink-0">
        <div className="flex items-center gap-3">
          {keyInfo ? (
            <span className="font-medium text-zinc-200">
              {keyInfo.tonic} {SCALE_LABELS[keyInfo.scale]}
            </span>
          ) : (
            <span className="font-medium text-zinc-300">Fretboard</span>
          )}
          <span className="text-zinc-500 font-mono tabular-nums">
            Active Box: Frets {boxMin}–{boxMax}
          </span>
        </div>

        {/* Legend + Controls */}
        <div className="flex items-center gap-3">
          <div className="hidden md:flex items-center gap-3 text-[11px] text-zinc-400 mr-2">
            <span className="flex items-center gap-1">
              <span className="w-2.5 h-2.5 rounded-full bg-cyan-400 inline-block" /> Playing
            </span>
            <span className="flex items-center gap-1">
              <span className="w-2.5 h-2.5 rounded-full border border-cyan-400 inline-block" /> Next
            </span>
            {showScale && (
              <>
                <span className="flex items-center gap-1">
                  <span className="w-2 h-2 rounded-xs border border-emerald-400/80 bg-emerald-400/20 inline-block" /> Root
                </span>
                <span className="flex items-center gap-1">
                  <span className="w-2 h-2 bg-red-500 rotate-45 inline-block" /> Out of scale
                </span>
              </>
            )}
          </div>

          <button
            type="button"
            onClick={onToggleLabelMode}
            className="px-2 py-0.5 rounded border border-[#272a30] bg-[#181a1d] text-zinc-300 hover:text-white font-mono text-[11px] cursor-pointer"
            title="Toggle fret number or note name"
          >
            Label: {labelMode === 'fret' ? 'Fret' : 'Note'}
          </button>

          <div className="flex items-center bg-[#111214] border border-[#272a30] rounded p-0.5 text-[11px]">
            <button
              type="button"
              onClick={() => onChangeViewMode('box')}
              className={`px-2 py-0.5 rounded-sm cursor-pointer ${
                viewMode === 'box' ? 'bg-zinc-700/60 text-zinc-100' : 'text-zinc-400 hover:text-zinc-200'
              }`}
            >
              Active Box
            </button>
            <button
              type="button"
              onClick={() => onChangeViewMode('full')}
              className={`px-2 py-0.5 rounded-sm cursor-pointer ${
                viewMode === 'full' ? 'bg-zinc-700/60 text-zinc-100' : 'text-zinc-400 hover:text-zinc-200'
              }`}
            >
              Full Neck
            </button>
          </div>
        </div>
      </div>

      {/* SVG Neck */}
      <div className="flex-1 min-h-0 px-2 py-1 flex items-center justify-center">
        <svg
          viewBox={`0 0 ${svgWidth} ${svgHeight}`}
          className="w-full h-full max-h-full"
          preserveAspectRatio="xMidYMid meet"
        >
          {/* Neck background */}
          <rect
            x={leftPad + nutWidth}
            y={topPad - 8}
            width={neckWidth}
            height={boardHeight + 16}
            rx={3}
            fill="#181a1d"
            stroke="#272a30"
            strokeWidth={1}
          />

          {/* Nut */}
          {startFret === 0 && (
            <line
              x1={leftPad + nutWidth}
              y1={topPad - 8}
              x2={leftPad + nutWidth}
              y2={topPad + boardHeight + 8}
              stroke="#71717a"
              strokeWidth={3}
            />
          )}

          {/* Active Fret Position Box */}
          {showBoxRect && (
            <rect
              x={boxX}
              y={topPad - 10}
              width={boxW}
              height={boardHeight + 20}
              rx={5}
              fill="rgba(34, 211, 238, 0.06)"
              stroke="rgba(34, 211, 238, 0.35)"
              strokeWidth={1.25}
            />
          )}

          {/* Fret wires & fret numbers */}
          {Array.from({ length: endFret - Math.max(1, startFret) + 1 }, (_, i) => {
            const fret = Math.max(1, startFret) + i;
            const lineX = getFretLineX(fret);
            const centerX = getFretCenterX(fret);
            const isInlay = INLAY_FRETS.has(fret);

            return (
              <g key={`fret-${fret}`}>
                <line
                  x1={lineX}
                  y1={topPad - 8}
                  x2={lineX}
                  y2={topPad + boardHeight + 8}
                  stroke="#2b2f36"
                  strokeWidth={1}
                />
                {/* Fret number at top */}
                <text
                  x={centerX}
                  y={14}
                  textAnchor="middle"
                  fill={isInlay ? '#a1a1aa' : '#52525b'}
                  fontSize={10}
                  fontFamily="ui-monospace, SFMono-Regular, Menlo, monospace"
                >
                  {fret}
                </text>
                {/* Subtle inlay dots */}
                {isInlay && fret !== 12 && (
                  <circle
                    cx={centerX}
                    cy={topPad + boardHeight / 2}
                    r={3.5}
                    fill="#262930"
                  />
                )}
                {fret === 12 && (
                  <>
                    <circle
                      cx={centerX}
                      cy={topPad + stringSpacing * 1.5}
                      r={3.5}
                      fill="#2e323a"
                    />
                    <circle
                      cx={centerX}
                      cy={topPad + stringSpacing * 3.5}
                      r={3.5}
                      fill="#2e323a"
                    />
                  </>
                )}
              </g>
            );
          })}

          {/* Open fret label */}
          {startFret === 0 && (
            <text
              x={getFretCenterX(0)}
              y={14}
              textAnchor="middle"
              fill="#71717a"
              fontSize={10}
              fontFamily="ui-monospace, SFMono-Regular, Menlo, monospace"
            >
              0
            </text>
          )}

          {/* 6 Strings (1 = high e on top, 6 = low E on bottom) */}
          {STRING_LABELS.map((label, idx) => {
            const stringNum = idx + 1;
            const y = getStringY(stringNum);
            const thickness = 0.8 + idx * 0.25;
            return (
              <g key={`string-${stringNum}`}>
                <text
                  x={leftPad - 14}
                  y={y + 4}
                  textAnchor="middle"
                  fill="#71717a"
                  fontSize={11}
                  fontFamily="ui-monospace, SFMono-Regular, Menlo, monospace"
                >
                  {label}
                </text>
                <line
                  x1={leftPad + nutWidth}
                  y1={y}
                  x2={svgWidth - rightPad}
                  y2={y}
                  stroke="#3f4451"
                  strokeWidth={thickness}
                />
              </g>
            );
          })}

          {/* Scale overlay + Next + Active + Selected notes */}
          {Array.from({ length: 6 }, (_, sIdx) => {
            const stringNum = sIdx + 1;
            const y = getStringY(stringNum);

            return Array.from({ length: endFret - startFret + 1 }, (_, fOffset) => {
              const fret = startFret + fOffset;
              const cx = getFretCenterX(fret);
              const midi = getMidiPitch(tuning, stringNum, fret, capo);
              const inScale = isPitchInScale(midi, keyInfo);
              const isRoot = isRootPitch(midi, keyInfo);
              const inBox = fret >= boxMin && fret <= boxMax;

              const active = isMarkerMatch(activeNotes, stringNum, fret);
              const next = isMarkerMatch(nextNotes, stringNum, fret);
              const selected = isMarkerMatch(selectedNotes, stringNum, fret);
              const labelText = labelMode === 'note' ? midiToNoteName(midi) : String(fret);

              return (
                <g key={`n-${stringNum}-${fret}`}>
                  {/* 1. Scale shape dots (when enabled and not currently active) */}
                  {showScale && inScale && !active && (
                    isRoot ? (
                      <rect
                        x={cx - 5}
                        y={y - 5}
                        width={10}
                        height={10}
                        rx={2}
                        fill={inBox ? 'rgba(52, 211, 153, 0.28)' : 'rgba(52, 211, 153, 0.12)'}
                        stroke={inBox ? 'rgba(52, 211, 153, 0.85)' : 'rgba(52, 211, 153, 0.35)'}
                        strokeWidth={1.2}
                      />
                    ) : (
                      <circle
                        cx={cx}
                        cy={y}
                        r={inBox ? 4.2 : 3}
                        fill={inBox ? 'rgba(52, 211, 153, 0.45)' : 'rgba(113, 113, 122, 0.32)'}
                      />
                    )
                  )}

                  {/* 2. Next-beat preview (hollow circle) */}
                  {next && !active && (
                    <circle
                      cx={cx}
                      cy={y}
                      r={8.5}
                      fill="none"
                      stroke="#22d3ee"
                      strokeOpacity={0.75}
                      strokeWidth={1.5}
                      strokeDasharray="3 2"
                    />
                  )}

                  {/* 3. Selected note ring (clicked in tab) */}
                  {selected && (
                    <circle
                      cx={cx}
                      cy={y}
                      r={11.5}
                      fill="none"
                      stroke="#f4f4f5"
                      strokeWidth={1.5}
                    />
                  )}

                  {/* 4. Active playing note */}
                  {active && (
                    <>
                      {showScale && !inScale ? (
                        /* Out-of-scale played note -> red diamond */
                        <polygon
                          points={`${cx},${y - 10} ${cx + 10},${y} ${cx},${y + 10} ${cx - 10},${y}`}
                          fill="#ef4444"
                          stroke="#fecaca"
                          strokeWidth={1}
                        />
                      ) : (
                        <circle
                          cx={cx}
                          cy={y}
                          r={9.5}
                          fill={active.track === 'Rhythm' ? '#10b981' : '#06b6d4'}
                          stroke="#ecfeff"
                          strokeWidth={1.2}
                        />
                      )}
                      <text
                        x={cx}
                        y={y + 3.5}
                        textAnchor="middle"
                        fill="#090a0c"
                        fontSize={labelMode === 'note' ? 8.5 : 9.5}
                        fontWeight={700}
                        fontFamily="ui-monospace, SFMono-Regular, Menlo, monospace"
                      >
                        {labelText}
                      </text>
                    </>
                  )}
                </g>
              );
            });
          })}
        </svg>
      </div>
    </div>
  );
}
