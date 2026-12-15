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

  const clampedBoxMin = Math.max(Math.max(1, startFret), boxMin);
  const clampedBoxMax = Math.min(endFret, boxMax);
  const showBoxRect = clampedBoxMax >= clampedBoxMin;
  const boxX = leftPad + nutWidth + (clampedBoxMin - Math.max(1, startFret)) * fretWidth + 3;
  const boxW = (clampedBoxMax - clampedBoxMin + 1) * fretWidth - 6;

  return (
    <div className="h-full flex flex-col bg-[#121215] select-none">
      {/* Fretboard Header */}
      <div className="h-8 px-4 border-b border-[#1e1e24] flex items-center justify-between text-xs shrink-0">
        <div className="flex items-center gap-3">
          {keyInfo ? (
            <span className="font-medium text-[#ececef]">
              {keyInfo.tonic} {SCALE_LABELS[keyInfo.scale]}
            </span>
          ) : (
            <span className="font-medium text-[#d4d4dc]">Fretboard</span>
          )}
          <span className="text-[#71717e] font-mono tabular-nums">
            Position: Frets {boxMin}–{boxMax}
          </span>
        </div>

        {/* Legend + Controls */}
        <div className="flex items-center gap-3">
          <div className="hidden md:flex items-center gap-3 text-[11px] text-[#8b8b96] mr-2">
            <span className="flex items-center gap-1.5">
              <span className="w-2.5 h-2.5 rounded-full bg-[#e5a044] inline-block" /> Playing
            </span>
            <span className="flex items-center gap-1.5">
              <span className="w-2.5 h-2.5 rounded-full border border-[#e5a044]/80 inline-block" /> Next
            </span>
            {showScale && (
              <>
                <span className="flex items-center gap-1.5">
                  <span className="w-2 h-2 rounded-[2px] border border-[#d4d4dc]/80 bg-[#d4d4dc]/15 inline-block" /> Root
                </span>
                <span className="flex items-center gap-1.5">
                  <span className="w-2 h-2 bg-[#dc4a4a] rotate-45 inline-block" /> Out of scale
                </span>
              </>
            )}
          </div>

          <button
            type="button"
            onClick={onToggleLabelMode}
            className="px-2 py-0.5 rounded-md border border-[#25252c] bg-[#151518] text-[#d4d4dc] hover:text-white hover:border-[#34343e] font-mono text-[11px] transition-colors cursor-pointer"
            title="Toggle fret number or note name"
          >
            Label: {labelMode === 'fret' ? 'Fret' : 'Note'}
          </button>

          <div className="flex items-center bg-[#0e0e10] border border-[#25252c] rounded-md p-0.5 text-[11px]">
            <button
              type="button"
              onClick={() => onChangeViewMode('box')}
              className={`px-2 py-0.5 rounded-[4px] transition-colors cursor-pointer ${
                viewMode === 'box'
                  ? 'bg-[#1e1e24] text-[#ececef]'
                  : 'text-[#71717e] hover:text-[#d4d4dc]'
              }`}
            >
              Active Box
            </button>
            <button
              type="button"
              onClick={() => onChangeViewMode('full')}
              className={`px-2 py-0.5 rounded-[4px] transition-colors cursor-pointer ${
                viewMode === 'full'
                  ? 'bg-[#1e1e24] text-[#ececef]'
                  : 'text-[#71717e] hover:text-[#d4d4dc]'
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
          {/* Rosewood-charcoal fretboard surface */}
          <rect
            x={leftPad + nutWidth}
            y={topPad - 8}
            width={neckWidth}
            height={boardHeight + 16}
            rx={3}
            fill="#171619"
            stroke="#26252c"
            strokeWidth={1}
          />

          {/* Bone nut */}
          {startFret === 0 && (
            <line
              x1={leftPad + nutWidth}
              y1={topPad - 8}
              x2={leftPad + nutWidth}
              y2={topPad + boardHeight + 8}
              stroke="#8c8a96"
              strokeWidth={3}
            />
          )}

          {/* Active Fret Position Box (compositor-only transform glide) */}
          {showBoxRect && (
            <rect
              className="fret-box-rect"
              x={0}
              y={topPad - 10}
              width={100}
              height={boardHeight + 20}
              rx={5}
              style={{
                transform: `translateX(${boxX}px) scaleX(${boxW / 100})`,
              }}
              fill="rgba(229, 160, 68, 0.055)"
              stroke="rgba(229, 160, 68, 0.34)"
              strokeWidth={1.2}
              vectorEffect="non-scaling-stroke"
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
                  stroke="#2b2a33"
                  strokeWidth={1}
                />
                <text
                  x={centerX}
                  y={14}
                  textAnchor="middle"
                  fill={isInlay ? '#9898a6' : '#52525e'}
                  fontSize={10}
                  fontFamily="IBM Plex Mono, ui-monospace, monospace"
                >
                  {fret}
                </text>
                {isInlay && fret !== 12 && (
                  <circle cx={centerX} cy={topPad + boardHeight / 2} r={3.5} fill="#25242c" />
                )}
                {fret === 12 && (
                  <>
                    <circle cx={centerX} cy={topPad + stringSpacing * 1.5} r={3.5} fill="#2d2c36" />
                    <circle cx={centerX} cy={topPad + stringSpacing * 3.5} r={3.5} fill="#2d2c36" />
                  </>
                )}
              </g>
            );
          })}

          {startFret === 0 && (
            <text
              x={getFretCenterX(0)}
              y={14}
              textAnchor="middle"
              fill="#71717e"
              fontSize={10}
              fontFamily="IBM Plex Mono, ui-monospace, monospace"
            >
              0
            </text>
          )}

          {/* 6 Strings (1 = high e on top, 6 = low E on bottom) */}
          {STRING_LABELS.map((label, idx) => {
            const stringNum = idx + 1;
            const y = getStringY(stringNum);
            const thickness = 0.8 + idx * 0.24;
            return (
              <g key={`string-${stringNum}`}>
                <text
                  x={leftPad - 14}
                  y={y + 4}
                  textAnchor="middle"
                  fill="#71717e"
                  fontSize={11}
                  fontFamily="IBM Plex Mono, ui-monospace, monospace"
                >
                  {label}
                </text>
                <line
                  x1={leftPad + nutWidth}
                  y1={y}
                  x2={svgWidth - rightPad}
                  y2={y}
                  stroke="#3b3a45"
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
                  {/* 1. Scale shape dots (warm ivory roots + muted stone scale notes) */}
                  {showScale && inScale && !active && (
                    isRoot ? (
                      <rect
                        x={cx - 5}
                        y={y - 5}
                        width={10}
                        height={10}
                        rx={2}
                        fill={inBox ? 'rgba(236, 236, 239, 0.22)' : 'rgba(236, 236, 239, 0.08)'}
                        stroke={inBox ? 'rgba(236, 236, 239, 0.85)' : 'rgba(236, 236, 239, 0.32)'}
                        strokeWidth={1.2}
                      />
                    ) : (
                      <circle
                        cx={cx}
                        cy={y}
                        r={inBox ? 4 : 2.8}
                        fill={inBox ? 'rgba(180, 180, 194, 0.5)' : 'rgba(113, 113, 126, 0.3)'}
                      />
                    )
                  )}

                  {/* 2. Next-beat preview (hollow dashed amber circle) */}
                  {next && !active && (
                    <circle
                      cx={cx}
                      cy={y}
                      r={8.5}
                      fill="none"
                      stroke="#e5a044"
                      strokeOpacity={0.75}
                      strokeWidth={1.5}
                      strokeDasharray="3 2"
                    />
                  )}

                  {/* 3. Selected note ring (clicked in tab — cool steel blue) */}
                  {selected && (
                    <circle
                      cx={cx}
                      cy={y}
                      r={11.5}
                      fill="none"
                      stroke="#60a5fa"
                      strokeWidth={1.6}
                    />
                  )}

                  {/* 4. Active playing note */}
                  {active && (
                    <>
                      {showScale && !inScale ? (
                        <polygon
                          points={`${cx},${y - 10} ${cx + 10},${y} ${cx},${y + 10} ${cx - 10},${y}`}
                          fill="#dc4a4a"
                          stroke="#fecaca"
                          strokeWidth={1}
                        />
                      ) : (
                        <circle
                          cx={cx}
                          cy={y}
                          r={9.5}
                          fill={active.track === 'Rhythm' ? '#6ba3be' : '#e5a044'}
                          stroke="#fef3c7"
                          strokeWidth={1.2}
                        />
                      )}
                      <text
                        x={cx}
                        y={y + 3.5}
                        textAnchor="middle"
                        fill="#0e0e10"
                        fontSize={labelMode === 'note' ? 8.5 : 9.5}
                        fontWeight={700}
                        fontFamily="IBM Plex Mono, ui-monospace, monospace"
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
