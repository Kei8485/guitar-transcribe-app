import {
  getMidiPitch,
  isPitchInScale,
  isRootPitch,
  midiToIntervalLabel,
  midiToNoteName,
  SCALE_LABELS,
} from '../lib/music';
import type { FretNoteMarker } from '../store/playerStore';
import type { FretLabelMode, KeyInfo } from '../types/score';

type FretboardProps = {
  tuning: number[];
  capo?: number;
  activeNotes: FretNoteMarker[];
  nextNotes: FretNoteMarker[];
  selectedNotes: FretNoteMarker[];
  activeBox: [number, number];
  keyInfo?: KeyInfo;
  showScale: boolean;
  labelMode: FretLabelMode;
  viewMode: 'box' | 'full';
  showTrackToggle?: boolean;
  fretboardTrack?: 'lead' | 'rhythm';
  onChangeFretboardTrack?: (track: 'lead' | 'rhythm') => void;
  onChangeLabelMode: (mode: FretLabelMode) => void;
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
  showTrackToggle = false,
  fretboardTrack = 'lead',
  onChangeFretboardTrack,
  onChangeLabelMode,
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

  const getLabelText = (midi: number, fret: number): string => {
    if (labelMode === 'note') return midiToNoteName(midi);
    if (labelMode === 'interval') return midiToIntervalLabel(midi, keyInfo);
    return String(fret);
  };

  return (
    <div className="h-full flex flex-col bg-[#16191e] select-none">
      {/* Fretboard Header */}
      <div className="h-9 px-4 border-b border-[#2b303a] flex items-center justify-between text-xs shrink-0">
        <div className="flex items-center gap-3">
          {keyInfo ? (
            <span className="font-semibold text-[#f3f4f6]">
              {keyInfo.tonic} {SCALE_LABELS[keyInfo.scale]}
            </span>
          ) : (
            <span className="font-semibold text-[#f3f4f6]">Fretboard</span>
          )}
          <span className="text-[#94a3b8] font-mono tabular-nums">
            Active Box: Frets {boxMin}–{boxMax}
          </span>

          {showTrackToggle && onChangeFretboardTrack && (
            <div className="flex items-center bg-[#121417] border border-[#323845] rounded-md p-0.5 text-[11px] ml-1">
              <button
                type="button"
                onClick={() => onChangeFretboardTrack('lead')}
                className={`px-2 py-0.5 rounded-[4px] font-medium flex items-center gap-1 transition-colors cursor-pointer ${
                  fretboardTrack === 'lead'
                    ? 'bg-[#2a303a] text-[#f3f4f6]'
                    : 'text-[#94a3b8] hover:text-[#f3f4f6]'
                }`}
              >
                <span className="w-1.5 h-1.5 rounded-full bg-[#60a5fa]" />
                Lead
              </button>
              <button
                type="button"
                onClick={() => onChangeFretboardTrack('rhythm')}
                className={`px-2 py-0.5 rounded-[4px] font-medium flex items-center gap-1 transition-colors cursor-pointer ${
                  fretboardTrack === 'rhythm'
                    ? 'bg-[#2a303a] text-[#f3f4f6]'
                    : 'text-[#94a3b8] hover:text-[#f3f4f6]'
                }`}
              >
                <span className="w-1.5 h-1.5 rounded-full bg-[#10b981]" />
                Rhythm
              </button>
            </div>
          )}
        </div>

        {/* Legend + Controls */}
        <div className="flex items-center gap-3">
          <div className="hidden xl:flex items-center gap-3.5 text-[11px] text-[#cbd5e1] mr-1">
            <span className="flex items-center gap-1.5">
              <span
                className={`w-2.5 h-2.5 rounded-full inline-block ${
                  showTrackToggle && fretboardTrack === 'rhythm'
                    ? 'bg-[#10b981]'
                    : 'bg-[#3b82f6]'
                }`}
              />
              Playing
            </span>
            <span className="flex items-center gap-1.5">
              <span className="w-2.5 h-2.5 rounded-full border border-[#60a5fa] inline-block" /> Next
            </span>
            {showScale && (
              <>
                <span className="flex items-center gap-1.5">
                  <span className="w-2.5 h-2.5 rounded-[2px] border border-[#f59e0b] bg-[#f59e0b]/25 inline-block" /> Root
                </span>
                <span className="flex items-center gap-1.5">
                  <span className="w-2 h-2 bg-[#ef4444] rotate-45 inline-block" /> Out of scale
                </span>
              </>
            )}
          </div>

          <div className="flex items-center gap-1.5">
            <label htmlFor="fret-label-select" className="text-[#94a3b8] text-[11px]">
              Show
            </label>
            <select
              id="fret-label-select"
              name="fret-label"
              value={labelMode}
              onChange={(e) => onChangeLabelMode(e.target.value as FretLabelMode)}
              className="studio-select min-w-[116px]"
            >
              <option value="fret">Fret (0–22)</option>
              <option value="note">Note (A, C, D)</option>
              <option value="interval">Interval (R, b3, 5)</option>
            </select>
          </div>

          <div className="flex items-center bg-[#121417] border border-[#323845] rounded-md p-0.5 text-[11px]">
            <button
              type="button"
              onClick={() => onChangeViewMode('box')}
              className={`px-2.5 py-0.5 rounded-[4px] font-medium transition-colors cursor-pointer ${
                viewMode === 'box'
                  ? 'bg-[#2a303a] text-[#f3f4f6]'
                  : 'text-[#94a3b8] hover:text-[#f3f4f6]'
              }`}
            >
              Active Box
            </button>
            <button
              type="button"
              onClick={() => onChangeViewMode('full')}
              className={`px-2.5 py-0.5 rounded-[4px] font-medium transition-colors cursor-pointer ${
                viewMode === 'full'
                  ? 'bg-[#2a303a] text-[#f3f4f6]'
                  : 'text-[#94a3b8] hover:text-[#f3f4f6]'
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
          {/* Fretboard surface */}
          <rect
            x={leftPad + nutWidth}
            y={topPad - 8}
            width={neckWidth}
            height={boardHeight + 16}
            rx={3}
            fill="#1a1e25"
            stroke="#2f3542"
            strokeWidth={1}
          />

          {/* Nut */}
          {startFret === 0 && (
            <line
              x1={leftPad + nutWidth}
              y1={topPad - 8}
              x2={leftPad + nutWidth}
              y2={topPad + boardHeight + 8}
              stroke="#94a3b8"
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
              fill="rgba(59, 130, 246, 0.08)"
              stroke="rgba(96, 165, 250, 0.48)"
              strokeWidth={1.3}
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
                  stroke="#323845"
                  strokeWidth={1}
                />
                <text
                  x={centerX}
                  y={14}
                  textAnchor="middle"
                  fill={isInlay ? '#cbd5e1' : '#64748b'}
                  fontSize={10.5}
                  fontWeight={isInlay ? 600 : 400}
                  fontFamily="JetBrains Mono, ui-monospace, monospace"
                >
                  {fret}
                </text>
                {isInlay && fret !== 12 && (
                  <circle cx={centerX} cy={topPad + boardHeight / 2} r={3.5} fill="#2a303c" />
                )}
                {fret === 12 && (
                  <>
                    <circle cx={centerX} cy={topPad + stringSpacing * 1.5} r={3.5} fill="#333a48" />
                    <circle cx={centerX} cy={topPad + stringSpacing * 3.5} r={3.5} fill="#333a48" />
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
              fill="#94a3b8"
              fontSize={10.5}
              fontFamily="JetBrains Mono, ui-monospace, monospace"
            >
              0
            </text>
          )}

          {/* 6 Strings (1 = high e on top, 6 = low E on bottom) */}
          {STRING_LABELS.map((label, idx) => {
            const stringNum = idx + 1;
            const y = getStringY(stringNum);
            const thickness = 0.85 + idx * 0.24;
            return (
              <g key={`string-${stringNum}`}>
                <text
                  x={leftPad - 14}
                  y={y + 4}
                  textAnchor="middle"
                  fill="#cbd5e1"
                  fontSize={11}
                  fontWeight={600}
                  fontFamily="JetBrains Mono, ui-monospace, monospace"
                >
                  {label}
                </text>
                <line
                  x1={leftPad + nutWidth}
                  y1={y}
                  x2={svgWidth - rightPad}
                  y2={y}
                  stroke="#475062"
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

              const labelText = getLabelText(midi, fret);
              const showBadgeTextOnScale =
                showScale &&
                inScale &&
                !active &&
                inBox &&
                (labelMode === 'interval' || labelMode === 'note');

              return (
                <g key={`n-${stringNum}-${fret}`}>
                  {/* 1. Scale shape markers (Warm Gold roots + crisp blue/slate scale degrees) */}
                  {showScale && inScale && !active && (
                    showBadgeTextOnScale ? (
                      <>
                        {isRoot ? (
                          <rect
                            x={cx - 8}
                            y={y - 8}
                            width={16}
                            height={16}
                            rx={3}
                            fill="rgba(245, 158, 11, 0.22)"
                            stroke="#f59e0b"
                            strokeWidth={1.25}
                          />
                        ) : (
                          <circle
                            cx={cx}
                            cy={y}
                            r={8}
                            fill="#222834"
                            stroke="#64748b"
                            strokeWidth={1}
                          />
                        )}
                        <text
                          x={cx}
                          y={y + 3}
                          textAnchor="middle"
                          fill={isRoot ? '#fde68a' : '#e2e8f0'}
                          fontSize={7.8}
                          fontWeight={700}
                          fontFamily="JetBrains Mono, ui-monospace, monospace"
                        >
                          {labelText}
                        </text>
                      </>
                    ) : isRoot ? (
                      <rect
                        x={cx - 5.5}
                        y={y - 5.5}
                        width={11}
                        height={11}
                        rx={2.5}
                        fill={inBox ? 'rgba(245, 158, 11, 0.28)' : 'rgba(245, 158, 11, 0.12)'}
                        stroke={inBox ? '#f59e0b' : 'rgba(245, 158, 11, 0.45)'}
                        strokeWidth={1.25}
                      />
                    ) : (
                      <circle
                        cx={cx}
                        cy={y}
                        r={inBox ? 4.2 : 3}
                        fill={inBox ? 'rgba(148, 163, 184, 0.72)' : 'rgba(100, 116, 139, 0.4)'}
                      />
                    )
                  )}

                  {/* 2. Next-beat preview (hollow dashed cobalt circle) */}
                  {next && !active && (
                    <circle
                      cx={cx}
                      cy={y}
                      r={9}
                      fill="none"
                      stroke="#60a5fa"
                      strokeOpacity={0.85}
                      strokeWidth={1.6}
                      strokeDasharray="3 2"
                    />
                  )}

                  {/* 3. Selected note ring (clicked in tab — warm gold) */}
                  {selected && (
                    <circle
                      cx={cx}
                      cy={y}
                      r={12}
                      fill="none"
                      stroke="#fbbf24"
                      strokeWidth={1.8}
                    />
                  )}

                  {/* 4. Active playing note */}
                  {active && (
                    <>
                      {showScale && !inScale ? (
                        <polygon
                          points={`${cx},${y - 10.5} ${cx + 10.5},${y} ${cx},${y + 10.5} ${cx - 10.5},${y}`}
                          fill="#ef4444"
                          stroke="#fecaca"
                          strokeWidth={1.2}
                        />
                      ) : (
                        <circle
                          cx={cx}
                          cy={y}
                          r={10}
                          fill={
                            showTrackToggle && fretboardTrack === 'rhythm'
                              ? '#10b981'
                              : '#3b82f6'
                          }
                          stroke="#f8fafc"
                          strokeWidth={1.4}
                        />
                      )}
                      <text
                        x={cx}
                        y={y + 3.5}
                        textAnchor="middle"
                        fill="#ffffff"
                        fontSize={labelText.length > 2 ? 7.5 : 9}
                        fontWeight={700}
                        fontFamily="JetBrains Mono, ui-monospace, monospace"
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
