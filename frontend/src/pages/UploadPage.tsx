import { useEffect, useRef, useState } from 'react';
import { useNavigate } from 'react-router-dom';
import { ArrowLeft, ChevronDown, FileAudio, Loader2, Minus, Plus, Upload, X } from 'lucide-react';
import { cancelJob, createJob, getJob, type CreateJobOptions, type JobResponse } from '../lib/api';

const STAGE_LABELS: Record<string, string> = {
  queued: 'Queued for GPU',
  normalizing: 'Preparing audio',
  separating: 'Separating guitar stem (BS-Roformer-SW)',
  tracking_beats: 'Tracking beats & downbeats (beat_this)',
  transcribing: 'Transcribing guitar notes & frets',
  finalizing: 'Finalizing Score JSON',
  ready: 'Tab ready',
  failed: 'Transcription failed',
};

const STAGE_DESCRIPTIONS: Record<string, string> = {
  queued: 'Waiting for the local GPU worker to become free.',
  normalizing: 'Validating file and converting audio (stripping video if needed).',
  separating: 'Isolating guitar from drums, bass, and vocals. First run downloads model weights.',
  tracking_beats: 'Finding real beats and downbeats so bars stay locked to the tempo.',
  transcribing: 'Detecting pitches, rhythms, and playable string/fret positions.',
  finalizing: 'Saving your interactive Score JSON and audio stems.',
  ready: 'Opening your tab in the player…',
  failed: 'Something went wrong while processing this file.',
};

export function UploadPage() {
  const navigate = useNavigate();
  const inputRef = useRef<HTMLInputElement | null>(null);

  const [file, setFile] = useState<File | null>(null);
  const [title, setTitle] = useState('');
  const [tuning, setTuning] = useState('auto');
  const [capo, setCapo] = useState(0);
  const [model, setModel] = useState<'auto' | 'yourmt3' | 'guitar_fl' | 'basic_pitch'>('auto');
  const [fretMode, setFretMode] = useState<'adaptive' | 'legato' | 'beginner' | 'position_lock'>('adaptive');
  const [anchorFret, setAnchorFret] = useState(8);
  const [skipSeparation, setSkipSeparation] = useState(false);
  const [showAdvanced, setShowAdvanced] = useState(false);

  const [isDragging, setIsDragging] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [cancelling, setCancelling] = useState(false);
  const [confirmAction, setConfirmAction] = useState<'leave' | 'cancel' | 'redo' | 'generate' | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [job, setJob] = useState<JobResponse | null>(null);

  const handleSelectFile = (selected: File | null) => {
    setFile(selected);
    setError(null);
    if (selected && !title.trim()) {
      setTitle(selected.name.replace(/\.[^.]+$/, ''));
    }
  };

  const submitUpload = async (allowNoGuitar = false) => {
    if (!file) return;
    setSubmitting(true);
    setError(null);
    try {
      const opts: CreateJobOptions = {
        title: title.trim() || undefined,
        tuning,
        capo,
        model,
        fretMode,
        anchorFret: fretMode === 'position_lock' ? anchorFret : undefined,
        skipSeparation,
        allowNoGuitar,
      };
      const created = await createJob(file, opts);
      setJob(created);
      if (created.status === 'ready') {
        navigate(`/?job=${encodeURIComponent(created.jobId)}`);
      } else if (created.status === 'failed') {
        setError(created.error || 'Transcription failed.');
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Upload failed.');
    } finally {
      setSubmitting(false);
    }
  };

  useEffect(() => {
    if (!job || job.status === 'ready' || job.status === 'failed') return;

    let cancelled = false;
    let timerId: number | undefined;

    const poll = async () => {
      try {
        const next = await getJob(job.jobId);
        if (cancelled) return;
        setJob(next);
        if (next.status === 'ready') {
          navigate(`/?job=${encodeURIComponent(next.jobId)}`);
          return;
        }
        if (next.status === 'failed') {
          setError(next.error || 'Transcription failed.');
          return;
        }
        timerId = window.setTimeout(poll, 1000);
      } catch (err) {
        if (cancelled) return;
        setError(err instanceof Error ? err.message : 'Lost connection to backend.');
      }
    };

    timerId = window.setTimeout(poll, 1000);
    return () => {
      cancelled = true;
      if (timerId !== undefined) window.clearTimeout(timerId);
    };
  }, [job, navigate]);

  const isNoGuitarError = Boolean(error && error.toLowerCase().includes('no guitar detected'));
  const isRunning = Boolean(job && (job.status === 'queued' || job.status === 'processing'));

  useEffect(() => {
    if (!isRunning) return;
    const onBeforeUnload = (e: BeforeUnloadEvent) => {
      e.preventDefault();
      e.returnValue = '';
    };
    window.addEventListener('beforeunload', onBeforeUnload);
    return () => window.removeEventListener('beforeunload', onBeforeUnload);
  }, [isRunning]);

  const handleBackClick = () => {
    if (isRunning || (file && job?.status !== 'ready')) {
      setConfirmAction('leave');
    } else {
      navigate('/');
    }
  };

  const handleConfirmedAction = async () => {
    const action = confirmAction;
    setConfirmAction(null);
    if (!action) return;

    if (action === 'generate') {
      await submitUpload(false);
      return;
    }

    if (job && isRunning) {
      setCancelling(true);
      try {
        await cancelJob(job.jobId);
      } catch {
        // Ignore network errors if backend already stopped
      } finally {
        setCancelling(false);
      }
    }

    if (action === 'leave') {
      navigate('/');
      return;
    }

    setJob(null);
    setError(null);
    if (action === 'redo') {
      setFile(null);
      setTitle('');
    }
  };

  return (
    <div className="min-h-screen bg-[#111214] text-[#f3f4f6] flex flex-col">
      <header className="h-12 px-4 bg-[#191c21] border-b border-[#2b303a] flex items-center justify-between">
        <div className="flex items-center gap-3">
          <button
            type="button"
            onClick={handleBackClick}
            className="inline-flex items-center gap-1.5 text-xs font-medium text-[#cbd5e1] hover:text-white px-2.5 py-1.5 rounded-md bg-[#22262e] border border-[#3c4352] cursor-pointer"
          >
            <ArrowLeft className="w-3.5 h-3.5" />
            <span>Back to Player</span>
          </button>
          <h1 className="text-sm font-semibold tracking-tight">Transcribe Guitar Audio / Video</h1>
        </div>
        <span className="text-xs font-mono text-[#e2e8f0] bg-[#121417] border border-[#2b303a] px-2.5 py-1 rounded-md tabular-nums">
          Max 50 MB · 8 min
        </span>
      </header>

      <main className="flex-1 flex items-center justify-center p-6">
        <div className="w-full max-w-xl bg-[#191c21] border border-[#2b303a] rounded-lg p-6 space-y-5 shadow-xl">
          {/* Dropzone */}
          <div
            onDragOver={(e) => {
              e.preventDefault();
              setIsDragging(true);
            }}
            onDragLeave={() => setIsDragging(false)}
            onDrop={(e) => {
              e.preventDefault();
              setIsDragging(false);
              handleSelectFile(e.dataTransfer.files?.[0] ?? null);
            }}
            onClick={() => !isRunning && inputRef.current?.click()}
            className={`border border-dashed rounded-lg p-6 text-center transition-colors ${
              isRunning
                ? 'border-[#272a30] opacity-60 cursor-not-allowed'
                : isDragging
                  ? 'border-[#60a5fa] bg-[#3b82f6]/10 cursor-pointer'
                  : 'border-[#3c4352] hover:border-[#60a5fa] bg-[#121417] cursor-pointer'
            }`}
          >
            <input
              ref={inputRef}
              type="file"
              accept="audio/*,video/*"
              className="hidden"
              onChange={(e) => handleSelectFile(e.target.files?.[0] ?? null)}
            />
            {file ? (
              <div className="flex items-center justify-center gap-2.5 text-sm">
                <FileAudio className="w-5 h-5 text-[#60a5fa]" />
                <span className="font-medium truncate max-w-xs">{file.name}</span>
                <span className="font-mono text-xs text-[#94a3b8]">
                  ({(file.size / (1024 * 1024)).toFixed(1)} MB)
                </span>
                {!isRunning && (
                  <button
                    type="button"
                    onClick={(e) => {
                      e.stopPropagation();
                      setConfirmAction('redo');
                    }}
                    className="ml-1 px-2 py-0.5 rounded text-xs bg-[#22262e] border border-[#3c4352] text-[#cbd5e1] hover:text-white hover:bg-[#2a303a] cursor-pointer"
                    title="Clear file and start over"
                  >
                    Redo
                  </button>
                )}
              </div>
            ) : (
              <div className="space-y-1.5">
                <Upload className="w-6 h-6 mx-auto text-[#94a3b8]" />
                <p className="text-sm text-[#e5e7eb]">Drop MP3, WAV, FLAC, or MP4/MOV video here</p>
                <p className="text-xs text-[#94a3b8]">or click to browse</p>
              </div>
            )}
          </div>

          {/* Options */}
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-4 text-xs">
            <label className="sm:col-span-2 flex flex-col gap-1.5">
              <span className="text-[#cbd5e1] font-medium">Song Title</span>
              <input
                type="text"
                maxLength={120}
                value={title}
                disabled={isRunning}
                onChange={(e) => setTitle(e.target.value)}
                placeholder="Auto from filename"
                className="h-9 w-full px-3 rounded-md bg-[#121417] border border-[#2b303a] text-[#f3f4f6] placeholder:text-[#64748b] focus:outline-none focus:border-[#60a5fa] transition-colors"
              />
            </label>

            <label className="flex flex-col gap-1.5">
              <span className="text-[#cbd5e1] font-medium">Tuning</span>
              <select
                value={tuning}
                disabled={isRunning}
                onChange={(e) => setTuning(e.target.value)}
                className="studio-select h-9 w-full px-3"
              >
                <option value="auto">Auto-detect</option>
                <option value="standard">Standard (E A D G B E)</option>
                <option value="drop_d">Drop D</option>
                <option value="eb">Eb Standard</option>
                <option value="d">D Standard</option>
                <option value="drop_c">Drop C</option>
              </select>
            </label>

            <div className="flex flex-col gap-1.5">
              <div className="flex items-center justify-between">
                <span className="text-[#cbd5e1] font-medium">Capo (0–12)</span>
                {capo > 0 && (
                  <button
                    type="button"
                    disabled={isRunning}
                    onClick={() => setCapo(0)}
                    className="text-[11px] text-[#60a5fa] hover:text-[#93c5fd] disabled:opacity-40 cursor-pointer"
                  >
                    Reset
                  </button>
                )}
              </div>
              <div className="h-9 flex items-center rounded-md bg-[#121417] border border-[#2b303a] overflow-hidden">
                <button
                  type="button"
                  disabled={isRunning || capo <= 0}
                  onClick={() => setCapo((c) => Math.max(0, c - 1))}
                  className="h-full px-3 text-[#94a3b8] hover:text-white hover:bg-[#22262e] disabled:opacity-35 disabled:cursor-not-allowed cursor-pointer transition-colors"
                  aria-label="Decrease capo"
                >
                  <Minus className="w-3.5 h-3.5" />
                </button>
                <span className="flex-1 text-center font-mono tabular-nums text-[#f3f4f6] select-none">
                  {capo === 0 ? 'None (0)' : `Fret ${capo}`}
                </span>
                <button
                  type="button"
                  disabled={isRunning || capo >= 12}
                  onClick={() => setCapo((c) => Math.min(12, c + 1))}
                  className="h-full px-3 text-[#94a3b8] hover:text-white hover:bg-[#22262e] disabled:opacity-35 disabled:cursor-not-allowed cursor-pointer transition-colors"
                  aria-label="Increase capo"
                >
                  <Plus className="w-3.5 h-3.5" />
                </button>
              </div>
            </div>

            <div className="sm:col-span-2 pt-0.5">
              <button
                type="button"
                onClick={() => setShowAdvanced((v) => !v)}
                className="inline-flex items-center gap-1.5 text-xs text-[#94a3b8] hover:text-[#f3f4f6] cursor-pointer"
              >
                <ChevronDown className={`w-3.5 h-3.5 transition-transform ${showAdvanced ? 'rotate-180' : ''}`} />
                <span>Advanced options (Fret mode: {fretMode})</span>
              </button>
            </div>

            {showAdvanced && (
              <>
                <label className="flex flex-col gap-1.5">
                  <span className="text-[#cbd5e1] font-medium">AI Model</span>
                  <select
                    value={model}
                    disabled={isRunning}
                    onChange={(e) => setModel(e.target.value as typeof model)}
                    className="studio-select h-9 w-full px-3"
                  >
                    <option value="auto">Auto (YourMT3+ default)</option>
                    <option value="yourmt3">YourMT3+ (best durations)</option>
                    <option value="guitar_fl">Guitar-FL (fast)</option>
                    <option value="basic_pitch">Basic Pitch (lightweight)</option>
                  </select>
                </label>

                <label className="flex flex-col gap-1.5">
                  <span className="text-[#cbd5e1] font-medium">Fret Mode</span>
                  <select
                    value={fretMode}
                    disabled={isRunning}
                    onChange={(e) => setFretMode(e.target.value as typeof fretMode)}
                    className="studio-select h-9 w-full px-3"
                  >
                    <option value="adaptive">Adaptive (default)</option>
                    <option value="legato">Legato (same-string runs)</option>
                    <option value="beginner">Beginner (open / low frets)</option>
                    <option value="position_lock">Position Lock</option>
                  </select>
                </label>

                {fretMode === 'position_lock' && (
                  <div className="flex flex-col gap-1.5">
                    <span className="text-[#cbd5e1] font-medium">Anchor Fret (0–20)</span>
                    <div className="h-9 flex items-center rounded-md bg-[#121417] border border-[#2b303a] overflow-hidden">
                      <button
                        type="button"
                        disabled={isRunning || anchorFret <= 0}
                        onClick={() => setAnchorFret((f) => Math.max(0, f - 1))}
                        className="h-full px-3 text-[#94a3b8] hover:text-white hover:bg-[#22262e] disabled:opacity-35 disabled:cursor-not-allowed cursor-pointer transition-colors"
                        aria-label="Decrease anchor fret"
                      >
                        <Minus className="w-3.5 h-3.5" />
                      </button>
                      <span className="flex-1 text-center font-mono tabular-nums text-[#f3f4f6] select-none">
                        Fret {anchorFret}
                      </span>
                      <button
                        type="button"
                        disabled={isRunning || anchorFret >= 20}
                        onClick={() => setAnchorFret((f) => Math.min(20, f + 1))}
                        className="h-full px-3 text-[#94a3b8] hover:text-white hover:bg-[#22262e] disabled:opacity-35 disabled:cursor-not-allowed cursor-pointer transition-colors"
                        aria-label="Increase anchor fret"
                      >
                        <Plus className="w-3.5 h-3.5" />
                      </button>
                    </div>
                  </div>
                )}
              </>
            )}

            <label className="sm:col-span-2 flex items-center gap-2 pt-0.5 cursor-pointer select-none">
              <input
                type="checkbox"
                checked={skipSeparation}
                disabled={isRunning}
                onChange={(e) => setSkipSeparation(e.target.checked)}
                className="rounded border-[#3c4352] bg-[#121417]"
              />
              <span className="text-[#cbd5e1]">
                Solo guitar clip (skip BS-Roformer separation for faster transcription)
              </span>
            </label>
          </div>

          {/* Progress */}
          {job && (
            <div className="bg-[#121417] border border-[#2b303a] rounded-md p-3.5 space-y-2">
              <div className="flex items-center justify-between text-xs gap-2">
                <span className="text-[#e5e7eb] font-medium flex items-center gap-2">
                  {isRunning && <Loader2 className="w-3.5 h-3.5 animate-spin text-[#60a5fa]" />}
                  {STAGE_LABELS[job.stage] ?? job.stage}
                </span>
                <div className="flex items-center gap-2.5">
                  <span className="font-mono text-[#94a3b8] tabular-nums">{job.progress}%</span>
                  {isRunning && (
                    <button
                      type="button"
                      disabled={cancelling}
                      onClick={() => setConfirmAction('cancel')}
                      className="inline-flex items-center gap-1 px-2 py-0.5 rounded bg-[#22262e] border border-[#3c4352] text-[#e2e8f0] hover:bg-[#7f1d1d]/40 hover:border-[#ef4444]/50 hover:text-[#fecaca] disabled:opacity-50 cursor-pointer transition-colors"
                    >
                      <X className="w-3 h-3" />
                      <span>{cancelling ? 'Cancelling…' : 'Cancel'}</span>
                    </button>
                  )}
                </div>
              </div>
              <div className="h-1.5 rounded-full bg-[#22262e] overflow-hidden">
                <div
                  className="h-full bg-[#3b82f6] transition-all duration-300"
                  style={{ width: `${Math.max(4, job.progress)}%` }}
                />
              </div>
              <p className="text-[11px] text-[#94a3b8]">
                {STAGE_DESCRIPTIONS[job.stage] ?? 'Processing audio…'}
              </p>
            </div>
          )}

          {/* Error */}
          {error && (
            <div className="bg-[#7f1d1d]/30 border border-[#ef4444]/40 rounded-md p-3 text-xs text-[#fecaca] space-y-2">
              <p>{error}</p>
              {isNoGuitarError && (
                <button
                  type="button"
                  onClick={() => void submitUpload(true)}
                  className="px-3 py-1 rounded bg-[#22262e] border border-[#3c4352] text-[#f3f4f6] hover:bg-[#2a303a] cursor-pointer"
                >
                  Transcribe anyway
                </button>
              )}
            </div>
          )}

          <button
            type="button"
            disabled={!file || submitting || isRunning}
            onClick={() => setConfirmAction('generate')}
            className="w-full py-2.5 rounded-md bg-[#2563eb] hover:bg-[#1d4ed8] disabled:opacity-45 disabled:cursor-not-allowed text-sm font-medium text-white transition-colors cursor-pointer"
          >
            {submitting ? 'Uploading…' : isRunning ? 'Transcribing…' : 'Generate Interactive Tab'}
          </button>
        </div>
      </main>

      {confirmAction && (
        <div className="fixed inset-0 z-50 bg-black/65 flex items-center justify-center p-4">
          <div className="w-full max-w-sm bg-[#191c21] border border-[#3c4352] rounded-lg p-5 space-y-4 shadow-2xl">
            <h2 className="text-sm font-semibold text-[#f3f4f6]">
              {confirmAction === 'generate'
                ? 'Start GPU transcription?'
                : confirmAction === 'leave'
                  ? isRunning
                    ? 'Cancel transcription and leave?'
                    : 'Discard selected file and leave?'
                  : confirmAction === 'cancel'
                    ? 'Cancel active transcription?'
                    : 'Clear file and start over?'}
            </h2>
            <p className="text-xs text-[#94a3b8] leading-relaxed">
              {confirmAction === 'generate' ? (
                <>
                  Transcribe{' '}
                  <span className="font-mono text-[#60a5fa] font-medium break-all">
                    {file?.name ?? 'file'}
                  </span>{' '}
                  with{' '}
                  <span className="text-[#e2e8f0] font-medium">
                    {skipSeparation ? 'solo guitar (skip separation)' : 'full mix (BS-Roformer)'}
                  </span>
                  , tuning{' '}
                  <span className="text-[#fbbf24] font-mono">{tuning}</span>
                  {capo > 0 && (
                    <>
                      , capo <span className="text-[#fbbf24] font-mono">Fret {capo}</span>
                    </>
                  )}
                  , fret mode <span className="text-[#e2e8f0] font-mono">{fretMode}</span>.
                </>
              ) : isRunning ? (
                'The current GPU transcription job will be cancelled and any partial output will be discarded.'
              ) : (
                'Your selected file and current settings on this page will be cleared.'
              )}
            </p>
            <div className="flex items-center justify-end gap-2.5 text-xs">
              <button
                type="button"
                onClick={() => setConfirmAction(null)}
                className="px-3 py-1.5 rounded-md bg-[#22262e] border border-[#3c4352] text-[#e2e8f0] hover:bg-[#2a303a] cursor-pointer"
              >
                {confirmAction === 'generate' ? 'Cancel' : 'Keep Working'}
              </button>
              <button
                type="button"
                onClick={() => void handleConfirmedAction()}
                className={`px-3 py-1.5 rounded-md text-white font-medium cursor-pointer ${
                  confirmAction === 'generate'
                    ? 'bg-[#2563eb] hover:bg-[#1d4ed8]'
                    : 'bg-[#dc2626] hover:bg-[#b91c1c]'
                }`}
              >
                {confirmAction === 'generate'
                  ? 'Start Transcription'
                  : confirmAction === 'leave'
                    ? 'Leave'
                    : confirmAction === 'cancel'
                      ? 'Cancel Job'
                      : 'Reset'}
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
