import type { Score } from '../types/score';

export const API_BASE =
  (import.meta.env.VITE_API_URL as string | undefined)?.replace(/\/+$/, '') ??
  'http://localhost:8000';

export type JobStatus = 'queued' | 'processing' | 'ready' | 'failed';

export type JobResponse = {
  jobId: string;
  status: JobStatus;
  stage: string;
  progress: number;
  error?: string | null;
  scoreUrl?: string | null;
  originalAudioUrl?: string | null;
  guitarAudioUrl?: string | null;
};

export type CreateJobOptions = {
  title?: string;
  tuning?: string;
  capo?: number;
  model?: 'auto' | 'yourmt3' | 'guitar_fl' | 'guitar_gaps' | 'basic_pitch';
  fretMode?: 'adaptive' | 'legato' | 'beginner' | 'position_lock';
  anchorFret?: number;
  skipSeparation?: boolean;
  allowNoGuitar?: boolean;
};

export function resolveApiUrl(path: string | null | undefined): string | undefined {
  if (!path) return undefined;
  if (path.startsWith('http://') || path.startsWith('https://')) return path;
  return `${API_BASE}${path.startsWith('/') ? path : `/${path}`}`;
}

export async function createJob(file: File, opts: CreateJobOptions = {}): Promise<JobResponse> {
  const form = new FormData();
  form.append('file', file);
  if (opts.title?.trim()) form.append('title', opts.title.trim());
  if (opts.tuning) form.append('tuning', opts.tuning);
  if (opts.capo !== undefined) form.append('capo', String(opts.capo));
  if (opts.model) form.append('model', opts.model);
  if (opts.fretMode) form.append('fret_mode', opts.fretMode);
  if (opts.anchorFret !== undefined) form.append('anchor_fret', String(opts.anchorFret));
  if (opts.skipSeparation) form.append('skip_separation', 'true');
  if (opts.allowNoGuitar) form.append('allow_no_guitar', 'true');

  let res: Response;
  try {
    res = await fetch(`${API_BASE}/jobs`, { method: 'POST', body: form });
  } catch {
    throw new Error(`Cannot reach backend API at ${API_BASE}. Start the backend server (uvicorn) first.`);
  }
  if (!res.ok) {
    const body = (await res.json().catch(() => null)) as { detail?: string } | null;
    throw new Error(body?.detail || `Upload failed (${res.status})`);
  }
  return (await res.json()) as JobResponse;
}

export async function getJob(jobId: string): Promise<JobResponse> {
  const res = await fetch(`${API_BASE}/jobs/${encodeURIComponent(jobId)}`);
  if (!res.ok) {
    const body = (await res.json().catch(() => null)) as { detail?: string } | null;
    throw new Error(body?.detail || `Failed to fetch job (${res.status})`);
  }
  return (await res.json()) as JobResponse;
}

export async function cancelJob(jobId: string): Promise<JobResponse> {
  const res = await fetch(`${API_BASE}/jobs/${encodeURIComponent(jobId)}/cancel`, { method: 'POST' });
  if (!res.ok) {
    const body = (await res.json().catch(() => null)) as { detail?: string } | null;
    throw new Error(body?.detail || `Failed to cancel job (${res.status})`);
  }
  return (await res.json()) as JobResponse;
}

export async function getJobScore(jobId: string): Promise<Score> {
  const res = await fetch(`${API_BASE}/scores/${encodeURIComponent(jobId)}`);
  if (!res.ok) {
    const body = (await res.json().catch(() => null)) as { detail?: string } | null;
    throw new Error(body?.detail || `Failed to fetch score (${res.status})`);
  }
  return (await res.json()) as Score;
}
