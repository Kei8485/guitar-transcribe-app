# AGENTS.md — Guitar Transcribe App

Project guide for AI coding agents working in this repository.

## Project Goal & Architecture
- **Goal:** A Songsterr-style web app that turns uploaded guitar audio/video into an interactive two-track (`Lead` + `Rhythm`) tab draft with a live SVG fretboard and scale overlay.
- **Full plan:** [`docs/plan.md`](docs/plan.md) — always check it before making architectural changes.
- **Single source of truth:** All tabs are stored as our `Score` JSON model (Postgres `JSONB` in Supabase). AlphaTex and Guitar Pro exports are generated *from* `Score`, never edited directly.

## Tech Stack & Environment Quirks
- **OS:** Windows (PowerShell 5.1 — no `&&` or `||`, use `;`).
- **Frontend (`frontend/`):** React + TypeScript + Vite + Tailwind CSS + `@coderline/alphatab` + Lucide React + Zustand + React Router.
  - Run npm via `npm.cmd` / `npx.cmd` in PowerShell if `.ps1` scripts are blocked by execution policy; prefix with `$env:NODE_OPTIONS='--use-system-ca'` when installing packages so Node uses the Windows certificate store.
- **Backend (`backend/`):** Python **3.11** (NOT the system Python 3.14) + FastAPI + CUDA PyTorch (`backend/.venv`).
  - Always use `backend\.venv\Scripts\python.exe` / `pip.exe` (or `py -3.11`).
  - On this machine, `pip` requires `--use-feature=truststore` to use Windows' certificate store cleanly.
  - **GPU limit:** Local RTX 3050 Ti (**4 GB VRAM**) for inference — load one AI model per stage and free VRAM between stages (`del model; torch.cuda.empty_cache()`). **Google Colab Pro** is available for cloud GPU training/fine-tuning.
  - **ffmpeg** is installed on Windows for audio normalization and video-to-audio stripping.

## Git & Review Rules (Strict)
- **Never commit or push directly to `main`.**
- Work on phase/feature branches (e.g., `phase-0-setup`, `phase-1-player`).
- **Wait for explicit user review and approval** before merging to `main`, pushing to GitHub, or deploying anything.

## Security Rules (Non-Negotiable)
1. **Secrets:** Never commit `.env*`, Supabase keys, or service-role keys. Frontend uses **anon key only**; service-role key stays strictly in backend `.env`.
2. **RLS & Auth:** Enable Supabase Row Level Security on all tables and verify with a two-user test. Verify Supabase JWT on every protected FastAPI route (especially `POST /jobs`).
3. **IDOR:** Always verify `owner_id == current_user.id` on `/songs/{id}`, `/jobs/{id}`, `/scores/{id}`.
4. **Uploads:** Validate by magic bytes / `ffprobe` (not file extension), enforce 50 MB / 8 min server-side, store outside web root with random UUID filenames.
5. **Score edits:** Validate `string` (1–6), `fret` (0–24), and MIDI pitch server-side with Pydantic.
6. **CORS:** Allow only the explicit frontend origin (`http://localhost:5173` in dev, Cloudflare Pages domain in prod) — never `*`.
7. **Privacy:** User tabs and audio are **private by default**.

## UI & Visual Design Rules
- **Studio-tool aesthetic, NOT generic AI/SaaS UI:** flat charcoal surfaces (`#111214`, `#181a1d`), crisp `1px` borders (`#272a30`), tabular monospace (`JetBrains Mono` / `IBM Plex Mono`) for frets/timecodes/BPM, one restrained cyan/blue accent for playhead & active notes, red diamonds for out-of-scale notes, amber for low-confidence notes.
- **No** purple/pink neon gradients, glassmorphism blobs, or sparkle icons.
- **Player layout:** Vertical Songsterr-style wrapped tabs (`LayoutMode.Page`, 4–5 bars/row) in top ~65% scrollable pane + slim resizable transport bar + docked full-width SVG fretboard at the bottom (collapsible with `F`).

## Verification Before Reporting Done
- Backend: `backend\.venv\Scripts\python.exe -m pytest` and `ruff check .`
- Frontend: `npx tsc --noEmit` and `npm.cmd run build`

## Multi-Model Workflow & Token Discipline
- **Planner & Architecture Advisor:** `gpt-6.3-astra` (`reasoningEffort: "medium"`) via Codex `delegate_task` — consult Astra for planning, architectural trade-offs, and hard blockers.
- **Main Lead (Execution + Verification):** `Orchestrator (Neon)` / `Gemini Neon (Medium)` in the main chat.
- **Parallel Coders & Test Writers:** `Gemini Helium (Medium)` (`Low` for simple unit tests/docs) via native `invoke_subagent` on strictly disjoint files.
- **Hard DSP / DP Fallback:** `Gemini Helium (High)`, then `Gemini Neon (Medium)` (only if Helium Medium struggles on tricky math/DP).
- **Independent Second-Opinion Auditor:** via Codex `delegate_task` — pass **diffs only**:
  - **Routine diff audit:** `gpt-6.2-sol` (`reasoningEffort: "medium"`)
  - **Risky diff audit** (`quantize`, `beats`/`sync`, `frets`, audio filters): `gpt-6.2-sol` (`reasoningEffort: "high"`)
- **Read-Only Scans:** Always check `graphify` (`graphify-out/`) first and open only the exact files/lines needed — never reread the whole repo. Use `research` (`Gemini Helium Low`) for broader scans.
- **Replay-First, GPU-Last:** Validate pipeline changes on the 2-second cached Round 2 replay (`backend/eval/data/round2/*.json`) + GuitarSet (1,315 notes) before running the 3-minute 12-recording `jtc_suite`.

## Coding & Response Style
- Follow `ponytail` by default: smallest clean change that solves the task, no over-engineering.
- Follow `caveman` by default in main-chat replies: answer first, no fluff, keep every technical fact.
- **Skip loading `caveman` on small subagents** — instruct them to keep replies to **5 bullets max**.
