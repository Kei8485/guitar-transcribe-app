# Handover — Guitar Transcribe App (Phase 5, Step 2)

- **Status:** Branch `phase-5-jobs-upload` (uncommitted), Round 2 (6 JTC licks / 12 takes). No commits, pushes, video tracking, or AI training.
- **What works (`astra-timing`):** 12-take mean F1 **71.6%** (`456/592` hits, `200` extra, `55` timing-shifted, `309/592` exact frets, `5/16` bends); `01` `91.6%` / `01_slow` `96.1%` (`49/49`), `04` `89.5%` / `04_slow` `88.0%`, `14` `97.1%` / `14_slow` `87.2%`.
- **Shipped improvements:** Auto solo-guitar detection (`separate.py`/`cli.py`), 2D hand-box frets (`frets.py`), vibrato + slide-out filters (`sustain.py`), cadence/opening-pulse (`cadence.py`), 8th-grid + 32nd-burst + sparse-sync (`quantize.py`), Step 3 technique cleanup + split full-step bends (`techniques.py`); 1,315/1,315 GuitarSet notes preserved.
- **What failed & why:**
  - `03_slow` stuck at `33.3%` (`15` shifted extras: `104.1` vs `~106.4` BPM, quiet `-25.5 dB` pre-note at `0.302s`, broad sparse-bar warp penalty moved 2 correct notes off-beat so narrowed).
  - `05` normal `6.5%` unshifted (`91.9%` at `-4` beats — genuine `-12.9 dB` audible C4 pickup before beat 1 kept honest).
  - `02` `58.1%` / `02_slow` `70.9%` (4 missed bends + `02` lost 3 exact fingerings after 32nd-burst fix); harmonic & confidence filters rejected (no-op).
- **Key files:** `AGENTS.md`, `docs/plan.md`, `backend/pipeline/{separate,cli,sustain,cadence,subdivision,bass_voice,quantize,frets,techniques}.py`, `backend/eval/{jtc_suite,tab_accuracy,attack_diagnostics}.py`, results `backend/eval/data/astra-timing/auto-default/summary.json`, replay cache `backend/eval/data/round2/*.json`.
- **Test (PowerShell 5.1):** `Set-Location backend; .venv\Scripts\python.exe -m pytest -q; .venv\Scripts\python.exe -m ruff check .` (204 passed).
- **Frontend build:** `Set-Location frontend; npx.cmd tsc --noEmit; npm.cmd run build`.
- **JTC 12-take eval:** `Set-Location backend; .venv\Scripts\python.exe -m eval.jtc_suite "D:\fretboard vid\JTC - Martin Miller - 20 Sunny Style Fusion Licks" --licks 01 02 03 04 05 14 --output eval/data/<run>; .venv\Scripts\python.exe -m eval.attack_diagnostics eval/data/<run>/auto-default`.
- **Next step:** Fix **Lick 03 Slow** (`33.3%`, 15 shifted extras — tempo `104.1` vs `106.4` BPM, quiet `0.302s` pre-note, sparse-bar sync) using replay cache + GuitarSet guard first, then `05` bar alignment and `02` bends/fingering trade-off. Follow `AGENTS.md` workflow (`Orchestrator (Neon)` + `Helium (Medium)` + diff-only `GPT-6.2 Sol` audit).
