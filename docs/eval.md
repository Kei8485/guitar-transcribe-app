# Phase 3 Evaluation (`docs/eval.md`)

Evaluation of guitar transcription backends and post-processing on **GuitarSet** (10 clips, `mir_eval` via [`backend/eval/benchmark.py`](../backend/eval/benchmark.py)) and **JTC Martin Miller Lick 01** ([`backend/eval/jtc_lick01.py`](../backend/eval/jtc_lick01.py)).

All GPU runs executed sequentially on **NVIDIA RTX 3050 Ti (4 GB VRAM)** with `release_transcriber_vram()` between models.

---

## 1. GuitarSet Benchmark (10 Clips, 50 ms Onset Tolerance)

| Model | Clips | Raw Onset F1 | Cleaned Onset F1 | Cleaned Precision | Cleaned Recall | Onset+Offset F1 | Avg Time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `basic_pitch` | 10 | 0.729 | **0.711** | 0.754 | 0.688 | 0.462 | 3.24 |
| `guitar_gaps` | 10 | 0.895 | **0.886** | 0.944 | 0.835 | 0.396 | 4.29 |
| `guitar_fl` | 10 | 0.912 | **0.897** | 0.934 | 0.863 | 0.630 | 4.57 |
| `yourmt3` | 10 | 0.928 | **0.916** | 0.949 | 0.887 | 0.832 | 11.51 |

### Key Takeaways
- **`yourmt3` (YourMT3+) is the clear accuracy winner:** highest **Cleaned Onset F1 (0.916)** and dramatically better **Onset+Offset F1 (0.832 vs. 0.630 on `guitar_fl`)**, meaning note durations/sustains are much more accurate.
- **`guitar_fl` is the best fast fallback (4.57 s/clip vs. 11.51 s/clip):** strong onset F1 (0.897), though weaker on note offsets and prone to vibrato-tail fragmentation on sustained electric notes.
- **`basic_pitch` (0.711 onset F1)** remains as a lightweight CPU/fallback option.

**Model decision for `backend="auto"`:** Keep **`yourmt3` → `guitar_fl` → `basic_pitch`** priority order as implemented in [`backend/pipeline/transcribe.py`](../backend/pipeline/transcribe.py).

---

## 2. JTC Lick 01 Reference Check (49 Ground-Truth Notes)

Evaluated on `mm_20sunnystylefusionlicks_lick01_slow.mp3` using `Guitar-FL` against the official PDF ground truth in [`backend/eval/jtc_lick01.py`](../backend/eval/jtc_lick01.py):

| Run | Notes in Tab | Right Pitch on Right Beat | Same String & Fret as PDF |
|---|---:|---:|---:|
| Pre–Phase 3A (`lick01_slow.score.json`) | 55 | **95.9%** (47/49) | **44.9%** (22/49) |
| Phase 3A (`--fret-mode adaptive`) | 57 | **95.9%** (47/49) | **34.7%** (17/49) |

### Interpretation
- **Pitch & beat detection are already strong (95.9%)** on clean slowed guitar.
- **Tied sustains:** Phase 3A preserves compound sustained notes (`57` vs `55` note entries) and barline ties instead of truncating them to rests.
- **String/fret ambiguity is the main remaining gap:** Audio alone cannot tell whether a phrase was played in frets 4–8 (bars 1–4 of Lick 01) or frets 12–15 (bars 5–9), or on `E: 8–10–12` vs `A: 3–5–7` (Lick 14). Selectable fret modes (`adaptive`, `legato`, `beginner`, `position_lock` with `--anchor-fret`) give users control now, and optional **video hand-zone tracking** later can supply `--anchor-fret` per phrase automatically.
- **Techniques (`hammerOn`, `slide`, `bend`) & tempo shifts:** Schema parity is complete (`score.py` ↔ `score.ts` ↔ `toAlphaTex.ts`). Automatic technique detection and neural beat/downbeat tracking (`beat_this` in Phase 4) are the next high-impact upgrades.

---

## 3. Phase 3A Post-Processing & Schema Fixes Completed
- **Schema & AlphaTex ties:** Added `tie` and guitar technique fields (`hammerOn`, `slide`, `bend`, `harmonic`, `vibrato`, `palmMute`) in [`backend/pipeline/score.py`](../backend/pipeline/score.py), [`frontend/src/types/score.ts`](../frontend/src/types/score.ts), and [`frontend/src/lib/toAlphaTex.ts`](../frontend/src/lib/toAlphaTex.ts).
- **Quantization ([`quantize.py`](../backend/pipeline/quantize.py)):** Per-pitch sustain tracking and tied continuations across compound durations and barlines.
- **Cleanup & Voice Split ([`cleanup.py`](../backend/pipeline/cleanup.py), [`modes.py`](../backend/pipeline/modes.py)):** Preserves confident alternating chromatic/trill runs and non-octave solo double-stops.
- **Fret Solver ([`frets.py`](../backend/pipeline/frets.py), [`cli.py`](../backend/pipeline/cli.py)):** Selectable `FretMode` (`adaptive`, `legato`, `beginner`, `position_lock`), `--fret-mode` / `--anchor-fret` CLI flags, and per-pitch tied-note string/fret continuity.
