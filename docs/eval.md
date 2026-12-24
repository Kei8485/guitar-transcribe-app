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

The GuitarSet result favored YourMT3+ on note durations. The Phase 5 lead tab benchmark below informs the current Auto order.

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

## 4. Phase 5 lead tab benchmark

The four exercises each have a full mix and a separate slow recording. Full mixes use
stem separation and beat tracking. Slow takes use solo mode. Each comparison uses
the written base pitch and a tolerance of 0.06 quarter beats. A prediction can match
only once. Tied continuations do not count as attacks. The private references omit
grace notes and repeated trill ornaments, and record the peak of each bend.
The score receives no timing corrections or fret anchors from the references.

| Model | Analysis speed | Mean pitch and onset F1 | Exact string, fret and onset | Unmatched predictions |
|---|---:|---:|---:|---:|
| Guitar-FL | 1.0× | 51.5% | 98/374 | 209 |
| Guitar-FL | 0.75× | 43.1% | 80/374 | 275 |
| YourMT3+ | 1.0× | 40.1% | 73/374 | 162 |
| YourMT3+ | 0.75× | 30.1% | 54/374 | 235 |

The mean weights each of the eight recordings equally. Replaying the same native-speed
Guitar-FL notes through the earlier pipeline gave 39.0% mean F1. These are development
results on the same examples used for debugging. Check other licks before generalizing.

Auto now tries Guitar-FL at native speed, then YourMT3+, then Basic Pitch. Explicit
YourMT3+ uses 0.75× for full mixes and native speed for solo recordings. The current
Auto runs missed all 12 reference bend peaks at the correct pitch and onset. The
largest unresolved timing errors affect the pickups of Licks 2 and 3. On full-speed
Lick 3, shifting the draft two beats later for diagnosis recovers 25/30 matches
instead of 1/30. That correction is excluded from the benchmark.

### Reproducing the check

From `backend`, run the following with the private recordings and references available.
By default, `eval.jtc_suite` runs the 4 default licks (`01`, `02`, `03`, `14`). Use
`--licks` to select a custom subset, `--output` to write each run to a separate folder,
and the optional `--model` and `--speed` flags to force one configuration across all takes.

```powershell
.\.venv\Scripts\python.exe -m eval.jtc_suite "<recordings folder>"
.\.venv\Scripts\python.exe -m eval.jtc_suite "<recordings folder>" --model yourmt3 --speed 1.0
.\.venv\Scripts\python.exe -m eval.jtc_suite "<recordings folder>" --licks 01 02 03 04 05 14 --output eval/data/round2-example
.\.venv\Scripts\python.exe -m eval.attack_diagnostics eval/data/round2-example/auto-default
.\.venv\Scripts\python.exe -m eval.tab_accuracy eval/data/jtc_check/01.ref.json eval/data/jtc_runs/auto-default/01.score.json
```

Keep private reference files (such as `01.ref.json`, `02.ref.json`, `03.ref.json`, and
`14.ref.json`, plus any additional lick refs) under the git-ignored
`backend/eval/data/jtc_check` directory. Each is a JSON list of attacks such as
`{"beat": 0.5, "string": 2, "fret": 5, "bend": 0}`. Beat zero is the start of bar one,
string 1 is high E and bend units are quarter tones.

`eval.attack_diagnostics` reports per-take attack counts and diagnostic timing pairs:
- **Timing pairs** are diagnostic only; do not fit timing offsets to the references.
- **Extra rate** is unmatched predicted attacks divided by total predicted attacks.
- **Miss rate** is unmatched reference attacks divided by total reference attacks.

The runner writes per-take scores, note differences and a summary under
`backend/eval/data/jtc_runs` by default (rerunning the same output folder replaces its
results; use a separate `--output` folder for each run).
