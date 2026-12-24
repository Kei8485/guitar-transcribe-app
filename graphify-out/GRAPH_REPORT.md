# Graph Report - guitar transcribe app  (2026-12-22)

## Corpus Check
- Corpus is ~46,639 words - fits in a single context window. You may not need a graph.

## Summary
- 741 nodes · 1624 edges · 32 communities (21 shown, 11 thin omitted)
- Extraction: 95% EXTRACTED · 5% INFERRED · 0% AMBIGUOUS · INFERRED: 80 edges (avg confidence: 0.91)
- Token cost: 0 input · 0 output

## Community Hubs (Navigation)
- Note Cleanup & Fret Assignment
- Beat Tracking & Pipeline Orchestration
- FastAPI Job Queue & API
- JTC Tab Accuracy Suite
- Audio Storage & Transcription Models
- Frontend Package & Build Config
- GuitarSet Evaluation Harness
- Project Architecture & ML Docs
- Zustand Player Store
- Player Header & Demo Score
- Key Detection & DSP Techniques
- GitHub Actions CI Workflow
- Upload Page & Jobs API Client
- Frontend App TypeScript Config
- Main App & Playback Handlers
- Interactive SVG Fretboard
- Node TypeScript Config
- Transport Bar & Metronome Config
- AlphaTab Sheet & AlphaTex Export
- JTC Lick 01 Ground Truth
- Web Audio Metronome Engine
- Security & Hosting Architecture Docs
- Oxlint Frontend Linter Config
- TabSheet Imperative Handle
- Root TypeScript Config
- Pytest Testing Setup
- Librosa Dependency
- Ruff Linter Dependency
- Uvicorn Server Dependency

## God Nodes (most connected - your core abstractions)
1. `RawNote` - 103 edges
2. `quantize_to_bars()` - 36 edges
3. `PlayerState` - 32 edges
4. `transcribe_file_to_score()` - 28 edges
5. `build_score_from_notes()` - 26 edges
6. `Note` - 19 edges
7. `Bar` - 19 edges
8. `transcribe_audio()` - 19 edges
9. `compilerOptions` - 18 edges
10. `DpFretAssigner` - 17 edges

## Surprising Connections (you probably didn't know these)
- `QuantizedBeatSlot` --uses--> `RawNote`  [INFERRED]
  backend/pipeline/quantize.py → backend/pipeline/score.py
- `Guitar Transcribe App README` --references--> `Score JSON Model`  [INFERRED]
  README.md → docs/plan.md
- `app Web Server Module` --implements--> `In-Process Worker Job Queue`  [INFERRED]
  README.md → docs/plan.md
- `pipeline Audio-to-Tab Engine` --implements--> `Two-Track Lead and Rhythm Pipeline`  [INFERRED]
  README.md → docs/plan.md
- `In-Process Worker Job Queue` --implements--> `FastAPI`  [INFERRED]
  docs/plan.md → backend/requirements.txt

## Import Cycles
- None detected.

## Hyperedges (group relationships)
- **Sequential Audio-to-Tab Pipeline** — docs_plan_uploadhardening, docs_plan_beatthis, docs_plan_bsroformersw, docs_plan_twotrackpipeline, docs_plan_cleanupfilters, docs_plan_quantizer, docs_plan_fretassigner, docs_plan_keytuningautodetect, docs_plan_scoremodel [EXTRACTED 1.00]
- **Score-Driven Interactive Player & Fretboard Loop** — docs_plan_scoremodel, docs_plan_toalphatex, docs_plan_alphatab, docs_plan_svgfretboard [EXTRACTED 1.00]
- **Transcription Model Evaluation & Auto-Fallback Selection** — docs_eval_guitarsetbenchmark, docs_eval_yourmt3, docs_eval_guitarfl, backend_requirements_ml_basicpitch, docs_eval_phase5leadbenchmark [EXTRACTED 1.00]

## Communities (32 total, 11 thin omitted)

### Community 0 - "Note Cleanup & Fret Assignment"
Cohesion: 0.05
Nodes (61): cleanup_notes(), build_score_from_notes(), _candidate_positions(), _chord_candidates(), detect_tuning(), DpFretAssigner, _fingering_center(), _local_cost() (+53 more)

### Community 1 - "Beat Tracking & Pipeline Orchestration"
Cohesion: 0.06
Nodes (41): _default_pipeline_runner(), JobOptions, BeatTrackResult, _infer_bpm_and_meter(), _load_mono_audio(), _refine_half_bar_downbeat_phase(), _rel_advantage(), _robust_level() (+33 more)

### Community 2 - "FastAPI Job Queue & API"
Cohesion: 0.05
Nodes (23): JobCancelledError, JobManager, _on_progress(), JobRecord, cancel_job(), create_job(), get_audio(), get_job() (+15 more)

### Community 3 - "JTC Tab Accuracy Suite"
Cohesion: 0.09
Nodes (24): main(), Attack, compare(), lead_attacks(), read_reference(), FretAssigner, decompose_slots(), extract_phrases() (+16 more)

### Community 4 - "Audio Storage & Transcription Models"
Cohesion: 0.08
Nodes (18): probe_media_duration(), transcode_to_mp3(), AudioNormalizationError, estimate_audio_tempo(), _get_guitar_model(), _get_yourmt3_model(), _model_console(), normalize_to_wav() (+10 more)

### Community 5 - "Frontend Package & Build Config"
Cohesion: 0.07
Nodes (37): dependencies, @coderline/alphatab@^1.9.0, react@^19.3.1, react-dom@^19.3.1, react-router-dom@^7.18.7, tailwindcss@^4.3.5, @tailwindcss/vite@^4.3.5, zustand@^5.1.0 (+29 more)

### Community 6 - "GuitarSet Evaluation Harness"
Cohesion: 0.10
Nodes (18): benchmark_backend(), ClipResult, discover_pairs(), _load_reference(), main(), summarize_markdown(), EvalMetrics, evaluate_notes() (+10 more)

### Community 7 - "Project Architecture & ML Docs"
Cohesion: 0.08
Nodes (30): Guitar Transcribe App Architecture, audio-separator, Basic Pitch (ONNX), beat_this, hf-midi-transcription, Guitar-FL Transcription Backend, GuitarSet Benchmark, JTC Lick 01 Reference Check (+22 more)

### Community 9 - "Player Header & Demo Score"
Cohesion: 0.11
Nodes (22): MAJOR_SCALES, MINOR_SCALES, PlayerHeaderProps, DEMO_SCORE, n(), NoteExtras, STANDARD_TUNING, getMidiPitch() (+14 more)

### Community 10 - "Key Detection & DSP Techniques"
Cohesion: 0.12
Nodes (15): detect_key(), _pearson(), _classify_pitch_contour(), _has_split_bend_contour(), _merge_span_as_tie(), NoteSpan, test_detect_key_a_minor_pentatonic(), test_detect_key_c_major() (+7 more)

### Community 11 - "GitHub Actions CI Workflow"
Cohesion: 0.11
Nodes (22): runs-on, steps, runs-on, steps, jobs, backend, frontend, name (+14 more)

### Community 12 - "Upload Page & Jobs API Client"
Cohesion: 0.15
Nodes (14): API_BASE, cancelJob(), createJob(), CreateJobOptions, JobResponse, JobStatus, STAGE_DESCRIPTIONS, STAGE_LABELS (+6 more)

### Community 13 - "Frontend App TypeScript Config"
Cohesion: 0.10
Nodes (19): compilerOptions, allowArbitraryExtensions, allowImportingTsExtensions, erasableSyntaxOnly, jsx, lib, module, moduleDetection (+11 more)

### Community 14 - "Main App & Playback Handlers"
Cohesion: 0.18
Nodes (11): App(), handleLoopPhrase(), handleToggleLoop(), PlayerHeader(), formatTime(), TransportBar(), getJob(), getJobScore() (+3 more)

### Community 15 - "Interactive SVG Fretboard"
Cohesion: 0.15
Nodes (10): Fretboard(), getLabelText(), FretboardProps, INLAY_FRETS, STRING_LABELS, isPitchInScale(), isRootPitch(), midiToIntervalLabel() (+2 more)

### Community 16 - "Node TypeScript Config"
Cohesion: 0.12
Nodes (16): compilerOptions, allowImportingTsExtensions, erasableSyntaxOnly, lib, module, moduleDetection, noEmit, noFallthroughCasesInSwitch (+8 more)

### Community 17 - "Transport Bar & Metronome Config"
Cohesion: 0.16
Nodes (10): lucide-react@^1.92.0, SPEED_PRESETS, TransportBarProps, metronome, MetronomeSoundMode, AudioSource, AudioUrls, FretNoteMarker (+2 more)

### Community 18 - "AlphaTab Sheet & AlphaTex Export"
Cohesion: 0.25
Nodes (13): createStudioSettings(), findBeatAtTick(), mapAlphaTabBeatNotes(), samePlaybackRange(), TabSheet(), TabSheetProps, TabSkeleton(), formatBeat() (+5 more)

### Community 19 - "JTC Lick 01 Ground Truth"
Cohesion: 0.19
Nodes (5): align_and_score(), AlignResult, _count_matches(), pitch_sequence_accuracy(), score_tab_json()

### Community 21 - "Security & Hosting Architecture Docs"
Cohesion: 0.32
Nodes (7): Non-Negotiable Security Rules, FastAPI, Pydantic, In-Process Worker Job Queue, Supabase Auth, Postgres & RLS, Upload Validation & Normalization, app Web Server Module

### Community 22 - "Oxlint Frontend Linter Config"
Cohesion: 0.33
Nodes (5): plugins, rules, react/only-export-components, react/rules-of-hooks, $schema

## Knowledge Gaps
- **15 isolated node(s):** `Guitar Transcribe App Architecture`, `Guitar Transcribe App README`, `pipeline Audio-to-Tab Engine`, `tests Automated Pytest Module`, `Uvicorn` (+10 more)
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 283 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **11 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `RawNote` connect `Note Cleanup & Fret Assignment` to `Beat Tracking & Pipeline Orchestration`, `JTC Tab Accuracy Suite`, `Audio Storage & Transcription Models`, `GuitarSet Evaluation Harness`, `Key Detection & DSP Techniques`, `JTC Lick 01 Ground Truth`?**
  _High betweenness centrality (0.100) - this node is a cross-community bridge._
- **Are the 20 inferred relationships involving `RawNote` (e.g. with `_load_reference()` and `align_and_score()`) actually correct?**
  _`RawNote` has 20 INFERRED edges - model-reasoned connections that need verification._
- **What connects `Guitar Transcribe App Architecture`, `Guitar Transcribe App README`, `pipeline Audio-to-Tab Engine` to the rest of the system?**
  _15 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `Note Cleanup & Fret Assignment` be split into smaller, more focused modules?**
  _Cohesion score 0.05 - nodes in this community are weakly interconnected._
- **Why does `PlayerState` connect `Zustand Player Store` to `Transport Bar & Metronome Config`?**
  _High betweenness centrality (0.021) - this node is a cross-community bridge._
- **Are the 4 inferred relationships involving `transcribe_file_to_score()` (e.g. with `BeatTrackResult` and `RawNote`) actually correct?**
  _`transcribe_file_to_score()` has 4 INFERRED edges - model-reasoned connections that need verification._
- **Should `Beat Tracking & Pipeline Orchestration` be split into smaller, more focused modules?**
  _Cohesion score 0.05740740740740741 - nodes in this community are weakly interconnected._