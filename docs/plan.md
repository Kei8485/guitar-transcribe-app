# Guitar Audio → Tab: Improved Plan

Your stack and tool picks are good. Most of the problems are in **how the parts connect**, plus a few limits on your laptop that will cause trouble if you don't plan for them now.

---

## 1. Problems in the current plan (and the fixes)

| # | Problem | Why it matters | Fix |
|---|---|---|---|
| 1 | **Your laptop is Python 3.14** | Basic Pitch, PyTorch/CUDA wheels, and beat_this are built for Python 3.10–3.12. Installs will fail or install without GPU support. | Install **Python 3.11** next to 3.14 and create the venv with `py -3.11 -m venv .venv`. |
| 2 | **Your GPU is an RTX 3050 Ti with 4 GB VRAM** | BS-Roformer is a big model. If all the models stay loaded at once, you will run out of VRAM. | Run the stages **one at a time** and free VRAM after each (`del model; torch.cuda.empty_cache()`). Keep **htdemucs_6s** as a lighter separation fallback. |
| 3 | **There's no job system** | Separating one song takes minutes, so an HTTP request that waits for it will time out. | `POST /jobs` → returns `job_id` → a background worker runs the pipeline → the frontend polls `GET /jobs/{id}` (or listens over SSE) for each stage's progress. Use **one in-process worker thread** with a queue. No Celery/Redis needed. |
| 4 | **Tempo detection runs on the isolated guitar** | Drums are what make beat tracking accurate. | Run **beat_this on the original mix**, not the guitar stem. |
| 5 | **"beat_this snaps notes" is not something it does** | beat_this only returns beat and downbeat timestamps. | You write a **Quantizer** step yourself: beats → split each beat into a 16th grid (plus optional triplets) → snap note onsets/durations → bars and time signature from downbeats. |
| 6 | **No data format of your own; you go straight MIDI → Tuttut → AlphaTex** | Manual edits would mean editing AlphaTex text, which is fragile. Guitar Pro export would need a second converter. | Define one **`Score` JSON model** as the single source of truth (see §5). AlphaTex and `.gp` files are both *generated from it*. Edits change the JSON. |
| 7 | **Tuttut is a hard dependency** | It's a small project and expects a MIDI file in. Its timing/API might not fit your Score model. | Put it behind a `FretAssigner` interface. Plan B: your own **Viterbi/DP fingering** (~150 lines). Cost = fret jumps + hand span + penalty for high frets + a small bonus for open strings. |
| 8 | **The YourMT3+ test has no metric or time limit** | Without numbers you'll just compare by ear, which can drag on for weeks. | Give it **1–2 days max**. Score both models with **`mir_eval` note F1** on **GuitarSet** clips (free dataset with exact note labels) plus your 2 clips. YourMT3+ may not fit in 4 GB VRAM. If it doesn't, write that down as a result. |
| 9 | **The audio/synth toggle is harder than it looks** | Playing the real recording in time with the tab needs sync points. | You already have them: the **beat times from beat_this** give the exact bar → audio-time mapping. Feed them to alphaTab's external-media / backing-track sync (check the API for your alphaTab version). |
| 10 | **₱0 hosting = nobody can try it** | Recruiters and the capstone panel can't run your laptop's GPU. | **Demo mode**: deploy the frontend for free (Vercel/Cloudflare Pages) with 3–5 **pre-transcribed songs** stored in Supabase. The player, fretboard and editing all work without the GPU backend. For live demos, expose your laptop through a **Cloudflare Tunnel**. |
| 11 | **Tuning is never asked** | Drop D or half-step-down songs will get impossible frets. | Support **Auto-detect tuning** (default) + manual override (Standard, Drop D, Eb Standard, D Standard, Drop C) + capo. Changing tuning later re-runs fret assignment instantly without re-running the AI. |
| 12 | **No input limits** | A 40-minute file would lock up your GPU. | Accept **Audio + Video** (`MP3, WAV, FLAC, M4A, OGG, MP4, MOV, WEBM`), max **8 min / 50 MB**. Normalize/strip audio with **ffmpeg** to 44.1 kHz WAV. Install ffmpeg on Windows. |

---

## 2. Revised architecture

```mermaid
flowchart LR
  subgraph FE["Frontend: React + Vite + TS + Tailwind"]
    LOGIN["Login / Library"] --> UP["Upload form: tuning, capo, Lead or Rhythm"]
    UP --> JOB["Job progress UI"]
    JOB --> PLAYER["alphaTab player"]
    PLAYER <--> FB["SVG fretboard + scale overlay"]
    PLAYER --> EDIT["Note edit popover"]
  end
  subgraph BE["FastAPI on laptop (Python 3.11 venv, CUDA)"]
    API["REST API + JWT check"] --> Q["Job queue (1 worker thread)"]
    Q --> P["Pipeline"]
  end
  subgraph SB["Supabase (free)"]
    AUTH["Auth"]
    DB["Postgres: songs, jobs, score JSONB"]
    ST["Storage: compressed audio"]
  end
  UP -->|"POST /jobs"| API
  JOB -->|"poll / SSE"| API
  P --> DB
  P --> ST
  LOGIN --> AUTH
  FE -->|"read/save score"| DB
```

### Pipeline (one stage at a time, VRAM freed between stages)

```mermaid
flowchart TD
  A["1. Normalize (ffmpeg to 44.1k WAV, limits)"] --> B["2. Beat track on FULL MIX (beat_this)"]
  A --> C{"Solo guitar upload?"}
  C -->|"no"| D["3. Separate guitar (BS-Roformer-SW, fallback htdemucs_6s)"]
  C -->|"yes"| E
  D --> GC{"3b. Guitar check: enough guitar energy?"}
  GC -->|"no"| STOP["Stop: 'No guitar detected'"]
  GC -->|"yes"| SPLIT["3c. Lead/Rhythm audio split (model or stereo)"]
  SPLIT --> E
  E["4. Transcribe (Basic Pitch) to raw notes"] --> F["5. Cleanup filters"]
  F --> NC{"5a. Enough valid notes?"}
  NC -->|"no"| STOP
  NC -->|"yes"| V["5b. Voice split: Lead track + Rhythm track"]
  V --> G["6. Quantize to beat grid, bars"]
  B --> G
  G --> H["7. Fret assignment (Tuttut or own DP), using tuning/capo"]
  H --> K2["8. Key + scale detection"]
  K2 --> I["9. Score JSON, save to DB"]
  I --> J["AlphaTex (generated on request)"]
  I --> K["Guitar Pro .gp5 via PyGuitarPro (optional)"]
```

**Stage 3b / 5a: "No guitar detected" check (no extra AI):**
- **Check 1, right after separation (saves time):** compare the guitar stem's loudness (RMS) to the full mix, and count the seconds where the stem is clearly above its noise floor.
  - Stop if the stem is very quiet compared to the mix (starting point: below −30 dB) **or** has fewer than ~5 seconds of real guitar.
  - Tune both numbers on test songs (some with guitar, some without, like hip-hop or piano songs).
- **Check 2, after cleanup:** if fewer than ~20 valid notes remain, stop as well.
- **What the user sees:** a clear message, *"No guitar detected in this audio. Try a song with guitar or upload an isolated guitar track."*, plus a **"Transcribe anyway"** button for edge cases (very quiet acoustic guitar, for example).
- The job is saved with status `no_guitar` (not `failed`), so it shows up in the library correctly.
- Caveat: keyboards/synths that sound like guitar can leak into the stem, so a few non-guitar songs will pass check 1. Check 2 catches most of those.

**Stage 5 cleanup filters (be specific):**
- Pitch range: MIDI 40 (E2, lowered to match the chosen tuning) to about 88.
- Drop notes shorter than ~50 ms or quieter than the amplitude threshold. Tune both on your test clips.
- Merge same-pitch fragments separated by gaps under ~30 ms.
- Remove **octave/overtone ghosts**: a quieter note exactly +12 or +19 semitones above a louder note playing at the same time.
- Cap polyphony at **6 notes at once** (one per string).

---

## 3a. Two separate tracks: Lead + Rhythm (replaces the single-tab modes)

Instead of picking one mode and **throwing notes away**, the pipeline splits the guitar notes into **two tracks** and shows them like Songsterr does: a **track switcher** (Lead / Rhythm / Both) above the tab, each on its own clean tab staff.

It uses three layers. Each one catches what the previous one missed:

| Layer | How it splits | Strength |
|---|---|---|
| **1. Lead/Rhythm separation model (if the weights can be downloaded)** | A model trained specifically to split one guitar stem into lead and rhythm audio (MVSep has one). Run it after BS-Roformer, then transcribe each stem separately. | Best quality. ⚠️ Need to check in Phase 3 whether the weights are public. MVSep's web service isn't ₱0 or local, so the plan doesn't depend on it. |
| **2. Stereo split (free, always available)** | Mixes usually pan rhythm guitars hard left/right and keep the lead in the center. Mid/side math (center = L+R, sides = L−R) gives two audio versions before transcription. | Works well on most rock/metal studio songs; weak on mono or live recordings. |
| **3. Note-level voice split (always runs)** | After transcription, each moment's notes are assigned to a voice instead of being dropped: the **top melodic line → Lead**, stacked chords/low notes → **Rhythm**. Uses pitch, loudness, note length, and which stereo side the note was louder in. | Always gives two playable tabs, even on hard songs. |

```mermaid
flowchart LR
  G["Guitar stem"] --> S{"Lead/Rhythm model available?"}
  S -->|"yes"| A1["Lead audio"] & A2["Rhythm audio"]
  S -->|"no"| MS["Stereo split: center vs sides"]
  MS --> A1 & A2
  A1 --> T1["Transcribe"]
  A2 --> T2["Transcribe"]
  T1 & T2 --> V["Voice split cleanup: move each note to the track it fits"]
  V --> L["Lead track"] & R["Rhythm track"]
```

**What the user sees:** one song, **two tracks**. Each track is its own playable 6-string tab (no frets 3 and 15 at the same time), with its own fretboard highlights. Users can mute/solo each track in the synth, and the fretboard follows the selected track.

**Fallback:** if the song only has one guitar, the Rhythm track ends up nearly empty and gets hidden automatically.

## 3. Lead vs Rhythm filters (now used inside the voice split)

> [!IMPORTANT]
> The separation model outputs **one guitar stem containing all the guitars together**. No reliable free model splits "lead guitar" from "rhythm guitar". So the choice is made **after** transcription, using music rules.

| Mode | What it does | Best for |
|---|---|---|
| **Lead** (default) | Keeps **one note at a time**: at each moment the highest, loudest note wins (the "skyline" rule), with a penalty on big jumps so the melody stays connected. Chords underneath are dropped. Fret assignment favors one hand position. | Solos, riffs, melodies |
| **Rhythm** | Keeps **chords** (2–6 notes together), merges strums into one chord per beat, drops stray single notes. Fret assignment favors common chord shapes and open strings. Optional: chord names above the tab (stretch goal). | Strumming, power chords, arpeggios |
| **Full (raw)** | No mode filter; everything the AI heard. | Debugging / advanced users |

**Optional, experimental:** a **Stereo side** picker (Left / Center / Right). Studio mixes often pan the rhythm guitars hard left/right and keep the lead in the center. Splitting the guitar stem by stereo position before transcription can isolate one guitar part. It's cheap to try and it will clearly fail on some songs, so label it "experimental".

---

## 4. Output quality: honest expectations

It **will not be perfect**, and no free tool is: even paid apps produce a draft that needs fixing. That's why click-to-edit is in v1.

| Input | Expected result |
|---|---|
| Clean / acoustic solo guitar, single notes | **Good.** Most notes are right; you mainly fix rhythm and frets. |
| Clean guitar in a full band mix | **Decent.** Depends on separation quality. |
| Heavy distortion | **Weaker.** Octave mistakes and extra ghost notes; the cleanup filters help but don't solve it. |
| Fast shred, two guitars playing at once, big chords | **Rough draft only.** Lead mode helps a lot here. |
| Bends, slides, hammer-ons | **Not detected in v1.** Shows up as plain notes. |

Ways the plan makes output **better** than a basic Basic Pitch → tab script:
1. Separating the guitar first (fewer drum and bass notes leaking in).
2. Cleanup filters plus Lead/Rhythm mode.
3. A real beat grid, so the rhythm is readable.
4. Tuning/capo input, so frets are possible to play.
5. Measured tuning of the thresholds on GuitarSet instead of guessing.
6. Low-confidence notes colored in the tab, so the user knows what to check.

---

## 5. The `Score` model (central fix)

```ts
type Score = {
  version: 1;
  tuning: number[];          // MIDI pitches, low→high, e.g. [40,45,50,55,59,64]
  capo: number;
  key?: { tonic: string; scale: 'major' | 'minor' | 'majorPent' | 'minorPent' | 'blues'; confidence: number };
  tempo: { bpm: number; offsetSec: number };   // v1: constant tempo + pickup offset
  timeSignature: [number, number];
  syncPoints: { bar: number; timeSec: number }[]; // from beat_this, for audio sync
  phrases: { index: number; startBar: number; endBar: number }[]; // auto-split at pauses or every 4-8 bars
  tracks: { name: 'Lead' | 'Rhythm'; bars: Bar[] }[];  // each track = its own tab staff
};

type Bar = {
    beats: {
      duration: 1 | 2 | 4 | 8 | 16 | 32; dotted?: boolean; tuplet?: 3;
      rest?: boolean;
      notes: { id: string; string: number; fret: number; pitch: number; confidence: number }[];
    }[];
};
```

- Stored as **JSONB** in Postgres. Every save creates a new row in `score_versions`, so you get edit history and undo for free.
- `toAlphaTex(score)` lives in **one place**. Put it in the frontend so edits re-render right away without calling the backend.
- ⚠️ String numbering: in AlphaTex, **string 1 = high E**. Convert at the boundary and nowhere else.

---

## 6. Player screen layout (v1: just the tab and the fretboard)

Based on your reference screenshots. **No sidebars, AI notes, or phrase tags in v1.** The screen has three stacked zones, all dark.

```
┌──────────────────────────────────────────────────────────────────────────┐
│  Song title · [Lead | Rhythm | Both] · Phrase 1/12 ‹ ›   [Edit] [Save]   │  ← slim header (~40px)
│  Key: A minor ▾ · Tuning: Standard (auto) ▾ · Neck: frets 5–12           │  ← compact info strip (~32px)
├──────────────────────────────────────────────────────────────────────────┤
│  TAB SHEET — alphaTab Page Mode (4–5 bars/row, vertical scroll, ~65%)    │
│  [1] e|---3---4---5---| [2] e|---7---8---| [3] e|---9---10---| [4] ...   │
│      B|---------------|     B|-----------|     B|------------|           │  ← 3–4 rows visible
│      ...                                        ▌ cyan playhead          │     at once; auto-scrolls
│  [5] e|---10---9------| [6] e|---8---10--| [7] e|---8---10---| [8] ...   │     keeping active row
│  [9] e|---3---5---5---| [10] e|---4---5--| [11] e|---7---9---| [12] ...  │     in upper-middle
├═════════════════════════════ ⋮ drag to resize ⋮ ═════════════════════════┤
│ ▶ 0:01/0:29 [⟲ Loop] Speed[100%▾] [Original|Guitar|Synth] [Scale▾] [F]   │  ← transport bar (~44px)
├──────────────────────────────────────────────────────────────────────────┤
│  A Minor Pentatonic · Active Box: Frets 5–8        [Active Box | Full]   │  ← fretboard dock (~190px)
│   3    5      7      9        12        15    17    19    21             │     (collapsible with 'F')
│ e ──·──┌──◆───·──●───┐──·─────○────────────────────────────              │
│ B ──·──│──·──────·───│──·──────────────────────────────────              │
│ G ─────│──■──────·───│──·──────────────────────────────────              │
│ D ─ A ─└──·──────·───┘─ E ...                                            │
└──────────────────────────────────────────────────────────────────────────┘
   ● playing now   ○ next note   ■ root note   · scale shape   ◆ outside scale   ┌┐ active box
```

### How vertical tabs + fretboard fit cleanly on one screen
- **Vertical page layout (`LayoutMode.Page`):** wraps 4–5 bars per row (like Songsterr) inside an independent scrollable tab pane (~65% of screen height), so you see **3–4 full rows (12–20 bars) at once**. Auto-scroll keeps the active row in the upper-middle of the pane so you can always read ahead.
- **Docked bottom fretboard (~190px):** a guitar neck is naturally wide and short, so docking it full-width at the bottom gives crisp, readable frets without squeezing the tabs.
- **Resizable & collapsible:** the transport bar between them doubles as a drag handle to resize the split, and pressing **`F`** (or clicking the toggle) collapses/expands the fretboard when you want 100% full-page tab reading.

### Feature verdicts

| Feature | Difficulty | Verdict |
|---|---|---|
| Dark UI, loop, speed & synced playhead | Easy–Medium | **Build in v1.** alphaTab gives you the cursor, loop range and playback speed. You style it with Tailwind. |
| Live fretboard (bottom) + **Fret Position Box** | Medium | **Build in v1.** Custom SVG driven by alphaTab's beat events, with a translucent box framing the current phrase's active fret range (e.g. frets 7–12). |
| **Key + scale overlay on fretboard** | Medium | **Build in v1** (major, minor, major/minor pentatonic, blues). Modes like Dorian/Mixolydian come **later**, because they're hard to tell apart automatically. |
| **Auto-detect tuning** (+ 1-click override) | Easy–Medium | **Build in v1** (see below). |
| **Auto-split Phrases (`Phrase 1/12`) + `Loop phrase`** | Easy–Medium | **Build in v1.** Split at guitar pauses or every 4–8 bars (no AI phrase naming needed). |
| **Key + Tuning + Neck summary strip** | Easy | **Build in v1.** Pure stats computed from the `Score` JSON. |
| Lead + Rhythm as two tracks with a track switcher | Medium–Hard | **Build in v1** using stereo split + note-level voice split (see §3a). Test the dedicated separation model as an upgrade. |
| **`Original | Guitar Only | Synth` audio toggle** | Easy–Medium | **Build in v1.** Save both the original mix and the BS-Roformer guitar stem (compressed Opus/MP3) so users can isolate the guitar in playback. |
| Click a note to edit string/fret | Medium | **Build in v1.** Selecting a note highlights it on the fretboard too. |
| Accounts + saved library | Medium | **Build in v1** (see §8). |
| Beat shifting ("One beat earlier/later", ×2, ÷2) | Medium | **Later (v1.1).** Shift or rescale the sync points/grid, then re-quantize. |
| Auto technique tags (bends, slides, hammer-ons, modes) & AI chat box ("What's wrong with this tab?") | Hard | **Skip for v1.** |

### Fretboard & scale shape behavior
- **Scale header label** → shows the detected scale and current neck region right above the strings (e.g., `A Minor Pentatonic · Frets 5–8`), with a dropdown to switch scale view (e.g., Natural Minor ↔ Minor Pentatonic ↔ Blues) and a toggle between **Active Box** (emphasizes the scale shape in the current hand position) and **Full Neck** (all 22 frets).
- **Scale shapes on the neck:**
  - **Root notes** → distinct brighter marker (e.g., bordered ring or square) so you immediately see the shape's anchor notes.
  - **In-scale notes** → muted dots forming the scale pattern (brighter inside the active fret box, dimmer outside it).
  - **Out-of-scale / chromatic passing notes** → red diamond marker when played.
- **Active fret position box** → translucent frame around the current bar/phrase's fret span (e.g., frets 5–8), moving smoothly as the solo shifts up the neck.
- **Playing now** → bright solid circle with a **toggleable Fret number / Note name** label (default: Fret number).
- **String order** → High `e` on top, matching the tab sheet above it 1-to-1.
- **Next note** → hollow outline (preview), so your hand knows where to move next.
- **Selected note** (from clicking the tab) → ring highlight.
- Fret markers at 3, 5, 7, 9, 12 (double), 15, 17, 19, 21. Open strings are shown at the nut.

### How key & tuning auto-detection work
- **Key detection:** the backend counts how long each of the 12 note names is played (a "pitch-class histogram") and matches it against major/minor key profiles (Krumhansl–Schmuckler, via **music21** or ~40 lines of Python). If pentatonic or blues notes fit better, it labels it that way. Confidence threshold hides the key chip if uncertain, and the user can always override it from a dropdown.
- **Tuning auto-detection (best-effort):**
  - Checks the **lowest reliable note** played (e.g., a low D2 = MIDI 38 rules out Standard E and points to Drop D / D Standard) and scores how cleanly the transcribed notes fit open strings & comfortable hand positions across common tunings (`Standard`, `Drop D`, `Eb Standard`, `D Standard`, `Drop C`).
  - **Honest limit:** audio alone *cannot* distinguish tunings if the song never plays the detuned strings (e.g. a Drop D song that never hits low D).
  - **Fix:** show the detected tuning (`Standard (auto)`) in the header dropdown; changing it re-runs fret assignment immediately in under a second without re-running any AI models.

### Controls
- **Space** play/pause, **L** loop toggle, **`F`** show/hide fretboard dock, **[ / ]** speed −/+ 10% (range 25–100%).
- **Loop**: drag across bars in the tab (alphaTab selection) → loops that range. "Loop" with no selection loops the current bar.

---

## 7. Frontend details

- **alphaTab**: load the score with `api.tex(toAlphaTex(score))`. Use the playback events (`playedBeatChanged` / `activeBeatsChanged`) to feed the fretboard, and the note mouse events (`noteMouseDown`) to select a note for editing. Built-in loop range + playback speed cover the loop/speed controls.
- **SVG fretboard**: a pure component, `<Fretboard tuning activeNotes nextNotes scale selected />`. It should not know about alphaTab, so you can test it on its own.
- **Editing in v1**: click a note → compact popover to **re-fret** (one-click same-pitch string/fret options), **fix pitch** (+/- fret or string), or **delete** ghost notes → update the `Score` → instant re-render. Includes **Ctrl+Z / Ctrl+Y undo/redo** (Score snapshot stack).
- **State**: Zustand (small) for `score`, `selection`, `playback`.
- **Pages**: **Library & Demo Hub** (landing page — guests can open & play demo songs locally without saving to DB; Upload/Save prompts login), **Login**, **Upload**, **Player**.

### UI & visual design principles (no generic "AI-designed" look)
- **Studio-tool aesthetic, not SaaS marketing:** think DAW / Songsterr / hardware tuner — flat, high-contrast dark charcoal surfaces (`#111214`, `#181a1d`), crisp `1px` hairline borders (`#272a30`), zero purple/pink neon gradients, zero glassmorphism blobs, zero sparkle icons or decorative fluff.
- **Typography:** clean sans-serif for labels + **tabular monospace** (`JetBrains Mono` / `IBM Plex Mono`) for fret numbers, timecodes, BPM, and phrase counters so numbers never jitter during playback.
- **Color discipline:** one functional accent (crisp cyan/blue for playhead & active note) + muted semantic states (red diamond for out-of-scale note, amber for low-confidence note). Everything else stays neutral gray/white so the tab and fretboard are the star of the screen.
- **Dense, purposeful controls:** compact transport bar and slim header so 85%+ of the viewport is dedicated to the tab and the fretboard.

---

## 8. Accounts & saved library (Supabase)

**Yes, there is an account system.** Every transcription a user makes is saved to their account automatically.

- **Sign in** with email + password or **Google** (both are free in Supabase Auth).
- **My Library** page: a list of the user's songs (title, mode, key, date, status: processing / ready / failed). Click one to open it in the player.
- **Auto-save**: the AI draft is saved when the job finishes; every edit saves a new version (with "restore previous version").
- **Rename, delete, re-transcribe** (for example, run the same audio again in Rhythm mode).
- **Guests** can try the demo songs without an account but can't upload.

| Table | Key columns |
|---|---|
| `profiles` | `id (= auth.users.id)`, `display_name` |
| `songs` | `id`, `owner_id`, `title`, `mode`, `tuning`, `capo`, `audio_path`, `is_public`, `created_at` |
| `jobs` | `id`, `song_id`, `status`, `stage`, `progress`, `error`, `timings jsonb` |
| `score_versions` | `id`, `song_id`, `score jsonb`, `source ('ai'\|'user')`, `created_at` |

- Turn on **Row Level Security**, so users can only see their own songs (plus public read when `is_public`).
- FastAPI checks the Supabase JWT on every request.
- **Local dev first (Phases 1–5):** use a `DEV_LOCAL_MODE` with local JSON/file storage and no login required so the Player and AI pipeline can be built and tested fast; wire up Supabase Auth + Postgres in Phase 6.
- **Swappable audio storage:** keep audio upload/download behind a small `StorageService` interface (`upload_audio`, `get_audio_url`, `delete_audio`) — starts on Supabase Storage (1 GB free, ~150–250 compressed songs) and can swap to Cloudflare R2 (10 GB free) in ~30 lines later if needed.
- Free tier limits: **500 MB Postgres DB** (holds 10,000+ tabs since each `Score` JSON is ~20–50 KB) + **1 GB File Storage** (save audio as compressed Opus/MP3, never raw WAV), and projects **pause after ~1 week with no activity** (one click in the dashboard wakes it).
- Make tabs **private by default**, since users may upload copyrighted songs.

---

## 9. Repo layout & `.gitignore`

```
guitar-transcribe-app/
├─ frontend/            # Vite React TS
├─ backend/
│  ├─ app/              # FastAPI routes, auth, job queue
│  ├─ pipeline/         # separate.py, beats.py, transcribe.py, cleanup.py, modes.py,
│  │                    # quantize.py, frets.py, key.py, score.py, export_gp.py
│  ├─ eval/             # GuitarSet + mir_eval benchmark scripts
│  └─ tests/            # pytest, golden files
├─ docs/                # architecture, eval results, screenshots
└─ .github/workflows/   # CI: lint + tests (no GPU; models mocked)
```

`.gitignore` must include: `.env*`, `.venv/`, `node_modules/`, `uploads/`, `outputs/`, `models/`, `*.wav *.mp3 *.flac *.ogg *.opus`, `*.ckpt *.pth *.onnx *.pt *.safetensors`.

### Git & Review Workflow
- Work on **feature branches** per phase (e.g., `phase-0-setup`, `phase-1-player`), never directly on `main`.
- **No merges to `main`, no pushes to GitHub, and no deployments** without explicit user review and approval.

---

## 9a. Security Checklist (Non-Negotiable)

| Area | Requirement |
|---|---|
| **Secrets in Git** | Never commit `.env*`, Supabase keys, or service-role keys. Frontend uses **anon key only**; **service-role key** stays strictly in backend `.env`. Rotate immediately if ever exposed. |
| **Row Level Security (RLS)** | Enable RLS on all Supabase tables. Verify with an explicit **two-user test** (User A must get `0` rows / `403` when requesting User B's songs). Never rely on frontend hiding. |
| **Auth on every backend route** | FastAPI verifies the Supabase JWT on every protected endpoint (especially `POST /jobs`, which uses the GPU). Only health/demo-read routes are public. |
| **Upload hardening** | Validate file type by **magic bytes / ffprobe** (not just file extension). Enforce **50 MB** and **8 min** limits on the server. Store uploads outside any web-served folder using random UUID filenames (never trust user filenames). |
| **Ownership checks (IDOR)** | Every `/songs/{id}`, `/jobs/{id}`, and `/scores/{id}` route verifies `owner_id == current_user.id` on the server. |
| **Copyright & privacy** | All user tabs & uploads are **private by default**. Never publish copyrighted audio publicly. |
| **Dependencies & models** | Pin package versions; run `pip-audit` and `npm audit` periodically. Download AI weights **only** from official verified repos/registries (avoid untrusted pickle/ckpt files). |
| **Rate limiting** | Rate-limit `POST /jobs` per user (e.g., max 3 jobs/hour or 1 active job at a time) so no one can lock up the GPU. |
| **Score edit validation** | Validate all saved edits on the server with strict Pydantic schemas (`string` 1–6, `fret` 0–24, valid MIDI pitch, bounded array sizes). |
| **CORS** | Explicitly allow only the frontend origin (`http://localhost:5173` in dev, your Cloudflare Pages domain in prod) — **never `*`**. |

---

## 9b. Hosting & Deployment Map (Only Deploy With Permission)

| Component | Where it runs (₱0 setup) | Notes |
|---|---|---|
| **Frontend** | **Cloudflare Pages** (free) | Runs 24/7 with pre-transcribed demo songs even when your laptop is off. |
| **Database & Auth** | **Supabase** (free: 500 MB Postgres + Auth) | Stores accounts, songs metadata, jobs, and `Score` JSONB. |
| **Audio Storage** | **Supabase Storage** (1 GB free) or **Cloudflare R2** (10 GB free) | R2 is **file storage only** — it cannot host Python/FastAPI or Postgres. |
| **AI Backend (FastAPI + GPU)** | **Your laptop GPU + Cloudflare Tunnel (`cloudflared`)** | Free cloud tiers don't include GPUs. Run locally for dev and live demos. *(Optional later upgrade: **Modal** serverless GPU — $30/mo free credits, pay-per-second for 24/7 cloud transcription.)* |

---

## 10. Build order (build the visible part first, AI last)

Each phase runs on its own feature branch, ends with something you can demo, and waits for your review before merging to `main`.

| Phase | Deliverable | Done when |
|---|---|---|
| **0. Setup** | `phase-0-setup` branch, Python 3.11 venv, CUDA torch, ffmpeg, Vite + Tailwind + alphaTab, `.gitignore`, CI, `docs/plan.md` | `torch.cuda.is_available()` is True; CI is green |
| **1. Player first** | Hardcoded `Score` (Lead + Rhythm) → vertical dark alphaTab (`LayoutMode.Page`) + docked SVG fretboard + active fret box + scale shapes + track switcher + loop/speed | Fretboard lights up in time with synth; scale shapes & fret box render cleanly |
| **2. Pipeline (clean guitar)** | Basic Pitch → cleanup → Lead/Rhythm voice split → quantize → auto-detect tuning + frets → key detection → `Score` (CLI script) | A clean clip gives readable Lead & Rhythm tabs |
| **3. Evaluation** | GuitarSet + `mir_eval`; Basic Pitch vs YourMT3+ bake-off (1–2 days max) + check public Lead/Rhythm model weights | Results table in `docs/eval.md`; pipeline model chosen |
| **4. Separation + beats** | `BS-Roformer-SW` + `"No guitar detected"` check + `beat_this` on full mixes + sync points + `Original \| Guitar Only \| Synth` toggle | A full-band song gives Lead/Rhythm tabs and real audio plays in sync |
| **5. Jobs API & Upload** | FastAPI job queue, JWT/rate-limit/upload-validation security, progress UI, upload form (Audio+Video, tuning auto/override, capo) | Upload in browser → watch stages → tab appears |
| **6. Accounts + DB** | Supabase Auth, Postgres + RLS (verified with 2-user test), `StorageService`, Library & Demo Hub, auto-save | Log out/in & songs persist; User A cannot read User B's songs |
| **7. Editing** | Click-to-edit (re-fret, fix pitch, delete), `Ctrl+Z/Y` undo/redo, server-side Pydantic edit validation, version history | Edit, reload the page, edits persist |
| **8. Deploy demo** | Frontend on Cloudflare Pages + 3–5 pre-transcribed demo songs (only with your approval); optional GP export | Public URL works with your laptop off |

> [!NOTE]
> If the scale overlay turns out harder than expected, it's isolated in its own component and toggle. Turn it off and the app is still the tab + fretboard player.

---

## 11. Risks

| Risk | Plan B |
|---|---|
| Distorted guitar → octave errors and messy chords | Overtone filter + Lead mode + confidence coloring. Be honest in the docs; it's a *draft* tab. |
| Song has no guitar | Two-step "No guitar detected" check with a "Transcribe anyway" override |
| Lead and rhythm guitar mixed in one stem | Lead/Rhythm filters; experimental stereo-side picker |
| Wrong key detected | Confidence threshold + user override dropdown |
| BS-Roformer runs out of VRAM / too slow on 4 GB | Smaller chunk size, fp16, or htdemucs_6s; add a "solo guitar, skip separation" option |
| Tempo changes / rubato | v1 handles constant tempo only; say so on the upload form |
| Tuttut doesn't fit | Your own DP fingering (`frets.py`) |
| alphaTab media-sync API differs by version | Pin the alphaTab version; fall back to synth-only playback |

---

## 12. Portfolio boosters (cheap, high impact)
- An **evaluation page** with real numbers (note F1 per stage, before/after cleanup, Lead vs Full mode). This is what sets a capstone apart from a tutorial project.
- An **architecture diagram + stage timings** in the README.
- A 60-second **demo GIF** at the top of the README.
