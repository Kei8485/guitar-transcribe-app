# Guitar Transcribe App

A Songsterr-style web app that turns uploaded guitar audio/video into an interactive two-track (Lead + Rhythm) tab draft with a live SVG fretboard and scale overlay.

See [`docs/plan.md`](docs/plan.md) for the full architecture, pipeline, security checklist, and phased roadmap.

= = start = =
for frontend folder
npm run dev

for backend
cd backend
.\.venv\Scripts\uvicorn.exe app.main:app --reload --port 8000
= = = = = Folder Struction Explanation = = = = =
.venv: Your isolated Python 3.11 environment holding installed packages like PyTorch and FastAPI (greyed out because Git ignores it).

app: The web server—handles FastAPI routes, Supabase login checks, file uploads, and the background job queue.

pipeline: The audio-to-tab engine—runs guitar separation, beat tracking, note transcription, cleanup, and fret assignment.

eval: Benchmark scripts to test and score model accuracy (like Basic Pitch vs. YourMT3+) using GuitarSet clips.

tests: Automated pytest checks to catch bugs in your logic without needing a GPU.
