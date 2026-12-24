"""Chroma-DTW forced aligner mapping beat-timed tab references (.ref.json / .mid) to audio timestamps.

Used to build high-precision, quality-gated private training/evaluation manifests from
Guitar Pro / PowerTab exports without relying on fragile constant-BPM assumptions.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from training.dataset import NoteEvent, TrackSample, build_recording_disjoint_splits, save_manifest

STD_TUNING = [40, 45, 50, 55, 59, 64]  # string 6 -> string 1


def _load_beat_tab_notes(tab_path: Path, tuning: list[int] = STD_TUNING) -> list[tuple[float, float, int]]:
    """Return `(start_beat, end_beat, midi_pitch)` from a `.ref.json` or `.mid` tab file."""
    if tab_path.suffix.lower() in (".mid", ".midi"):
        import pretty_midi

        pm = pretty_midi.PrettyMIDI(str(tab_path))
        tempos = pm.get_tempo_changes()[1]
        bpm = float(tempos[0]) if len(tempos) > 0 else 120.0
        bps = bpm / 60.0
        out: list[tuple[float, float, int]] = []
        for inst in pm.instruments:
            if inst.is_drum:
                continue
            for n in inst.notes:
                out.append((n.start * bps, max(n.start + 0.05, n.end) * bps, int(n.pitch)))
        out.sort(key=lambda x: (x[0], x[2]))
        return out

    raw = json.loads(tab_path.read_text(encoding="utf-8"))
    rows = raw if isinstance(raw, list) else raw.get("notes", [])
    rows_sorted = sorted(rows, key=lambda r: float(r["beat"]))
    out = []
    for idx, r in enumerate(rows_sorted):
        b0 = float(r["beat"])
        if "pitch" in r:
            pitch = int(r["pitch"])
        else:
            s = int(r["string"])  # 1=high e .. 6=low E
            f = int(r["fret"])
            pitch = tuning[6 - s] + f
        if "duration_beats" in r:
            dur = max(0.125, float(r["duration_beats"]))
        elif idx + 1 < len(rows_sorted):
            next_b = float(rows_sorted[idx + 1]["beat"])
            dur = max(0.125, min(2.0, next_b - b0)) if next_b > b0 else 0.5
        else:
            dur = 1.0
        out.append((b0, b0 + dur, pitch))
    return out


def _synthesize_harmonic_guide(
    beat_notes: list[tuple[float, float, int]],
    *,
    guide_bpm: float = 120.0,
    sr: int = 16000,
) -> tuple[np.ndarray, float]:
    """Synthesize a clean multi-harmonic plucked guide track at `guide_bpm` for chroma DTW."""
    sec_per_beat = 60.0 / guide_bpm
    min_beat = min(b0 for b0, _, _ in beat_notes)
    max_beat = max(b1 for _, b1, _ in beat_notes)
    total_sec = max(0.5, (max_beat - min_beat) * sec_per_beat + 0.5)
    y = np.zeros(int(math.ceil(total_sec * sr)), dtype=np.float32)

    for b0, b1, pitch in beat_notes:
        t0 = (b0 - min_beat) * sec_per_beat
        dur = max(0.05, (b1 - b0) * sec_per_beat)
        s0 = int(round(t0 * sr))
        n_samp = min(len(y) - s0, int(round(dur * sr)))
        if n_samp <= 8 or s0 < 0:
            continue
        f0 = 440.0 * (2.0 ** ((pitch - 69) / 12.0))
        t = np.arange(n_samp, dtype=np.float32) / float(sr)
        env = np.exp(-3.5 * t) * np.minimum(1.0, t / 0.008)
        sig = (
            1.0 * np.sin(2.0 * np.pi * f0 * t)
            + 0.5 * np.sin(2.0 * np.pi * 2.0 * f0 * t)
            + 0.25 * np.sin(2.0 * np.pi * 3.0 * f0 * t)
        ) * env
        y[s0 : s0 + n_samp] += sig.astype(np.float32)

    peak = float(np.max(np.abs(y))) + 1e-6
    return (y / peak).astype(np.float32), min_beat


def align_tab_to_audio(
    tab_path: Path,
    audio_path: Path,
    *,
    sr: int = 16000,
    hop_length: int = 256,
    guide_bpm: float = 120.0,
) -> tuple[list[NoteEvent], float]:
    """Forced-align beat-timed tab notes to audio via CQT chroma DTW.

    Returns `(aligned_notes, alignment_confidence)` where confidence in `[0, 1]` is the
    mean cosine similarity along the DTW warp path (higher is tighter alignment).
    """
    import librosa

    beat_notes = _load_beat_tab_notes(tab_path)
    if not beat_notes:
        return [], 0.0

    guide_y, min_beat = _synthesize_harmonic_guide(beat_notes, guide_bpm=guide_bpm, sr=sr)
    real_y, _ = librosa.load(str(audio_path), sr=sr, mono=True)
    if len(real_y) < sr * 0.5:
        return [], 0.0

    # Trim leading/trailing pure silence on real_y so subsequence DTW stays sharp
    non_silent, (trim_s0, trim_s1) = librosa.effects.trim(real_y, top_db=35)
    trim_offset_sec = trim_s0 / float(sr)
    if len(non_silent) < sr * 0.4:
        non_silent = real_y
        trim_offset_sec = 0.0

    c_guide = librosa.feature.chroma_cqt(y=guide_y, sr=sr, hop_length=hop_length)
    c_real = librosa.feature.chroma_cqt(y=non_silent, sr=sr, hop_length=hop_length)
    # Normalize frame vectors for cosine distance
    c_guide = c_guide / (np.linalg.norm(c_guide, axis=0, keepdims=True) + 1e-6)
    c_real = c_real / (np.linalg.norm(c_real, axis=0, keepdims=True) + 1e-6)

    D, wp = librosa.sequence.dtw(X=c_guide, Y=c_real, metric="cosine", subseq=True)
    # wp is (K, 2) descending; reverse to ascending (guide_frame, real_frame)
    wp_asc = wp[::-1]
    guide_frames = wp_asc[:, 0].astype(np.float64)
    real_frames = wp_asc[:, 1].astype(np.float64)

    # Mean cosine similarity along the optimal warp path
    cos_sims = np.sum(c_guide[:, wp_asc[:, 0]] * c_real[:, wp_asc[:, 1]], axis=0)
    conf = float(np.clip(np.mean(cos_sims), 0.0, 1.0))

    # Build monotonic guide_sec -> real_sec lookup
    sec_per_frame = hop_length / float(sr)
    guide_times = guide_frames * sec_per_frame
    real_times = trim_offset_sec + real_frames * sec_per_frame
    sec_per_beat = 60.0 / guide_bpm

    aligned: list[NoteEvent] = []
    for b0, b1, pitch in beat_notes:
        g0 = (b0 - min_beat) * sec_per_beat
        g1 = (b1 - min_beat) * sec_per_beat
        t0 = float(np.interp(g0, guide_times, real_times))
        t1 = float(np.interp(g1, guide_times, real_times))
        if t1 < t0 + 0.04:
            t1 = t0 + 0.06
        aligned.append(NoteEvent(pitch=pitch, start_sec=round(t0, 4), end_sec=round(t1, 4), velocity=0.8))

    return aligned, round(conf, 4)


def main() -> None:
    parser = argparse.ArgumentParser(description="DTW-align beat-timed tabs (.ref.json / .mid) to audio.")
    parser.add_argument("--tabs-dir", type=Path, required=True, help="Directory with .ref.json or .mid tabs")
    parser.add_argument("--audio-dir", type=Path, required=True, help="Directory with matching .mp3 / .wav audio")
    parser.add_argument("--out-manifest", type=Path, required=True, help="Output JSON manifest path")
    parser.add_argument("--min-conf", type=float, default=0.55, help="Drop alignments below this DTW cosine score")
    parser.add_argument("--source", type=str, default="jtc_private", help="Dataset source tag")
    args = parser.parse_args()

    samples: list[TrackSample] = []
    for audio_path in sorted(args.audio_dir.glob("*")):
        if audio_path.suffix.lower() not in (".mp3", ".wav", ".flac"):
            continue
        lick_key = audio_path.stem.removesuffix("_slow")
        tab_cand = next(
            (
                p
                for p in (
                    args.tabs_dir / f"{audio_path.stem}.mid",
                    args.tabs_dir / f"{lick_key}.mid",
                    args.tabs_dir / f"{lick_key}.ref.json",
                )
                if p.is_file()
            ),
            None,
        )
        if tab_cand is None:
            continue
        notes, conf = align_tab_to_audio(tab_cand, audio_path)
        status = "KEEP" if conf >= args.min_conf and notes else "SKIP"
        print(f"  [{status}] {audio_path.name:20s} <- {tab_cand.name:15s} | notes={len(notes):3d} | dtw_conf={conf:.3f}")
        if status == "KEEP":
            samples.append(
                TrackSample(
                    track_id=f"{args.source}:{audio_path.stem}",
                    group_id=f"{args.source}:{lick_key}",
                    audio_path=str(audio_path.resolve()),
                    notes=notes,
                    source=args.source,
                )
            )

    split_samples = build_recording_disjoint_splits(samples)
    save_manifest(split_samples, args.out_manifest)
    print(f"Saved {len(split_samples)} aligned tracks to {args.out_manifest}")


if __name__ == "__main__":
    main()
