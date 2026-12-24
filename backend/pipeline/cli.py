from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import tempfile
from typing import Callable

from pipeline.bass_voice import split_bass_voice
from pipeline.beats import BeatTrackResult, track_beats, warp_notes_to_downbeats
from pipeline.cadence import refine_cadence
from pipeline.cleanup import cleanup_notes
from pipeline.frets import COMMON_TUNINGS, DpFretAssigner, FretAssigner, FretMode, detect_tuning
from pipeline.key import detect_key
from pipeline.modes import split_lead_rhythm
from pipeline.quantize import (
    align_notes_to_bar_sync_points,
    estimate_bpm,
    extract_phrases,
    quantize_to_bars,
    refine_tempo_and_offset,
)
from pipeline.score import RawNote, Score, SyncPoint, TempoInfo, Track
from pipeline.separate import SeparationResult, separate_guitar_stem
from pipeline.subdivision import align_subdivision_runs
from pipeline.sustain import filter_sustain
from pipeline.techniques import annotate_techniques_from_audio
from pipeline.transcribe import TranscriberBackend, estimate_audio_tempo, transcribe_audio
from pipeline.video_tracker import build_visual_hints_for_bars, track_video_fretboard

VIDEO_EXTENSIONS: frozenset[str] = frozenset({".mp4", ".mov", ".webm", ".mkv", ".avi", ".m4v"})

TUNING_PRESETS: dict[str, tuple[str, list[int]]] = {
    "standard": COMMON_TUNINGS[0],
    "drop_d": COMMON_TUNINGS[1],
    "eb": COMMON_TUNINGS[2],
    "d": COMMON_TUNINGS[3],
    "drop_c": COMMON_TUNINGS[4],
}


def build_score_from_notes(
    raw_notes: list[RawNote],
    *,
    title: str,
    bpm: float | None = None,
    offset_sec: float | None = None,
    tuning_preset: str = "auto",
    capo: int = 0,
    time_signature: tuple[int, int] = (4, 4),
    fret_assigner: FretAssigner | None = None,
    fret_mode: FretMode = "adaptive",
    anchor_fret: int | None = None,
    sync_bars: bool = False,
    beat_track: BeatTrackResult | None = None,
    sustain_audio: Path | None = None,
    separated_mix: bool = False,
) -> Score:
    """Run cleanup -> Lead/Rhythm split -> quantize -> tuning & frets -> key -> Score."""
    if anchor_fret is not None and not (0 <= anchor_fret <= 20):
        raise ValueError("anchor_fret must be between 0 and 20.")
    if fret_mode == "position_lock" and anchor_fret is None:
        raise ValueError("anchor_fret is required when fret_mode='position_lock'.")
    if tuning_preset == "auto":
        # Pre-clean noise/glitches before tuning detection so stray <50ms or sub-bass artifacts don't skew it
        pre_cleaned = cleanup_notes(raw_notes, min_pitch=max(24, 36 + capo))
        tuning_name, tuning = detect_tuning(pre_cleaned, capo=capo)
    elif tuning_preset in TUNING_PRESETS:
        tuning_name, tuning = TUNING_PRESETS[tuning_preset]
    else:
        raise ValueError(f"Unknown tuning preset: {tuning_preset}")

    min_guitar_pitch = max(24, tuning[0] + capo)
    cleaned = cleanup_notes(raw_notes, min_pitch=min_guitar_pitch)
    if len(cleaned) < 5:
        raise ValueError(
            "No guitar detected (too few valid guitar notes after cleanup)."
        )

    if sustain_audio is not None:
        merged = filter_sustain(cleaned, sustain_audio)
        if len(merged) >= 5:
            cleaned = merged

    bar_sync_points: list[SyncPoint] | None = None
    used_neural_downbeats = False
    if bpm is not None:
        detected_bpm = float(bpm)
        grid_offset = float(offset_sec) if offset_sec is not None else max(0.0, cleaned[0].start_sec)
        if sync_bars:
            if (
                offset_sec is not None
                and not separated_mix
                and sustain_audio is not None
                and time_signature == (4, 4)
            ):
                detected_bpm, grid_offset = refine_cadence(cleaned, detected_bpm, grid_offset)
            cleaned, grid_offset, bar_sync_points = align_notes_to_bar_sync_points(
                cleaned, bpm=detected_bpm, offset_sec=grid_offset, time_signature=time_signature
            )
    elif beat_track is not None and beat_track.downbeats:
        detected_bpm = beat_track.bpm
        time_signature = beat_track.time_signature
        used_neural_downbeats = True
        cleaned, grid_offset, bar_sync_points = warp_notes_to_downbeats(
            cleaned, beat_track.downbeats, detected_bpm, time_signature=time_signature
        )
    else:
        rough_bpm = estimate_bpm(cleaned)
        detected_bpm, auto_offset = refine_tempo_and_offset(
            cleaned, rough_bpm, time_signature=time_signature
        )
        grid_offset = float(offset_sec) if offset_sec is not None else auto_offset
        cleaned, grid_offset, bar_sync_points = align_notes_to_bar_sync_points(
            cleaned, bpm=detected_bpm, offset_sec=grid_offset, time_signature=time_signature
        )

    if (
        not separated_mix
        and sync_bars
        and not used_neural_downbeats
        and sustain_audio is not None
        and time_signature == (4, 4)
    ):
        cleaned = align_subdivision_runs(cleaned, detected_bpm, grid_offset)

    lead_raw, rhythm_raw = split_lead_rhythm(cleaned)
    if (
        separated_mix
        and used_neural_downbeats
        and sustain_audio is not None
        and time_signature == (4, 4)
    ):
        lead_raw, rhythm_raw = split_bass_voice(lead_raw, rhythm_raw, detected_bpm)

    lead_bars = quantize_to_bars(
        lead_raw, bpm=detected_bpm, offset_sec=grid_offset, time_signature=time_signature, is_lead=True
    )
    total_bars = len(lead_bars)

    lead_assigner = fret_assigner or DpFretAssigner(
        prefer_closed_position=(fret_mode != "beginner"),
        mode=fret_mode,
        anchor_fret=anchor_fret,
    )
    rhythm_assigner = fret_assigner or DpFretAssigner(prefer_closed_position=False, mode="beginner")
    lead_bars = lead_assigner.assign(lead_bars, tuning, capo=capo)

    tracks = [Track(name="Lead", instrument=29, bars=lead_bars)]
    if rhythm_raw:
        rhythm_bars = quantize_to_bars(
            rhythm_raw,
            bpm=detected_bpm,
            offset_sec=grid_offset,
            time_signature=time_signature,
            total_bars=total_bars,
        )
        rhythm_bars = rhythm_assigner.assign(rhythm_bars, tuning, capo=capo)
        # Ensure Lead matches total_bars if Rhythm ran longer
        if len(rhythm_bars) > len(lead_bars):
            lead_bars = quantize_to_bars(
                lead_raw,
                bpm=detected_bpm,
                offset_sec=grid_offset,
                time_signature=time_signature,
                total_bars=len(rhythm_bars),
                is_lead=True,
            )
            lead_bars = lead_assigner.assign(lead_bars, tuning, capo=capo)
            tracks[0] = Track(name="Lead", instrument=29, bars=lead_bars)
            total_bars = len(rhythm_bars)
        tracks.append(Track(name="Rhythm", instrument=30, bars=rhythm_bars))

    key_info = detect_key(cleaned)
    phrases = extract_phrases(lead_bars)
    bar_sec = (60.0 / detected_bpm) * time_signature[0] * (4.0 / max(1, time_signature[1]))
    if bar_sync_points is not None:
        sync_points = list(bar_sync_points[:total_bars])
        while len(sync_points) < total_bars:
            idx = len(sync_points)
            last_t = sync_points[-1].time_sec if sync_points else 0.0
            sync_points.append(SyncPoint(bar=idx, timeSec=round(last_t + bar_sec, 4)))
    else:
        sync_points = [SyncPoint(bar=i, timeSec=round(i * bar_sec, 4)) for i in range(total_bars)]

    return Score(
        version=1,
        title=title,
        tuning=tuning,
        tuningName=tuning_name,
        capo=capo,
        key=key_info,
        tempo=TempoInfo(bpm=detected_bpm, offsetSec=round(grid_offset, 4)),
        timeSignature=time_signature,
        syncPoints=sync_points,
        phrases=phrases,
        tracks=tracks,
    )


def transcribe_file_to_score(
    audio_path: Path,
    *,
    title: str | None = None,
    bpm: float | None = None,
    tuning_preset: str = "auto",
    capo: int = 0,
    backend: TranscriberBackend = "auto",
    fret_mode: FretMode = "adaptive",
    anchor_fret: int | None = None,
    skip_separation: bool = False,
    allow_no_guitar: bool = False,
    use_beat_this: bool = True,
    slow_mo_factor: float | None = None,
    detect_techniques: bool = True,
    stems_dir: Path | None = None,
    video_path: Path | None = None,
    on_stage: Callable[[str, int], None] | None = None,
    transcriber: Callable[[Path], list[RawNote]] | None = None,
    separator: Callable[[Path, Path], SeparationResult] | None = None,
    beat_tracker: Callable[[Path], BeatTrackResult] | None = None,
) -> Score:
    if transcriber is not None and separator is None and beat_tracker is None:
        raw_notes = transcriber(audio_path)
        resolved_bpm = bpm
        return build_score_from_notes(
            raw_notes,
            title=title or audio_path.stem,
            bpm=resolved_bpm,
            tuning_preset=tuning_preset,
            capo=capo,
            fret_mode=fret_mode,
            anchor_fret=anchor_fret,
        )

    tmp_dir: tempfile.TemporaryDirectory[str] | None = None
    try:
        # Stage 1: Separate guitar stem (BS-Roformer-SW) unless skipped
        transcription_audio = audio_path
        is_separated_mix = not skip_separation
        sep_res: SeparationResult | None = None
        if not skip_separation:
            if on_stage is not None:
                on_stage("separating", 25)
            if stems_dir is not None:
                stem_out_dir = stems_dir
                stem_out_dir.mkdir(parents=True, exist_ok=True)
            else:
                tmp_dir = tempfile.TemporaryDirectory(prefix="guitar_stem_")
                stem_out_dir = Path(tmp_dir.name)
            if separator is not None:
                sep_res = separator(audio_path, stem_out_dir)
            else:
                sep_res = separate_guitar_stem(audio_path, stem_out_dir, allow_no_guitar=allow_no_guitar)
            if sep_res.is_solo_guitar:
                is_separated_mix = False
                transcription_audio = audio_path
            else:
                transcription_audio = sep_res.guitar_stem
                if stems_dir is not None and transcription_audio.parent != stems_dir:
                    dest = stems_dir / transcription_audio.name
                    shutil.copy2(transcription_audio, dest)
                    transcription_audio = dest

        # Stage 2: Neural beat & downbeat tracking on full mixes (skip on drumless solo guitar clips)
        beat_res: BeatTrackResult | None = None
        if bpm is None and use_beat_this and (
            is_separated_mix
            or (beat_tracker is not None and not (sep_res is not None and sep_res.is_solo_guitar))
        ):
            if on_stage is not None:
                on_stage("tracking_beats", 55)
            if beat_tracker is not None:
                beat_res = beat_tracker(audio_path)
            else:
                try:
                    beat_res = track_beats(audio_path)
                except Exception:
                    beat_res = None

        # Stage 3: Keep Auto at native speed. YourMT3+ benefits from stretching
        # on some separated mixes, but can lose the opening of already slow solos.
        if on_stage is not None:
            on_stage("transcribing", 75)
        effective_slow = slow_mo_factor
        if effective_slow is None:
            effective_slow = 0.75 if backend == "yourmt3" and is_separated_mix else 1.0
        raw_notes = (
            transcriber(transcription_audio)
            if transcriber is not None
            else transcribe_audio(transcription_audio, backend=backend, slow_mo_factor=effective_slow)
        )

        rough_bpm: float | None = None
        if bpm is None and (beat_res is None or not beat_res.downbeats):
            rough_bpm = estimate_audio_tempo(transcription_audio)

        if bpm is not None:
            resolved_bpm = bpm
            resolved_offset = None
            should_sync = False
        elif beat_res is not None and beat_res.downbeats:
            resolved_bpm = None
            resolved_offset = None
            should_sync = False
        else:
            if rough_bpm is not None:
                pre_cleaned = cleanup_notes(raw_notes)
                resolved_bpm, resolved_offset = refine_tempo_and_offset(pre_cleaned, rough_bpm)
                should_sync = True
            else:
                resolved_bpm = None
                resolved_offset = None
                should_sync = True

        sustain_audio = (
            transcription_audio
            if transcriber is None and backend in ("auto", "guitar_fl")
            else None
        )
        score = build_score_from_notes(
            raw_notes,
            title=title or audio_path.stem,
            bpm=resolved_bpm,
            offset_sec=resolved_offset,
            tuning_preset=tuning_preset,
            capo=capo,
            fret_mode=fret_mode,
            anchor_fret=anchor_fret,
            sync_bars=should_sync,
            beat_track=beat_res,
            sustain_audio=sustain_audio,
            separated_mix=is_separated_mix,
        )

        # Stage 3b: Optional CPU video fretboard tracking for video uploads (soft DP fret prior)
        effective_video = video_path or (
            audio_path if audio_path.suffix.lower() in VIDEO_EXTENSIONS else None
        )
        if (
            effective_video is not None
            and effective_video.is_file()
            and transcriber is None
            and score.tracks
            and score.tracks[0].bars
        ):
            if on_stage is not None:
                on_stage("tracking_video", 85)
            try:
                ref_sync = audio_path if effective_video != audio_path else None
                sidecar = track_video_fretboard(effective_video, ref_audio_path=ref_sync)
                if sidecar.observations:
                    visual_hints = build_visual_hints_for_bars(
                        score.tracks[0].bars,
                        sidecar,
                        bpm=score.tempo.bpm,
                        offset_sec=score.tempo.offset_sec,
                        time_signature=score.time_signature,
                        sync_points=score.sync_points,
                    )
                    if visual_hints:
                        assigner = DpFretAssigner(
                            prefer_closed_position=(fret_mode != "beginner"),
                            mode=fret_mode,
                            anchor_fret=anchor_fret,
                        )
                        score.tracks[0].bars = assigner.assign(
                            score.tracks[0].bars,
                            score.tuning,
                            score.capo,
                            visual_hints=visual_hints,
                        )
            except Exception:
                pass

        # Stage 4: Optional DSP technique annotation (bends, vibrato, slides, hammer-ons/pull-offs)
        if detect_techniques and transcriber is None and score.tracks and transcription_audio.exists():
            try:
                annotate_techniques_from_audio(
                    transcription_audio,
                    score.tracks[0].bars,
                    bpm=score.tempo.bpm,
                    offset_sec=score.tempo.offset_sec,
                    time_signature=score.time_signature,
                    sync_points=score.sync_points,
                    min_midi=score.tuning[0] + score.capo,
                )
            except Exception:
                pass
        return score
    finally:
        if tmp_dir is not None:
            tmp_dir.cleanup()


def main() -> None:
    parser = argparse.ArgumentParser(description="Transcribe clean guitar audio to Score JSON")
    parser.add_argument("audio", type=Path, help="Path to clean guitar audio or video file")
    parser.add_argument("-o", "--out", type=Path, default=None, help="Output Score JSON path")
    parser.add_argument("--title", type=str, default=None, help="Song title")
    parser.add_argument("--bpm", type=float, default=None, help="Override BPM")
    parser.add_argument(
        "--tuning",
        choices=["auto", *TUNING_PRESETS.keys()],
        default="auto",
        help="Guitar tuning preset (default: auto)",
    )
    parser.add_argument("--capo", type=int, default=0, help="Capo fret (0-12)")
    parser.add_argument(
        "--model",
        choices=["auto", "yourmt3", "guitar_fl", "guitar_gaps", "basic_pitch"],
        default="auto",
        help="Transcription model backend (default: auto -> guitar_fl > YourMT3+ > basic_pitch)",
    )
    parser.add_argument(
        "--fret-mode",
        choices=["adaptive", "legato", "beginner", "position_lock"],
        default="adaptive",
        help="Fret assignment strategy for Lead track (default: adaptive)",
    )
    parser.add_argument(
        "--anchor-fret",
        type=int,
        default=None,
        help="Anchor fret (0-20) when --fret-mode position_lock is used",
    )
    parser.add_argument(
        "--skip-separation",
        action="store_true",
        help="Skip BS-Roformer-SW guitar separation (use for clean solo guitar audio)",
    )
    parser.add_argument(
        "--allow-no-guitar",
        action="store_true",
        help="Transcribe even if the separated guitar stem fails the RMS presence check",
    )
    parser.add_argument(
        "--no-beat-this",
        action="store_true",
        help="Disable beat_this neural beat tracking and fall back to onset tempo estimation",
    )
    parser.add_argument(
        "--stems-dir",
        type=Path,
        default=None,
        help="Optional directory to keep the separated guitar stem WAV",
    )
    args = parser.parse_args()

    score = transcribe_file_to_score(
        args.audio,
        title=args.title,
        bpm=args.bpm,
        tuning_preset=args.tuning,
        capo=args.capo,
        backend=args.model,
        fret_mode=args.fret_mode,
        anchor_fret=args.anchor_fret,
        skip_separation=args.skip_separation,
        allow_no_guitar=args.allow_no_guitar,
        use_beat_this=not args.no_beat_this,
        stems_dir=args.stems_dir,
    )

    out_path = args.out or args.audio.with_suffix(".score.json")
    out_path.write_text(score.model_dump_json(by_alias=True, indent=2, exclude_none=True), encoding="utf-8")

    lead_notes = sum(len(b.notes) for bar in score.tracks[0].bars for b in bar.beats)
    rhythm_notes = (
        sum(len(b.notes) for bar in score.tracks[1].bars for b in bar.beats)
        if len(score.tracks) > 1
        else 0
    )
    key_str = f"{score.key.tonic} {score.key.scale}" if score.key else "Unknown"
    print(f"Wrote {out_path}")
    print(
        f"Title: {score.title} | BPM: {score.tempo.bpm} | Tuning: {score.tuning_name} | "
        f"Key: {key_str} | Lead notes: {lead_notes} | Rhythm notes: {rhythm_notes}"
    )


if __name__ == "__main__":
    main()
