"""Unit tests for Phase A Colab Pro training pipeline, dataset targets, and CUDA fallback."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch

from pipeline import transcribe as tr
from training.align_tab_to_audio import align_tab_to_audio
from training.dataset import (
    NoteEvent,
    TrackSample,
    augment_electric_guitar,
    build_recording_disjoint_splits,
    discover_paired_directory,
    notes_to_crnn_targets,
)
from training.train_guitar_fl import (
    GUITARSET_BENCHMARK_GROUPS,
    GUITARSET_BENCHMARK_TRACKS,
    _parse_guitarset_parquet_notes,
    assert_zero_benchmark_overlap,
    compute_crnn_loss,
    load_guitarset_hf_samples,
    print_label_side_by_side_audit,
    save_dropin_checkpoint,
    summarize_splits_by_dataset,
)


def test_recording_disjoint_splits_never_leak_group_across_splits() -> None:
    samples = []
    for g in range(10):
        for variant in ("clean", "crunch", "highgain", "slow"):
            samples.append(
                TrackSample(
                    track_id=f"rec{g}_{variant}",
                    group_id=f"rec{g}",
                    audio_path=f"/tmp/rec{g}_{variant}.wav",
                    notes=[NoteEvent(pitch=64, start_sec=0.2, end_sec=0.5)],
                )
            )
    split_samples = build_recording_disjoint_splits(samples, train_ratio=0.7, val_ratio=0.2, seed=7)
    by_group: dict[str, set[str]] = {}
    for s in split_samples:
        by_group.setdefault(s.group_id, set()).add(s.split)
    assert all(len(v) == 1 for v in by_group.values()), "Variants of one recording leaked across splits!"
    splits_seen = {s.split for s in split_samples}
    assert {"train", "val", "test"}.issubset(splits_seen)


def test_notes_to_crnn_targets_shapes_and_triangular_onsets() -> None:
    notes = [NoteEvent(pitch=69, start_sec=1.0, end_sec=1.5, velocity=0.9)]
    on, off, fr, vel = notes_to_crnn_targets(notes, num_frames=501, fps=100, start_sec=0.0)
    assert on.shape == off.shape == fr.shape == vel.shape == (501, 88)
    k = 69 - 21  # A4 index in 88-key output space
    assert on[100, k] == pytest.approx(1.0)
    assert 0.5 < on[102, k] < 1.0
    assert on[106, k] == 0.0
    assert off[150, k] == pytest.approx(1.0)
    assert fr[100:151, k].min() == 1.0
    assert vel[100, k] == pytest.approx(0.9)


def test_augment_electric_guitar_preserves_shape_and_bounds() -> None:
    t = np.linspace(0, 1.0, 16000, dtype=np.float32)
    sine = 0.5 * np.sin(2 * np.pi * 220.0 * t).astype(np.float32)
    aug = augment_electric_guitar(sine, sr=16000, rng=np.random.default_rng(123))
    assert aug.shape == sine.shape
    assert np.all(np.isfinite(aug))
    assert float(np.max(np.abs(aug))) <= 1.0


def test_compute_crnn_loss_and_dropin_checkpoint_roundtrip(tmp_path: Path) -> None:
    batch_size, t_len = 2, 101
    out = {
        "reg_onset_output": torch.full((batch_size, t_len, 88), 0.2, requires_grad=True),
        "reg_offset_output": torch.full((batch_size, t_len, 88), 0.2, requires_grad=True),
        "frame_output": torch.full((batch_size, t_len, 88), 0.3, requires_grad=True),
        "velocity_output": torch.full((batch_size, t_len, 88), 0.7, requires_grad=True),
    }
    batch = {
        "reg_onset": torch.zeros((batch_size, t_len, 88)),
        "reg_offset": torch.zeros((batch_size, t_len, 88)),
        "frame": torch.zeros((batch_size, t_len, 88)),
        "velocity": torch.zeros((batch_size, t_len, 88)),
    }
    batch["reg_onset"][:, 20, 48] = 1.0
    batch["frame"][:, 20:40, 48] = 1.0
    batch["velocity"][:, 20:40, 48] = 0.8

    loss, stats = compute_crnn_loss(out, batch)
    assert torch.isfinite(loss)
    loss.backward()
    assert stats["loss"] > 0.0

    dummy_model = torch.nn.Linear(4, 2)
    ckpt_path = tmp_path / "guitar-fl-finetuned.pth"
    save_dropin_checkpoint(dummy_model, ckpt_path, iteration=12, metrics={"val_onset_f1": 0.81})
    loaded = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    assert loaded["iteration"] == 12
    assert "model" in loaded and "weight" in loaded["model"]


def test_align_tab_to_audio_on_synthetic_melody(tmp_path: Path) -> None:
    sr = 16000
    # 3 notes at 120 BPM starting at t=0.5s: A4(69), C5(72), E5(76)
    pitches = [(0.0, 69), (1.0, 72), (2.0, 76)]
    y = np.zeros(int(sr * 2.5), dtype=np.float32)
    for beat, midi in pitches:
        s0 = int((0.5 + beat * 0.5) * sr)
        n = int(0.45 * sr)
        t = np.arange(n, dtype=np.float32) / sr
        f0 = 440.0 * (2.0 ** ((midi - 69) / 12.0))
        y[s0 : s0 + n] += (0.6 * np.sin(2 * np.pi * f0 * t) * np.exp(-2.0 * t)).astype(np.float32)
    wav_path = tmp_path / "melody.wav"
    sf.write(str(wav_path), y, sr)
    ref_path = tmp_path / "melody.ref.json"
    ref_path.write_text(
        '[{"beat": 0.0, "pitch": 69}, {"beat": 1.0, "pitch": 72}, {"beat": 2.0, "pitch": 76}]',
        encoding="utf-8",
    )
    aligned, conf = align_tab_to_audio(ref_path, wav_path)
    assert len(aligned) == 3
    assert conf >= 0.75
    assert abs(aligned[0].start_sec - 0.5) < 0.12
    assert abs(aligned[2].start_sec - 1.5) < 0.12


def test_transcribe_with_guitar_model_falls_back_to_cpu_on_cuda_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    wav_path = tmp_path / "note.wav"
    sf.write(str(wav_path), np.zeros(16000, dtype=np.float32), 16000)

    calls: list[str] = []

    class _FakeModel:
        def __init__(self, device: str) -> None:
            self.device = device

        def transcribe_audio_array(self, _arr, _midi, activations=True):
            calls.append(self.device)
            if self.device != "cpu":
                raise RuntimeError("CUDA error: unknown error")
            return None, {"est_note_events": [{"midi_note": 64, "onset_time": 0.2, "offset_time": 0.6, "velocity": 80}]}

    monkeypatch.setattr(tr, "_get_guitar_model", lambda checkpoint="guitar-fl.pth", device="auto": _FakeModel(device))
    monkeypatch.setattr(tr, "normalize_to_wav", lambda src, dst, sample_rate=16000: dst.write_bytes(src.read_bytes()))

    notes = tr.transcribe_with_guitar_model(wav_path, device="auto")
    assert calls == ["auto", "cpu"]
    assert len(notes) == 1 and notes[0].pitch == 64


def test_guitarset_parquet_parser_strict_schema_and_benchmark_exclusion(tmp_path: Path) -> None:
    parsed = _parse_guitarset_parquet_notes(
        [{"onset_s": 1.25, "offset_s": 1.85, "midi": 64.0}, {"onset_s": 2.0, "offset_s": 2.6, "midi": 67.0}],
        "test_track",
    )
    assert len(parsed) == 2
    assert parsed[0].start_sec == pytest.approx(1.25)
    assert parsed[0].end_sec == pytest.approx(1.85)

    # Missing onset_s/offset_s (e.g. legacy onset/duration dict) MUST raise ValueError
    with pytest.raises(ValueError, match="missing required keys"):
        _parse_guitarset_parquet_notes([{"onset": 1.0, "duration": 0.5, "midi": 64}], "bad_keys")
    with pytest.raises(ValueError, match="Invalid onset/offset"):
        _parse_guitarset_parquet_notes([{"onset_s": 1.5, "offset_s": 1.5, "midi": 64}], "zero_dur")

    # Benchmark overlap assertion MUST reject both exact track, sibling group, and excluded JTC MM licks (01,02,03,04,05,14)
    leaked = [
        TrackSample("guitarset:00_BN1-129-Eb_solo", "guitarset:00_BN1-129-Eb", "/tmp/a.wav", parsed, split="train")
    ]
    with pytest.raises(AssertionError, match="Benchmark leakage"):
        assert_zero_benchmark_overlap(leaked)

    leaked_jtc = [
        TrackSample(
            "jtc:mm_20sunnystylefusionlicks_lick03_slow",
            "jtc:mm_20sunnystylefusionlicks_lick03",
            "D:/fretboard vid/JTC - Martin Miller - 20 Sunny Style Fusion Licks/mm_20sunnystylefusionlicks_lick03_slow.mp3",
            parsed,
            split="train",
        )
    ]
    with pytest.raises(AssertionError, match="Benchmark leakage"):
        assert_zero_benchmark_overlap(leaked_jtc)

    # Real cached shard check (if 0000.parquet is cached in local HF hub)
    cached_samples = load_guitarset_hf_samples(tmp_path, max_tracks=20, lead_only=True, local_files_only=True)
    if cached_samples:
        for s in cached_samples:
            raw_tid = s.track_id.split(":", 1)[-1]
            raw_gid = s.group_id.split(":", 1)[-1]
            assert raw_tid not in GUITARSET_BENCHMARK_TRACKS
            assert raw_gid not in GUITARSET_BENCHMARK_GROUPS
            assert any(n.start_sec > 0.5 for n in s.notes), f"Notes look collapsed to 0.0s in {s.track_id}"
            assert any((n.end_sec - n.start_sec) > 0.15 for n in s.notes)


def test_discover_egdb_and_guitar_techs_layouts_skip_chords_and_group_variants(tmp_path: Path) -> None:
    import pretty_midi

    def _write_midi(path: Path, pitch: int) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        pm = pretty_midi.PrettyMIDI()
        inst = pretty_midi.Instrument(program=29)
        inst.notes.append(pretty_midi.Note(velocity=100, pitch=pitch, start=0.25, end=0.75))
        pm.instruments.append(inst)
        pm.write(str(path))

    def _write_wav(path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(path), np.zeros(16000, dtype=np.float32), 16000)

    # 1. EGDB layout: audio_DI + audio_Marshall -> shared audio_label/1.mid
    egdb_root = tmp_path / "egdb"
    _write_midi(egdb_root / "audio_label" / "1.mid", pitch=64)
    _write_wav(egdb_root / "audio_DI" / "1.wav")
    _write_wav(egdb_root / "audio_Marshall" / "1.wav")
    egdb_samples = discover_paired_directory(egdb_root, source="egdb", skip_chord_paths=True)
    assert len(egdb_samples) == 2
    assert len({s.track_id for s in egdb_samples}) == 2
    assert len({s.group_id for s in egdb_samples}) == 1, "DI and Marshall renders must share group_id!"

    # 2. Guitar-TECHS layout: P1_techniques/audio/directinput/directinput_Vibrato.wav -> P1_techniques/midi/midi_Vibrato.mid
    #    AND P1_chords must be skipped when skip_chord_paths=True
    gt_root = tmp_path / "guitar_techs"
    _write_midi(gt_root / "P1_techniques" / "midi" / "midi_Vibrato.mid", pitch=69)
    _write_wav(gt_root / "P1_techniques" / "audio" / "directinput" / "directinput_Vibrato.wav")
    _write_wav(gt_root / "P1_techniques" / "audio" / "ampmic" / "ampmic_Vibrato.wav")
    _write_midi(gt_root / "P1_chords" / "midi" / "midi_Major.mid", pitch=60)
    _write_wav(gt_root / "P1_chords" / "audio" / "directinput" / "directinput_Major.wav")
    gt_samples = discover_paired_directory(gt_root, source="guitar_techs", skip_chord_paths=True)
    assert len(gt_samples) == 2
    assert all("chord" not in s.track_id.lower() for s in gt_samples)
    assert len({s.group_id for s in gt_samples}) == 1, "DI and ampmic renders must share group_id!"

    # 3. Stratified split summary + side-by-side raw-vs-loaded audit across both electric datasets
    combined = build_recording_disjoint_splits(egdb_samples + gt_samples)
    summary = summarize_splits_by_dataset(combined)
    assert summary["egdb"]["total"] == {"clips": 2, "notes": 2}
    assert summary["guitar_techs"]["total"] == {"clips": 2, "notes": 2}
    audit_rows = print_label_side_by_side_audit(combined, {}, n_labels=4)
    assert len(audit_rows) == 4
