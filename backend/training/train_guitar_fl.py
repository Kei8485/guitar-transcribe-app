"""Phase A Colab Pro fine-tuning script for Guitar-FL (Regress_onset_offset_frame_velocity_CRNN).

Trains on recording-disjoint electric guitar datasets (EGDB, Guitar-TECHS, GuitarSet replay,
and optional aligned private manifests) with FP16 mixed precision, distortion augmentation,
and validation onset/frame F1 tracking. Exports a drop-in `.pth` checkpoint directly loadable
by `backend/pipeline/transcribe.py` (`backend/models/guitar-fl-finetuned.pth`).
"""

from __future__ import annotations

import argparse
import gc
import json
import math
from pathlib import Path
import re
import tempfile
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from training.dataset import (
    DEFAULT_FPS,
    DEFAULT_SR,
    GuitarTranscriptionDataset,
    NoteEvent,
    TrackSample,
    _load_mono_16k,
    build_recording_disjoint_splits,
    discover_paired_directory,
    load_manifest,
)


# Permanent 10-track / 1,315-note GuitarSet evaluation benchmark — NEVER allowed in train or val splits!
GUITARSET_BENCHMARK_TRACKS: frozenset[str] = frozenset(
    {
        "00_BN1-129-Eb_comp",
        "00_BN1-129-Eb_solo",
        "00_BN1-147-Gb_comp",
        "00_BN1-147-Gb_solo",
        "00_BN2-131-B_comp",
        "00_BN2-131-B_solo",
        "00_BN2-166-Ab_comp",
        "00_BN2-166-Ab_solo",
        "00_BN3-119-G_comp",
        "00_BN3-119-G_solo",
    }
)


def _guitarset_group_key(track_id: str) -> str:
    """Extract recording-group key (e.g. `00_BN1-129-Eb` from `00_BN1-129-Eb_solo`)."""
    parts = track_id.split("_")
    return "_".join(parts[:2]) if len(parts) >= 2 else track_id


GUITARSET_BENCHMARK_GROUPS: frozenset[str] = frozenset(
    _guitarset_group_key(tid) for tid in GUITARSET_BENCHMARK_TRACKS
)

# Permanent JTC Martin Miller debug/regression holdout licks — NEVER allowed in train or val splits!
EXCLUDED_JTC_MM_LICKS: frozenset[str] = frozenset({"01", "02", "03", "04", "05", "14"})
_JTC_MM_LICK_RE = re.compile(r"(?:mm_|martin[_\s-]*miller|sunnystylefusionlicks).*?lick[_\s-]*0*(\d+)", re.IGNORECASE)


def _is_excluded_jtc_mm_track(track_id: str, group_id: str, audio_path: str = "") -> bool:
    """Return True if track/group/path belongs to excluded JTC Martin Miller licks 01, 02, 03, 04, 05, 14."""
    for text in (track_id, group_id, audio_path):
        m = _JTC_MM_LICK_RE.search(text)
        if m and m.group(1).zfill(2) in EXCLUDED_JTC_MM_LICKS:
            return True
    return False


def _parse_guitarset_parquet_notes(raw_notes: list[dict[str, Any]], track_id: str) -> list[NoteEvent]:
    """Strictly parse `jhartquist/guitarset` Parquet notes (`onset_s`, `offset_s`, `midi`).

    Raises ValueError on missing/invalid fields so schema mismatches can never silently corrupt targets.
    """
    if not raw_notes:
        raise ValueError(f"GuitarSet track {track_id!r} has empty notes list.")
    notes: list[NoteEvent] = []
    for idx, n in enumerate(raw_notes):
        if "onset_s" not in n or "offset_s" not in n or "midi" not in n:
            raise ValueError(
                f"GuitarSet track {track_id!r} note[{idx}] missing required keys "
                f"(expected onset_s/offset_s/midi, got {sorted(n.keys())})."
            )
        t0 = float(n["onset_s"])
        t1 = float(n["offset_s"])
        midi_val = float(n["midi"])
        if not (math.isfinite(t0) and math.isfinite(t1) and math.isfinite(midi_val)):
            raise ValueError(f"Non-finite note values in {track_id!r} note[{idx}]: {n}")
        if t0 < 0.0 or t1 <= t0:
            raise ValueError(f"Invalid onset/offset ({t0}, {t1}) in {track_id!r} note[{idx}].")
        pitch = int(round(midi_val))
        if not (21 <= pitch <= 108):
            raise ValueError(f"Out-of-range MIDI pitch {pitch} in {track_id!r} note[{idx}].")
        notes.append(NoteEvent(pitch=pitch, start_sec=t0, end_sec=t1, velocity=0.8))
    notes.sort(key=lambda e: (e.start_sec, e.pitch))
    return notes


def _collect_excluded_guitarset_ids(
    extra_benchmark_dir: Path | None = None,
) -> tuple[set[str], set[str]]:
    """Return `(excluded_track_ids, excluded_group_keys)` combining built-in and local benchmark JAMS."""
    excl_tracks = set(GUITARSET_BENCHMARK_TRACKS)
    excl_groups = set(GUITARSET_BENCHMARK_GROUPS)
    bench_dir = extra_benchmark_dir or (Path(__file__).resolve().parent.parent / "eval" / "data" / "guitarset" / "jams")
    if bench_dir.is_dir():
        for jp in bench_dir.glob("*.jams"):
            excl_tracks.add(jp.stem)
            excl_groups.add(_guitarset_group_key(jp.stem))
    return excl_tracks, excl_groups


def assert_zero_benchmark_overlap(
    samples: list[TrackSample],
    *,
    extra_benchmark_dir: Path | None = None,
) -> dict[str, int]:
    """Fail hard if any GuitarSet benchmark track or recording group appears in train/val samples."""
    excl_tracks, excl_groups = _collect_excluded_guitarset_ids(extra_benchmark_dir)
    leaked: list[str] = []
    checked = 0
    for s in samples:
        if s.split not in ("train", "val"):
            continue
        checked += 1
        raw_tid = s.track_id.split(":", 1)[-1]
        raw_gid = s.group_id.split(":", 1)[-1]
        if (
            raw_tid in excl_tracks
            or raw_gid in excl_groups
            or _guitarset_group_key(raw_tid) in excl_groups
            or _is_excluded_jtc_mm_track(s.track_id, s.group_id, s.audio_path)
        ):
            leaked.append(f"{s.track_id} ({s.split})")
    if leaked:
        raise AssertionError(f"Benchmark leakage detected in train/val splits: {leaked[:10]}")
    return {
        "checked_train_val_clips": checked,
        "excluded_benchmark_tracks": len(excl_tracks),
        "excluded_benchmark_groups": len(excl_groups),
        "overlap_tracks": 0,
        "overlap_groups": 0,
    }


def summarize_splits_by_dataset(
    samples: list[TrackSample],
) -> dict[str, dict[str, dict[str, int]]]:
    """Aggregate clip counts and note counts per dataset (`source`) for `train`, `val`, `test`, and `total`."""
    summary: dict[str, dict[str, dict[str, int]]] = {}
    for s in samples:
        src_bucket = summary.setdefault(
            s.source,
            {
                "train": {"clips": 0, "notes": 0},
                "val": {"clips": 0, "notes": 0},
                "test": {"clips": 0, "notes": 0},
                "total": {"clips": 0, "notes": 0},
            },
        )
        sp = s.split if s.split in ("train", "val", "test") else "train"
        n_notes = len(s.notes)
        src_bucket[sp]["clips"] += 1
        src_bucket[sp]["notes"] += n_notes
        src_bucket["total"]["clips"] += 1
        src_bucket["total"]["notes"] += n_notes
    return summary


def print_preflight_dataset_report(
    samples: list[TrackSample],
    *,
    lead_only: bool = True,
) -> dict[str, dict[str, dict[str, int]]]:
    """Print per-dataset train/val/test clip & note counts and confirm electric datasets are preserved."""
    summary = summarize_splits_by_dataset(samples)
    print("\n=== PRE-FLIGHT DATASET SPLIT SUMMARY (clips / notes) ===")
    header = f"{'Dataset':<18} | {'Train (c/n)':<18} | {'Val (c/n)':<16} | {'Test (c/n)':<16} | {'Total (c/n)':<18}"
    print(header)
    print("-" * len(header))
    totals = {sp: {"clips": 0, "notes": 0} for sp in ("train", "val", "test", "total")}
    for src in sorted(summary):
        b = summary[src]
        for sp in ("train", "val", "test", "total"):
            totals[sp]["clips"] += b[sp]["clips"]
            totals[sp]["notes"] += b[sp]["notes"]
        print(
            f"{src:<18} | "
            f"{b['train']['clips']:4d} / {b['train']['notes']:<11d} | "
            f"{b['val']['clips']:3d} / {b['val']['notes']:<10d} | "
            f"{b['test']['clips']:3d} / {b['test']['notes']:<10d} | "
            f"{b['total']['clips']:4d} / {b['total']['notes']:<11d}"
        )
    print("-" * len(header))
    print(
        f"{'ALL DATASETS':<18} | "
        f"{totals['train']['clips']:4d} / {totals['train']['notes']:<11d} | "
        f"{totals['val']['clips']:3d} / {totals['val']['notes']:<10d} | "
        f"{totals['test']['clips']:3d} / {totals['test']['notes']:<10d} | "
        f"{totals['total']['clips']:4d} / {totals['total']['notes']:<11d}"
    )
    non_gs = [src for src in sorted(summary) if src != "guitarset"]
    if lead_only:
        if non_gs:
            print(
                f"Lead-only filter check: GuitarSet restricted to style=='solo'; "
                f"electric datasets retained untouched: {non_gs}"
            )
        else:
            print(
                "Lead-only filter check: GuitarSet restricted to style=='solo' "
                "(no --data-dir electric datasets passed in this run)."
            )
    return summary


def _read_raw_label_entries(sample: TrackSample, max_items: int = 5) -> list[dict[str, Any]]:
    """Read raw annotation entries directly from the original `.mid`, `.jams`, or `.json` label file."""
    if not sample.label_path:
        return []
    lp = Path(sample.label_path)
    if not lp.is_file():
        return []
    ext = lp.suffix.lower()
    out: list[dict[str, Any]] = []
    if ext in (".mid", ".midi"):
        import pretty_midi

        pm = pretty_midi.PrettyMIDI(str(lp))
        raw_list = []
        for inst in pm.instruments:
            if inst.is_drum:
                continue
            for n in inst.notes:
                if 21 <= int(n.pitch) <= 108:
                    raw_list.append((float(n.start), int(n.pitch), float(n.end), int(n.velocity)))
        raw_list.sort(key=lambda x: (x[0], x[1]))
        for start, pitch, end, vel in raw_list[:max_items]:
            out.append({"pitch": pitch, "start_sec": start, "end_sec": end, "raw_str": f"midi(p={pitch}, {start:.3f}->{end:.3f}s, v={vel})"})
    elif ext == ".jams":
        data = json.loads(lp.read_text(encoding="utf-8"))
        raw_list = []
        for ann in data.get("annotations", []):
            if ann.get("namespace") != "note_midi":
                continue
            for obs in ann.get("data", []):
                pitch = int(round(float(obs["value"])))
                if 21 <= pitch <= 108:
                    t0 = max(0.0, float(obs["time"]))
                    dur = max(0.02, float(obs["duration"]))
                    raw_list.append((t0, pitch, t0 + dur, float(obs["value"]), float(obs["duration"])))
        raw_list.sort(key=lambda x: (x[0], x[1]))
        for t0, pitch, t1, val, dur in raw_list[:max_items]:
            out.append({"pitch": pitch, "start_sec": t0, "end_sec": t1, "raw_str": f"jams(val={val:.2f}, t={t0:.3f}s, dur={dur:.3f}s)"})
    elif ext == ".json":
        raw = json.loads(lp.read_text(encoding="utf-8"))
        items = raw.get("notes", raw) if isinstance(raw, dict) else raw
        raw_list = []
        for item in items:
            pitch = int(round(float(item["pitch"])))
            if 21 <= pitch <= 108:
                t0 = max(0.0, float(item["start_sec"]))
                t1 = max(t0 + 0.02, float(item["end_sec"]))
                raw_list.append((t0, pitch, t1))
        raw_list.sort(key=lambda x: (x[0], x[1]))
        for t0, pitch, t1 in raw_list[:max_items]:
            out.append({"pitch": pitch, "start_sec": t0, "end_sec": t1, "raw_str": f"json(p={pitch}, {t0:.3f}->{t1:.3f}s)"})
    return out


def print_label_side_by_side_audit(
    samples: list[TrackSample],
    raw_guitarset_by_tid: dict[str, list[dict[str, Any]]],
    *,
    n_labels: int = 10,
) -> list[dict[str, Any]]:
    """Print `n_labels` loaded `NoteEvent` labels side-by-side next to original raw annotations."""
    rows: list[dict[str, Any]] = []
    # Spread across datasets so every loaded source gets audited
    by_source: dict[str, list[TrackSample]] = {}
    for s in samples:
        by_source.setdefault(s.source, []).append(s)
    sources = sorted(by_source)
    per_src = max(2, math.ceil(n_labels / max(1, len(sources))))

    for src in sources:
        src_rows = 0
        for s in sorted(by_source[src], key=lambda x: x.track_id):
            if src_rows >= per_src:
                break
            if s.track_id in raw_guitarset_by_tid:
                raw_notes = sorted(
                    raw_guitarset_by_tid[s.track_id],
                    key=lambda r: (float(r["onset_s"]), int(round(float(r["midi"])))),
                )
                for raw_n, loaded_n in zip(raw_notes, s.notes):
                    if src_rows >= per_src:
                        break
                    raw_t0 = float(raw_n["onset_s"])
                    raw_t1 = float(raw_n["offset_s"])
                    raw_p = int(round(float(raw_n["midi"])))
                    assert loaded_n.pitch == raw_p, f"Pitch mismatch in {s.track_id}"
                    assert abs(loaded_n.start_sec - raw_t0) < 1e-4, f"Start mismatch in {s.track_id}"
                    assert abs(loaded_n.end_sec - raw_t1) < 1e-4, f"End mismatch in {s.track_id}"
                    rows.append(
                        {
                            "source": src,
                            "track_id": s.track_id,
                            "raw": f"parquet(midi={float(raw_n['midi']):.2f}, onset_s={raw_t0:.3f}, offset_s={raw_t1:.3f})",
                            "loaded": f"NoteEvent(pitch={loaded_n.pitch}, start={loaded_n.start_sec:.3f}s, end={loaded_n.end_sec:.3f}s)",
                        }
                    )
                    src_rows += 1
            elif s.label_path:
                raw_entries = _read_raw_label_entries(s, max_items=per_src - src_rows)
                for raw_e, loaded_n in zip(raw_entries, s.notes):
                    assert loaded_n.pitch == raw_e["pitch"], f"Pitch mismatch in {s.track_id}"
                    assert abs(loaded_n.start_sec - raw_e["start_sec"]) < 1e-3, f"Start mismatch in {s.track_id}"
                    assert abs(loaded_n.end_sec - raw_e["end_sec"]) < 1e-3, f"End mismatch in {s.track_id}"
                    rows.append(
                        {
                            "source": src,
                            "track_id": s.track_id,
                            "raw": raw_e["raw_str"],
                            "loaded": f"NoteEvent(pitch={loaded_n.pitch}, start={loaded_n.start_sec:.3f}s, end={loaded_n.end_sec:.3f}s)",
                        }
                    )
                    src_rows += 1

    rows = rows[:n_labels]
    print(f"\n=== SIDE-BY-SIDE LABEL AUDIT ({len(rows)} loaded vs raw annotations) ===")
    for idx, r in enumerate(rows, start=1):
        print(f"  {idx:2d}. [{r['track_id']}]")
        print(f"      RAW   : {r['raw']}")
        print(f"      LOADED: {r['loaded']}")
    return rows


def load_guitarset_hf_samples(
    cache_dir: Path,
    *,
    max_tracks: int = 180,
    lead_only: bool = True,
    local_files_only: bool = False,
    extra_benchmark_dir: Path | None = None,
    raw_audit_out: dict[str, list[dict[str, Any]]] | None = None,
) -> list[TrackSample]:
    """Download `jhartquist/guitarset` Parquet shard(s) from HuggingFace and materialize wav + notes.

    Defaults to `lead_only=True` (`style == 'solo'`) and ALWAYS excludes the 10-track / 1,315-note
    GuitarSet benchmark tracks and their recording groups before splitting.
    """
    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as pq

    excl_tracks, excl_groups = _collect_excluded_guitarset_ids(extra_benchmark_dir)
    audio_dir = cache_dir / "guitarset_wav"
    audio_dir.mkdir(parents=True, exist_ok=True)
    samples: list[TrackSample] = []

    for shard_idx in range(6):
        if len(samples) >= max_tracks:
            break
        shard_name = f"data/train/{shard_idx:04d}.parquet"
        try:
            pq_path = hf_hub_download(
                "jhartquist/guitarset",
                shard_name,
                repo_type="dataset",
                local_files_only=local_files_only,
            )
        except Exception:
            break
        table = pq.read_table(pq_path, columns=["track_id", "style", "audio_mono_mic", "notes"])
        for i in range(table.num_rows):
            if len(samples) >= max_tracks:
                break
            style = str(table["style"][i].as_py())
            if lead_only and style != "solo":
                continue
            tid = str(table["track_id"][i].as_py())
            group_key = _guitarset_group_key(tid)
            if tid in excl_tracks or group_key in excl_groups:
                continue
            raw_notes = table["notes"][i].as_py()
            notes = _parse_guitarset_parquet_notes(raw_notes, tid)
            full_tid = f"guitarset:{tid}"
            if raw_audit_out is not None and len(raw_audit_out) < 10:
                raw_audit_out[full_tid] = list(raw_notes[:10])
            wav_path = audio_dir / f"{tid}.wav"
            if not wav_path.is_file():
                wav_path.write_bytes(table["audio_mono_mic"][i].as_py()["bytes"])
            samples.append(
                TrackSample(
                    track_id=full_tid,
                    group_id=f"guitarset:{group_key}",
                    audio_path=str(wav_path.resolve()),
                    notes=notes,
                    source="guitarset",
                )
            )
    assert_zero_benchmark_overlap(samples, extra_benchmark_dir=extra_benchmark_dir)
    return samples


def _patch_crnn_inplace_dropout() -> None:
    """Fix PyTorch 2.x autograd RuntimeError from `F.dropout(..., inplace=True)` after `F.relu` in
    `piano_transcription_inference.models.AcousticModelCRnn8Dropout.forward`."""
    from piano_transcription_inference.models import AcousticModelCRnn8Dropout

    if getattr(AcousticModelCRnn8Dropout, "_antigravity_inplace_patched", False):
        return

    def _safe_forward(self: Any, input: torch.Tensor) -> torch.Tensor:
        x = self.conv_block1(input, pool_size=(1, 2), pool_type="avg")
        x = F.dropout(x, p=0.2, training=self.training)
        x = self.conv_block2(x, pool_size=(1, 2), pool_type="avg")
        x = F.dropout(x, p=0.2, training=self.training)
        x = self.conv_block3(x, pool_size=(1, 2), pool_type="avg")
        x = F.dropout(x, p=0.2, training=self.training)
        x = self.conv_block4(x, pool_size=(1, 2), pool_type="avg")
        x = F.dropout(x, p=0.2, training=self.training)

        x = x.transpose(1, 2).flatten(2)
        x = F.relu(self.bn5(self.fc5(x).transpose(1, 2)).transpose(1, 2))
        x = F.dropout(x, p=0.5, training=self.training, inplace=False)

        x, _ = self.gru(x)
        x = F.dropout(x, p=0.5, training=self.training, inplace=False)
        return torch.sigmoid(self.fc(x))

    AcousticModelCRnn8Dropout.forward = _safe_forward  # type: ignore[method-assign]
    AcousticModelCRnn8Dropout._antigravity_inplace_patched = True


def build_guitar_fl_model(
    checkpoint_path: str | Path | None = None,
    *,
    device: str = "cuda",
    freeze_early: bool = True,
) -> tuple[torch.nn.Module, int]:
    """Load `Regress_onset_offset_frame_velocity_CRNN` initialized from `guitar-fl.pth`."""
    from piano_transcription_inference.models import Regress_onset_offset_frame_velocity_CRNN

    _patch_crnn_inplace_dropout()

    if checkpoint_path is None or not Path(checkpoint_path).is_file():
        from huggingface_hub import hf_hub_download

        try:
            ckpt_file = hf_hub_download(
                "xavriley/midi-transcription-models", "guitar-fl.pth", local_files_only=True
            )
        except Exception:
            ckpt_file = hf_hub_download("xavriley/midi-transcription-models", "guitar-fl.pth")
    else:
        ckpt_file = str(checkpoint_path)

    ckpt = torch.load(ckpt_file, map_location="cpu", weights_only=False)
    state_dict = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    start_iter = int(ckpt.get("iteration", 0)) if isinstance(ckpt, dict) else 0

    model = Regress_onset_offset_frame_velocity_CRNN(frames_per_second=DEFAULT_FPS, classes_num=88)
    model.load_state_dict(state_dict, strict=False)

    # Always freeze fixed DSP spectrogram/logmel front-end
    for name, param in model.named_parameters():
        if name.startswith(("spectrogram_extractor", "logmel_extractor")):
            param.requires_grad = False
        elif freeze_early and (".conv_block1." in name or name.startswith("bn0.")):
            param.requires_grad = False

    return model.to(device), start_iter


def _amp_dtype(device: str) -> torch.dtype | None:
    """Use BF16 on Ampere+/L4/A100 GPUs; stay in FP32 on T4/CPU because torchlibrosa STFT overflows FP16."""
    if device == "cuda" and torch.cuda.is_available() and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return None


def compute_crnn_loss(
    out: dict[str, torch.Tensor],
    batch: dict[str, torch.Tensor],
    *,
    onset_weight: float = 3.0,
    offset_weight: float = 1.0,
    frame_weight: float = 1.0,
    velocity_weight: float = 0.5,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute Kong-style multi-head transcription loss on `(B, T, 88)` outputs strictly in FP32."""
    # Align time dimension in case model outputs T +/- 1 frames
    t_min = min(out["reg_onset_output"].shape[1], batch["reg_onset"].shape[1])

    def _bce(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        p = pred[:, :t_min, :].float().clamp(1e-6, 1.0 - 1e-6)
        y = target[:, :t_min, :].float().clamp(0.0, 1.0)
        return F.binary_cross_entropy(p, y)

    with torch.amp.autocast(device_type=out["reg_onset_output"].device.type, enabled=False):
        loss_on = _bce(out["reg_onset_output"], batch["reg_onset"])
        loss_off = _bce(out["reg_offset_output"], batch["reg_offset"])
        loss_fr = _bce(out["frame_output"], batch["frame"])

        # Velocity loss masked to active onset/frame regions
        v_pred = out["velocity_output"][:, :t_min, :].float().clamp(1e-6, 1.0 - 1e-6)
        v_tgt = batch["velocity"][:, :t_min, :].float().clamp(0.0, 1.0)
        v_mask = (batch["reg_onset"][:, :t_min, :].float() > 0.1).float()
        if float(v_mask.sum()) > 0.0:
            loss_vel = (F.binary_cross_entropy(v_pred, v_tgt, reduction="none") * v_mask).sum() / v_mask.sum()
        else:
            loss_vel = torch.zeros((), device=v_pred.device, dtype=torch.float32)

        total = (
            onset_weight * loss_on
            + offset_weight * loss_off
            + frame_weight * loss_fr
            + velocity_weight * loss_vel
        )
    return total, {
        "loss": float(total.detach().item()),
        "onset": float(loss_on.detach().item()),
        "offset": float(loss_off.detach().item()),
        "frame": float(loss_fr.detach().item()),
        "vel": float(loss_vel.detach().item()),
    }


def _extract_onset_peaks(roll: np.ndarray, thresh: float = 0.40, min_gap: int = 4) -> list[tuple[int, int]]:
    """Simple local-maximum peak picker returning `(frame_idx, pitch_idx)` pairs."""
    peaks: list[tuple[int, int]] = []
    t_len, n_pitches = roll.shape
    for k in range(n_pitches):
        col = roll[:, k]
        last_t = -min_gap - 1
        for t in range(1, t_len - 1):
            v = float(col[t])
            if v >= thresh and v >= float(col[t - 1]) and v >= float(col[t + 1]) and (t - last_t) >= min_gap:
                peaks.append((t, k))
                last_t = t
    return peaks


@torch.no_grad()
def evaluate_model(
    model: torch.nn.Module,
    loader: DataLoader[dict[str, Any]],
    *,
    device: str = "cuda",
    onset_thresh: float = 0.40,
    frame_thresh: float = 0.25,
    onset_tol_frames: int = 5,  # 50 ms at 100 fps
) -> dict[str, float]:
    """Evaluate validation loss, frame F1, and 50ms-tolerance onset F1."""
    model.eval()
    total_loss = 0.0
    n_batches = 0
    fr_tp = fr_fp = fr_fn = 0
    on_tp = on_fp = on_fn = 0

    amp_dt = _amp_dtype(device)
    for batch in loader:
        audio = batch["audio"].to(device)
        targets = {k: batch[k].to(device) for k in ("reg_onset", "reg_offset", "frame", "velocity")}
        with torch.amp.autocast(device_type="cuda", dtype=amp_dt, enabled=(amp_dt is not None)):
            out = model(audio)
        loss, _ = compute_crnn_loss(out, targets)
        total_loss += float(loss.item())
        n_batches += 1

        t_min = min(out["frame_output"].shape[1], batch["frame"].shape[1])
        pred_fr = out["frame_output"][:, :t_min, :].float().cpu().numpy() >= frame_thresh
        true_fr = batch["frame"][:, :t_min, :].float().numpy() >= 0.5
        fr_tp += int(np.sum(pred_fr & true_fr))
        fr_fp += int(np.sum(pred_fr & ~true_fr))
        fr_fn += int(np.sum(~pred_fr & true_fr))

        pred_on_np = out["reg_onset_output"][:, :t_min, :].float().cpu().numpy()
        true_on_np = batch["reg_onset"][:, :t_min, :].float().numpy()
        for b in range(pred_on_np.shape[0]):
            est_p = _extract_onset_peaks(pred_on_np[b], thresh=onset_thresh)
            ref_p = _extract_onset_peaks(true_on_np[b], thresh=0.90)
            used: set[int] = set()
            matched = 0
            for rt, rk in ref_p:
                best_j = -1
                best_dt = onset_tol_frames + 1
                for j, (et, ek) in enumerate(est_p):
                    if j in used or ek != rk:
                        continue
                    dt = abs(et - rt)
                    if dt <= onset_tol_frames and dt < best_dt:
                        best_dt = dt
                        best_j = j
                if best_j >= 0:
                    used.add(best_j)
                    matched += 1
            on_tp += matched
            on_fp += len(est_p) - matched
            on_fn += len(ref_p) - matched

    def _f1(tp: int, fp: int, fn: int) -> float:
        denom = 2 * tp + fp + fn
        return (2.0 * tp / denom) if denom > 0 else 0.0

    return {
        "val_loss": total_loss / max(1, n_batches),
        "val_frame_f1": _f1(fr_tp, fr_fp, fr_fn),
        "val_onset_f1": _f1(on_tp, on_fp, on_fn),
    }


def _match_notes_f1(
    est_notes: list[tuple[int, float]],
    ref_notes: list[tuple[int, float]],
    *,
    onset_tol_sec: float = 0.05,
) -> dict[str, float]:
    """Compute 1-to-1 pitch + onset-within-tolerance precision, recall, F1."""
    used: set[int] = set()
    tp = 0
    for rp, rt in ref_notes:
        best_j = -1
        best_dt = onset_tol_sec + 1.0
        for j, (ep, et) in enumerate(est_notes):
            if j in used or ep != rp:
                continue
            dt = abs(et - rt)
            if dt <= onset_tol_sec and dt < best_dt:
                best_dt = dt
                best_j = j
        if best_j >= 0:
            used.add(best_j)
            tp += 1
    fp = len(est_notes) - tp
    fn = len(ref_notes) - tp
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return {"tp": float(tp), "fp": float(fp), "fn": float(fn), "precision": prec, "recall": rec, "f1": f1}


def evaluate_decoded_midi_f1(
    samples: list[TrackSample],
    *,
    checkpoint_path: str | Path | None = None,
    device: str = "cuda",
    onset_tol_sec: float = 0.05,
) -> dict[str, Any]:
    """Run the production `hf_midi_transcription.MidiTranscriptionModel` decoder on full clips."""
    from hf_midi_transcription import MidiTranscriptionModel

    if checkpoint_path is None or not Path(checkpoint_path).is_file():
        from huggingface_hub import hf_hub_download

        try:
            ckpt_file = hf_hub_download(
                "xavriley/midi-transcription-models", "guitar-fl.pth", local_files_only=True
            )
        except Exception:
            ckpt_file = hf_hub_download("xavriley/midi-transcription-models", "guitar-fl.pth")
    else:
        ckpt_file = str(checkpoint_path)

    _patch_crnn_inplace_dropout()
    decoder = MidiTranscriptionModel(
        instrument="guitar",
        checkpoint_path=ckpt_file,
        device=device,
        batch_size=2,
        onset_threshold=0.40,
        offset_threshold=0.35,
        frame_threshold=0.25,
    )

    per_clip: list[dict[str, Any]] = []
    tot_tp = tot_fp = tot_fn = 0
    with tempfile.TemporaryDirectory() as tmpdir, torch.no_grad():
        for idx, s in enumerate(samples):
            y = _load_mono_16k(Path(s.audio_path), sr=DEFAULT_SR)
            midi_out = Path(tmpdir) / f"clip_{idx}.mid"
            _, res = decoder.transcribe_audio_array(y, str(midi_out), activations=True)
            est = [(int(ev["midi_note"]), float(ev["onset_time"])) for ev in res.get("est_note_events", [])]
            ref = [(n.pitch, n.start_sec) for n in s.notes]
            m = _match_notes_f1(est, ref, onset_tol_sec=onset_tol_sec)
            tot_tp += int(m["tp"])
            tot_fp += int(m["fp"])
            tot_fn += int(m["fn"])
            per_clip.append(
                {
                    "track_id": s.track_id,
                    "ref_notes": len(ref),
                    "est_notes": len(est),
                    "tp": int(m["tp"]),
                    "precision": m["precision"],
                    "recall": m["recall"],
                    "f1": m["f1"],
                }
            )
    del decoder
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    prec = tot_tp / (tot_tp + tot_fp) if (tot_tp + tot_fp) > 0 else 0.0
    rec = tot_tp / (tot_tp + tot_fn) if (tot_tp + tot_fn) > 0 else 0.0
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return {
        "micro_precision": prec,
        "micro_recall": rec,
        "micro_f1": f1,
        "tp": tot_tp,
        "fp": tot_fp,
        "fn": tot_fn,
        "per_clip": per_clip,
    }


def save_dropin_checkpoint(
    model: torch.nn.Module,
    out_path: Path,
    *,
    iteration: int,
    metrics: dict[str, float],
) -> None:
    """Save checkpoint in exact `hf_midi_transcription` drop-in format."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "iteration": iteration,
            "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "metrics": metrics,
        },
        str(out_path),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune Guitar-FL on Colab Pro (Phase A).")
    parser.add_argument("--data-dir", type=Path, action="append", default=[], help="Paired audio+(mid/jams/json) dir")
    parser.add_argument("--manifest", type=Path, action="append", default=[], help="Pre-built JSON manifest")
    parser.add_argument("--include-guitarset-hf", action="store_true", help="Download GuitarSet solo tracks from HF")
    parser.add_argument("--include-comp", action="store_true", help="Also include GuitarSet comping/rhythm tracks")
    parser.add_argument("--guitarset-max", type=int, default=180, help="Max GuitarSet tracks to include")
    parser.add_argument("--cache-dir", type=Path, default=Path("./cache_datasets"), help="HF dataset cache dir")
    parser.add_argument("--checkpoint", type=Path, default=None, help="Starting .pth (defaults to HF guitar-fl.pth)")
    parser.add_argument("--out-dir", type=Path, default=Path("./checkpoints_phase_a"), help="Output directory")
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=6)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--segment-sec", type=float, default=5.0)
    parser.add_argument("--windows-per-track", type=int, default=6)
    parser.add_argument("--augment-distortion", action="store_true", help="Enable electric-guitar distortion aug")
    parser.add_argument("--freeze-early", action="store_true", default=True)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--overfit-sanity", type=int, default=0, help="Overfit N fixed clips with no aug to verify pipeline")
    parser.add_argument("--preflight-only", action="store_true", help="Print split table, 10 raw-vs-loaded labels, zero-overlap check, then exit")
    parser.add_argument("--local-files-only", action="store_true", help="Use cached HF GuitarSet/checkpoint files without network access")
    parser.add_argument("--max-steps", type=int, default=0, help="Optional cap for fast smoke tests (0=unlimited)")
    args = parser.parse_args()

    all_samples: list[TrackSample] = []
    raw_gs_audit: dict[str, list[dict[str, Any]]] = {}
    for d in args.data_dir:
        found = discover_paired_directory(d, source=d.name, skip_chord_paths=not args.include_comp)
        print(f"Loaded {len(found)} tracks from directory {d}")
        all_samples.extend(found)
    for m in args.manifest:
        found = load_manifest(m)
        print(f"Loaded {len(found)} tracks from manifest {m}")
        all_samples.extend(found)
    if args.include_guitarset_hf:
        gs = load_guitarset_hf_samples(
            args.cache_dir,
            max_tracks=args.guitarset_max,
            lead_only=not args.include_comp,
            local_files_only=args.local_files_only,
            raw_audit_out=raw_gs_audit,
        )
        print(f"Loaded {len(gs)} {'lead-only ' if not args.include_comp else ''}tracks from HuggingFace GuitarSet")
        all_samples.extend(gs)

    if not all_samples:
        raise SystemExit("No training tracks found. Pass --data-dir, --manifest, or --include-guitarset-hf.")

    # Always strip any GuitarSet benchmark tracks/groups AND excluded JTC Martin Miller licks (01,02,03,04,05,14)
    excl_tracks, excl_groups = _collect_excluded_guitarset_ids()
    all_samples = [
        s
        for s in all_samples
        if s.track_id.split(":", 1)[-1] not in excl_tracks
        and s.group_id.split(":", 1)[-1] not in excl_groups
        and _guitarset_group_key(s.track_id.split(":", 1)[-1]) not in excl_groups
        and not _is_excluded_jtc_mm_track(s.track_id, s.group_id, s.audio_path)
    ]

    if args.overfit_sanity > 0:
        fixed = sorted(all_samples, key=lambda s: s.track_id)[: args.overfit_sanity]
        for s in fixed:
            s.split = "train"
        train_samples = fixed
        val_samples = fixed
        args.augment_distortion = False
        print(f"[OVERFIT SANITY] Using {len(fixed)} fixed non-benchmark clips, augmentation disabled.")
    else:
        # Ensure recording-disjoint train/val splits if manifests didn't already include a val split
        if not any(s.split == "val" for s in all_samples):
            all_samples = build_recording_disjoint_splits(all_samples)
        train_samples = [s for s in all_samples if s.split == "train"]
        val_samples = [s for s in all_samples if s.split == "val"]

    overlap_report = assert_zero_benchmark_overlap(train_samples + val_samples)
    print(
        f"Benchmark overlap check PASSED: {overlap_report['overlap_tracks']} / "
        f"{overlap_report['excluded_benchmark_tracks']} benchmark tracks, "
        f"{overlap_report['overlap_groups']} / {overlap_report['excluded_benchmark_groups']} recording groups "
        f"in {overlap_report['checked_train_val_clips']} train/val clips."
    )
    print_preflight_dataset_report(all_samples if args.overfit_sanity == 0 else train_samples, lead_only=not args.include_comp)
    print_label_side_by_side_audit(all_samples if args.overfit_sanity == 0 else train_samples, raw_gs_audit, n_labels=10)

    if args.preflight_only:
        print("\n[--preflight-only] Audit complete. Stopping before training.")
        return

    train_ds = GuitarTranscriptionDataset(
        train_samples,
        segment_sec=args.segment_sec,
        sr=DEFAULT_SR,
        fps=DEFAULT_FPS,
        augment_distortion=args.augment_distortion,
        windows_per_track=args.windows_per_track,
        deterministic=(args.overfit_sanity > 0),
    )
    val_ds = GuitarTranscriptionDataset(
        val_samples or train_samples[:4],
        segment_sec=args.segment_sec,
        sr=DEFAULT_SR,
        fps=DEFAULT_FPS,
        augment_distortion=False,
        deterministic=True,
    )

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    model, start_iter = build_guitar_fl_model(args.checkpoint, device=args.device, freeze_early=args.freeze_early)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=1e-4)
    total_steps = max(1, (len(train_loader) * args.epochs) // max(1, args.grad_accum))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=args.lr * 0.1)
    amp_dt = _amp_dtype(args.device)
    scaler = torch.amp.GradScaler("cuda", enabled=False)

    # Epoch 0 baseline evaluation BEFORE any weight updates
    base_metrics = evaluate_model(model, val_loader, device=args.device)
    print(
        f"[Baseline Epoch 0] val_loss={base_metrics['val_loss']:.4f} | "
        f"val_onset_f1={base_metrics['val_onset_f1']:.4f} | val_frame_f1={base_metrics['val_frame_f1']:.4f}"
    )
    best_f1 = base_metrics["val_onset_f1"]
    history: list[dict[str, Any]] = [{"epoch": 0, **base_metrics}]
    global_step = start_iter

    for epoch in range(1, args.epochs + 1):
        model.train()
        t0 = time.perf_counter()
        running_loss = 0.0
        n_b = 0
        optimizer.zero_grad(set_to_none=True)

        for step_i, batch in enumerate(train_loader, start=1):
            audio = batch["audio"].to(args.device)
            targets = {k: batch[k].to(args.device) for k in ("reg_onset", "reg_offset", "frame", "velocity")}
            with torch.amp.autocast(device_type="cuda", dtype=amp_dt, enabled=(amp_dt is not None)):
                out = model(audio)
            loss, _ = compute_crnn_loss(out, targets)
            scaled_loss = loss / float(max(1, args.grad_accum))

            scaler.scale(scaled_loss).backward()
            running_loss += float(loss.item())
            n_b += 1

            if step_i % max(1, args.grad_accum) == 0 or step_i == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(trainable, max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                global_step += 1

            if args.max_steps > 0 and n_b >= args.max_steps:
                break

        val_metrics = evaluate_model(model, val_loader, device=args.device)
        dt = time.perf_counter() - t0
        row = {
            "epoch": epoch,
            "train_loss": running_loss / max(1, n_b),
            "elapsed_sec": round(dt, 1),
            **val_metrics,
        }
        history.append(row)
        print(
            f"[Epoch {epoch}/{args.epochs}] {dt:5.1f}s | train_loss={row['train_loss']:.4f} | "
            f"val_loss={val_metrics['val_loss']:.4f} | val_onset_f1={val_metrics['val_onset_f1']:.4f} | "
            f"val_frame_f1={val_metrics['val_frame_f1']:.4f}"
        )

        save_dropin_checkpoint(model, args.out_dir / "last.pth", iteration=global_step, metrics=val_metrics)
        if val_metrics["val_onset_f1"] >= best_f1:
            best_f1 = val_metrics["val_onset_f1"]
            save_dropin_checkpoint(
                model,
                args.out_dir / "guitar-fl-finetuned.pth",
                iteration=global_step,
                metrics=val_metrics,
            )
            print(f"  -> New best checkpoint saved (val_onset_f1={best_f1:.4f})")

        (args.out_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
        if args.max_steps > 0:
            break

    if args.overfit_sanity > 0:
        best_ckpt = args.out_dir / "guitar-fl-finetuned.pth"
        if not best_ckpt.is_file():
            best_ckpt = args.out_dir / "last.pth"
        # Free training model & optimizer BEFORE loading MidiTranscriptionModel (4 GB VRAM safety)
        del model, optimizer, scheduler, trainable
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        print("\n[OVERFIT SANITY] Evaluating ORIGINAL guitar-fl.pth end-to-end decoded MIDI on the fixed clips...")
        base_decoded_report = evaluate_decoded_midi_f1(
            train_samples, checkpoint_path=args.checkpoint, device=args.device
        )
        print(
            f"  Original guitar-fl.pth decoded MIDI (50ms): "
            f"F1={base_decoded_report['micro_f1']:.4f} "
            f"(P={base_decoded_report['micro_precision']:.4f}, R={base_decoded_report['micro_recall']:.4f}, "
            f"TP={base_decoded_report['tp']}, FP={base_decoded_report['fp']}, FN={base_decoded_report['fn']})"
        )

        print("\n[OVERFIT SANITY] Evaluating FINE-TUNED checkpoint end-to-end decoded MIDI on the SAME fixed clips...")
        ft_decoded_report = evaluate_decoded_midi_f1(
            train_samples, checkpoint_path=best_ckpt, device=args.device
        )
        print("\n=== SANITY COMPARISON: ORIGINAL guitar-fl.pth vs FINE-TUNED (50ms decoded MIDI) ===")
        print(f"{'Clip':<38} | {'Ref':>4} | {'Orig F1':>8} | {'FineTuned F1':>12} | {'Delta':>8}")
        print("-" * 82)
        for b_row, f_row in zip(base_decoded_report["per_clip"], ft_decoded_report["per_clip"]):
            delta = f_row["f1"] - b_row["f1"]
            print(
                f"{b_row['track_id']:<38} | {b_row['ref_notes']:4d} | "
                f"{b_row['f1']:8.4f} | {f_row['f1']:12.4f} | {delta:+8.4f}"
            )
        print("-" * 82)
        d_micro = ft_decoded_report["micro_f1"] - base_decoded_report["micro_f1"]
        print(
            f"{'MICRO AGGREGATE (all clips)':<38} | "
            f"{sum(r['ref_notes'] for r in base_decoded_report['per_clip']):4d} | "
            f"{base_decoded_report['micro_f1']:8.4f} | {ft_decoded_report['micro_f1']:12.4f} | {d_micro:+8.4f}"
        )
        (args.out_dir / "sanity_comparison.json").write_text(
            json.dumps(
                {
                    "raw_heads_epoch0": history[0],
                    "raw_heads_final": history[-1],
                    "decoded_original": base_decoded_report,
                    "decoded_finetuned": ft_decoded_report,
                },
                indent=2,
            ),
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
