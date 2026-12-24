"""Unified audio + note dataset, Kong CRNN target encoding, and distortion augmentation."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import random
from typing import Any

import numpy as np
import soundfile as sf
import torch
from torch.utils.data import Dataset

MIDI_MIN = 21  # A0 (standard 88-key output space used by Guitar-FL / Kong CRNN)
MIDI_MAX = 108  # C8
CLASSES_NUM = 88
DEFAULT_SR = 16000
DEFAULT_FPS = 100


@dataclass(slots=True)
class NoteEvent:
    pitch: int
    start_sec: float
    end_sec: float
    velocity: float = 0.8


@dataclass(slots=True)
class TrackSample:
    track_id: str
    group_id: str  # Recording/performance ID: all amp/speed variants share one group_id!
    audio_path: str
    notes: list[NoteEvent]
    source: str = "custom"
    split: str = "train"
    label_path: str = ""


def load_notes_from_midi(midi_path: Path) -> list[NoteEvent]:
    """Parse note events from a MIDI file (EGDB, Guitar-TECHS, or exported tab MIDI)."""
    import pretty_midi

    pm = pretty_midi.PrettyMIDI(str(midi_path))
    events: list[NoteEvent] = []
    for inst in pm.instruments:
        if inst.is_drum:
            continue
        for n in inst.notes:
            pitch = int(n.pitch)
            if not (MIDI_MIN <= pitch <= MIDI_MAX):
                continue
            start = max(0.0, float(n.start))
            end = max(start + 0.02, float(n.end))
            vel = max(0.05, min(1.0, float(n.velocity) / 127.0))
            events.append(NoteEvent(pitch=pitch, start_sec=start, end_sec=end, velocity=vel))
    events.sort(key=lambda e: (e.start_sec, e.pitch))
    return events


def load_notes_from_jams(jams_path: Path) -> list[NoteEvent]:
    """Parse note_midi annotations from a GuitarSet JAMS JSON file."""
    data = json.loads(jams_path.read_text(encoding="utf-8"))
    events: list[NoteEvent] = []
    for ann in data.get("annotations", []):
        if ann.get("namespace") != "note_midi":
            continue
        for obs in ann.get("data", []):
            pitch = int(round(float(obs["value"])))
            if not (MIDI_MIN <= pitch <= MIDI_MAX):
                continue
            start = max(0.0, float(obs["time"]))
            dur = max(0.02, float(obs["duration"]))
            events.append(NoteEvent(pitch=pitch, start_sec=start, end_sec=start + dur, velocity=0.8))
    events.sort(key=lambda e: (e.start_sec, e.pitch))
    return events


def load_notes_from_json(json_path: Path) -> list[NoteEvent]:
    """Parse note events from our simple JSON list `[{pitch, start_sec, end_sec, velocity?}]`."""
    raw = json.loads(json_path.read_text(encoding="utf-8"))
    items = raw.get("notes", raw) if isinstance(raw, dict) else raw
    events: list[NoteEvent] = []
    for item in items:
        pitch = int(round(float(item["pitch"])))
        if not (MIDI_MIN <= pitch <= MIDI_MAX):
            continue
        start = max(0.0, float(item["start_sec"]))
        end = max(start + 0.02, float(item["end_sec"]))
        vel = float(item.get("velocity", item.get("confidence", 0.8)))
        vel = max(0.05, min(1.0, vel / 127.0 if vel > 1.0 else vel))
        events.append(NoteEvent(pitch=pitch, start_sec=start, end_sec=end, velocity=vel))
    events.sort(key=lambda e: (e.start_sec, e.pitch))
    return events


def build_recording_disjoint_splits(
    samples: list[TrackSample],
    *,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> list[TrackSample]:
    """Assign `train`/`val`/`test` strictly by `group_id` (stratified per `source`).

    All amp/mic/speed variants of one performance share a `group_id` so they never leak across splits,
    while stratifying by `source` ensures every dataset (GuitarSet, EGDB, Guitar-TECHS) is represented
    in train, val, and test.
    """
    sources = sorted({s.source for s in samples})
    group_split: dict[str, str] = {}
    for src_idx, src in enumerate(sources):
        groups = sorted({s.group_id for s in samples if s.source == src})
        rng = random.Random(seed + src_idx * 1009)
        rng.shuffle(groups)
        n = len(groups)
        n_train = max(1, int(round(n * train_ratio))) if n >= 2 else n
        n_val = max(1, int(round(n * val_ratio))) if n >= 3 else max(0, n - n_train)
        if n_train + n_val > n:
            n_val = max(0, n - n_train)

        for idx, gid in enumerate(groups):
            if idx < n_train:
                group_split[gid] = "train"
            elif idx < n_train + n_val:
                group_split[gid] = "val"
            else:
                group_split[gid] = "test"

    out: list[TrackSample] = []
    for s in samples:
        out.append(
            TrackSample(
                track_id=s.track_id,
                group_id=s.group_id,
                audio_path=s.audio_path,
                notes=s.notes,
                source=s.source,
                split=group_split[s.group_id],
                label_path=s.label_path,
            )
        )
    return out


def save_manifest(samples: list[TrackSample], manifest_path: Path) -> None:
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    payload = [
        {
            "track_id": s.track_id,
            "group_id": s.group_id,
            "audio_path": s.audio_path,
            "source": s.source,
            "split": s.split,
            "label_path": s.label_path,
            "notes": [asdict(n) for n in s.notes],
        }
        for s in samples
    ]
    manifest_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def load_manifest(manifest_path: Path) -> list[TrackSample]:
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    out: list[TrackSample] = []
    for entry in raw:
        notes = [NoteEvent(**n) for n in entry.get("notes", [])]
        out.append(
            TrackSample(
                track_id=str(entry["track_id"]),
                group_id=str(entry["group_id"]),
                audio_path=str(entry["audio_path"]),
                notes=notes,
                source=str(entry.get("source", "custom")),
                split=str(entry.get("split", "train")),
                label_path=str(entry.get("label_path", "")),
            )
        )
    return out


_MODALITY_PREFIXES = (
    "directinput_",
    "ampmic_",
    "egocentric_",
    "exocentric_",
    "midi_",
    "di_",
    "mic_",
    "amp_",
    "clean_",
)

_LABEL_DIR_NAMES = ("audio_label", "label", "labels", "midi", "jams", "annotations")


def _normalize_stem(stem: str) -> str:
    """Strip common Guitar-TECHS / EGDB mic-perspective prefixes and `_slow` suffix."""
    s = stem.strip().lower()
    changed = True
    while changed:
        changed = False
        for pref in _MODALITY_PREFIXES:
            if s.startswith(pref):
                s = s[len(pref) :]
                changed = True
    if s.endswith("_slow"):
        s = s[:-5]
    return s.split("__")[0]


def _is_chord_path(path: Path, root_dir: Path) -> bool:
    """Return True if any relative folder or filename indicates chord/rhythm-only material."""
    try:
        rel_parts = path.relative_to(root_dir).parts
    except ValueError:
        rel_parts = path.parts
    for part in rel_parts:
        low = part.lower()
        if "chord" in low or "_comp" in low:
            return True
    return False


def discover_paired_directory(
    root_dir: Path,
    *,
    source: str = "custom",
    skip_chord_paths: bool = True,
) -> list[TrackSample]:
    """Scan a directory recursively for audio files paired with matching `.mid`, `.jams`, or `.json`.

    Supports flat paired folders, EGDB (`audio_DI/1.wav` + `audio_Marshall/1.wav` -> `audio_label/1.mid`),
    and Guitar-TECHS (`P1_techniques/audio/directinput/directinput_Vibrato.wav` -> `P1_techniques/midi/midi_Vibrato.mid`).
    All amp/mic renders pointing to the same label file share one `group_id` so they never leak across splits.
    """
    audio_exts = {".wav", ".flac", ".mp3", ".ogg"}
    label_loaders = {
        ".mid": load_notes_from_midi,
        ".midi": load_notes_from_midi,
        ".jams": load_notes_from_jams,
        ".json": load_notes_from_json,
    }
    root_resolved = root_dir.resolve()
    if not root_resolved.is_dir():
        return []

    # Index all label files once so EGDB (audio_label/) and Guitar-TECHS (midi/) pair cleanly in O(1)
    labels_by_norm: dict[str, list[Path]] = {}
    for p in sorted(root_resolved.rglob("*")):
        if not p.is_file() or p.suffix.lower() not in label_loaders:
            continue
        if skip_chord_paths and _is_chord_path(p, root_resolved):
            continue
        labels_by_norm.setdefault(_normalize_stem(p.stem), []).append(p)

    label_cache: dict[Path, list[NoteEvent]] = {}

    def _find_label(audio_path: Path) -> Path | None:
        stem = audio_path.stem
        norm = _normalize_stem(stem)
        # 1. Fast direct check: beside audio or in ancestor sibling label folders (up to 3 levels up)
        search_dirs: list[Path] = [audio_path.parent]
        cur = audio_path.parent
        for _ in range(3):
            if cur == root_resolved or cur.parent == cur:
                break
            cur = cur.parent
            for ldir in _LABEL_DIR_NAMES:
                cand_dir = cur / ldir
                if cand_dir.is_dir():
                    search_dirs.append(cand_dir)
        for ext in (".mid", ".midi", ".jams", ".json"):
            for d in search_dirs:
                for cand_name in (f"{stem}{ext}", f"{norm}{ext}", f"midi_{norm}{ext}"):
                    p = d / cand_name
                    if p.is_file():
                        return p
        # 2. Fallback: closest normalized match in recursive index (prefer deepest shared ancestor)
        cands = labels_by_norm.get(norm)
        if not cands:
            return None
        if len(cands) == 1:
            return cands[0]
        audio_parts = audio_path.relative_to(root_resolved).parts

        def _shared_depth(lp: Path) -> int:
            lp_parts = lp.relative_to(root_resolved).parts
            depth = 0
            for a, b in zip(audio_parts, lp_parts):
                if a == b:
                    depth += 1
                else:
                    break
            return depth

        return max(cands, key=_shared_depth)

    samples: list[TrackSample] = []
    for audio_path in sorted(root_resolved.rglob("*")):
        if not audio_path.is_file() or audio_path.suffix.lower() not in audio_exts:
            continue
        if skip_chord_paths and _is_chord_path(audio_path, root_resolved):
            continue
        hit = _find_label(audio_path)
        if hit is None:
            continue
        if hit not in label_cache:
            try:
                label_cache[hit] = label_loaders[hit.suffix.lower()](hit)
            except Exception:
                label_cache[hit] = []
        notes = label_cache[hit]
        if not notes:
            continue

        rel_audio = audio_path.relative_to(root_resolved).with_suffix("").as_posix()
        rel_label = hit.relative_to(root_resolved).with_suffix("").as_posix()
        # Strip `_slow` from group_id so slow/normal takes of the same label never split apart
        group_key = rel_label[:-5] if rel_label.endswith("_slow") else rel_label
        samples.append(
            TrackSample(
                track_id=f"{source}:{rel_audio}",
                group_id=f"{source}:{group_key}",
                audio_path=str(audio_path),
                notes=notes,
                source=source,
                label_path=str(hit),
            )
        )
    return samples


def notes_to_crnn_targets(
    notes: list[NoteEvent],
    num_frames: int,
    *,
    fps: int = DEFAULT_FPS,
    start_sec: float = 0.0,
    onset_radius: int = 5,
    offset_radius: int = 5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Encode NoteEvents into Kong CRNN `(T, 88)` regression targets:
    `(reg_onset_roll, reg_offset_roll, frame_roll, velocity_roll)`.
    """
    reg_onset = np.zeros((num_frames, CLASSES_NUM), dtype=np.float32)
    reg_offset = np.zeros((num_frames, CLASSES_NUM), dtype=np.float32)
    frame_roll = np.zeros((num_frames, CLASSES_NUM), dtype=np.float32)
    velocity_roll = np.zeros((num_frames, CLASSES_NUM), dtype=np.float32)

    window_end = start_sec + num_frames / float(fps)
    for n in notes:
        if n.end_sec < start_sec or n.start_sec > window_end:
            continue
        k = n.pitch - MIDI_MIN
        if not (0 <= k < CLASSES_NUM):
            continue

        on_f = (n.start_sec - start_sec) * fps
        off_f = (n.end_sec - start_sec) * fps

        # Frame activation across [onset, offset]
        f0 = max(0, int(math.floor(on_f)))
        f1 = min(num_frames - 1, int(math.ceil(off_f)))
        if f1 >= f0:
            frame_roll[f0 : f1 + 1, k] = 1.0
            velocity_roll[f0 : f1 + 1, k] = np.maximum(velocity_roll[f0 : f1 + 1, k], n.velocity)

        # Triangular onset regression target (1.0 at exact onset, linear decay over +-onset_radius frames)
        c_on = int(round(on_f))
        for df in range(-onset_radius, onset_radius + 1):
            idx = c_on + df
            if 0 <= idx < num_frames:
                val = max(0.0, 1.0 - abs(idx - on_f) / float(onset_radius))
                if val > reg_onset[idx, k]:
                    reg_onset[idx, k] = val

        # Triangular offset regression target
        c_off = int(round(off_f))
        for df in range(-offset_radius, offset_radius + 1):
            idx = c_off + df
            if 0 <= idx < num_frames:
                val = max(0.0, 1.0 - abs(idx - off_f) / float(offset_radius))
                if val > reg_offset[idx, k]:
                    reg_offset[idx, k] = val

    return reg_onset, reg_offset, frame_roll, velocity_roll


def augment_electric_guitar(
    audio: np.ndarray,
    *,
    sr: int = DEFAULT_SR,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Pitch-preserving electric-guitar augmentation (overdrive waveshaping, cab rolloff, gain, noise).

    Teaches distortion/overdrive invariance without shifting pitch or timing.
    """
    gen = rng if rng is not None else np.random.default_rng()
    y = audio.astype(np.float32, copy=True)
    peak = float(np.max(np.abs(y)))
    if peak < 1e-5:
        return y

    # 1. Random overdrive / distortion waveshaping (65% probability)
    if gen.random() < 0.65:
        y_norm = y / peak
        drive = float(np.exp(gen.uniform(math.log(1.8), math.log(12.0))))
        if gen.random() < 0.5:
            # Asymmetric tube-like soft clipping (adds both even & odd harmonics)
            bias = float(gen.uniform(-0.15, 0.15))
            shaped = np.tanh(drive * (y_norm + bias)) - math.tanh(drive * bias)
        else:
            shaped = np.tanh(drive * y_norm)
        # Simple 1-pole speaker cabinet low-pass rolloff (3.2..6.5 kHz)
        cutoff = float(gen.uniform(3200.0, 6500.0))
        alpha = min(0.95, (2.0 * math.pi * cutoff / sr) / (1.0 + 2.0 * math.pi * cutoff / sr))
        out = np.empty_like(shaped)
        acc = 0.0
        for i in range(len(shaped)):
            acc += alpha * (float(shaped[i]) - acc)
            out[i] = acc
        out_peak = float(np.max(np.abs(out))) + 1e-6
        y = (out / out_peak) * peak

    # 2. Random gain scaling (-8 dB .. +3 dB)
    gain_db = float(gen.uniform(-8.0, 3.0))
    y *= 10.0 ** (gain_db / 20.0)

    # 3. Light background noise floor (35% probability, SNR ~30..45 dB)
    if gen.random() < 0.35:
        rms = float(np.sqrt(np.mean(y * y))) + 1e-6
        snr_db = float(gen.uniform(28.0, 45.0))
        noise_std = rms * (10.0 ** (-snr_db / 20.0))
        y += gen.normal(0.0, noise_std, size=y.shape).astype(np.float32)

    return np.clip(y, -1.0, 1.0)


def _load_mono_16k(audio_path: Path, sr: int = DEFAULT_SR) -> np.ndarray:
    try:
        y, file_sr = sf.read(str(audio_path), dtype="float32", always_2d=False)
        if y.ndim > 1:
            y = np.mean(y, axis=1, dtype=np.float32)
        if file_sr != sr:
            import librosa

            y = librosa.resample(y, orig_sr=file_sr, target_sr=sr).astype(np.float32)
        return y
    except Exception:
        import librosa

        y, _ = librosa.load(str(audio_path), sr=sr, mono=True)
        return y.astype(np.float32)


class GuitarTranscriptionDataset(Dataset[dict[str, Any]]):
    """Windowed 16 kHz audio + Kong CRNN `(T, 88)` target dataset."""

    def __init__(
        self,
        samples: list[TrackSample],
        *,
        segment_sec: float = 5.0,
        sr: int = DEFAULT_SR,
        fps: int = DEFAULT_FPS,
        augment_distortion: bool = False,
        windows_per_track: int = 4,
        deterministic: bool = False,
        seed: int = 42,
    ) -> None:
        self.samples = samples
        self.segment_sec = segment_sec
        self.sr = sr
        self.fps = fps
        self.segment_samples = int(round(segment_sec * sr))
        self.num_frames = int(round(segment_sec * fps)) + 1  # matches Kong CRNN output length (501 for 5s)
        self.augment_distortion = augment_distortion
        self.deterministic = deterministic
        self.rng = np.random.default_rng(seed)
        self._audio_cache: dict[str, np.ndarray] = {}

        # Build index of (sample_idx, fixed_start_sec_or_None)
        self.items: list[tuple[int, float | None]] = []
        for s_idx, s in enumerate(samples):
            if deterministic:
                max_t = max((n.end_sec for n in s.notes), default=segment_sec)
                n_win = max(1, int(math.ceil(max_t / segment_sec)))
                for w in range(n_win):
                    self.items.append((s_idx, w * segment_sec))
            else:
                for _ in range(max(1, windows_per_track)):
                    self.items.append((s_idx, None))

    def __len__(self) -> int:
        return len(self.items)

    def _get_audio(self, path_str: str) -> np.ndarray:
        if path_str not in self._audio_cache:
            # Keep bounded cache (~200 tracks max in RAM; ~60 MB at 16 kHz)
            if len(self._audio_cache) >= 200:
                self._audio_cache.clear()
            self._audio_cache[path_str] = _load_mono_16k(Path(path_str), sr=self.sr)
        return self._audio_cache[path_str]

    def __getitem__(self, index: int) -> dict[str, Any]:
        s_idx, fixed_start = self.items[index]
        sample = self.samples[s_idx]
        full_audio = self._get_audio(sample.audio_path)
        total_sec = len(full_audio) / float(self.sr)

        if fixed_start is not None:
            start_sec = fixed_start
        else:
            # Sample around active notes so silent video intros don't waste training batches
            if sample.notes and self.rng.random() < 0.85:
                anchor = sample.notes[int(self.rng.integers(0, len(sample.notes)))]
                lo = max(0.0, anchor.start_sec - self.segment_sec * 0.85)
                hi = min(max(0.0, total_sec - self.segment_sec), anchor.start_sec)
                start_sec = float(self.rng.uniform(lo, max(lo, hi)))
            else:
                hi = max(0.0, total_sec - self.segment_sec)
                start_sec = float(self.rng.uniform(0.0, hi)) if hi > 0 else 0.0

        s0 = int(round(start_sec * self.sr))
        s1 = s0 + self.segment_samples
        chunk = full_audio[s0:s1]
        if len(chunk) < self.segment_samples:
            chunk = np.pad(chunk, (0, self.segment_samples - len(chunk)), mode="constant")
        else:
            chunk = chunk.copy()

        if self.augment_distortion and not self.deterministic:
            chunk = augment_electric_guitar(chunk, sr=self.sr, rng=self.rng)

        reg_on, reg_off, frame, vel = notes_to_crnn_targets(
            sample.notes,
            self.num_frames,
            fps=self.fps,
            start_sec=start_sec,
        )
        return {
            "audio": torch.from_numpy(chunk),
            "reg_onset": torch.from_numpy(reg_on),
            "reg_offset": torch.from_numpy(reg_off),
            "frame": torch.from_numpy(frame),
            "velocity": torch.from_numpy(vel),
            "track_id": sample.track_id,
        }
