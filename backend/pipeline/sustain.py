from __future__ import annotations

from dataclasses import replace
import math
from pathlib import Path

import numpy as np
from scipy.signal import stft
import soundfile as sf

from pipeline.score import RawNote

_EPS = 1e-8
_SHORT_PAIR_MAX_PHASE_ERROR_RAD = 0.4
_VIBRATO_MIN_NOTES = 5
_VIBRATO_MIN_PITCH_CHANGES = 4
_VIBRATO_MIN_GAP_SEC = -0.025
_VIBRATO_MAX_GAP_SEC = 0.030
_VIBRATO_MAX_ENVELOPE_RISE_DB = 3.0
_SLIDE_OUT_MIN_SUSTAIN_SEC = 0.45
_SLIDE_OUT_SAME_PITCH_MAX_GAP_SEC = 0.03
_SLIDE_OUT_BODY_START_PAD_SEC = 0.02
_SLIDE_OUT_BODY_END_PAD_SEC = 0.12
_SLIDE_OUT_MIN_OVERLAP_GAP_SEC = -0.18
_SLIDE_OUT_FIRST_MAX_GAP_SEC = -0.02
_SLIDE_OUT_CHAIN_MAX_GAP_SEC = 0.02
_SLIDE_OUT_FIRST_MAX_DUR_SEC = 0.30
_SLIDE_OUT_CHAIN_MAX_DUR_SEC = 0.50
_SLIDE_OUT_END_REST_SEC = 0.03
_SLIDE_OUT_END_JUMP_SEMITONES = 4
_PRE_SWELL_MIN_RMS_DIFF_DB = 10.0
_PRE_SWELL_MIN_ATTACK_DIFF_DB = 12.0
_PRE_SWELL_MIN_RISE_DB = 3.0
_PRE_SWELL_ATTACK_WIN_SEC = 0.050
_PRE_SWELL_MIN_CURR_RMS = 1e-4


def _load_mono_audio(audio_path: Path) -> tuple[np.ndarray, int]:
    """Load audio as 1-D float32 mono array and sample rate."""
    data, sr = sf.read(str(audio_path), dtype="float32", always_2d=False)
    if data.ndim > 1:
        data = np.mean(data, axis=1, dtype=np.float32)
    return np.ascontiguousarray(data, dtype=np.float32), int(sr)


def _midi_to_hz(pitch: int) -> float:
    return 440.0 * (2.0 ** ((pitch - 69) / 12.0))


def _frame_rms(samples: np.ndarray, frame_len: int, hop_len: int) -> np.ndarray:
    """Compute short-time RMS energy frames."""
    if len(samples) < frame_len:
        if len(samples) == 0:
            return np.array([], dtype=np.float32)
        return np.array([float(np.sqrt(np.mean(samples * samples)))], dtype=np.float32)

    n_frames = 1 + (len(samples) - frame_len) // hop_len
    strides = (samples.strides[0] * hop_len, samples.strides[0])
    frames = np.lib.stride_tricks.as_strided(
        samples, shape=(n_frames, frame_len), strides=strides
    )
    return np.sqrt(np.mean(frames * frames, axis=1, dtype=np.float64)).astype(np.float32)


def _has_energy_attack(
    audio: np.ndarray,
    sr: int,
    t_boundary: float,
    prev_start: float,
    curr_end: float,
    *,
    max_rise_db: float,
    max_dip_rise_db: float,
) -> bool:
    """Return True if the RMS envelope shows a dip/rise or positive attack jump at `t_boundary`."""
    audio_dur = len(audio) / sr
    pre_start = max(0.0, max(prev_start + 0.015, t_boundary - 0.055))
    post_end = min(audio_dur, min(curr_end, t_boundary + 0.055))
    if post_end - pre_start < 0.025:
        return True

    s0 = int(round(pre_start * sr))
    s1 = int(round(post_end * sr))
    segment = audio[s0:s1]

    frame_len = max(32, int(round(sr * 0.010)))
    hop_len = max(16, int(round(sr * 0.0025)))
    rms = _frame_rms(segment, frame_len, hop_len)
    if len(rms) < 4:
        return True

    times = pre_start + (np.arange(len(rms)) * hop_len + frame_len * 0.5) / sr

    pre_mask = (times >= pre_start) & (times <= t_boundary - 0.008)
    dip_mask = (times >= t_boundary - 0.022) & (times <= t_boundary + 0.006)
    post_mask = (times >= t_boundary - 0.004) & (times <= post_end)

    if not (np.any(pre_mask) and np.any(post_mask)):
        return True

    pre_rms = float(np.median(rms[pre_mask]))
    dip_rms = float(np.min(rms[dip_mask])) if np.any(dip_mask) else pre_rms
    post_peak_rms = float(np.max(rms[post_mask]))

    if pre_rms < 1e-5 and post_peak_rms < 1e-5:
        return True

    rise_db = 20.0 * np.log10((post_peak_rms + _EPS) / (pre_rms + _EPS))
    dip_rise_db = 20.0 * np.log10((post_peak_rms + _EPS) / (dip_rms + _EPS))

    return bool(rise_db >= max_rise_db or dip_rise_db >= max_dip_rise_db)


def _has_spectral_flux_spike(
    audio: np.ndarray,
    sr: int,
    t_boundary: float,
    prev_start: float,
    curr_end: float,
    *,
    max_flux_ratio: float,
    min_flux_abs: float,
) -> bool:
    """Return True if positive log-spectral flux spikes around `t_boundary`."""
    audio_dur = len(audio) / sr
    win_start = max(0.0, max(prev_start + 0.015, t_boundary - 0.08))
    win_end = min(audio_dur, min(curr_end, t_boundary + 0.08))
    if win_end - win_start < 0.04:
        return True

    s0 = int(round(win_start * sr))
    s1 = int(round(win_end * sr))
    segment = audio[s0:s1]

    nperseg = min(len(segment), max(128, int(round(sr * 0.023))))
    nperseg = 1 << (nperseg.bit_length() - 1)
    if nperseg < 64 or len(segment) < nperseg:
        return True
    hop = max(32, nperseg // 4)

    _, times, zxx = stft(
        segment,
        fs=sr,
        window="hann",
        nperseg=nperseg,
        noverlap=nperseg - hop,
        boundary=None,
        padded=False,
    )
    if zxx.shape[1] < 4:
        return True

    log_mag = np.log1p(10.0 * np.abs(zxx))
    flux = np.sum(np.maximum(np.diff(log_mag, axis=1), 0.0), axis=0)
    flux_times = win_start + times[1:]

    onset_mask = (flux_times >= t_boundary - 0.015) & (flux_times <= t_boundary + 0.025)
    base_mask = ~onset_mask
    if not (np.any(onset_mask) and np.any(base_mask)):
        return True

    onset_peak = float(np.max(flux[onset_mask]))
    baseline = float(np.median(flux[base_mask]))

    return bool(onset_peak >= min_flux_abs and (onset_peak / (baseline + _EPS)) >= max_flux_ratio)


def _has_phase_discontinuity(
    audio: np.ndarray,
    sr: int,
    pitch: int,
    t_boundary: float,
    *,
    max_phase_error_rad: float,
) -> bool:
    """Return True if fundamental phase jumps across `t_boundary` or phase evidence is weak/missing."""
    f0 = _midi_to_hz(pitch)
    dt = float(np.clip(2.0 / f0, 0.010, 0.025))
    half_win = 2.5 * dt

    audio_dur = len(audio) / sr
    if t_boundary - half_win < 0.0 or t_boundary + half_win > audio_dur:
        return True

    s0 = int(round((t_boundary - half_win) * sr))
    s1 = int(round((t_boundary + half_win) * sr))
    seg = audio[s0:s1]
    if len(seg) < 16:
        return True

    t = (np.arange(len(seg), dtype=np.float64) + s0) / sr
    demod = seg.astype(np.float64) * np.exp(-1j * 2.0 * np.pi * f0 * t)

    def _mean_phasor(t_center: float) -> complex | None:
        a = max(0, int(round((t_center - 0.5 * dt) * sr)) - s0)
        b = min(len(demod), int(round((t_center + 0.5 * dt) * sr)) - s0)
        if b <= a:
            return None
        return complex(np.mean(demod[a:b]))

    z_pre2 = _mean_phasor(t_boundary - 1.5 * dt)
    z_pre1 = _mean_phasor(t_boundary - 0.5 * dt)
    z_post = _mean_phasor(t_boundary + 0.5 * dt)

    if (
        z_pre2 is None
        or z_pre1 is None
        or z_post is None
        or min(abs(z_pre2), abs(z_pre1), abs(z_post)) < 1e-4
    ):
        return True

    phi_pre2 = np.angle(z_pre2)
    phi_pre1 = np.angle(z_pre1)
    phi_post = np.angle(z_post)

    delta_pre = np.angle(np.exp(1j * (phi_pre1 - phi_pre2)))
    phi_expected = phi_pre1 + delta_pre
    phase_err = abs(float(np.angle(np.exp(1j * (phi_post - phi_expected)))))
    return phase_err >= max_phase_error_rad


def _has_concurrent_other(
    notes: list[RawNote],
    prev_indices: set[int],
    curr_idx: int,
    span_start: float,
    span_end: float,
) -> bool:
    """Return True if any note outside `prev_indices | {curr_idx}` overlaps `(span_start, span_end)`."""
    for idx, other in enumerate(notes):
        if idx in prev_indices or idx == curr_idx:
            continue
        if other.start_sec < span_end and other.end_sec > span_start:
            return True
    return False


def _is_merge_candidate(
    ordered: list[RawNote],
    prev: RawNote,
    prev_indices: set[int],
    curr: RawNote,
    curr_idx: int,
    *,
    max_gap_sec: float,
    min_prev_duration_sec: float,
) -> bool:
    """Return True if `(prev, curr)` meets all structural preconditions for sustain merging."""
    if curr.pitch != prev.pitch:
        return False

    gap = curr.start_sec - prev.end_sec
    if gap < 0.0 or gap > max_gap_sec:
        return False

    prev_dur = prev.end_sec - prev.start_sec
    curr_dur = curr.end_sec - curr.start_sec
    is_standard_sustain = prev_dur >= min_prev_duration_sec
    is_short_pair_sustain = (
        prev_dur < min_prev_duration_sec
        and curr_dur < min_prev_duration_sec
        and (prev_dur + curr_dur) >= min_prev_duration_sec
    )
    if not (is_standard_sustain or is_short_pair_sustain):
        return False

    return not _has_concurrent_other(
        ordered,
        prev_indices,
        curr_idx,
        prev.start_sec,
        max(prev.end_sec, curr.end_sec),
    )


def _has_short_chain_candidate(
    ordered: list[RawNote],
    *,
    max_gap_sec: float,
    min_prev_duration_sec: float,
) -> bool:
    """Return True if 3+ contiguous short same-pitch notes could merge into one sustain."""
    n = len(ordered)
    i = 0
    while i < n:
        j = i + 1
        while (
            j < n
            and ordered[j].pitch == ordered[i].pitch
            and 0.0 <= (ordered[j].start_sec - ordered[j - 1].end_sec) <= max_gap_sec
        ):
            j += 1
        run = ordered[i:j]
        if (
            len(run) >= 3
            and run[0].duration_sec < min_prev_duration_sec
            and run[1].duration_sec < min_prev_duration_sec
            and sum(x.duration_sec for x in run) >= min_prev_duration_sec
        ):
            return True
        i = j
    return False


def _merge_short_same_pitch_chains(
    notes: list[RawNote],
    audio: np.ndarray,
    sr: int,
    *,
    max_gap_sec: float,
    min_prev_duration_sec: float,
    max_rise_db: float,
    max_dip_rise_db: float,
    max_flux_ratio: float,
    min_flux_abs: float,
    max_phase_error_rad: float,
) -> list[RawNote]:
    """Merge 3+ contiguous short same-pitch sustain fragments that lack audio attacks."""
    n = len(notes)
    if n < 3:
        return list(notes)

    out: list[RawNote] = []
    i = 0
    while i < n:
        j = i + 1
        while (
            j < n
            and notes[j].pitch == notes[i].pitch
            and 0.0 <= (notes[j].start_sec - notes[j - 1].end_sec) <= max_gap_sec
        ):
            j += 1
        run = notes[i:j]
        if (
            len(run) >= 3
            and run[0].duration_sec < min_prev_duration_sec
            and run[1].duration_sec < min_prev_duration_sec
            and sum(x.duration_sec for x in run) >= min_prev_duration_sec
            and not _has_concurrent_other(
                notes,
                set(range(i, j)),
                i,
                run[0].start_sec,
                max(x.end_sec for x in run),
            )
        ):
            # Split at detected attacks first so duration eligibility never crosses an attack.
            subchains: list[list[RawNote]] = [[run[0]]]
            for nxt in run[1:]:
                prev_n = subchains[-1][-1]
                has_attack = (
                    _has_energy_attack(
                        audio,
                        sr,
                        nxt.start_sec,
                        prev_n.start_sec,
                        nxt.end_sec,
                        max_rise_db=max_rise_db,
                        max_dip_rise_db=max_dip_rise_db,
                    )
                    or _has_spectral_flux_spike(
                        audio,
                        sr,
                        nxt.start_sec,
                        prev_n.start_sec,
                        nxt.end_sec,
                        max_flux_ratio=max_flux_ratio,
                        min_flux_abs=min_flux_abs,
                    )
                    or _has_phase_discontinuity(
                        audio,
                        sr,
                        nxt.pitch,
                        nxt.start_sec,
                        max_phase_error_rad=max_phase_error_rad,
                    )
                )
                if not has_attack:
                    subchains[-1].append(nxt)
                else:
                    subchains.append([nxt])

            for sub in subchains:
                if (
                    len(sub) >= 3
                    and sub[0].duration_sec < min_prev_duration_sec
                    and sub[1].duration_sec < min_prev_duration_sec
                    and sum(x.duration_sec for x in sub) >= min_prev_duration_sec
                ):
                    out.append(
                        replace(
                            sub[0],
                            end_sec=max(x.end_sec for x in sub),
                            confidence=max(x.confidence for x in sub),
                        )
                    )
                else:
                    out.extend(sub)
        else:
            out.extend(run)
        i = j
    return out


def _envelope_is_non_rising(
    audio: np.ndarray,
    sr: int,
    span_start: float,
    span_end: float,
    *,
    max_rise_db: float = _VIBRATO_MAX_ENVELOPE_RISE_DB,
) -> bool:
    """Return True if second-half median short-time RMS does not exceed first half by > max_rise_db."""
    audio_dur = len(audio) / sr
    s_start = max(0.0, span_start)
    s_end = min(audio_dur, span_end)
    if s_end <= s_start:
        return False

    s0 = int(round(s_start * sr))
    s1 = int(round(s_end * sr))
    segment = audio[s0:s1]

    frame_len = max(32, int(round(sr * 0.010)))
    hop_len = max(16, int(round(sr * 0.0025)))
    rms = _frame_rms(segment, frame_len, hop_len)
    if len(rms) < 4:
        return False

    mid = len(rms) // 2
    first_half = rms[:mid]
    second_half = rms[mid:]
    if len(first_half) == 0 or len(second_half) == 0:
        return False

    first_rms = float(np.median(first_half))
    second_rms = float(np.median(second_half))
    if first_rms < 1e-5 and second_rms < 1e-5:
        return False

    rise_db = 20.0 * np.log10((second_rms + _EPS) / (first_rms + _EPS))
    return bool(rise_db <= max_rise_db)


def _is_leading_pre_swell(
    audio: np.ndarray,
    sr: int,
    prev: RawNote,
    curr: RawNote,
) -> bool:
    """Return True if `prev` is a much quieter rising pre-attack swell into `curr`."""

    def _rms(s: float, e: float) -> float | None:
        s0 = max(0, int(round(s * sr)))
        s1 = min(len(audio), int(round(e * sr)))
        if s1 <= s0:
            return None
        seg = audio[s0:s1].astype(np.float64, copy=False)
        return float(np.sqrt(np.mean(seg * seg)))

    prev_rms = _rms(prev.start_sec, prev.end_sec)
    curr_rms = _rms(curr.start_sec, curr.end_sec)
    prev_att_rms = _rms(prev.start_sec, min(prev.end_sec, prev.start_sec + _PRE_SWELL_ATTACK_WIN_SEC))
    curr_att_rms = _rms(curr.start_sec, min(curr.end_sec, curr.start_sec + _PRE_SWELL_ATTACK_WIN_SEC))
    mid = 0.5 * (prev.start_sec + prev.end_sec)
    prev_h1_rms = _rms(prev.start_sec, mid)
    prev_h2_rms = _rms(mid, prev.end_sec)

    if (
        prev_rms is None
        or curr_rms is None
        or prev_att_rms is None
        or curr_att_rms is None
        or prev_h1_rms is None
        or prev_h2_rms is None
    ):
        return False
    if curr_rms < _PRE_SWELL_MIN_CURR_RMS or curr_att_rms < _PRE_SWELL_MIN_CURR_RMS:
        return False

    def _db(val: float) -> float:
        return 20.0 * math.log10(max(val, _EPS))

    return (
        (_db(curr_rms) - _db(prev_rms)) >= _PRE_SWELL_MIN_RMS_DIFF_DB
        and (_db(curr_att_rms) - _db(prev_att_rms)) >= _PRE_SWELL_MIN_ATTACK_DIFF_DB
        and (_db(prev_h2_rms) - _db(prev_h1_rms)) >= _PRE_SWELL_MIN_RISE_DB
    )


def _has_vibrato_candidate(notes: list[RawNote]) -> bool:
    """Fast structural pre-check for whether any vibrato sustain chain could exist."""
    n = len(notes)
    if n < _VIBRATO_MIN_NOTES:
        return False

    for i in range(n - _VIBRATO_MIN_NOTES + 1):
        min_p = notes[i].pitch
        max_p = notes[i].pitch
        chain_start = notes[i].start_sec
        chain_end = notes[i].end_sec
        chain_indices = {i}
        pitch_changes = 0
        prev = notes[i]

        for j in range(i + 1, n):
            curr = notes[j]
            new_min = min(min_p, curr.pitch)
            new_max = max(max_p, curr.pitch)
            if new_max - new_min > 1:
                break

            gap = curr.start_sec - prev.end_sec
            if gap < _VIBRATO_MIN_GAP_SEC or gap > _VIBRATO_MAX_GAP_SEC:
                break

            if curr.pitch != prev.pitch:
                pitch_changes += 1
            min_p = new_min
            max_p = new_max
            chain_end = max(chain_end, curr.end_sec)
            chain_indices.add(j)
            prev = curr

            if (
                len(chain_indices) >= _VIBRATO_MIN_NOTES
                and (max_p - min_p) == 1
                and pitch_changes >= _VIBRATO_MIN_PITCH_CHANGES
                and not _has_concurrent_other(notes, chain_indices, i, chain_start, chain_end)
            ):
                return True

    return False


def _merge_vibrato_sustain(
    notes: list[RawNote],
    audio: np.ndarray,
    sr: int,
    *,
    max_rise_db: float,
    max_dip_rise_db: float,
    max_flux_ratio: float,
    min_flux_abs: float,
) -> list[RawNote]:
    """Merge contiguous +-1 semitone vibrato chains that lack audio attack evidence."""
    n = len(notes)
    if n < _VIBRATO_MIN_NOTES:
        return list(notes)

    merged: list[RawNote] = []
    i = 0
    while i < n:
        run: list[RawNote] = [notes[i]]
        chain_indices: set[int] = {i}
        min_p = notes[i].pitch
        max_p = notes[i].pitch
        chain_start = notes[i].start_sec
        chain_end = notes[i].end_sec

        j = i + 1
        while j < n:
            prev = run[-1]
            curr = notes[j]

            new_min = min(min_p, curr.pitch)
            new_max = max(max_p, curr.pitch)
            if new_max - new_min > 1:
                break

            gap = curr.start_sec - prev.end_sec
            if gap < _VIBRATO_MIN_GAP_SEC or gap > _VIBRATO_MAX_GAP_SEC:
                break

            t_boundary = curr.start_sec
            if _has_energy_attack(
                audio,
                sr,
                t_boundary,
                prev.start_sec,
                curr.end_sec,
                max_rise_db=max_rise_db,
                max_dip_rise_db=max_dip_rise_db,
            ) or _has_spectral_flux_spike(
                audio,
                sr,
                t_boundary,
                prev.start_sec,
                curr.end_sec,
                max_flux_ratio=max_flux_ratio,
                min_flux_abs=min_flux_abs,
            ):
                break

            run.append(curr)
            chain_indices.add(j)
            min_p = new_min
            max_p = new_max
            chain_end = max(chain_end, curr.end_sec)
            j += 1

        pitch_changes = sum(1 for a, b in zip(run, run[1:]) if a.pitch != b.pitch)
        if (
            len(run) >= _VIBRATO_MIN_NOTES
            and (max_p - min_p) == 1
            and pitch_changes >= _VIBRATO_MIN_PITCH_CHANGES
            and not _has_concurrent_other(notes, chain_indices, i, chain_start, chain_end)
            and _envelope_is_non_rising(
                audio,
                sr,
                chain_start,
                chain_end,
                max_rise_db=_VIBRATO_MAX_ENVELOPE_RISE_DB,
            )
        ):
            merged.append(
                RawNote(
                    pitch=run[0].pitch,
                    start_sec=run[0].start_sec,
                    end_sec=chain_end,
                    confidence=max(note.confidence for note in run),
                )
            )
            i = j
        else:
            merged.append(notes[i])
            i += 1

    return merged


def _is_slide_out_anchor(notes: list[RawNote], idx: int) -> bool:
    """Return True if notes[idx] ends a monophonic same-pitch sustain >= 0.45s."""
    cur = notes[idx]
    sustain_start = cur.start_sec
    k = idx - 1
    while (
        k >= 0
        and notes[k].pitch == cur.pitch
        and (notes[k + 1].start_sec - notes[k].end_sec) <= _SLIDE_OUT_SAME_PITCH_MAX_GAP_SEC
    ):
        sustain_start = notes[k].start_sec
        k -= 1

    if cur.end_sec - sustain_start < _SLIDE_OUT_MIN_SUSTAIN_SEC:
        return False

    body_start = sustain_start + _SLIDE_OUT_BODY_START_PAD_SEC
    body_end = cur.end_sec - _SLIDE_OUT_BODY_END_PAD_SEC
    for j, other in enumerate(notes):
        if j == idx or other.pitch == cur.pitch:
            continue
        if other.start_sec < body_end and other.end_sec > body_start:
            return False

    return True


def _has_slide_out_candidate(notes: list[RawNote]) -> bool:
    """Fast structural pre-check for whether any descending slide-out tail could exist."""
    n = len(notes)
    if n < 2:
        return False

    for i in range(n - 1):
        if not _is_slide_out_anchor(notes, i):
            continue
        cur = notes[i]
        nxt = notes[i + 1]
        dp = nxt.pitch - cur.pitch
        gap = nxt.start_sec - cur.end_sec
        if (
            -2 <= dp <= -1
            and _SLIDE_OUT_MIN_OVERLAP_GAP_SEC <= gap <= _SLIDE_OUT_FIRST_MAX_GAP_SEC
            and nxt.duration_sec <= _SLIDE_OUT_FIRST_MAX_DUR_SEC
        ):
            return True

    return False


def _drop_slide_out_tails(
    notes: list[RawNote],
    audio: np.ndarray,
    sr: int,
    *,
    max_flux_ratio: float,
    min_flux_abs: float,
) -> list[RawNote]:
    """Drop overlapping descending no-flux slide-out tail artifacts after sustained monophonic notes."""
    n = len(notes)
    if n < 2:
        return list(notes)

    kept: list[RawNote] = []
    i = 0
    while i < n:
        cur = notes[i]
        kept.append(cur)

        if not _is_slide_out_anchor(notes, i):
            i += 1
            continue

        j = i + 1
        prev = cur
        dropped: list[RawNote] = []
        while j < n:
            nxt = notes[j]
            dp = nxt.pitch - prev.pitch
            gap = nxt.start_sec - prev.end_sec
            max_gap = _SLIDE_OUT_FIRST_MAX_GAP_SEC if not dropped else _SLIDE_OUT_CHAIN_MAX_GAP_SEC
            max_dur = _SLIDE_OUT_FIRST_MAX_DUR_SEC if not dropped else _SLIDE_OUT_CHAIN_MAX_DUR_SEC
            if (
                -2 <= dp <= -1
                and _SLIDE_OUT_MIN_OVERLAP_GAP_SEC <= gap <= max_gap
                and nxt.duration_sec <= max_dur
                and not _has_spectral_flux_spike(
                    audio,
                    sr,
                    nxt.start_sec,
                    prev.start_sec,
                    nxt.end_sec,
                    max_flux_ratio=max_flux_ratio,
                    min_flux_abs=min_flux_abs,
                )
            ):
                dropped.append(nxt)
                prev = nxt
                j += 1
            else:
                break

        if dropped and (
            j == n
            or (notes[j].start_sec - dropped[-1].end_sec) >= _SLIDE_OUT_END_REST_SEC
            or abs(notes[j].pitch - dropped[-1].pitch) >= _SLIDE_OUT_END_JUMP_SEMITONES
        ):
            i = j
        else:
            i += 1

    return kept


def filter_sustain(
    notes: list[RawNote],
    audio_path: Path,
    *,
    max_gap_sec: float = 0.020,
    min_prev_duration_sec: float = 0.200,
    max_rise_db: float = 3.0,
    max_dip_rise_db: float = 5.0,
    max_flux_ratio: float = 2.5,
    min_flux_abs: float = 1.5,
    max_phase_error_rad: float = 1.0,
) -> list[RawNote]:
    """Conservatively merge immediately adjacent same-pitch sustain fragments using audio evidence.

    Two immediately adjacent notes `(prev, curr)` in chronological order are only
    considered for merging when:
    - They have the same pitch.
    - `0.0 <= curr.start_sec - prev.end_sec <= max_gap_sec`.
    - Either `prev` has already sustained at least `min_prev_duration_sec`
      (including prior merges), or both `prev` and `curr` are shorter than
      `min_prev_duration_sec` while their combined sounding duration
      `(prev.end_sec - prev.start_sec) + (curr.end_sec - curr.start_sec)` is at
      least `min_prev_duration_sec`.
    - No other note overlaps `[prev.start_sec, max(prev.end_sec, curr.end_sec)]`.

    Candidate pairs are merged only when all three CPU DSP checks find no attack
    at `curr.start_sec` (RMS envelope, positive log-spectral flux, and fundamental
    phase continuity). For the short-pair case where both notes are shorter than
    `min_prev_duration_sec`, the phase error threshold is tightened to
    `min(0.4, max_phase_error_rad)`. Weak/missing evidence or audio I/O errors
    preserve the notes.

    Input notes are never mutated. Returns a new list sorted by `(start_sec, pitch)`.
    """
    if not notes:
        return []

    ordered = sorted(
        (
            RawNote(
                pitch=n.pitch,
                start_sec=n.start_sec,
                end_sec=n.end_sec,
                confidence=n.confidence,
            )
            for n in notes
        ),
        key=lambda n: (n.start_sec, n.pitch),
    )

    has_same_pitch_candidate = any(
        _is_merge_candidate(
            ordered,
            ordered[i - 1],
            {i - 1},
            ordered[i],
            i,
            max_gap_sec=max_gap_sec,
            min_prev_duration_sec=min_prev_duration_sec,
        )
        for i in range(1, len(ordered))
    )
    has_short_chain_candidate = _has_short_chain_candidate(
        ordered,
        max_gap_sec=max_gap_sec,
        min_prev_duration_sec=min_prev_duration_sec,
    )
    has_vibrato_candidate = _has_vibrato_candidate(ordered)
    has_slide_out_candidate = _has_slide_out_candidate(ordered)
    if (
        not has_same_pitch_candidate
        and not has_short_chain_candidate
        and not has_vibrato_candidate
        and not has_slide_out_candidate
    ):
        return ordered

    try:
        audio, sr = _load_mono_audio(Path(audio_path))
    except (OSError, RuntimeError, ValueError, sf.SoundFileError):
        return ordered

    if len(audio) == 0 or sr <= 0:
        return ordered

    kept: list[RawNote] = [ordered[0]]
    kept_indices: list[set[int]] = [{0}]

    for curr_idx in range(1, len(ordered)):
        curr = ordered[curr_idx]
        prev = kept[-1]
        prev_indices = kept_indices[-1]

        if not _is_merge_candidate(
            ordered,
            prev,
            prev_indices,
            curr,
            curr_idx,
            max_gap_sec=max_gap_sec,
            min_prev_duration_sec=min_prev_duration_sec,
        ):
            kept.append(curr)
            kept_indices.append({curr_idx})
            continue

        t_boundary = curr.start_sec
        effective_max_phase_error_rad = (
            min(_SHORT_PAIR_MAX_PHASE_ERROR_RAD, max_phase_error_rad)
            if (prev.end_sec - prev.start_sec) < min_prev_duration_sec
            else max_phase_error_rad
        )
        has_attack = (
            _has_energy_attack(
                audio,
                sr,
                t_boundary,
                prev.start_sec,
                curr.end_sec,
                max_rise_db=max_rise_db,
                max_dip_rise_db=max_dip_rise_db,
            )
            or _has_spectral_flux_spike(
                audio,
                sr,
                t_boundary,
                prev.start_sec,
                curr.end_sec,
                max_flux_ratio=max_flux_ratio,
                min_flux_abs=min_flux_abs,
            )
            or _has_phase_discontinuity(
                audio,
                sr,
                curr.pitch,
                t_boundary,
                max_phase_error_rad=effective_max_phase_error_rad,
            )
        )

        if not has_attack:
            kept[-1] = replace(
                prev,
                end_sec=max(prev.end_sec, curr.end_sec),
                confidence=max(prev.confidence, curr.confidence),
            )
            prev_indices.add(curr_idx)
        elif (
            prev_indices == {0}
            and (prev.end_sec - prev.start_sec) >= min_prev_duration_sec
            and _is_leading_pre_swell(audio, sr, prev, curr)
        ):
            kept[-1] = curr
            kept_indices[-1] = {curr_idx}
        else:
            kept.append(curr)
            kept_indices.append({curr_idx})

    after_short_chains = _merge_short_same_pitch_chains(
        kept,
        audio,
        sr,
        max_gap_sec=max_gap_sec,
        min_prev_duration_sec=min_prev_duration_sec,
        max_rise_db=max_rise_db,
        max_dip_rise_db=max_dip_rise_db,
        max_flux_ratio=max_flux_ratio,
        min_flux_abs=min_flux_abs,
        max_phase_error_rad=max_phase_error_rad,
    )
    after_vibrato = _merge_vibrato_sustain(
        after_short_chains,
        audio,
        sr,
        max_rise_db=max_rise_db,
        max_dip_rise_db=max_dip_rise_db,
        max_flux_ratio=max_flux_ratio,
        min_flux_abs=min_flux_abs,
    )
    return _drop_slide_out_tails(
        after_vibrato,
        audio,
        sr,
        max_flux_ratio=max_flux_ratio,
        min_flux_abs=min_flux_abs,
    )
