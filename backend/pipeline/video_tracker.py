from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from typing import Any

import numpy as np
from scipy.signal import correlate, find_peaks
import soundfile as sf


def _import_cv2_and_mp():
    """Import cv2 and mediapipe without triggering broken TF 2.15 + NumPy 2.x optional doc_controls."""
    import cv2

    prev_tf = sys.modules.get("tensorflow", _MISSING)
    if prev_tf is _MISSING:
        sys.modules["tensorflow"] = None  # type: ignore[assignment]
    try:
        import mediapipe as mp
    finally:
        if prev_tf is _MISSING:
            sys.modules.pop("tensorflow", None)
    return cv2, mp


_MISSING = object()
_INLAY_SINGLE_FRETS = (3, 5, 7, 9, 15, 17, 19, 21)
_INLAY_DOUBLE_FRET = 12
_FINGERTIP_IDS = (8, 12, 16, 20)  # index, middle, ring, pinky


@dataclass(slots=True)
class NeckGeometry:
    """Neck coordinate frame + 1D projective 12-TET fret mapping.

    `origin` (2,) is the reference point in image pixels, `u_axis` (2,) points from nut
    toward bridge (unit vector), `v_axis` (2,) points across neck from low-E to high-e
    (unit vector), `half_width` is half the neck width in pixels, and `proj` = (a, b, c)
    maps scale fraction `s = 1 - 2^(-f/12)` to coordinate `u = (a*s + b) / (c*s + 1)`.
    """

    origin: tuple[float, float]
    u_axis: tuple[float, float]
    v_axis: tuple[float, float]
    half_width: float
    proj: tuple[float, float, float]  # (a, b, c)
    u_min: float
    u_max: float
    confidence: float

    def fret_to_u(self, fret: float) -> float:
        s = 1.0 - (2.0 ** (-fret / 12.0))
        a, b, c = self.proj
        return (a * s + b) / max(1e-6, c * s + 1.0)

    def u_to_fret(self, u: float) -> float | None:
        a, b, c = self.proj
        denom = a - c * u
        if abs(denom) < 1e-6:
            return None
        s = (u - b) / denom
        if s <= -0.08 or s >= 0.96:
            return None
        if s <= 0.0:
            return 0.0
        return float(-12.0 * math.log2(1.0 - s))

    def uv_to_xy(self, u: float, v: float) -> tuple[float, float]:
        ox, oy = self.origin
        ux, uy = self.u_axis
        vx, vy = self.v_axis
        return (ox + u * ux + v * vx, oy + u * uy + v * vy)

    def xy_to_uv(self, x: float, y: float) -> tuple[float, float]:
        dx = x - self.origin[0]
        dy = y - self.origin[1]
        u = dx * self.u_axis[0] + dy * self.u_axis[1]
        v = dx * self.v_axis[0] + dy * self.v_axis[1]
        return u, v


@dataclass(slots=True)
class HandBoxObservation:
    """Single-frame visual fretting-hand estimate in fretboard coordinates."""

    time_sec: float
    fret_low: float
    fret_high: float
    confidence: float
    geometry_conf: float
    hand_conf: float
    fingertips_fret: list[float]
    fingertips_string: list[float]


@dataclass(slots=True)
class VideoSidecar:
    video_path: str
    fps: float
    audio_offset_sec: float
    ref_frame_idx: int
    geometry_conf: float
    observations: list[HandBoxObservation]

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2)

    @classmethod
    def from_json(cls, raw: str) -> VideoSidecar:
        data = json.loads(raw)
        obs = [HandBoxObservation(**o) for o in data.get("observations", [])]
        return cls(
            video_path=str(data["video_path"]),
            fps=float(data["fps"]),
            audio_offset_sec=float(data.get("audio_offset_sec", 0.0)),
            ref_frame_idx=int(data.get("ref_frame_idx", 0)),
            geometry_conf=float(data.get("geometry_conf", 0.0)),
            observations=obs,
        )


def _is_title_card(gray: np.ndarray) -> bool:
    """Reject bright-white or flat intro/outro title cards."""
    white_frac = float(np.mean(gray > 235))
    return white_frac > 0.45 or float(np.std(gray)) < 18.0


def _fit_1d_projective(s_vals: np.ndarray, u_vals: np.ndarray) -> tuple[float, float, float] | None:
    """Fit u = (a*s + b) / (c*s + 1) by linear least squares on >= 3 correspondences."""
    if len(s_vals) < 3:
        return None
    # u*(c*s + 1) = a*s + b  =>  a*s + b - c*(s*u) = u
    A = np.column_stack([s_vals, np.ones_like(s_vals), -(s_vals * u_vals)])
    try:
        sol, _, _, _ = np.linalg.lstsq(A, u_vals, rcond=None)
    except np.linalg.LinAlgError:
        return None
    a, b, c = float(sol[0]), float(sol[1]), float(sol[2])
    if not (math.isfinite(a) and math.isfinite(b) and math.isfinite(c)):
        return None
    if abs(c) > 0.6:
        return None
    return (a, b, c)


def _detect_neck_strips(
    frame_bgr: np.ndarray,
    cv2: Any,
    *,
    max_candidates: int = 8,
) -> list[tuple[tuple[float, float], tuple[float, float], tuple[float, float], float, float, float]]:
    """Find candidate parallel neck strips across dominant LSD line angles."""
    h, w = frame_bgr.shape[:2]
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    if _is_title_card(gray):
        return []

    lsd = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
    lines, _, _, _ = lsd.detect(gray)
    if lines is None or len(lines) < 4:
        return []

    # Keep near-neck segments (angle within +-42 deg, length >= 30px so fret-to-fret upper rail/string segments survive)
    segs: list[tuple[float, float, float, float, float, float]] = []  # x1,y1,x2,y2,len,ang
    for raw_l in np.asarray(lines, dtype=np.float64).reshape(-1, 4):
        x1, y1, x2, y2 = [float(v) for v in raw_l]
        dx, dy = x2 - x1, y2 - y1
        length = math.hypot(dx, dy)
        if length < 30.0:
            continue
        if dx < 0:
            x1, y1, x2, y2 = x2, y2, x1, y1
            dx, dy = -dx, -dy
        ang = math.degrees(math.atan2(dy, dx))
        if abs(ang) > 42.0:
            continue
        # Reject top/bottom border artifacts
        ym = 0.5 * (y1 + y2)
        if ym < h * 0.12 or ym > h * 0.88:
            continue
        segs.append((x1, y1, x2, y2, length, ang))

    if len(segs) < 2:
        return []

    # Find dominant neck angles via length-weighted histogram (1-degree bins)
    bins = np.zeros(90, dtype=np.float64)
    for *_, length, ang in segs:
        b = int(round(ang + 45.0))
        if 0 <= b < 90:
            bins[b] += length
    smooth = np.convolve(bins, [0.25, 0.5, 0.25], mode="same")
    # Search top 6 angle peaks so a horizontal desk/monitor never crowds out a slanted guitar neck
    cand_angles: list[float] = []
    for peak_b in np.argsort(smooth)[::-1]:
        if smooth[peak_b] < 180.0:
            break
        ang_deg = float(peak_b - 45.0)
        if all(abs(ang_deg - prev) >= 5.0 for prev in cand_angles):
            cand_angles.append(ang_deg)
        if len(cand_angles) >= 6:
            break

    candidates: list[
        tuple[float, tuple[tuple[float, float], tuple[float, float], tuple[float, float], float, float, float]]
    ] = []

    for ang_deg in cand_angles:
        rad = math.radians(ang_deg)
        ux, uy = math.cos(rad), math.sin(rad)
        vx, vy = -uy, ux  # perpendicular (pointing roughly downward in image)

        aligned = [s for s in segs if abs(s[5] - ang_deg) <= 4.0]
        if len(aligned) < 2:
            continue

        # Project segment midpoints onto v-axis (perpendicular to neck) and u-axis (along neck)
        proj_segs: list[tuple[float, float, float, float]] = []  # v, u1, u2, length
        for x1, y1, x2, y2, length, _ in aligned:
            u1 = x1 * ux + y1 * uy
            u2 = x2 * ux + y2 * uy
            v = 0.5 * ((x1 * vx + y1 * vy) + (x2 * vx + y2 * vy))
            proj_segs.append((v, min(u1, u2), max(u1, u2), length))

        # Cluster v positions into candidate rails (within 9px)
        proj_segs.sort(key=lambda t: t[0])
        rails: list[tuple[float, float, float, float]] = []  # v_mean, u_lo, u_hi, total_len
        for v, u1, u2, length in proj_segs:
            if rails and abs(v - rails[-1][0]) <= 9.0:
                rv, ru1, ru2, rlen = rails[-1]
                nlen = rlen + length
                rails[-1] = ((rv * rlen + v * length) / nlen, min(ru1, u1), max(ru2, u2), nlen)
            else:
                rails.append((v, u1, u2, length))

        angle_cands: list[
            tuple[float, tuple[tuple[float, float], tuple[float, float], tuple[float, float], float, float, float]]
        ] = []

        # Score parallel rail pairs with guitar-neck width (28..95 px) and interior fret-wire energy
        for i in range(len(rails)):
            for j in range(i + 1, len(rails)):
                v1, u1a, u1b, l1 = rails[i]
                v2, u2a, u2b, l2 = rails[j]
                width = abs(v2 - v1)
                if not (28.0 <= width <= 95.0):
                    continue
                ov_lo = max(u1a, u2a)
                ov_hi = min(u1b, u2b)
                span = max(u1b, u2b) - min(u1a, u2a)
                if (ov_hi - ov_lo) < 80.0 or span < 260.0:
                    continue

                v_mid = 0.5 * (v1 + v2)
                u_lo = min(u1a, u2a)
                u_hi = max(u1b, u2b)
                strip_w = int(round(u_hi - u_lo))
                strip_h = int(round(width))
                if strip_w < 250 or strip_h < 24:
                    continue

                v0 = v_mid - 0.5 * width
                M = np.array(
                    [[ux, uy, -u_lo], [vx, vy, -v0]],
                    dtype=np.float32,
                )
                strip = cv2.warpAffine(gray, M, (strip_w, strip_h), flags=cv2.INTER_LINEAR)
                gx = np.abs(cv2.Sobel(strip, cv2.CV_32F, 1, 0, ksize=3))
                y0, y1 = int(strip_h * 0.2), max(int(strip_h * 0.8), int(strip_h * 0.2) + 1)
                prof = gx[y0:y1, :].mean(axis=0)
                med_p = float(np.median(prof)) + 1e-3
                peaks, _ = find_peaks(prof, height=med_p * 1.45, distance=12, prominence=med_p * 0.45)
                if len(peaks) < 6:
                    continue

                darkness_bonus = 1.2 if float(np.median(strip[y0:y1, :])) < 120.0 else 0.7
                score = (len(peaks) * 35.0 + min(l1, l2) * 0.4 + (ov_hi - ov_lo) * 0.3) * darkness_bonus
                ox = u_lo * ux + v_mid * vx
                oy = u_lo * uy + v_mid * vy
                angle_cands.append((score, ((ox, oy), (ux, uy), (vx, vy), 0.5 * width, 0.0, float(strip_w))))

        angle_cands.sort(key=lambda item: item[0], reverse=True)
        candidates.extend(angle_cands[:2])

    candidates.sort(key=lambda item: item[0], reverse=True)
    return [c[1] for c in candidates[:max_candidates]]


def _detect_fret_wires_and_dots(
    frame_bgr: np.ndarray,
    origin: tuple[float, float],
    u_axis: tuple[float, float],
    v_axis: tuple[float, float],
    half_width: float,
    strip_w: int,
    cv2: Any,
) -> tuple[np.ndarray, list[tuple[float, float]], list[float], np.ndarray]:
    """Extract fret wire u-positions and single/double inlay dot u-positions on a rectified neck strip."""
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    strip_h = max(24, int(round(2.0 * half_width)))
    ox, oy = origin
    ux, uy = u_axis
    vx, vy = v_axis
    # Map image (x,y) -> (u, v + half_width)
    tx = -(ox * ux + oy * uy)
    ty = -(ox * vx + oy * vy) + half_width
    M = np.array([[ux, uy, tx], [vx, vy, ty]], dtype=np.float32)
    strip = cv2.warpAffine(gray, M, (strip_w, strip_h), flags=cv2.INTER_LINEAR)

    # 1. Fret wire peaks: combine bright thin vertical ridges (top-hat X) + vertical gradient magnitude
    y0, y1 = int(strip_h * 0.15), int(strip_h * 0.85)
    roi = strip[y0:y1, :].astype(np.float32)
    # 1D vertical column median suppresses skin/finger smudges and keeps crisp fret wires
    col_med = np.median(roi, axis=0)
    # High-pass along u to isolate thin bright fret wires
    kernel_w = 11
    bg = cv2.GaussianBlur(col_med.reshape(1, -1), (kernel_w, 1), 0).ravel()
    wire_resp = np.maximum(0.0, col_med - bg)
    # Also add vertical Sobel X energy for frets that are darker/specular on one side
    gx = np.abs(cv2.Sobel(roi, cv2.CV_32F, 1, 0, ksize=3))
    grad_prof = np.median(gx, axis=0)
    grad_prof = grad_prof / (float(np.percentile(grad_prof, 95)) + 1e-4)
    wire_norm = wire_resp / (float(np.percentile(wire_resp, 95)) + 1e-4)
    combined = 0.6 * wire_norm + 0.4 * grad_prof
    peaks, props = find_peaks(combined, height=0.22, distance=11, prominence=0.10)
    wire_u = peaks.astype(np.float64)

    # 2. Bright inlay dots (white circular blobs on dark fretboard)
    # Subtract local horizontal background so fret wires don't look like dots; require compact 2D blob
    blur_bg = cv2.GaussianBlur(strip, (21, 21), 0)
    diff = cv2.subtract(strip, blur_bg)
    # Suppress top/bottom 12% edges (binding / background)
    mask_h0, mask_h1 = int(strip_h * 0.14), int(strip_h * 0.86)
    dot_roi = np.zeros_like(diff)
    dot_roi[mask_h0:mask_h1, :] = diff[mask_h0:mask_h1, :]
    thresh_val = max(25.0, float(np.percentile(dot_roi[mask_h0:mask_h1, :], 98.5)))
    _, bw = cv2.threshold(dot_roi, thresh_val, 255, cv2.THRESH_BINARY)
    bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    num_lbl, _, stats, centroids = cv2.connectedComponentsWithStats(bw, connectivity=8)

    dots: list[tuple[float, float]] = []  # (u, v_norm in 0..1)
    for k in range(1, num_lbl):
        area = int(stats[k, cv2.CC_STAT_AREA])
        bw_w = int(stats[k, cv2.CC_STAT_WIDTH])
        bw_h = int(stats[k, cv2.CC_STAT_HEIGHT])
        if not (8 <= area <= 160):
            continue
        aspect = max(bw_w, bw_h) / max(1, min(bw_w, bw_h))
        if aspect > 2.2:
            continue
        cu, cv_y = float(centroids[k][0]), float(centroids[k][1])
        dots.append((cu, cv_y / float(strip_h)))

    # Group vertically aligned dot pairs -> double-dot (fret 12) candidates!
    double_dot_u: list[float] = []
    for a in range(len(dots)):
        for b in range(a + 1, len(dots)):
            ua, va = dots[a]
            ub, vb = dots[b]
            if abs(ua - ub) <= 6.0 and 0.22 <= abs(va - vb) <= 0.65:
                double_dot_u.append(0.5 * (ua + ub))

    return wire_u, dots, double_dot_u, strip


def _fit_fret_scale(
    wire_u: np.ndarray,
    dots: list[tuple[float, float]],
    double_dot_u: list[float],
    strip_w: int,
    strip: np.ndarray | None = None,
) -> tuple[bool, tuple[float, float, float], float, float] | None:
    """Fit 1D projective 12-TET scale u(f) = (a*s + b)/(c*s + 1) anchored on fret wires + inlay dots.

    Returns `(flip_u, proj, confidence, raw_score)` where `flip_u=True` means nut is on the RIGHT
    (high u) and bridge is on the LEFT (low u) — standard right-handed guitarist facing camera!
    """
    if len(wire_u) < 6:
        return None

    # Determine nut direction: frets get NARROWER toward the bridge!
    # Compare median wire spacing on left third vs right third of detected wires
    gaps = np.diff(wire_u)
    valid_gaps = gaps[(gaps >= 11.0) & (gaps <= 95.0)]
    if len(valid_gaps) < 4:
        return None

    single_dot_u = np.array([u for u, v in dots if 0.35 <= v <= 0.65], dtype=np.float64)
    best_fit = None
    best_score = -1.0

    # Test both orientations (flip_u=True: nut at high u, bridge at low u; flip_u=False: nut at low u)
    for flip_u in (True, False):
        w_u = (strip_w - wire_u)[::-1] if flip_u else wire_u.copy()
        s_dots = (strip_w - single_dot_u) if flip_u else single_dot_u.copy()
        d_dots = [strip_w - u for u in double_dot_u] if flip_u else list(double_dot_u)

        # Anchor candidate f=12 from double-dot (at f=11.5) or fallback sweep over wire pairs
        f12_candidates: list[float] = []
        for du in d_dots:
            # Find nearest wire right after du (fret 12 wire)
            after = w_u[w_u > du + 3.0]
            if len(after) > 0:
                f12_candidates.append(float(after[0]))

        # Also add fallback f=12 candidates from middle wires in case fret 12 dot is occluded
        if not f12_candidates:
            mid_wires = w_u[(w_u > strip_w * 0.25) & (w_u < strip_w * 0.85)]
            f12_candidates = [float(x) for x in mid_wires[::2]]

        for u12 in f12_candidates:
            # Estimate local fret-12 spacing from adjacent wires around u12
            idx12 = int(np.argmin(np.abs(w_u - u12)))
            local_steps: list[float] = []
            for d_idx in (-2, -1, 1, 2):
                k = idx12 + d_idx
                if 0 <= k < len(w_u) and k != idx12:
                    step = abs(w_u[k] - w_u[idx12]) / abs(d_idx)
                    if 12.0 <= step <= 55.0:
                        local_steps.append(step)
            if not local_steps:
                continue
            med_step12 = float(np.median(local_steps))
            # At f=12, ds/df = ln(2)/12 * 0.5 = 0.028881 => scale_L ~= step12 / 0.028881
            scale_est = med_step12 / (math.log(2.0) / 24.0)

            for mult in (0.90, 0.95, 1.0, 1.05, 1.10):
                L = scale_est * mult
                u0_est = u12 - 0.5 * L  # nut position in u
                # Match all frets 1..22 to nearest detected wire within 5.5px
                matched_s: list[float] = []
                matched_u: list[float] = []
                for f in range(1, 23):
                    sf = 1.0 - (2.0 ** (-f / 12.0))
                    uf_pred = u0_est + sf * L
                    if uf_pred < -5.0 or uf_pred > strip_w + 5.0:
                        continue
                    dists = np.abs(w_u - uf_pred)
                    mi = int(np.argmin(dists))
                    if dists[mi] <= 6.0:
                        matched_s.append(sf)
                        matched_u.append(float(w_u[mi]))

                if len(matched_s) < 6:
                    continue

                # Refine with 1D projective fit + 2nd-pass inlier match
                proj = _fit_1d_projective(np.array(matched_s), np.array(matched_u))
                if proj is None:
                    continue
                a, b, c = proj
                inlier_s: list[float] = []
                inlier_u: list[float] = []
                inlier_errs: list[float] = []
                for f in range(1, 23):
                    sf = 1.0 - (2.0 ** (-f / 12.0))
                    uf_pred = (a * sf + b) / max(1e-6, c * sf + 1.0)
                    if uf_pred < -5.0 or uf_pred > strip_w + 5.0:
                        continue
                    dists = np.abs(w_u - uf_pred)
                    mi = int(np.argmin(dists))
                    if dists[mi] <= 4.5:
                        inlier_s.append(sf)
                        inlier_u.append(float(w_u[mi]))
                        inlier_errs.append(float(dists[mi]))
                if len(inlier_s) < 7:
                    continue
                proj2 = _fit_1d_projective(np.array(inlier_s), np.array(inlier_u))
                if proj2 is None:
                    continue
                a, b, c = proj2

                # Validate single inlay dots at f - 0.5 for f in (3,5,7,9,15,17,19,21) and double-dot at 11.5
                dot_hits = 0
                if len(s_dots) > 0:
                    for df in _INLAY_SINGLE_FRETS:
                        sd = 1.0 - (2.0 ** (-(df - 0.5) / 12.0))
                        ud = (a * sd + b) / max(1e-6, c * sd + 1.0)
                        if float(np.min(np.abs(s_dots - ud))) <= 8.0:
                            dot_hits += 1
                dd_hit = 0
                if d_dots:
                    sd12 = 1.0 - (2.0 ** (-11.5 / 12.0))
                    ud12 = (a * sd12 + b) / max(1e-6, c * sd12 + 1.0)
                    if min(abs(du - ud12) for du in d_dots) <= 8.0:
                        dd_hit = 1

                # Also check fret spacing monotonicity (a > 0) and sub-2.8px average wire residual
                if a <= 150.0:
                    continue
                mean_err = float(np.mean(inlier_errs))
                if mean_err > 2.8:
                    continue

                # Check wire precision inside fitted [u(1), u(22)] span
                u1_fit = (a * (1.0 - 2.0 ** (-1.0 / 12.0)) + b) / max(1e-6, c * (1.0 - 2.0 ** (-1.0 / 12.0)) + 1.0)
                u22_fit = (a * (1.0 - 2.0 ** (-22.0 / 12.0)) + b) / max(1e-6, c * (1.0 - 2.0 ** (-22.0 / 12.0)) + 1.0)
                u_span_lo = max(0.0, min(u1_fit, u22_fit))
                u_span_hi = min(float(strip_w), max(u1_fit, u22_fit))
                wires_in_span = int(np.sum((w_u >= u_span_lo - 4.0) & (w_u <= u_span_hi + 4.0)))
                inlier_ratio = len(inlier_s) / max(1, wires_in_span)
                if inlier_ratio < 0.50:
                    continue

                # Penalize non-uniform background slices (e.g. horizontal desk + white pickguard + black shirt)
                uniformity_pen = 0.0
                if strip is not None and (u_span_hi - u_span_lo) >= 100.0:
                    sh = strip.shape[0]
                    sub_strip = strip[int(sh * 0.2) : max(int(sh * 0.8), int(sh * 0.2) + 1), :]
                    if flip_u:
                        sub_strip = sub_strip[:, ::-1]
                    x0 = max(0, int(round(u_span_lo)))
                    x1 = min(sub_strip.shape[1], int(round(u_span_hi)))
                    if x1 - x0 >= 80:
                        col_med_span = np.median(sub_strip[:, x0:x1], axis=0)
                        col_iqr = float(np.percentile(col_med_span, 80) - np.percentile(col_med_span, 20))
                        uniformity_pen = max(0.0, col_iqr - 55.0) * 0.35

                score = (
                    len(inlier_s) * 2.2
                    + dot_hits * 4.0
                    + dd_hit * 9.0
                    + inlier_ratio * 8.0
                    - mean_err * 2.5
                    - uniformity_pen
                )
                if score > best_score:
                    best_score = score
                    conf = min(
                        1.0,
                        max(
                            0.0,
                            (len(inlier_s) / 14.0) * 0.55
                            + (dot_hits / 6.0) * 0.25
                            + dd_hit * 0.15
                            + (inlier_ratio * 0.05)
                            - (uniformity_pen / 60.0),
                        ),
                    )
                    best_fit = (flip_u, proj2, conf, score)

    return best_fit


def detect_fretboard_geometry(frame_bgr: np.ndarray) -> NeckGeometry | None:
    """Detect neck rails, fret wires, and 12-TET projective fret mapping on a single BGR frame."""
    cv2, _ = _import_cv2_and_mp()
    strips = _detect_neck_strips(frame_bgr, cv2)
    if not strips:
        return None

    best_geom: NeckGeometry | None = None
    best_raw_score = -1e9
    for origin, u_axis, v_axis, half_width, u_min, u_max in strips:
        strip_w = int(round(u_max - u_min))
        wire_u, dots, double_dot_u, strip = _detect_fret_wires_and_dots(
            frame_bgr, origin, u_axis, v_axis, half_width, strip_w, cv2
        )
        fit = _fit_fret_scale(wire_u, dots, double_dot_u, strip_w, strip=strip)
        if fit is None:
            continue
        flip_u, proj, conf, raw_score = fit
        if raw_score <= best_raw_score:
            continue
        best_raw_score = raw_score
        if flip_u:
            new_origin = (
                origin[0] + strip_w * u_axis[0],
                origin[1] + strip_w * u_axis[1],
            )
            new_u_axis = (-u_axis[0], -u_axis[1])
            best_geom = NeckGeometry(
                origin=new_origin,
                u_axis=new_u_axis,
                v_axis=v_axis,
                half_width=half_width,
                proj=proj,
                u_min=0.0,
                u_max=float(strip_w),
                confidence=conf,
            )
        else:
            best_geom = NeckGeometry(
                origin=origin,
                u_axis=u_axis,
                v_axis=v_axis,
                half_width=half_width,
                proj=proj,
                u_min=0.0,
                u_max=float(strip_w),
                confidence=conf,
            )
    return best_geom


def estimate_audio_offset_sec(video_path: Path, ref_audio_path: Path) -> float:
    """Cross-correlate embedded video audio against `ref_audio_path` to find video_time - ref_time."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return 0.0
    sr = 8000
    with tempfile.TemporaryDirectory(prefix="vid_sync_") as tmp:
        v_wav = Path(tmp) / "v.wav"
        r_wav = Path(tmp) / "r.wav"
        for src, dst in ((video_path, v_wav), (ref_audio_path, r_wav)):
            subprocess.run(
                [ffmpeg, "-y", "-i", str(src), "-vn", "-ac", "1", "-ar", str(sr), "-c:a", "pcm_s16le", str(dst)],
                capture_output=True,
                check=True,
            )
        vy, _ = sf.read(str(v_wav), dtype="float32")
        ry, _ = sf.read(str(r_wav), dtype="float32")

    hop = 160  # 20ms hop
    n_fft = 256
    if len(vy) < n_fft or len(ry) < n_fft:
        return 0.0

    def _spec_bands(y: np.ndarray) -> np.ndarray:
        n_frames = max(1, (len(y) - n_fft) // hop + 1)
        idx = np.arange(n_fft)[None, :] + np.arange(n_frames)[:, None] * hop
        idx = np.clip(idx, 0, len(y) - 1)
        win = np.hanning(n_fft).astype(np.float32)
        mag = np.abs(np.fft.rfft(y[idx] * win, axis=1))
        edges = np.unique(np.geomspace(3, mag.shape[1] - 1, 13).astype(int))
        bands = np.stack(
            [np.log1p(mag[:, edges[i] : edges[i + 1]].mean(axis=1)) for i in range(len(edges) - 1)],
            axis=1,
        )
        bands -= bands.mean(axis=0, keepdims=True)
        bands /= bands.std(axis=0, keepdims=True) + 1e-6
        return bands

    bv = _spec_bands(vy)
    br = _spec_bands(ry)
    if len(bv) < 4 or len(br) < 4:
        return 0.0
    corr = np.zeros(len(bv) + len(br) - 1, dtype=np.float64)
    for k in range(bv.shape[1]):
        corr += correlate(bv[:, k], br[:, k], mode="full")
    if float(np.max(corr)) <= 1e-6:
        return 0.0
    lag_frames = int(np.argmax(corr)) - (len(br) - 1)
    return float(lag_frames * hop / sr)


def _transform_geometry(geom: NeckGeometry, M_2x3: np.ndarray) -> NeckGeometry:
    """Apply a 2x3 image-space affine transform to NeckGeometry."""
    ox, oy = geom.origin
    nx = float(M_2x3[0, 0] * ox + M_2x3[0, 1] * oy + M_2x3[0, 2])
    ny = float(M_2x3[1, 0] * ox + M_2x3[1, 1] * oy + M_2x3[1, 2])
    ux, uy = geom.u_axis
    nux = float(M_2x3[0, 0] * ux + M_2x3[0, 1] * uy)
    nuy = float(M_2x3[1, 0] * ux + M_2x3[1, 1] * uy)
    ulen = max(1e-6, math.hypot(nux, nuy))
    vx, vy = geom.v_axis
    nvx = float(M_2x3[0, 0] * vx + M_2x3[0, 1] * vy)
    nvy = float(M_2x3[1, 0] * vx + M_2x3[1, 1] * vy)
    vlen = max(1e-6, math.hypot(nvx, nvy))
    return NeckGeometry(
        origin=(nx, ny),
        u_axis=(nux / ulen, nuy / ulen),
        v_axis=(nvx / vlen, nvy / vlen),
        half_width=geom.half_width * vlen,
        proj=(geom.proj[0] * ulen, geom.proj[1] * ulen, geom.proj[2]),
        u_min=geom.u_min * ulen,
        u_max=geom.u_max * ulen,
        confidence=geom.confidence,
    )


def _geometry_consistent(cand: NeckGeometry, ref: NeckGeometry, *, max_ang_deg: float = 6.0, max_f12_px: float = 28.0) -> bool:
    """Reject sudden re-detection jumps (desk locks, scale slips, or fret-index slips)."""
    dot = cand.u_axis[0] * ref.u_axis[0] + cand.u_axis[1] * ref.u_axis[1]
    dot = max(-1.0, min(1.0, dot))
    ang_diff = math.degrees(math.acos(dot))
    if ang_diff > max_ang_deg:
        return False
    for anchor_fret in (5.0, 12.0):
        c_pt = cand.uv_to_xy(cand.fret_to_u(anchor_fret), 0.0)
        r_pt = ref.uv_to_xy(ref.fret_to_u(anchor_fret), 0.0)
        if math.hypot(c_pt[0] - r_pt[0], c_pt[1] - r_pt[1]) > max_f12_px:
            return False
    return True


def _sample_neck_track_points(geom: NeckGeometry, gray: np.ndarray, cv2: Any) -> np.ndarray:
    """Generate Shi-Tomasi corners along the neck region for Lucas-Kanade optical flow."""
    h, w = gray.shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    # Draw neck polygon slightly padded
    pad_v = geom.half_width * 1.35
    pts = np.array(
        [
            geom.uv_to_xy(geom.u_min, -pad_v),
            geom.uv_to_xy(geom.u_max, -pad_v),
            geom.uv_to_xy(geom.u_max, pad_v),
            geom.uv_to_xy(geom.u_min, pad_v),
        ],
        dtype=np.int32,
    )
    cv2.fillConvexPoly(mask, pts, 255)
    corners = cv2.goodFeaturesToTrack(gray, maxCorners=80, qualityLevel=0.05, minDistance=12, mask=mask)
    if corners is None:
        return np.empty((0, 1, 2), dtype=np.float32)
    return corners.astype(np.float32)


def draw_debug_overlay(
    frame_bgr: np.ndarray,
    geom: NeckGeometry,
    obs: HandBoxObservation | None,
    hand_xy: list[tuple[float, float]] | None = None,
) -> np.ndarray:
    """Draw detected neck rails, fret lines 0..22, fingertips, and [L, H] hand-box."""
    cv2, _ = _import_cv2_and_mp()
    vis = frame_bgr.copy()
    hw = geom.half_width

    # Draw rails
    for sign in (-1.0, 1.0):
        p0 = tuple(int(round(x)) for x in geom.uv_to_xy(geom.u_min, sign * hw))
        p1 = tuple(int(round(x)) for x in geom.uv_to_xy(geom.u_max, sign * hw))
        cv2.line(vis, p0, p1, (0, 220, 255), 2)

    # Draw frets 0..22
    for f in range(0, 23):
        uf = geom.fret_to_u(float(f))
        if uf < geom.u_min - 20 or uf > geom.u_max + 20:
            continue
        p0 = tuple(int(round(x)) for x in geom.uv_to_xy(uf, -hw))
        p1 = tuple(int(round(x)) for x in geom.uv_to_xy(uf, hw))
        color = (0, 255, 120) if f in (0, 5, 7, 12, 15, 17) else (220, 220, 80)
        cv2.line(vis, p0, p1, color, 2 if f == 12 else 1)
        if f in (0, 3, 5, 7, 9, 12, 15, 17, 19, 22):
            lbl_pt = tuple(int(round(x)) for x in geom.uv_to_xy(uf, -hw - 10))
            cv2.putText(vis, str(f), lbl_pt, cv2.FONT_HERSHEY_SIMPLEX, 0.48, color, 1, cv2.LINE_AA)

    if hand_xy:
        for cx, cy in hand_xy:
            cv2.circle(vis, (int(round(cx)), int(round(cy))), 6, (255, 60, 255), -1)

    if obs is not None:
        # Highlight [fret_low, fret_high] box on fretboard
        u_lo = geom.fret_to_u(max(0.0, obs.fret_low - 0.5))
        u_hi = geom.fret_to_u(min(23.0, obs.fret_high + 0.5))
        poly = np.array(
            [
                geom.uv_to_xy(u_lo, -hw * 1.15),
                geom.uv_to_xy(u_hi, -hw * 1.15),
                geom.uv_to_xy(u_hi, hw * 1.15),
                geom.uv_to_xy(u_lo, hw * 1.15),
            ],
            dtype=np.int32,
        )
        cv2.polylines(vis, [poly], True, (255, 100, 0), 3)
        cv2.putText(
            vis,
            f"t={obs.time_sec:.2f}s box=[{obs.fret_low:.1f}, {obs.fret_high:.1f}] q={obs.confidence:.2f} (g={obs.geometry_conf:.2f}, h={obs.hand_conf:.2f})",
            (20, 36),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (0, 255, 255),
            2,
            cv2.LINE_AA,
        )
    return vis


def track_video_fretboard(
    video_path: Path,
    *,
    ref_audio_path: Path | None = None,
    hand_model_path: Path | None = None,
    overlay_dir: Path | None = None,
    overlay_times_sec: tuple[float, ...] = (),
) -> VideoSidecar:
    """Extract per-frame fretboard geometry and fretting-hand [L, H] boxes on CPU."""
    cv2, mp = _import_cv2_and_mp()
    model_path = hand_model_path or (Path(__file__).resolve().parent.parent / "models" / "hand_landmarker.task")
    if not model_path.is_file():
        raise FileNotFoundError(f"Missing MediaPipe hand_landmarker.task at {model_path}")

    audio_offset_sec = (
        estimate_audio_offset_sec(video_path, ref_audio_path)
        if ref_audio_path is not None and ref_audio_path.is_file()
        else 0.0
    )

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)

    # Pass 1: Sample at ~4 fps and pick the highest-confidence frame inside the consensus neck-angle cluster
    sample_step = max(1, int(round(fps / 4.0)))
    sampled_geoms: list[tuple[int, NeckGeometry, np.ndarray, float]] = []

    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % sample_step == 0:
            geom = detect_fretboard_geometry(frame)
            if geom is not None and geom.confidence >= 0.45:
                ang = math.degrees(math.atan2(geom.u_axis[1], geom.u_axis[0]))
                sampled_geoms.append((idx, geom, cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), ang))
        idx += 1

    best_geom: NeckGeometry | None = None
    best_ref_idx = 0
    best_ref_gray: np.ndarray | None = None
    if sampled_geoms:
        # Find the consensus angle cluster (within +-8 deg) with highest total confidence
        best_cluster_w = -1.0
        best_center_ang = sampled_geoms[0][3]
        for _, _, _, a0 in sampled_geoms:
            w_sum = sum(
                g.confidence
                for _, g, _, a in sampled_geoms
                if abs(((a - a0 + 180.0) % 360.0) - 180.0) <= 8.0
            )
            if w_sum > best_cluster_w:
                best_cluster_w = w_sum
                best_center_ang = a0
        in_cluster = [
            item
            for item in sampled_geoms
            if abs(((item[3] - best_center_ang + 180.0) % 360.0) - 180.0) <= 8.0
        ]
        best_ref_idx, best_geom, best_ref_gray, _ = max(in_cluster, key=lambda x: x[1].confidence)

    if best_geom is None or best_ref_gray is None:
        cap.release()
        return VideoSidecar(
            video_path=str(video_path),
            fps=fps,
            audio_offset_sec=audio_offset_sec,
            ref_frame_idx=0,
            geometry_conf=0.0,
            observations=[],
        )

    # Pass 2: Track neck across all frames + run MediaPipe HandLandmarker (CPU, 2 hands, VIDEO mode)
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.35,
        min_hand_presence_confidence=0.35,
        min_tracking_confidence=0.35,
    )
    landmarker = mp.tasks.vision.HandLandmarker.create_from_options(options)

    observations: list[HandBoxObservation] = []
    prev_gray: np.ndarray | None = None
    cur_geom = best_geom
    cur_pts = _sample_neck_track_points(best_geom, best_ref_gray, cv2)
    lost_ms = 0.0
    prev_center: float | None = None

    # Pre-target overlay frames (in audio time!)
    pending_overlays = {round(t, 2): False for t in overlay_times_sec}
    if overlay_dir is not None:
        overlay_dir.mkdir(parents=True, exist_ok=True)

    f_idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            t_vid = f_idx / fps
            t_aud = t_vid - audio_offset_sec
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            if _is_title_card(gray):
                prev_gray = None
                f_idx += 1
                continue

            # Update neck geometry via LK optical flow from previous playing frame
            if prev_gray is None:
                # Re-anchor on first playing frame after title card
                re_g = detect_fretboard_geometry(frame)
                if re_g is not None and re_g.confidence >= 0.45 and _geometry_consistent(re_g, best_geom):
                    cur_geom = re_g
                    lost_ms = 0.0
                else:
                    cur_geom = best_geom
                cur_pts = _sample_neck_track_points(cur_geom, gray, cv2)
                prev_gray = gray
            else:
                if len(cur_pts) < 12:
                    cur_pts = _sample_neck_track_points(cur_geom, prev_gray, cv2)
                if len(cur_pts) >= 6:
                    nxt_pts, st, _ = cv2.calcOpticalFlowPyrLK(prev_gray, gray, cur_pts, None)
                    good_old = cur_pts[st.ravel() == 1]
                    good_new = nxt_pts[st.ravel() == 1]
                    if len(good_old) >= 6:
                        M, inliers = cv2.estimateAffinePartial2D(
                            good_old, good_new, method=cv2.RANSAC, ransacReprojThreshold=3.0
                        )
                        if M is not None and inliers is not None and int(np.sum(inliers)) >= 5:
                            # Reject absurd jumps (>25px/frame)
                            shift = math.hypot(float(M[0, 2]), float(M[1, 2]))
                            if shift < 25.0:
                                cur_geom = _transform_geometry(cur_geom, M)
                                cur_pts = good_new[inliers.ravel() == 1].reshape(-1, 1, 2)
                                lost_ms = 0.0
                            else:
                                lost_ms += 1000.0 / fps
                        else:
                            lost_ms += 1000.0 / fps
                    else:
                        lost_ms += 1000.0 / fps
                else:
                    lost_ms += 1000.0 / fps

                # Periodic re-detection every 1.0s to prevent LK drift (never downgrade a high-conf tracked neck!)
                if f_idx % max(1, int(round(fps))) == 0 or lost_ms >= 200.0:
                    re_g = detect_fretboard_geometry(frame)
                    if re_g is not None:
                        min_re_conf = 0.55 if lost_ms >= 200.0 else max(0.75, cur_geom.confidence - 0.05)
                        max_px = 28.0 if lost_ms >= 200.0 else 15.0
                        if re_g.confidence >= min_re_conf and _geometry_consistent(
                            re_g, cur_geom, max_f12_px=max_px
                        ):
                            cur_geom = re_g
                            cur_pts = _sample_neck_track_points(cur_geom, gray, cv2)
                            lost_ms = 0.0
                prev_gray = gray

            geom_conf = cur_geom.confidence * max(0.0, 1.0 - lost_ms / 250.0)

            # Detect hands with MediaPipe (VIDEO mode requires strictly increasing timestamp_ms)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            res = landmarker.detect_for_video(mp_img, max(1, int(round(t_vid * 1000.0))))

            best_obs: HandBoxObservation | None = None
            best_hand_xy: list[tuple[float, float]] = []
            h_img, w_img = frame.shape[:2]

            if res.hand_landmarks and geom_conf > 0.0:
                best_hand_score = -1.0
                for h_i, lms in enumerate(res.hand_landmarks):
                    tip_xy = [(lms[tid].x * w_img, lms[tid].y * h_img) for tid in _FINGERTIP_IDS]
                    frets_valid: list[float] = []
                    strings_valid: list[float] = []
                    on_neck_count = 0
                    for tx, ty in tip_xy:
                        u, v = cur_geom.xy_to_uv(tx, ty)
                        v_norm = (v / max(1.0, 2.0 * cur_geom.half_width)) + 0.5  # 0=lowE, 1=highE
                        f_val = cur_geom.u_to_fret(u)
                        if f_val is not None and -0.5 <= f_val <= 24.5 and -0.8 <= v_norm <= 1.8:
                            on_neck_count += 1
                            frets_valid.append(max(0.0, min(24.0, f_val)))
                            # String 6=lowE (v_norm~0), String 1=highE (v_norm~1)
                            strings_valid.append(max(1.0, min(6.0, 6.0 - 5.0 * v_norm)))

                    if on_neck_count == 0:
                        continue

                    h_conf = float(res.handedness[h_i][0].score) if res.handedness and h_i < len(res.handedness) else 0.7
                    # Select hand with most fingertips overlapping neck (secondary: closer to nut than bridge)
                    mean_f = float(np.mean(frets_valid))
                    # Picking hand sits past fret 22 (off neck) so on_neck_count cleanly picks fretting hand
                    hand_score = on_neck_count * 2.0 + h_conf - (0.05 * max(0.0, mean_f - 20.0))
                    if hand_score > best_hand_score:
                        best_hand_score = hand_score
                        f_lo = float(min(frets_valid))
                        f_hi = float(max(frets_valid))
                        # Clamp implausibly wide fingertip spread (>6 frets) around median
                        if (f_hi - f_lo) > 6.0:
                            med_f = float(np.median(frets_valid))
                            f_lo = max(0.0, med_f - 2.0)
                            f_hi = min(24.0, med_f + 2.0)
                        center = 0.5 * (f_lo + f_hi)
                        temp_cons = (
                            1.0
                            if prev_center is None
                            else max(0.3, 1.0 - max(0.0, abs(center - prev_center) - 3.5) / 10.0)
                        )
                        q = float(min(1.0, geom_conf * h_conf * temp_cons))
                        best_obs = HandBoxObservation(
                            time_sec=round(t_aud, 4),
                            fret_low=round(f_lo, 2),
                            fret_high=round(f_hi, 2),
                            confidence=round(q, 3),
                            geometry_conf=round(geom_conf, 3),
                            hand_conf=round(h_conf, 3),
                            fingertips_fret=[round(x, 2) for x in frets_valid],
                            fingertips_string=[round(x, 2) for x in strings_valid],
                        )
                        best_hand_xy = tip_xy

            if best_obs is not None:
                observations.append(best_obs)
                prev_center = 0.5 * (best_obs.fret_low + best_obs.fret_high)

            # Save requested debug overlays
            if overlay_dir is not None:
                for target_t, done in list(pending_overlays.items()):
                    if not done and t_aud >= target_t:
                        ov = draw_debug_overlay(frame, cur_geom, best_obs, best_hand_xy)
                        cv2.imwrite(str(overlay_dir / f"{video_path.stem}_t{target_t:05.2f}s.jpg"), ov)
                        pending_overlays[target_t] = True

            f_idx += 1
    finally:
        landmarker.close()
        cap.release()

    return VideoSidecar(
        video_path=str(video_path),
        fps=round(fps, 3),
        audio_offset_sec=round(audio_offset_sec, 4),
        ref_frame_idx=best_ref_idx,
        geometry_conf=round(best_geom.confidence, 3),
        observations=observations,
    )


def _weighted_median(values: list[float], weights: list[float]) -> float:
    pairs = sorted(zip(values, weights, strict=True), key=lambda x: x[0])
    total = sum(w for _, w in pairs)
    if total <= 0.0:
        return pairs[len(pairs) // 2][0]
    acc = 0.0
    half = 0.5 * total
    for v, w in pairs:
        acc += w
        if acc >= half:
            return v
    return pairs[-1][0]


def query_hand_box(
    sidecar: VideoSidecar,
    time_sec: float,
    *,
    window_sec: float = 0.08,
    wire_to_fret_offset: float = 0.4,
) -> tuple[float, float, float] | None:
    """Return confidence-weighted median `(L, H, q)` of visual observations within `+-window_sec`."""
    cands = [o for o in sidecar.observations if abs(o.time_sec - time_sec) <= window_sec]
    if not cands:
        return None
    ws = [max(1e-3, o.confidence) for o in cands]
    lo = min(24.0, max(0.0, _weighted_median([o.fret_low for o in cands], ws) + wire_to_fret_offset))
    hi = min(24.0, max(lo, _weighted_median([o.fret_high for o in cands], ws) + wire_to_fret_offset))
    q = _weighted_median([o.confidence for o in cands], ws)
    return (lo, hi, float(q))


def _beat_duration_quarters(beat: Any) -> float:
    base = 4.0 / float(beat.duration)
    if getattr(beat, "dotted", False):
        base *= 1.5
    tuplet = getattr(beat, "tuplet", None)
    if tuplet is not None:
        if isinstance(tuplet, int):
            base *= (2.0 / 3.0) if tuplet == 3 else (4.0 / float(tuplet))
        else:
            base *= float(tuplet.normal) / float(tuplet.actual)
    return base


def build_visual_hints_for_bars(
    bars: list[Any],
    sidecar: VideoSidecar,
    *,
    bpm: float,
    offset_sec: float = 0.0,
    time_signature: tuple[int, int] = (4, 4),
    sync_points: list[Any] | None = None,
    window_sec: float = 0.08,
) -> dict[tuple[int, int], tuple[float, float, float]]:
    """Map every non-rest `(bar_idx, beat_idx)` to a visual `(L, H, q)` hint from `sidecar`.

    Uses the exact same `score_time -> audio_sec` conversion as `pipeline/techniques.py`
    so visual hints, bend DSP, and quantization stay tightly aligned even with negative
    pickup `offset_sec` or score-relative `sync_points`.
    """
    from pipeline.techniques import _score_time_to_audio_sec

    bar_quarters = float(time_signature[0]) * (4.0 / float(max(1, time_signature[1])))
    sec_per_quarter = 60.0 / max(20.0, float(bpm))
    bar_sec = bar_quarters * sec_per_quarter
    sp_list = list(sync_points) if sync_points else []

    hints: dict[tuple[int, int], tuple[float, float, float]] = {}
    for b_idx, bar in enumerate(bars):
        cur_q = b_idx * bar_quarters
        for bt_idx, beat in enumerate(bar.beats):
            score_sec = cur_q * sec_per_quarter
            t_audio = _score_time_to_audio_sec(score_sec, bar_sec, offset_sec, sp_list)
            if not beat.rest and beat.notes:
                h = query_hand_box(sidecar, t_audio, window_sec=window_sec)
                if h is not None:
                    hints[(b_idx, bt_idx)] = h
            cur_q += _beat_duration_quarters(beat)
    return hints


@dataclass(slots=True)
class PinchHarmonicCandidate:
    """Flag-only pinch harmonic candidate where sounding pitch exceeds the visual hand box."""

    bar_idx: int
    beat_idx: int
    sounding_pitch: int
    suggested_string: int
    suggested_fret: int
    fundamental_pitch: int
    harmonic_offset: int
    visual_box: tuple[float, float]
    confidence: float


_PINCH_HARMONIC_OFFSETS: tuple[int, ...] = (19, 24, 28, 31, 34, 36)


def detect_pinch_harmonic_candidates(
    bars: list[Any],
    visual_hints: dict[tuple[int, int], tuple[float, float, float]],
    tuning: list[int],
    capo: int = 0,
    *,
    min_conf: float = 0.60,
    max_box_high: float = 9.0,
) -> list[PinchHarmonicCandidate]:
    """Flag isolated high pitches that cannot be played inside a confident low-fret visual box
    but match a guitar pinch-harmonic overtone of a fretted fundamental inside that box.

    Flag-only diagnostic: does not mutate `bars` or remapped pitches.
    """
    candidates: list[PinchHarmonicCandidate] = []
    prev_pitch: int | None = None
    prev_string: int | None = None
    prev_was_ph = False
    prev_ph_anchor: tuple[int, int, int] | None = None  # (string, fret, fundamental)

    for b_idx, bar in enumerate(bars):
        for bt_idx, beat in enumerate(bar.beats):
            if beat.rest or not beat.notes:
                prev_was_ph = False
                prev_ph_anchor = None
                continue
            if len(beat.notes) != 1:
                prev_pitch = max(n.pitch for n in beat.notes)
                prev_string = beat.notes[0].string
                prev_was_ph = False
                prev_ph_anchor = None
                continue

            note = beat.notes[0]
            hint = visual_hints.get((b_idx, bt_idx))
            flagged = False

            if hint is not None:
                lo, hi, q = hint
                if q >= min_conf and hi <= max_box_high:
                    # 1. Confirm NO ordinary fretting of note.pitch fits inside [lo - 1.5, hi + 1.5]
                    fits_normally = False
                    for s_idx, open_midi in enumerate(tuning):
                        f_ord = note.pitch - (open_midi + capo)
                        if 0 <= f_ord <= 24 and (f_ord == 0 or (lo - 1.5 <= f_ord <= hi + 1.5)):
                            fits_normally = True
                            break

                    # 2. Require a large upward jump (>=15 st) from prior ordinary note, or continuation of a PH
                    large_jump = prev_pitch is not None and (note.pitch - prev_pitch) >= 15
                    if not fits_normally and (large_jump or prev_was_ph):
                        # 3. Search playable fundamentals inside [max(1, floor(lo)-1), ceil(hi)+1]
                        f_min = max(1, int(math.floor(lo)) - 1)
                        f_max = min(12, int(math.ceil(hi)) + 1)
                        best_cand: tuple[float, PinchHarmonicCandidate] | None = None
                        for s_idx, open_midi in enumerate(tuning):
                            string_num = 6 - s_idx  # tuning[0]=low E (string 6) .. tuning[5]=high e (string 1)
                            if prev_string is not None and abs(string_num - prev_string) > 1:
                                continue
                            for f_cand in range(f_min, f_max + 1):
                                fund = open_midi + capo + f_cand
                                diff = note.pitch - fund
                                # Match nearest pinch-harmonic overtone within +-1 semitone
                                nearest_off = min(_PINCH_HARMONIC_OFFSETS, key=lambda o: abs(diff - o))
                                err = abs(diff - nearest_off)
                                if err > 1:
                                    continue
                                # Score: prefer exact overtone, string continuity, and box center proximity
                                center = 0.5 * (lo + hi)
                                score = (
                                    (1.0 - 0.35 * err)
                                    + (0.5 if prev_string == string_num else 0.0)
                                    + (0.4 if prev_ph_anchor == (string_num, f_cand, fund) else 0.0)
                                    - 0.15 * abs(f_cand - center)
                                )
                                cand = PinchHarmonicCandidate(
                                    bar_idx=b_idx,
                                    beat_idx=bt_idx,
                                    sounding_pitch=note.pitch,
                                    suggested_string=string_num,
                                    suggested_fret=f_cand,
                                    fundamental_pitch=fund,
                                    harmonic_offset=nearest_off,
                                    visual_box=(round(lo, 2), round(hi, 2)),
                                    confidence=round(q, 3),
                                )
                                if best_cand is None or score > best_cand[0]:
                                    best_cand = (score, cand)
                        if best_cand is not None:
                            candidates.append(best_cand[1])
                            flagged = True
                            prev_was_ph = True
                            prev_ph_anchor = (
                                best_cand[1].suggested_string,
                                best_cand[1].suggested_fret,
                                best_cand[1].fundamental_pitch,
                            )

            if not flagged:
                prev_pitch = note.pitch
                prev_string = note.string
                prev_was_ph = False
                prev_ph_anchor = None

    return candidates
