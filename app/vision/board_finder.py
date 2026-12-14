from __future__ import annotations

from typing import List, Optional, Tuple
import numpy as np

from ..models import BoardRect


def _normalize_profile(profile: np.ndarray) -> Optional[np.ndarray]:
    """Normalize a 1D edge profile while resisting isolated bright UI borders AND clean backgrounds.

    Uses the 8th-largest value as the reference scale: up to 7 bright window/sidebar dividers
    can clip at 1.4 without drowning out the 7-9 chessboard grid lines, yet on clean dark
    desktops the reference stays locked to actual grid lines rather than collapsing to noise.
    """
    p = profile.astype(np.float64)
    baseline = float(np.percentile(p, 55))
    p = np.maximum(0.0, p - baseline)
    max_val = float(p.max())
    if max_val <= 1e-6:
        return None

    k_ref = min(len(p), 8)
    kth_val = float(np.partition(p, -k_ref)[-k_ref])
    norm_ref = max(kth_val, max_val * 0.25)
    if norm_ref <= 1e-6:
        return None

    p = np.clip(p / norm_ref, 0.0, 1.4)
    # Local 3-px max then gentle smooth so sub-pixel non-integer square pitches never miss a 1px edge
    p_pad = np.pad(p, 1, mode="edge")
    p_dilated = np.maximum(p_pad[:-2], np.maximum(p_pad[1:-1], p_pad[2:]))
    kernel = np.array([0.2, 0.6, 0.2], dtype=np.float64)
    return np.convolve(p_dilated, kernel, mode="same")


def _best_starts_for_known_step(
    profile: np.ndarray,
    step_f: float,
    top_k: int = 3,
) -> List[Tuple[int, int, float]]:
    """Fast vectorized 1D search for an 8-square span when the square pitch is already known."""
    n = len(profile)
    span = int(round(step_f * 8.0))
    if span >= n or span < 64:
        return []
    p_smooth = _normalize_profile(profile)
    if p_smooth is None:
        return []

    max_start = n - span - 1
    if max_start <= 0:
        return []

    starts = np.arange(0, max_start + 1, dtype=np.int32)
    interior_offsets = np.array([int(round(k * step_f)) for k in range(1, 8)], dtype=np.int32)
    mid_offsets = np.array([int(round((k + 0.5) * step_f)) for k in range(8)], dtype=np.int32)

    interior_mat = p_smooth[starts[:, None] + interior_offsets[None, :]]
    mid_mat = p_smooth[starts[:, None] + mid_offsets[None, :]]

    strong_counts = (interior_mat >= 0.16).sum(axis=1)
    line_scores = 0.6 * np.median(interior_mat, axis=1) + 0.4 * interior_mat.mean(axis=1)
    mid_means = mid_mat.mean(axis=1)
    border_bonus = 0.10 * (p_smooth[starts] + p_smooth[starts + span])
    scores = np.where(strong_counts >= 5, (line_scores - 0.85 * mid_means) + border_bonus, -1.0)

    results: List[Tuple[int, int, float]] = []
    # Pick well-separated top peaks
    order = np.argsort(scores)[::-1]
    min_sep = max(6, int(round(step_f * 0.45)))
    for idx in order:
        sc = float(scores[idx])
        if sc < 0.14:
            break
        s = int(starts[idx])
        if not any(abs(s - prev_s) < min_sep for prev_s, _, _ in results):
            results.append((s, span, sc))
            if len(results) >= top_k:
                break
    return results


def _find_periodic_candidates_1d(
    profile: np.ndarray,
    min_step: int = 20,
    max_step: Optional[int] = None,
    top_k: int = 4,
) -> List[Tuple[int, int, float]]:
    """Return up to top_k (start, span, score) 8-interval periodic grid candidates in a 1D edge profile."""
    n = len(profile)
    if n < min_step * 8:
        return []
    if max_step is None:
        max_step = min(n // 8, 220)
    if max_step < min_step:
        return []

    p_smooth = _normalize_profile(profile)
    if p_smooth is None:
        return []

    is_local_max = np.zeros(n, dtype=bool)
    if n >= 3:
        is_local_max[1:-1] = (p_smooth[1:-1] >= p_smooth[:-2]) & (p_smooth[1:-1] >= p_smooth[2:])
    peaks = np.where((p_smooth >= 0.22) & is_local_max)[0]
    if len(peaks) < 7:
        peaks = np.where(p_smooth >= 0.20)[0]
    if len(peaks) < 7:
        return []

    if len(peaks) > 55:
        order = np.argsort(p_smooth[peaks])[-55:]
        peaks = np.sort(peaks[order])

    step_votes: dict[int, int] = {}
    num_peaks = len(peaks)
    for idx_a in range(num_peaks):
        pa = int(peaks[idx_a])
        for idx_b in range(idx_a + 1, min(num_peaks, idx_a + 10)):
            diff = int(peaks[idx_b]) - pa
            if diff > max_step:
                break
            if diff >= min_step:
                step_votes[diff] = step_votes.get(diff, 0) + 1
                if diff - 1 >= min_step:
                    step_votes[diff - 1] = step_votes.get(diff - 1, 0) + 1
                if diff + 1 <= max_step:
                    step_votes[diff + 1] = step_votes.get(diff + 1, 0) + 1

    ranked_steps = sorted(step_votes.items(), key=lambda kv: kv[1], reverse=True)
    candidate_steps = [s for s, _ in ranked_steps[:20]]

    def _score_grid(start: int, step_f: float) -> Optional[Tuple[int, int, float]]:
        span = int(round(step_f * 8.0))
        if start < 0 or start + span >= n or span < min_step * 8:
            return None
        interior_vals = [float(p_smooth[int(round(start + k * step_f))]) for k in range(1, 8)]
        if sum(1 for v in interior_vals if v >= 0.18) < 6:
            return None
        mid_vals = [float(p_smooth[int(round(start + (k + 0.5) * step_f))]) for k in range(8)]
        line_score = 0.6 * float(np.median(interior_vals)) + 0.4 * float(np.mean(interior_vals))
        mid_mean = float(np.mean(mid_vals))
        border_bonus = 0.10 * (float(p_smooth[start]) + float(p_smooth[start + span]))
        score = (line_score - 0.85 * mid_mean) + border_bonus
        if score < 0.18:
            return None
        return start, span, score

    best_by_bucket: dict[Tuple[int, int], Tuple[int, int, float]] = {}
    for step_int in candidate_steps:
        step_f = float(step_int)
        span = step_int * 8
        if span >= n:
            continue
        candidate_starts = set()
        for pk in peaks:
            for line_k in (0, 1):
                s = int(pk) - line_k * step_int
                if 0 <= s and s + span < n:
                    candidate_starts.add(s)

        for start in candidate_starts:
            hit = _score_grid(start, step_f)
            if hit is None:
                continue
            bucket = (hit[0] // 8, hit[1] // 8)
            prev = best_by_bucket.get(bucket)
            if prev is None or hit[2] > prev[2]:
                best_by_bucket[bucket] = hit

    coarse = sorted(best_by_bucket.values(), key=lambda t: t[2], reverse=True)[:top_k]
    refined: List[Tuple[int, int, float]] = []
    for s0, sp0, sc0 in coarse:
        best_hit = (s0, sp0, sc0)
        base_step = sp0 / 8.0
        for ds in (-2, -1, 0, 1, 2):
            for dstep in (-0.5, -0.25, 0.0, 0.25, 0.5):
                hit = _score_grid(s0 + ds, base_step + dstep)
                if hit is not None and hit[2] > best_hit[2]:
                    best_hit = hit
        refined.append(best_hit)

    refined.sort(key=lambda t: t[2], reverse=True)
    return refined[:top_k]


def _checkerboard_verification_score(crop_rgb: np.ndarray) -> float:
    """Verify 2D 8x8 RGB checkerboard parity across ALL 8 rows and ALL 8 columns.

    Samples each square's 4 edge-midpoints (avoiding centered pieces and corner labels)
    and rejects off-by-one-square shifts where an outer row or column is uniform background.
    """
    ch, cw = crop_rgb.shape[:2]
    if ch < 64 or cw < 64:
        return 0.0

    sq_h = ch / 8.0
    sq_w = cw / 8.0
    grid_rgb = np.zeros((8, 8, 3), dtype=np.float32)

    for r in range(8):
        y_top = min(ch - 1, max(0, int(round((r + 0.12) * sq_h))))
        y_bot = min(ch - 1, max(0, int(round((r + 0.88) * sq_h))))
        y_mid = min(ch - 1, max(0, int(round((r + 0.50) * sq_h))))
        for c in range(8):
            x_left = min(cw - 1, max(0, int(round((c + 0.12) * sq_w))))
            x_right = min(cw - 1, max(0, int(round((c + 0.88) * sq_w))))
            x_mid = min(cw - 1, max(0, int(round((c + 0.50) * sq_w))))
            pts = np.stack(
                [
                    crop_rgb[y_top, x_mid],
                    crop_rgb[y_bot, x_mid],
                    crop_rgb[y_mid, x_left],
                    crop_rgb[y_mid, x_right],
                ],
                axis=0,
            )
            grid_rgb[r, c] = np.median(pts, axis=0)

    even_mask = ((np.arange(8)[:, None] + np.arange(8)[None, :]) % 2) == 0
    odd_mask = ~even_mask

    even_arr = grid_rgb[even_mask]
    odd_arr = grid_rgb[odd_mask]
    even_med = np.median(even_arr, axis=0)
    odd_med = np.median(odd_arr, axis=0)

    separation = float(np.linalg.norm(even_med - odd_med))
    if separation < 16.0:
        return 0.0

    d_even = np.linalg.norm(grid_rgb - even_med[None, None, :], axis=2)
    d_odd = np.linalg.norm(grid_rgb - odd_med[None, None, :], axis=2)

    max_color_err = max(24.0, separation * 0.55)
    match_grid = np.where(
        even_mask,
        (d_even < d_odd) & (d_even <= max_color_err),
        (d_odd < d_even) & (d_odd <= max_color_err),
    )

    row_counts = match_grid.sum(axis=1)
    col_counts = match_grid.sum(axis=0)
    if int(row_counts.min()) < 5 or int(col_counts.min()) < 5:
        return 0.0

    parity_acc = float(match_grid.sum()) / 64.0
    if parity_acc < 0.80:
        return 0.0

    intra_spread = float(np.median(d_even[even_mask]) + np.median(d_odd[odd_mask])) * 0.5
    if intra_spread > separation * 0.50:
        return 0.0

    uniformity = max(0.0, 1.0 - intra_spread / max(1.0, separation))
    return parity_acc * (0.60 + 0.40 * uniformity)


def find_board_in_frame(
    frame_bgr: np.ndarray,
    min_board_size: int = 200,
    aspect_tolerance: float = 0.08,
) -> Optional[BoardRect]:
    """Automatically locate an 8x8 chessboard bounding box inside a full-screen or browser screenshot.

    Uses clamped RGB edge gradients across overlapping bands, square-pitch cross-axis locking,
    and strict per-row/per-column 2D checkerboard verification so browser sidebars, alternating
    move lists, and high-contrast window dividers cannot obscure or shift the board.
    """
    if frame_bgr is None or frame_bgr.size == 0 or frame_bgr.ndim < 2:
        return None

    h, w = frame_bgr.shape[:2]
    if h < min_board_size or w < min_board_size:
        return None

    if frame_bgr.ndim == 2:
        rgb = np.stack([frame_bgr, frame_bgr, frame_bgr], axis=-1).astype(np.float32)
    else:
        rgb = frame_bgr[:, :, :3].astype(np.float32)

    scale = 1.0
    max_dim = max(h, w)
    if max_dim > 960:
        scale = 960.0 / max_dim
        new_h = max(1, int(round(h * scale)))
        new_w = max(1, int(round(w * scale)))
        ys = np.linspace(0, h - 1, new_h).astype(int)
        xs = np.linspace(0, w - 1, new_w).astype(int)
        work = rgb[np.ix_(ys, xs)]
    else:
        work = rgb

    wh, ww = work.shape[:2]
    min_step = max(16, int((min_board_size * scale) // 8))

    gx = np.minimum(np.abs(work[:, 1:, :] - work[:, :-1, :]).max(axis=2), 40.0)
    gy = np.minimum(np.abs(work[1:, :, :] - work[:-1, :, :]).max(axis=2), 40.0)
    gx = np.where(gx >= 7.0, gx, 0.0)
    gy = np.where(gy >= 7.0, gy, 0.0)

    def _dedupe(cands: List[Tuple[int, int, float]], limit: int = 6) -> List[Tuple[int, int, float]]:
        kept: List[Tuple[int, int, float]] = []
        for s, sp, sc in sorted(cands, key=lambda t: t[2], reverse=True):
            if not any(abs(s - ks) <= 6 and abs(sp - ksp) <= 8 for ks, ksp, _ in kept):
                kept.append((s, sp, sc))
            if len(kept) >= limit:
                break
        return kept

    y_bands = [(0, wh), (0, int(wh * 0.68)), (int(wh * 0.16), int(wh * 0.84)), (int(wh * 0.32), wh)]
    x_bands = [(0, ww), (0, int(ww * 0.68)), (int(ww * 0.16), int(ww * 0.84)), (int(ww * 0.32), ww)]

    x_cands: List[Tuple[int, int, float]] = []
    for y0b, y1b in y_bands:
        if y1b - y0b >= min_step * 4:
            x_cands.extend(_find_periodic_candidates_1d(gx[y0b:y1b, :].mean(axis=0), min_step=min_step, top_k=3))

    y_cands: List[Tuple[int, int, float]] = []
    for x0b, x1b in x_bands:
        if x1b - x0b >= min_step * 4:
            y_cands.extend(_find_periodic_candidates_1d(gy[:, x0b:x1b].mean(axis=1), min_step=min_step, top_k=3))

    x_top = _dedupe(x_cands, limit=6)
    y_top = _dedupe(y_cands, limit=6)

    # Generate candidate (x, y, span_x, span_y, grid_score) boxes by locking the opposite axis
    # strictly inside each candidate slice (eliminates interference from sidebars/move lists)
    proposals: List[Tuple[int, int, int, int, float]] = []

    for rx, rspan_x, sx_score in x_top:
        step = rspan_x / 8.0
        sub_gy = gy[:, rx : min(ww, rx + rspan_x)].mean(axis=1)
        for ry, rspan_y, sy_score in _best_starts_for_known_step(sub_gy, step, top_k=2):
            proposals.append((rx, ry, rspan_x, rspan_y, 0.5 * (sx_score + sy_score)))

    for ry, rspan_y, sy_score in y_top:
        step = rspan_y / 8.0
        sub_gx = gx[ry : min(wh, ry + rspan_y), :].mean(axis=0)
        for rx, rspan_x, sx_score in _best_starts_for_known_step(sub_gx, step, top_k=2):
            proposals.append((rx, ry, rspan_x, rspan_y, 0.5 * (sx_score + sy_score)))

    best_total = 0.0
    best_box: Optional[Tuple[int, int, int, int]] = None
    evaluated: set[Tuple[int, int, int, int]] = set()

    for rx, ry, rspan_x, rspan_y, g_score in proposals:
        if abs(rspan_x - rspan_y) / max(rspan_x, rspan_y) > aspect_tolerance:
            side = min(rspan_x, rspan_y)
            rspan_x = side
            rspan_y = side

        step_x = rspan_x / 8.0
        step_y = rspan_y / 8.0
        for sh_x in (0, -1, 1):
            cx = int(round(rx + sh_x * step_x))
            if cx < 0 or cx + rspan_x > ww:
                continue
            for sh_y in (0, -1, 1):
                cy = int(round(ry + sh_y * step_y))
                if cy < 0 or cy + rspan_y > wh:
                    continue
                key = (cx // 2, cy // 2, rspan_x // 2, rspan_y // 2)
                if key in evaluated:
                    continue
                evaluated.add(key)

                cb_score = _checkerboard_verification_score(work[cy : cy + rspan_y, cx : cx + rspan_x])
                if cb_score <= 0.0:
                    continue
                total = cb_score * (0.65 + 0.35 * min(1.5, g_score))
                if total > best_total:
                    best_total = total
                    best_box = (cx, cy, rspan_x, rspan_y)

    if best_box is None:
        return None

    bx, by, bw, bh = best_box
    inv = 1.0 / scale
    rect = BoardRect(
        x=int(round(bx * inv)),
        y=int(round(by * inv)),
        width=int(round(bw * inv)),
        height=int(round(bh * inv)),
    )
    return rect if rect.is_valid() else None
