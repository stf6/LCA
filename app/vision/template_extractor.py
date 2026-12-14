from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional
import chess
import numpy as np

from ..config import DEFAULT_CONFIG_DIR
from ..models import BoardRect


TEMPLATE_SIZE = 32
INNER_MARGIN = 6  # ~18.75% margin skips corner rank/file coordinates (A-H, 1-8)


def sanitize_pack_name(name: str) -> str:
    cleaned = re.sub(r'[\\/:*?"<>|]+', "_", name.strip()).strip(" ._")
    return cleaned or "chess_theme"


def resize_square_np(square: np.ndarray, size: int = TEMPLATE_SIZE) -> np.ndarray:
    """Fast area-like resize using pure NumPy index sampling."""
    h, w = square.shape[:2]
    ys = np.linspace(0, max(0, h - 1), size).astype(int)
    xs = np.linspace(0, max(0, w - 1), size).astype(int)
    if square.ndim == 3:
        return square[np.ix_(ys, xs, np.arange(square.shape[2]))].astype(np.float32)
    return square[np.ix_(ys, xs)].astype(np.float32)


def extract_square_features(square_bgr: np.ndarray, size: int = TEMPLATE_SIZE) -> np.ndarray:
    """Compute a normalized foreground-subtracted template crop centered on the piece."""
    sq = resize_square_np(square_bgr, size)
    gray = sq.mean(axis=2) if sq.ndim == 3 else sq
    margin = max(2, min(INNER_MARGIN, size // 5))
    inner = gray[margin : size - margin, margin : size - margin]
    mid_lo = size // 3
    mid_hi = (2 * size) // 3
    ring = np.concatenate([
        gray[1, mid_lo:mid_hi],
        gray[-2, mid_lo:mid_hi],
        gray[mid_lo:mid_hi, 1],
        gray[mid_lo:mid_hi, -2],
    ])
    bg = float(np.median(ring))
    return (inner - bg).astype(np.float32)


def extract_edge_map(square_bgr: np.ndarray, size: int = TEMPLATE_SIZE) -> np.ndarray:
    """Compute background-invariant gradient magnitude inside the piece crop."""
    sq = resize_square_np(square_bgr, size)
    gray = sq.mean(axis=2) if sq.ndim == 3 else sq
    margin = max(2, min(INNER_MARGIN, size // 5))
    inner = gray[margin : size - margin, margin : size - margin].astype(np.float32)
    gx = np.zeros_like(inner)
    gy = np.zeros_like(inner)
    gx[:, 1:-1] = np.abs(inner[:, 2:] - inner[:, :-2]) * 0.5
    gy[1:-1, :] = np.abs(inner[2:, :] - inner[:-2, :]) * 0.5
    return np.hypot(gx, gy).astype(np.float32)


def extract_piece_interior_luma(square_bgr: np.ndarray, feat: np.ndarray, size: int = TEMPLATE_SIZE) -> float:
    """Estimate piece body brightness using horizontal scanline fill across the silhouette.

    Prevents white pieces with dark outlines sitting on light squares from being measured
    as dark (because outline pixels have larger |pixel - bg| than the white interior).
    """
    sq = resize_square_np(square_bgr, size)
    gray = sq.mean(axis=2) if sq.ndim == 3 else sq
    margin = max(2, min(INNER_MARGIN, size // 5))
    inner = gray[margin : size - margin, margin : size - margin].astype(np.float32)

    abs_f = np.abs(feat)
    edge = extract_edge_map(square_bgr, size)
    fg = (abs_f >= max(8.0, float(np.percentile(abs_f, 78)))) | (edge >= max(10.0, float(np.percentile(edge, 80))))

    h, w = fg.shape
    fill_mask = np.zeros_like(fg, dtype=bool)
    for r in range(h):
        cols = np.where(fg[r])[0]
        if len(cols) >= 2:
            c0, c1 = int(cols[0]), int(cols[-1])
            if c1 - c0 >= 3:
                fill_mask[r, c0 + 1 : c1] = True
            else:
                fill_mask[r, c0 : c1 + 1] = True

    if np.count_nonzero(fill_mask) >= 6:
        return float(np.percentile(inner[fill_mask], 70))

    r0, r1 = h // 4, max(h // 4 + 1, (3 * h) // 4)
    c0, c1 = w // 4, max(w // 4 + 1, (3 * w) // 4)
    return float(np.percentile(inner[r0:r1, c0:c1], 70))


def extract_border_color(square_bgr: np.ndarray) -> np.ndarray:
    """Return median BGR color of a square's 4 edge midpoints (avoids corner labels & centered pieces)."""
    if square_bgr.ndim == 2:
        val = float(np.median(square_bgr))
        return np.array([val, val, val], dtype=np.float32)
    h, w = square_bgr.shape[:2]
    t = max(1, min(h, w) // 10)
    y_lo, y_hi = max(0, h // 3), min(h, (2 * h) // 3)
    x_lo, x_hi = max(0, w // 3), min(w, (2 * w) // 3)
    top = square_bgr[:t, x_lo:x_hi, :3].reshape(-1, 3)
    bot = square_bgr[h - t :, x_lo:x_hi, :3].reshape(-1, 3)
    left = square_bgr[y_lo:y_hi, :t, :3].reshape(-1, 3)
    right = square_bgr[y_lo:y_hi, w - t :, :3].reshape(-1, 3)
    ring = np.vstack([top, bot, left, right])
    return np.median(ring, axis=0).astype(np.float32)


@dataclass
class TemplatePack:
    name: str
    piece_templates: Dict[str, List[np.ndarray]] = field(default_factory=dict)
    piece_edge_templates: Dict[str, List[np.ndarray]] = field(default_factory=dict)
    piece_mean_luma: Dict[str, float] = field(default_factory=dict)
    light_square_bgr: Optional[np.ndarray] = None
    dark_square_bgr: Optional[np.ndarray] = None

    def has_templates(self) -> bool:
        return any(len(v) > 0 for k, v in self.piece_templates.items() if k != ".")


class TemplatePackManager:
    """Extracts, saves, and loads per-theme piece template packs from screenshots."""

    def __init__(self, root_dir: Optional[Path] = None) -> None:
        self.root_dir = root_dir or (DEFAULT_CONFIG_DIR / "templates")

    def list_packs(self) -> List[str]:
        if not self.root_dir.exists():
            return []
        return sorted(p.stem for p in self.root_dir.glob("*.npz"))

    def extract_from_fen(
        self,
        frame_bgr: np.ndarray,
        rect: BoardRect,
        fen: str = chess.STARTING_FEN,
        flipped: bool = False,
        pack_name: str = "default",
    ) -> TemplatePack:
        safe_name = sanitize_pack_name(pack_name)
        board = chess.Board(fen)
        crop = frame_bgr[rect.y : rect.y + rect.height, rect.x : rect.x + rect.width]
        sq_h = crop.shape[0] / 8.0
        sq_w = crop.shape[1] / 8.0

        templates: Dict[str, List[np.ndarray]] = {}
        edge_templates: Dict[str, List[np.ndarray]] = {}
        luma_buckets: Dict[str, List[float]] = {}
        light_bgs: List[np.ndarray] = []
        dark_bgs: List[np.ndarray] = []

        for disp_r in range(8):
            for disp_c in range(8):
                sy0, sy1 = int(round(disp_r * sq_h)), int(round((disp_r + 1) * sq_h))
                sx0, sx1 = int(round(disp_c * sq_w)), int(round((disp_c + 1) * sq_w))
                sq_img = crop[sy0:sy1, sx0:sx1]

                rank_idx = 7 - disp_r if not flipped else disp_r
                file_idx = disp_c if not flipped else 7 - disp_c
                sq = chess.square(file_idx, rank_idx)
                piece = board.piece_at(sq)

                border_col = extract_border_color(sq_img)
                is_light = ((rank_idx + file_idx) % 2) == 1
                if piece is None:
                    if is_light:
                        light_bgs.append(border_col)
                    else:
                        dark_bgs.append(border_col)
                    continue

                sym = piece.symbol()
                feat = extract_square_features(sq_img)
                edge = extract_edge_map(sq_img)
                templates.setdefault(sym, []).append(feat)
                edge_templates.setdefault(sym, []).append(edge)

                core_luma = extract_piece_interior_luma(sq_img, feat)
                luma_buckets.setdefault(sym, []).append(core_luma)

        compact_templates = {sym: arrs[:4] for sym, arrs in templates.items()}
        compact_edges = {sym: arrs[:4] for sym, arrs in edge_templates.items()}
        mean_luma = {sym: float(np.mean(vals)) for sym, vals in luma_buckets.items() if vals}

        return TemplatePack(
            name=safe_name,
            piece_templates=compact_templates,
            piece_edge_templates=compact_edges,
            piece_mean_luma=mean_luma,
            light_square_bgr=np.median(light_bgs, axis=0).astype(np.float32) if light_bgs else None,
            dark_square_bgr=np.median(dark_bgs, axis=0).astype(np.float32) if dark_bgs else None,
        )

    def save_pack(self, pack: TemplatePack) -> Path:
        pack.name = sanitize_pack_name(pack.name)
        self.root_dir.mkdir(parents=True, exist_ok=True)
        out_path = self.root_dir / f"{pack.name}.npz"
        arrays: Dict[str, np.ndarray] = {}
        for sym, tmpls in pack.piece_templates.items():
            if tmpls:
                arrays[f"tmpl_{sym}"] = np.stack(tmpls, axis=0)
        for sym, edges in pack.piece_edge_templates.items():
            if edges:
                arrays[f"edge_{sym}"] = np.stack(edges, axis=0)
        for sym, luma in pack.piece_mean_luma.items():
            arrays[f"luma_{sym}"] = np.array([luma], dtype=np.float32)
        if pack.light_square_bgr is not None:
            arrays["light_bg"] = pack.light_square_bgr
        if pack.dark_square_bgr is not None:
            arrays["dark_bg"] = pack.dark_square_bgr
        np.savez_compressed(out_path, **arrays)
        return out_path

    def load_pack(self, pack_name: str) -> Optional[TemplatePack]:
        safe_name = sanitize_pack_name(pack_name)
        path = self.root_dir / f"{safe_name}.npz"
        if not path.exists():
            return None
        data = np.load(path)
        templates: Dict[str, List[np.ndarray]] = {}
        edge_templates: Dict[str, List[np.ndarray]] = {}
        mean_luma: Dict[str, float] = {}
        for key in data.files:
            if key.startswith("tmpl_"):
                sym = key[len("tmpl_") :]
                arr = data[key]
                templates[sym] = [arr[i] for i in range(arr.shape[0])]
            elif key.startswith("edge_"):
                sym = key[len("edge_") :]
                arr = data[key]
                edge_templates[sym] = [arr[i] for i in range(arr.shape[0])]
            elif key.startswith("luma_"):
                sym = key[len("luma_") :]
                mean_luma[sym] = float(data[key][0])
        return TemplatePack(
            name=safe_name,
            piece_templates=templates,
            piece_edge_templates=edge_templates,
            piece_mean_luma=mean_luma,
            light_square_bgr=data["light_bg"] if "light_bg" in data.files else None,
            dark_square_bgr=data["dark_bg"] if "dark_bg" in data.files else None,
        )
