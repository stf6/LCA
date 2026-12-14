from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import List, Optional, Tuple
import numpy as np

from .template_extractor import (
    INNER_MARGIN,
    TEMPLATE_SIZE,
    TemplatePack,
    extract_border_color,
    extract_edge_map,
    extract_piece_interior_luma,
    extract_square_features,
    resize_square_np,
)

PIECE_LABELS: List[str] = [
    ".",
    "P", "N", "B", "R", "Q", "K",
    "p", "n", "b", "r", "q", "k",
]


def _normalize_zero_mean(vec: np.ndarray) -> np.ndarray:
    flat = vec.reshape(-1).astype(np.float32)
    zero = flat - float(flat.mean())
    norm = float(np.linalg.norm(zero))
    if norm < 1e-6:
        return np.zeros_like(zero)
    return zero / norm


class PieceClassifier(ABC):
    """Abstract square piece classifier (rank 8..1, file a..h)."""

    @abstractmethod
    def classify_square(self, square_bgr: np.ndarray) -> Tuple[str, float]:
        """Return (piece_symbol, confidence) where '.' means empty."""


class TemplatePieceClassifier(PieceClassifier):
    """High-speed vectorized piece classifier using edge-invariant NCC + scanline interior luminance."""

    def __init__(
        self,
        templates_dir: Optional[Path] = None,
        template_pack: Optional[TemplatePack] = None,
    ) -> None:
        self.pack: TemplatePack = template_pack or TemplatePack(name="default")
        _ = templates_dir  # retained for backwards compatibility; use TemplatePackManager (.npz)
        self._feat_dim: int = 0
        self._tmpl_labels: List[str] = []
        self._mat_feat: Optional[np.ndarray] = None
        self._mat_abs: Optional[np.ndarray] = None
        self._mat_edge: Optional[np.ndarray] = None
        self._has_edge_mask: Optional[np.ndarray] = None
        self._luma_refs: Optional[np.ndarray] = None
        self._rebuild_index()

    def set_template_pack(self, pack: TemplatePack) -> None:
        self.pack = pack
        self._rebuild_index()

    def _rebuild_index(self) -> None:
        """Pre-normalize and stack all templates into contiguous float32 matrices for ~10x faster BLAS matching."""
        self._tmpl_labels = []
        self._mat_feat = None
        self._mat_abs = None
        self._mat_edge = None
        self._has_edge_mask = None
        self._luma_refs = None
        self._feat_dim = 0

        if not self.pack.has_templates():
            return

        margin = max(2, min(INNER_MARGIN, TEMPLATE_SIZE // 5))
        side = TEMPLATE_SIZE - 2 * margin
        self._feat_dim = side * side

        labels: List[str] = []
        feat_rows: List[np.ndarray] = []
        abs_rows: List[np.ndarray] = []
        edge_rows: List[np.ndarray] = []
        has_edge: List[bool] = []
        lumas: List[float] = []

        for label, tmpl_list in self.pack.piece_templates.items():
            if label == "." or not tmpl_list:
                continue
            edge_list = self.pack.piece_edge_templates.get(label, [])
            luma_val = self.pack.piece_mean_luma.get(label, -1.0)
            for idx, t in enumerate(tmpl_list):
                t_fit = t if t.shape == (side, side) else resize_square_np(t, side)
                labels.append(label)
                feat_rows.append(_normalize_zero_mean(t_fit))
                abs_rows.append(_normalize_zero_mean(np.abs(t_fit)))
                if idx < len(edge_list):
                    e_t = edge_list[idx]
                    e_fit = e_t if e_t.shape == (side, side) else resize_square_np(e_t, side)
                    edge_rows.append(_normalize_zero_mean(e_fit))
                    has_edge.append(True)
                else:
                    edge_rows.append(np.zeros(self._feat_dim, dtype=np.float32))
                    has_edge.append(False)
                lumas.append(float(luma_val))

        if labels:
            self._tmpl_labels = labels
            self._mat_feat = np.ascontiguousarray(np.stack(feat_rows, axis=0), dtype=np.float32)
            self._mat_abs = np.ascontiguousarray(np.stack(abs_rows, axis=0), dtype=np.float32)
            self._mat_edge = np.ascontiguousarray(np.stack(edge_rows, axis=0), dtype=np.float32)
            self._has_edge_mask = np.array(has_edge, dtype=bool)
            self._luma_refs = np.array(lumas, dtype=np.float32)

    @staticmethod
    def _empty_square_energy(square_bgr: np.ndarray, feat: np.ndarray) -> Tuple[float, float, float]:
        """Measure grayscale + RGB foreground contrast against the square's outer border ring."""
        abs_feat = np.abs(feat)
        mean_gray_diff = float(np.mean(abs_feat))
        p95_gray_diff = float(np.percentile(abs_feat, 95))

        sq_small = resize_square_np(square_bgr, TEMPLATE_SIZE)
        margin = max(2, min(INNER_MARGIN, TEMPLATE_SIZE // 5))
        if sq_small.ndim == 3 and sq_small.shape[2] >= 3:
            inner_rgb = sq_small[margin : TEMPLATE_SIZE - margin, margin : TEMPLATE_SIZE - margin, :3]
            border_rgb = extract_border_color(square_bgr)
            rgb_dist = np.linalg.norm(inner_rgb - border_rgb[None, None, :], axis=2)
            p95_rgb_diff = float(np.percentile(rgb_dist, 95))
        else:
            p95_rgb_diff = p95_gray_diff

        return mean_gray_diff, p95_gray_diff, p95_rgb_diff

    def classify_square(self, square_bgr: np.ndarray) -> Tuple[str, float]:
        if square_bgr is None or square_bgr.size == 0:
            return ".", 0.0

        feat = extract_square_features(square_bgr, TEMPLATE_SIZE)
        mean_diff, p95_gray, p95_rgb = self._empty_square_energy(square_bgr, feat)

        if mean_diff < 5.0 and p95_gray < 10.0 and p95_rgb < 14.0:
            conf = min(1.0, max(0.6, 1.0 - p95_rgb / 20.0))
            return ".", conf

        core_luma = extract_piece_interior_luma(square_bgr, feat, TEMPLATE_SIZE)

        if self._mat_feat is not None and self._mat_abs is not None and self._mat_edge is not None:
            v_feat = _normalize_zero_mean(feat)
            v_abs = _normalize_zero_mean(np.abs(feat))
            v_edge = _normalize_zero_mean(extract_edge_map(square_bgr, TEMPLATE_SIZE))

            sim_feat = self._mat_feat @ v_feat
            sim_abs = self._mat_abs @ v_abs
            sim_edge = self._mat_edge @ v_edge

            shape_scores = np.where(
                self._has_edge_mask,
                0.50 * sim_edge + 0.35 * sim_abs + 0.15 * sim_feat,
                0.65 * sim_abs + 0.35 * sim_feat,
            )
            luma_penalties = np.where(
                self._luma_refs >= 0.0,
                np.minimum(0.85, np.abs(core_luma - self._luma_refs) / 115.0),
                0.0,
            )
            combined = shape_scores - luma_penalties
            best_idx = int(np.argmax(combined))
            best_score = float(combined[best_idx])
            if best_score >= 0.24:
                return self._tmpl_labels[best_idx], float(min(1.0, max(0.0, best_score)))
            # Template pack is active: a square that matches none of the 12 piece templates
            # (e.g. slight grid edge bleed or corner coordinate) is empty, NOT a hallucinated pawn.
            return ".", float(min(1.0, max(0.5, 1.0 - max(0.0, best_score))))

        piece_char = "P" if core_luma >= 140.0 else "p"
        conf = min(0.85, max(0.35, p95_rgb / 55.0))
        return piece_char, conf


class OnnxPieceClassifier(PieceClassifier):
    """Optional ONNX Runtime classifier for 64x64 square piece crops."""

    def __init__(self, model_path: Path, labels: Optional[List[str]] = None) -> None:
        self.labels = labels or PIECE_LABELS
        self.session = None
        self.input_name: Optional[str] = None
        self._fallback = TemplatePieceClassifier()
        try:
            import onnxruntime as ort  # type: ignore

            self.session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
            self.input_name = self.session.get_inputs()[0].name
        except Exception:
            self.session = None

    def classify_square(self, square_bgr: np.ndarray) -> Tuple[str, float]:
        if self.session is None or self.input_name is None:
            return self._fallback.classify_square(square_bgr)

        img = resize_square_np(square_bgr, 64)
        if img.ndim == 3 and img.shape[2] >= 3:
            img = img[:, :, ::-1] / 255.0
        else:
            img = np.stack([img, img, img], axis=-1) / 255.0

        chw = np.transpose(img, (2, 0, 1))[np.newaxis, ...].astype(np.float32)
        logits = self.session.run(None, {self.input_name: chw})[0][0]
        exp_x = np.exp(logits - np.max(logits))
        probs = exp_x / np.sum(exp_x)
        idx = int(np.argmax(probs))
        return self.labels[idx], float(probs[idx])
