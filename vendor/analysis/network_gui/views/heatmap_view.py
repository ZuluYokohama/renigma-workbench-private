"""Multi-Scale Heatmap Inspector (Feature 27).

Displays 2D correlation matrix across 209 candidate pairs and 8 dyadic scales
(1s, 2s, 4s, 8s, 16s, 32s, 64s, 128s). Supports dynamic threshold filtering,
interactive tooltips with correlation gain readouts, and sort-by-gain capability.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, List, Optional, Sequence, Tuple
import numpy as np

# Import Qt primitives from compatibility layer
from network_gui._qt_compat import (
    QColor,
    QFont,
    QPainter,
    QRectF,
    Qt,
    QWidget,
    pyqtSignal,
)


DYADIC_SCALES: tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64, 128)
DYADIC_SCALE_LABELS: tuple[str, ...] = ("1s", "2s", "4s", "8s", "16s", "32s", "64s", "128s")


@dataclass
class HeatmapPairRecord:
    pair: tuple[str, str]
    correlations: np.ndarray  # shape (8,)
    raw_1s: float
    locked_scale: int
    peak_r: float
    gain: float


class HeatmapModel:
    """Underlying data and filtering model for 2D Dyadic Scale Heatmap."""

    def __init__(
        self,
        matrix: Optional[np.ndarray] = None,
        pairs: Optional[Sequence[tuple[str, str]]] = None,
        scales: Sequence[int] = DYADIC_SCALES,
        gains: Optional[Sequence[float]] = None,
    ):
        self.scales: list[int] = list(scales)
        self.scale_labels: list[str] = [f"{s}s" for s in self.scales]

        if pairs is not None:
            self.pairs: list[tuple[str, str]] = [tuple(sorted(p)) for p in pairs]
        else:
            self.pairs = []

        n_pairs = len(self.pairs)
        n_scales = len(self.scales)

        if matrix is not None:
            self.matrix: np.ndarray = np.asarray(matrix, dtype=float)
            if self.matrix.shape != (n_pairs, n_scales):
                raise ValueError(
                    f"Matrix shape {self.matrix.shape} does not match ({n_pairs}, {n_scales})"
                )
        else:
            self.matrix = np.zeros((n_pairs, n_scales), dtype=float)

        self.threshold: float = 0.55
        self.records: list[HeatmapPairRecord] = []
        self._rebuild_records(gains)

    def _rebuild_records(self, custom_gains: Optional[Sequence[float]] = None) -> None:
        self.records = []
        n_pairs, n_scales = self.matrix.shape
        for i in range(n_pairs):
            pair = self.pairs[i]
            row = self.matrix[i]
            raw_1s = float(row[0]) if n_scales > 0 else 0.0

            abs_row = np.abs(np.nan_to_num(row, nan=0.0))
            if len(abs_row) > 0:
                peak_idx = int(np.argmax(abs_row))
                peak_r = float(abs_row[peak_idx])
                locked_scale = self.scales[peak_idx]
            else:
                peak_r = 0.0
                locked_scale = self.scales[0]

            if custom_gains is not None and i < len(custom_gains):
                gain = float(custom_gains[i])
            else:
                gain = float(peak_r - abs(raw_1s))

            self.records.append(
                HeatmapPairRecord(
                    pair=pair,
                    correlations=row.copy(),
                    raw_1s=raw_1s,
                    locked_scale=locked_scale,
                    peak_r=peak_r,
                    gain=gain,
                )
            )

    def set_data(
        self,
        matrix: np.ndarray,
        pairs: Sequence[tuple[str, str]],
        gains: Optional[Sequence[float]] = None,
    ) -> None:
        self.pairs = [tuple(sorted(p)) for p in pairs]
        self.matrix = np.asarray(matrix, dtype=float)
        self._rebuild_records(gains)

    def clamp_pair_index(self, idx: int) -> int:
        n = len(self.pairs)
        if n == 0:
            return 0
        return min(n - 1, max(0, idx))

    def clamp_scale_index(self, idx: int) -> int:
        n = len(self.scales)
        if n == 0:
            return 0
        return min(n - 1, max(0, idx))

    def get_filtered_records(self, threshold: Optional[float] = None) -> list[HeatmapPairRecord]:
        t = self.threshold if threshold is None else threshold
        return [rec for rec in self.records if rec.peak_r >= t]

    def sort_by_gain(self, reverse: bool = True) -> None:
        self.records.sort(key=lambda rec: rec.gain, reverse=reverse)
        self.pairs = [rec.pair for rec in self.records]
        if len(self.records) > 0:
            self.matrix = np.array([rec.correlations for rec in self.records])


class HeatmapView(QWidget):
    """Multi-scale Dyadic Correlation Heatmap Inspector."""

    cell_hovered = pyqtSignal(int, int)
    threshold_changed = pyqtSignal(float)

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.model = HeatmapModel()
        self.threshold: float = 0.55
        self.hovered_cell: Optional[tuple[int, int]] = None

    def set_data(
        self,
        matrix: np.ndarray,
        pairs: Sequence[tuple[str, str]],
        gains: Optional[Sequence[float]] = None,
    ) -> None:
        self.model.set_data(matrix, pairs, gains)
        if hasattr(self, "update"):
            self.update()

    def set_threshold(self, threshold: float) -> None:
        self.threshold = float(threshold)
        self.model.threshold = float(threshold)
        if hasattr(self.threshold_changed, "emit"):
            self.threshold_changed.emit(self.threshold)
        if hasattr(self, "update"):
            self.update()

    def get_threshold(self) -> float:
        return self.threshold

    def sort_by_gain(self, reverse: bool = True) -> None:
        self.model.sort_by_gain(reverse=reverse)
        if hasattr(self, "update"):
            self.update()

    def clamp_pair_index(self, idx: int) -> int:
        return self.model.clamp_pair_index(idx)

    def clamp_scale_index(self, idx: int) -> int:
        return self.model.clamp_scale_index(idx)

    def get_grid_dimensions(self) -> tuple[int, int]:
        return self.model.matrix.shape

    def get_filtered_pairs(self, threshold: Optional[float] = None) -> list[tuple[tuple[str, str], float]]:
        t = self.threshold if threshold is None else threshold
        recs = self.model.get_filtered_records(t)
        return [(rec.pair, rec.peak_r) for rec in recs]

    def get_cell_tooltip(self, pair_idx: int, scale_idx: int) -> str:
        p_idx = self.clamp_pair_index(pair_idx)
        s_idx = self.clamp_scale_index(scale_idx)
        if not self.model.records:
            return ""

        rec = self.model.records[p_idx]
        corr = rec.correlations[s_idx]
        scale_label = self.model.scale_labels[s_idx]
        gain_str = f"Gain: +{rec.gain:.3f}" if rec.gain >= 0 else f"Gain: {rec.gain:.3f}"
        corr_str = "NaN" if np.isnan(corr) else f"{corr:.3f}"

        return (
            f"Pair: {rec.pair[0]} ↔ {rec.pair[1]}\n"
            f"Scale: {scale_label}\n"
            f"Correlation: {corr_str}\n"
            f"{gain_str}\n"
            f"Locked Scale: {rec.locked_scale}s"
        )

    def get_cell_color(self, pair_idx: int, scale_idx: int) -> str:
        p_idx = self.clamp_pair_index(pair_idx)
        s_idx = self.clamp_scale_index(scale_idx)
        if not self.model.records:
            return "#808080"

        val = self.model.records[p_idx].correlations[s_idx]
        if np.isnan(val):
            return "#808080"

        v = float(np.clip(abs(val), 0.0, 1.0))
        if v < 0.3:
            return "#1a2a3a"
        elif v < 0.55:
            return "#00adb5"
        elif v < 0.8:
            return "#f1c40f"
        else:
            return "#e67e22"

    def render_headless(self) -> dict[str, Any]:
        dim = self.get_grid_dimensions()
        filtered = self.get_filtered_pairs()
        return {
            "grid_dimensions": dim,
            "total_pairs": dim[0],
            "total_scales": dim[1],
            "scale_labels": list(self.model.scale_labels),
            "threshold": self.threshold,
            "filtered_pairs_count": len(filtered),
        }
