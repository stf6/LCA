from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

from ..models import PvLine


@dataclass
class StepMoveView:
    ply_index: int
    uci_move: str
    san_move: str
    is_active: bool


class PvStepper:
    """Interactive Take Take Take-style step-through controller for Principal Variations."""

    def __init__(self) -> None:
        self.lines: List[PvLine] = []
        self.selected_pv_idx: int = 0
        self.ply_index: int = 0

    def set_lines(self, lines: List[PvLine], preserve_selection: bool = False) -> None:
        self.lines = list(lines)
        if not self.lines:
            self.selected_pv_idx = 0
            self.ply_index = 0
            return
        if not preserve_selection or self.selected_pv_idx >= len(self.lines):
            self.selected_pv_idx = 0
        self.ply_index = 0

    def select_pv(self, pv_idx: int) -> None:
        if not self.lines:
            self.selected_pv_idx = 0
            self.ply_index = 0
            return
        self.selected_pv_idx = max(0, min(pv_idx, len(self.lines) - 1))
        self.ply_index = 0

    @property
    def active_line(self) -> Optional[PvLine]:
        if not self.lines:
            return None
        return self.lines[self.selected_pv_idx]

    @property
    def max_ply(self) -> int:
        line = self.active_line
        return max(0, len(line.uci_moves) - 1) if line and line.uci_moves else 0

    def step_next(self) -> int:
        if self.ply_index < self.max_ply:
            self.ply_index += 1
        return self.ply_index

    def step_prev(self) -> int:
        if self.ply_index > 0:
            self.ply_index -= 1
        return self.ply_index

    def reset_ply(self) -> int:
        self.ply_index = 0
        return self.ply_index

    def visible_continuation(self, max_ghosts: int = 2) -> List[StepMoveView]:
        line = self.active_line
        if not line or not line.uci_moves:
            return []
        start = max(0, self.ply_index - max(0, max_ghosts))
        views: List[StepMoveView] = []
        for idx in range(start, self.ply_index + 1):
            san = line.san_moves[idx] if idx < len(line.san_moves) else line.uci_moves[idx]
            views.append(
                StepMoveView(
                    ply_index=idx,
                    uci_move=line.uci_moves[idx],
                    san_move=san,
                    is_active=(idx == self.ply_index),
                )
            )
        return views
