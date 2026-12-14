from __future__ import annotations

from dataclasses import dataclass, field, asdict
from enum import Enum
from typing import Any, Dict, List, Optional


class MoveClassification(str, Enum):
    BRILLIANT = "Brilliant"
    GREAT = "Great"
    BEST = "Best"
    GOOD = "Good"
    INACCURACY = "Inaccuracy"
    MISTAKE = "Mistake"
    BLUNDER = "Blunder"

    @property
    def symbol(self) -> str:
        return {
            MoveClassification.BRILLIANT: "!!",
            MoveClassification.GREAT: "!",
            MoveClassification.BEST: "★",
            MoveClassification.GOOD: "✓",
            MoveClassification.INACCURACY: "?!",
            MoveClassification.MISTAKE: "?",
            MoveClassification.BLUNDER: "??",
        }[self]

    @property
    def color_hex(self) -> str:
        return {
            MoveClassification.BRILLIANT: "#1BADA6",
            MoveClassification.GREAT: "#5C8BB0",
            MoveClassification.BEST: "#81B64C",
            MoveClassification.GOOD: "#96AF8B",
            MoveClassification.INACCURACY: "#F7C631",
            MoveClassification.MISTAKE: "#E6912C",
            MoveClassification.BLUNDER: "#CA3431",
        }[self]

    @property
    def arrow_gradient(self) -> tuple[str, str]:
        """Classic Chess.com / Take Take Take (tail_hex, head_hex) arrow colors matching each badge."""
        return {
            MoveClassification.BRILLIANT: ("#179892", "#26D0CE"),
            MoveClassification.GREAT: ("#4A7CA5", "#60A5FA"),
            MoveClassification.BEST: ("#72A83E", "#96C952"),
            MoveClassification.GOOD: ("#83A374", "#A4C293"),
            MoveClassification.INACCURACY: ("#E5B21E", "#FCD34D"),
            MoveClassification.MISTAKE: ("#D97E1A", "#FB923C"),
            MoveClassification.BLUNDER: ("#B92B27", "#EF4444"),
        }[self]


@dataclass
class BoardRect:
    x: int
    y: int
    width: int
    height: int

    def is_valid(self) -> bool:
        return self.width >= 64 and self.height >= 64

    def to_dict(self) -> Dict[str, int]:
        return {"x": int(self.x), "y": int(self.y), "width": int(self.width), "height": int(self.height)}

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "BoardRect":
        return cls(
            x=int(data.get("x", 100)),
            y=int(data.get("y", 100)),
            width=int(data.get("width", 640)),
            height=int(data.get("height", 640)),
        )


@dataclass
class BoardPreset:
    name: str
    rect: BoardRect
    flipped: bool = False
    template_pack: str = "default"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "rect": self.rect.to_dict(),
            "flipped": bool(self.flipped),
            "template_pack": self.template_pack,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "BoardPreset":
        return cls(
            name=str(data.get("name", "Default")),
            rect=BoardRect.from_dict(data.get("rect", {})),
            flipped=bool(data.get("flipped", False)),
            template_pack=str(data.get("template_pack", "default")),
        )


@dataclass
class DetectedBoardState:
    piece_grid: List[List[str]]
    flipped: bool = False
    turn: Optional[str] = None
    confidence: float = 1.0
    highlighted_squares: List[str] = field(default_factory=list)

    def to_board_fen_part(self) -> str:
        ranks: List[str] = []
        for r in range(8):
            empty = 0
            parts: List[str] = []
            for c in range(8):
                ch = self.piece_grid[r][c]
                if not ch or ch == ".":
                    empty += 1
                else:
                    if empty > 0:
                        parts.append(str(empty))
                        empty = 0
                    parts.append(ch)
            if empty > 0:
                parts.append(str(empty))
            ranks.append("".join(parts))
        return "/".join(ranks)


@dataclass
class UciOptionSpec:
    name: str
    opt_type: str
    default: Any = None
    min_val: Optional[int] = None
    max_val: Optional[int] = None
    choices: List[str] = field(default_factory=list)


@dataclass
class EngineProfile:
    id: str
    name: str
    executable_path: str
    options: Dict[str, Any] = field(default_factory=lambda: {
        "MultiPV": 3,
        "Threads": 2,
        "Hash": 128,
    })
    movetime_ms: int = 350
    max_depth: Optional[int] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "EngineProfile":
        return cls(
            id=str(data.get("id", "default-engine")),
            name=str(data.get("name", "UCI Engine")),
            executable_path=str(data.get("executable_path", "")),
            options=dict(data.get("options", {"MultiPV": 3, "Threads": 2, "Hash": 128})),
            movetime_ms=int(data.get("movetime_ms", 350)),
            max_depth=int(data["max_depth"]) if data.get("max_depth") is not None else None,
        )


@dataclass
class OverlaySettings:
    show_all_lines: bool = True
    show_badges: bool = True
    show_last_move_badge: bool = True
    arrow_opacity: float = 0.88
    continuation_ghosts: int = 2
    window_overlay_mode: bool = False
    hud_opacity: float = 0.76

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "OverlaySettings":
        return cls(
            show_all_lines=bool(data.get("show_all_lines", True)),
            show_badges=bool(data.get("show_badges", True)),
            show_last_move_badge=bool(data.get("show_last_move_badge", True)),
            arrow_opacity=float(data.get("arrow_opacity", 0.88)),
            continuation_ghosts=int(data.get("continuation_ghosts", 2)),
            window_overlay_mode=bool(data.get("window_overlay_mode", False)),
            hud_opacity=float(data.get("hud_opacity", 0.76)),
        )


@dataclass
class PvLine:
    multipv: int
    uci_moves: List[str]
    san_moves: List[str]
    score_cp: Optional[int] = None
    mate_in: Optional[int] = None
    depth: int = 0
    win_prob: float = 0.5
    classification: MoveClassification = MoveClassification.GOOD

    @property
    def score_label(self) -> str:
        if self.mate_in is not None:
            sign = "+" if self.mate_in > 0 else ""
            return f"M{sign}{self.mate_in}"
        if self.score_cp is None:
            return "0.00"
        return f"{self.score_cp / 100.0:+.2f}"


@dataclass
class PlayedMoveReview:
    uci_move: str
    san_move: str
    to_square: str
    classification: MoveClassification
    eval_label: str
