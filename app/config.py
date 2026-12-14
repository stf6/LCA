from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

from .models import BoardPreset, BoardRect, EngineProfile, OverlaySettings


DEFAULT_CONFIG_DIR = Path.home() / ".livechessanalyzer_v2"


@dataclass
class AppConfig:
    board_presets: Dict[str, BoardPreset] = field(default_factory=lambda: {
        "Default": BoardPreset(name="Default", rect=BoardRect(100, 100, 640, 640), flipped=False)
    })
    active_preset: str = "Default"
    engine_profiles: List[EngineProfile] = field(default_factory=lambda: [
        EngineProfile(
            id="stockfish-default",
            name="Stockfish (Balanced)",
            executable_path="",
            options={"MultiPV": 3, "Threads": 2, "Hash": 128},
            movetime_ms=350,
            max_depth=None,
        )
    ])
    active_engine_id: str = "stockfish-default"
    overlay: OverlaySettings = field(default_factory=OverlaySettings)

    def get_active_preset(self) -> BoardPreset:
        if self.active_preset in self.board_presets:
            return self.board_presets[self.active_preset]
        if self.board_presets:
            first_key = next(iter(self.board_presets))
            self.active_preset = first_key
            return self.board_presets[first_key]
        default = BoardPreset(name="Default", rect=BoardRect(100, 100, 640, 640))
        self.board_presets["Default"] = default
        self.active_preset = "Default"
        return default

    def get_active_engine(self) -> EngineProfile:
        for prof in self.engine_profiles:
            if prof.id == self.active_engine_id:
                return prof
        if self.engine_profiles:
            self.active_engine_id = self.engine_profiles[0].id
            return self.engine_profiles[0]
        prof = EngineProfile(id="default-engine", name="UCI Engine", executable_path="")
        self.engine_profiles.append(prof)
        self.active_engine_id = prof.id
        return prof

    def upsert_engine_profile(self, profile: EngineProfile) -> None:
        for idx, existing in enumerate(self.engine_profiles):
            if existing.id == profile.id:
                self.engine_profiles[idx] = profile
                return
        self.engine_profiles.append(profile)

    def delete_engine_profile(self, profile_id: str) -> bool:
        if len(self.engine_profiles) <= 1:
            return False
        before = len(self.engine_profiles)
        self.engine_profiles = [p for p in self.engine_profiles if p.id != profile_id]
        if self.active_engine_id == profile_id and self.engine_profiles:
            self.active_engine_id = self.engine_profiles[0].id
        return len(self.engine_profiles) < before

    def save(self, path: Optional[Path] = None) -> Path:
        target = path or (DEFAULT_CONFIG_DIR / "config.json")
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "active_preset": self.active_preset,
            "board_presets": {k: v.to_dict() for k, v in self.board_presets.items()},
            "active_engine_id": self.active_engine_id,
            "engine_profiles": [p.to_dict() for p in self.engine_profiles],
            "overlay": self.overlay.to_dict(),
        }
        target.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return target

    @classmethod
    def load(cls, path: Optional[Path] = None) -> "AppConfig":
        target = path or (DEFAULT_CONFIG_DIR / "config.json")
        if not target.exists():
            return cls()
        try:
            raw = json.loads(target.read_text(encoding="utf-8"))
            presets = {
                k: BoardPreset.from_dict(v)
                for k, v in raw.get("board_presets", {}).items()
                if isinstance(v, dict)
            }
            profiles = [
                EngineProfile.from_dict(p)
                for p in raw.get("engine_profiles", [])
                if isinstance(p, dict)
            ]
            cfg = cls(
                board_presets=presets or cls().board_presets,
                active_preset=str(raw.get("active_preset", "Default")),
                engine_profiles=profiles or cls().engine_profiles,
                active_engine_id=str(raw.get("active_engine_id", "")),
                overlay=OverlaySettings.from_dict(raw.get("overlay", {})),
            )
            cfg.get_active_preset()
            cfg.get_active_engine()
            return cfg
        except Exception:
            return cls()
