from __future__ import annotations

import sys
import time
import uuid
from pathlib import Path
from typing import List, Optional
import mss
import numpy as np
from PySide6.QtCore import QObject, QPoint, QTimer, Signal
from PySide6.QtGui import QIcon
from PySide6.QtWidgets import QApplication, QMessageBox

from .config import AppConfig
from .engine.classifier import MoveQualityClassifier
from .engine.pv_stepper import PvStepper
from .engine.uci_manager import AsyncEngineRunner
from .models import BoardPreset, BoardRect, DetectedBoardState, EngineProfile, PlayedMoveReview, PvLine
from .overlay.arrows_overlay import BoardArrowOverlay
from .overlay.region_selector import ScreenRegionSelector
from .ui.control_panel import ControlPanelWindow
from .vision.board_finder import find_board_in_frame
from .vision.classifier import TemplatePieceClassifier
from .vision.detector import AnyPositionBoardDetector
from .vision.fen_builder import FenBuilder
from .vision.template_extractor import TemplatePackManager


class EngineSignalBridge(QObject):
    """Thread-safe bridge marshaling background UCI callbacks onto the Qt main thread."""

    pv_ready = Signal(str, object, bool)
    engine_error = Signal(str)


def main() -> None:
    if sys.platform == "win32":
        try:
            import ctypes

            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("stf6.LiveChessAnalyzer.v2")
        except Exception:
            pass

    app = QApplication(sys.argv)
    app.setApplicationName("LCA — Live Chess Analyzer")
    _base_dir = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent.parent))
    _app_icon: Optional[QIcon] = None
    for _cand in (_base_dir / "assets" / "lca_icon.png", _base_dir / "assets" / "lca_icon.ico"):
        if _cand.exists():
            _loaded_icon = QIcon(str(_cand))
            if not _loaded_icon.isNull():
                _app_icon = _loaded_icon
                app.setWindowIcon(_loaded_icon)
                break

    config = AppConfig.load()
    template_mgr = TemplatePackManager()
    classifier = TemplatePieceClassifier()

    active_preset = config.get_active_preset()
    loaded_pack = template_mgr.load_pack(active_preset.template_pack)
    if loaded_pack is not None:
        classifier.set_template_pack(loaded_pack)

    detector = AnyPositionBoardDetector(
        classifier=classifier,
        flipped=active_preset.flipped,
        stability_polls=1,
        require_both_kings=loaded_pack is not None,
    )
    stepper = PvStepper()
    runner = AsyncEngineRunner()
    bridge = EngineSignalBridge()

    overlay = BoardArrowOverlay()
    selector = ScreenRegionSelector()
    panel = ControlPanelWindow(config, template_packs=template_mgr.list_packs(), app_icon=_app_icon)

    current_rect: BoardRect = active_preset.rect
    current_fen: Optional[str] = None
    prev_fen: Optional[str] = None
    prev_pvs: List[PvLine] = []
    last_move_review: Optional[PlayedMoveReview] = None
    turn_override: Optional[str] = None

    sct = mss.mss()

    def _screen_and_dpr(rect: Optional[BoardRect] = None):
        screen = None
        if rect is not None:
            screen = QApplication.screenAt(QPoint(rect.x + rect.width // 2, rect.y + rect.height // 2))
        if screen is None:
            screen = QApplication.primaryScreen()
        dpr = float(screen.devicePixelRatio()) if screen is not None else 1.0
        return screen, max(1.0, dpr)

    def grab_full_screen() -> tuple[np.ndarray, dict, float]:
        screen, dpr = _screen_and_dpr()
        mon = sct.monitors[1] if len(sct.monitors) > 1 else sct.monitors[0]
        img = np.array(sct.grab(mon))[:, :, :3]
        return img, mon, dpr

    def grab_rect(rect: BoardRect) -> np.ndarray:
        screen, dpr = _screen_and_dpr(rect)
        if screen is not None and dpr != 1.0:
            geo = screen.geometry()
            phys_x = int(round(geo.x() * dpr + (rect.x - geo.x()) * dpr))
            phys_y = int(round(geo.y() * dpr + (rect.y - geo.y()) * dpr))
            phys_w = max(64, int(round(rect.width * dpr)))
            phys_h = max(64, int(round(rect.height * dpr)))
        else:
            phys_x, phys_y, phys_w, phys_h = rect.x, rect.y, rect.width, rect.height
        mon = {"left": phys_x, "top": phys_y, "width": phys_w, "height": phys_h}
        return np.array(sct.grab(mon))[:, :, :3]

    def refresh_overlay() -> None:
        if current_rect.is_valid():
            geo = overlay.geometry()
            if (
                geo.x() != current_rect.x
                or geo.y() != current_rect.y
                or geo.width() != current_rect.width
                or geo.height() != current_rect.height
            ):
                overlay.setGeometry(current_rect.x, current_rect.y, current_rect.width, current_rect.height)
            if not overlay.isVisible():
                overlay.show()
                overlay.raise_()
        step_views = stepper.visible_continuation(max_ghosts=config.overlay.continuation_ghosts)
        overlay.update_state(
            board_rect=current_rect,
            flipped=detector.flipped,
            pv_lines=stepper.lines,
            selected_pv_index=stepper.selected_pv_idx,
            step_views=step_views,
            last_move_review=last_move_review,
            settings=config.overlay,
        )
        panel.update_pv_lines(stepper.lines, stepper.selected_pv_idx, stepper.ply_index, step_views)
        panel.set_last_move_review(last_move_review)

    def start_engine_for_profile(profile: EngineProfile) -> None:
        if not profile.executable_path or not Path(profile.executable_path).exists():
            panel.rebuild_uci_options({}, {})
            return
        try:
            specs = runner.load_profile(profile)
            panel.rebuild_uci_options(specs, profile.options)
            if current_fen:
                trigger_analysis(current_fen)
        except Exception as exc:
            QMessageBox.warning(panel, "Engine Load Error", f"Failed to start engine:\n{exc}")

    def trigger_analysis(fen: str, is_manual: bool = False) -> bool:
        nonlocal current_fen, prev_fen, prev_pvs
        safe_fen, err_msg = FenBuilder.validate_fen_for_engine(
            fen, auto_flip_turn=(not is_manual and turn_override is None)
        )
        if safe_fen is None:
            if is_manual:
                panel.set_fen_text(f"Invalid FEN — {err_msg}")
            elif current_fen is None:
                panel.set_fen_text(f"Vision rejected ({err_msg}) | raw: {fen.split()[0]}")
            return False

        position_changed = current_fen != safe_fen
        if current_fen and position_changed:
            prev_fen = current_fen
            prev_pvs = list(stepper.lines)
        current_fen = safe_fen
        if runner.engine is None:
            panel.set_fen_text(f"{safe_fen}  (Load a UCI engine via Browse... to analyze)")
            return True

        # Clear stale arrows from the previous move immediately so they never linger
        if position_changed:
            stepper.set_lines([])
            refresh_overlay()

        panel.set_fen_text(safe_fen)
        max_lines = int(config.get_active_engine().options.get("MultiPV", 3))
        runner.analyze_async(
            safe_fen,
            max_lines=max_lines,
            on_update=lambda f, lines, final: bridge.pv_ready.emit(f, lines, final),
            on_error=lambda msg: bridge.engine_error.emit(msg),
        )
        return True

    def on_pv_ready(fen: str, lines: List[PvLine], is_final: bool) -> None:
        nonlocal last_move_review
        if fen != current_fen:
            return
        stepper.set_lines(lines, preserve_selection=not is_final)
        if is_final and prev_fen and prev_pvs and lines:
            board_part = fen.split()[0]
            inferred = FenBuilder.infer_last_move(prev_fen, board_part)
            if inferred is not None:
                last_move_review = MoveQualityClassifier.review_played_move(prev_fen, inferred, prev_pvs, lines)
        refresh_overlay()

    bridge.pv_ready.connect(on_pv_ready)
    bridge.engine_error.connect(lambda msg: panel.set_fen_text(f"Engine error: {msg}"))

    def apply_new_rect(rect: BoardRect) -> None:
        nonlocal current_rect, current_fen, last_analyzed_thumb, prev_poll_thumb, settled_frames
        current_rect = rect
        current_fen = None
        last_analyzed_thumb = None
        prev_poll_thumb = None
        settled_frames = 0
        detector.auto_orientation = True
        preset = config.get_active_preset()
        preset.rect = rect
        config.save()
        detector.reset_stability()
        panel.set_rect_status(rect)
        refresh_overlay()

    selector.region_selected.connect(apply_new_rect)
    panel.select_region_requested.connect(selector.begin_selection)

    def on_auto_detect(silent: bool = False) -> bool:
        was_visible = overlay.isVisible()
        if was_visible and not silent:
            overlay.hide()
            QApplication.processEvents()

        monitors = sct.monitors[1:] if len(sct.monitors) > 1 else [sct.monitors[0]]
        found_logical: Optional[BoardRect] = None
        for mon in monitors:
            shot = np.array(sct.grab(mon))[:, :, :3]
            found = find_board_in_frame(shot)
            if found is not None:
                phys_cx = int(mon.get("left", 0)) + found.x + found.width // 2
                phys_cy = int(mon.get("top", 0)) + found.y + found.height // 2
                matched_screen = QApplication.primaryScreen()
                for scr in QApplication.screens():
                    sdpr = max(1.0, float(scr.devicePixelRatio()))
                    g = scr.geometry()
                    if (
                        g.x() * sdpr <= phys_cx <= (g.x() + g.width()) * sdpr
                        and g.y() * sdpr <= phys_cy <= (g.y() + g.height()) * sdpr
                    ):
                        matched_screen = scr
                        break
                dpr = max(1.0, float(matched_screen.devicePixelRatio())) if matched_screen is not None else 1.0
                found_logical = BoardRect(
                    x=int(round((int(mon.get("left", 0)) + found.x) / dpr)),
                    y=int(round((int(mon.get("top", 0)) + found.y) / dpr)),
                    width=max(64, int(round(found.width / dpr))),
                    height=max(64, int(round(found.height / dpr))),
                )
                break

        if found_logical is None:
            if not silent:
                if was_visible:
                    refresh_overlay()
                QMessageBox.information(
                    panel,
                    "Auto-Detect Board",
                    "Could not find an 8x8 chess board automatically. Try 'Select Region (Drag)' instead.",
                )
            return False

        # In silent mode, skip redundant updates if the board hasn't actually moved
        if silent and current_rect.is_valid():
            if (
                abs(found_logical.x - current_rect.x) <= 4
                and abs(found_logical.y - current_rect.y) <= 4
                and abs(found_logical.width - current_rect.width) <= 6
                and abs(found_logical.height - current_rect.height) <= 6
            ):
                return False

        apply_new_rect(found_logical)
        return True

    panel.auto_detect_board_requested.connect(lambda: on_auto_detect(silent=False))

    def on_preset_selected(name: str) -> None:
        nonlocal current_rect
        if name not in config.board_presets:
            return
        config.active_preset = name
        preset = config.get_active_preset()
        current_rect = preset.rect
        detector.set_flipped(preset.flipped)
        detector.reset_stability()
        pack = template_mgr.load_pack(preset.template_pack)
        if pack is not None:
            classifier.set_template_pack(pack)
            detector.require_both_kings = True
        panel.refresh_presets(config)
        panel.refresh_template_packs(template_mgr.list_packs(), preset.template_pack)
        config.save()
        refresh_overlay()

    def on_save_preset(name: str) -> None:
        preset = BoardPreset(
            name=name,
            rect=current_rect,
            flipped=detector.flipped,
            template_pack=config.get_active_preset().template_pack,
        )
        config.board_presets[name] = preset
        config.active_preset = name
        config.save()
        panel.refresh_presets(config)

    def on_delete_preset(name: str) -> None:
        if len(config.board_presets) <= 1 or name not in config.board_presets:
            return
        del config.board_presets[name]
        config.active_preset = next(iter(config.board_presets))
        config.save()
        on_preset_selected(config.active_preset)

    panel.preset_selected.connect(on_preset_selected)
    panel.save_preset_requested.connect(on_save_preset)
    panel.delete_preset_requested.connect(on_delete_preset)

    def on_flip(flipped: bool) -> None:
        nonlocal current_fen, last_analyzed_thumb, prev_poll_thumb, settled_frames
        detector.auto_orientation = False
        detector.set_flipped(flipped)
        panel.set_flipped_state(flipped)
        current_fen = None
        last_analyzed_thumb = None
        prev_poll_thumb = None
        settled_frames = 0
        config.get_active_preset().flipped = flipped
        config.save()
        refresh_overlay()

    def on_turn_override(mode: str) -> None:
        nonlocal turn_override
        turn_override = None if mode == "auto" else mode
        if detector._last_grid is not None:
            st = DetectedBoardState(piece_grid=detector._last_grid, flipped=detector.flipped)
            trigger_analysis(FenBuilder.build_fen(st, turn_override=turn_override))

    def on_capture_templates(pack_name: str, source_fen: str) -> None:
        nonlocal current_fen, last_analyzed_thumb, prev_poll_thumb, settled_frames
        current_fen = None
        last_analyzed_thumb = None
        prev_poll_thumb = None
        settled_frames = 0
        was_visible = overlay.isVisible()
        if was_visible:
            overlay.hide()
            QApplication.processEvents()
        try:
            shot = grab_rect(current_rect)
            local_rect = BoardRect(0, 0, int(shot.shape[1]), int(shot.shape[0]))
            pack = template_mgr.extract_from_fen(
                shot, local_rect, fen=source_fen, flipped=detector.flipped, pack_name=pack_name
            )
            template_mgr.save_pack(pack)
            classifier.set_template_pack(pack)
            detector.require_both_kings = True
            detector.reset_stability()
            config.get_active_preset().template_pack = pack.name
            config.save()
            panel.refresh_template_packs(template_mgr.list_packs(), pack.name)
            panel.set_fen_text(f"Templates saved as '{pack.name}' — scanning board...")
        except Exception as exc:
            QMessageBox.warning(panel, "Template Capture Error", str(exc))
        finally:
            if was_visible:
                refresh_overlay()

    def on_template_pack_selected(pack_name: str) -> None:
        nonlocal current_fen, last_analyzed_thumb, prev_poll_thumb, settled_frames
        current_fen = None
        last_analyzed_thumb = None
        prev_poll_thumb = None
        settled_frames = 0
        pack = template_mgr.load_pack(pack_name)
        if pack is not None:
            classifier.set_template_pack(pack)
            detector.require_both_kings = True
            config.get_active_preset().template_pack = pack_name
        else:
            detector.require_both_kings = False
            config.get_active_preset().template_pack = ""
        config.save()
        detector.reset_stability()

    panel.flip_toggled.connect(on_flip)
    panel.turn_override_changed.connect(on_turn_override)
    panel.manual_fen_submitted.connect(lambda f: trigger_analysis(f, is_manual=True) if f else None)
    panel.capture_templates_requested.connect(on_capture_templates)
    panel.template_pack_selected.connect(on_template_pack_selected)

    panel.pv_selected.connect(lambda idx: (stepper.select_pv(idx), refresh_overlay()))
    panel.pv_step_prev.connect(lambda: (stepper.step_prev(), refresh_overlay()))
    panel.pv_step_next.connect(lambda: (stepper.step_next(), refresh_overlay()))
    panel.pv_step_reset.connect(lambda: (stepper.reset_ply(), refresh_overlay()))

    def on_show_all(checked: bool) -> None:
        config.overlay.show_all_lines = checked
        config.save()
        refresh_overlay()

    def on_show_last_badge(checked: bool) -> None:
        config.overlay.show_last_move_badge = checked
        config.save()
        refresh_overlay()

    def on_opacity(val: float) -> None:
        config.overlay.arrow_opacity = val
        config.save()
        refresh_overlay()

    def on_overlay_mode(enabled: bool) -> None:
        config.overlay.window_overlay_mode = enabled
        config.save()

    def on_hud_opacity(val: float) -> None:
        config.overlay.hud_opacity = val
        config.save()

    panel.show_all_pvs_toggled.connect(on_show_all)
    panel.show_last_move_badge_toggled.connect(on_show_last_badge)
    panel.arrow_opacity_changed.connect(on_opacity)
    panel.overlay_mode_toggled.connect(on_overlay_mode)
    panel.hud_opacity_changed.connect(on_hud_opacity)

    def on_engine_profile_selected(profile_id: str) -> None:
        config.active_engine_id = profile_id
        config.save()
        panel.refresh_engine_profiles(config)
        start_engine_for_profile(config.get_active_engine())

    def on_engine_profile_added(name: str) -> None:
        curr = config.get_active_engine()
        new_prof = EngineProfile(
            id=f"eng-{uuid.uuid4().hex[:8]}",
            name=name,
            executable_path=curr.executable_path,
            options=dict(curr.options),
            movetime_ms=curr.movetime_ms,
            max_depth=curr.max_depth,
        )
        config.upsert_engine_profile(new_prof)
        config.active_engine_id = new_prof.id
        config.save()
        panel.refresh_engine_profiles(config)
        start_engine_for_profile(new_prof)

    def on_engine_profile_deleted(profile_id: str) -> None:
        if config.delete_engine_profile(profile_id):
            config.save()
            panel.refresh_engine_profiles(config)
            start_engine_for_profile(config.get_active_engine())

    def on_engine_path(path_str: str) -> None:
        prof = config.get_active_engine()
        prof.executable_path = path_str
        config.save()
        start_engine_for_profile(prof)

    def on_movetime(ms: int) -> None:
        prof = config.get_active_engine()
        prof.movetime_ms = ms
        config.save()
        if current_fen:
            trigger_analysis(current_fen)

    def on_depth(depth: int) -> None:
        prof = config.get_active_engine()
        prof.max_depth = depth if depth > 0 else None
        config.save()
        if current_fen:
            trigger_analysis(current_fen)

    def on_uci_option(name: str, value: object) -> None:
        prof = config.get_active_engine()
        prof.options[name] = value
        config.save()
        if runner.engine is not None:
            runner.engine.set_option(name, value)
            if current_fen:
                trigger_analysis(current_fen)

    def on_uci_button(name: str) -> None:
        if runner.engine is not None:
            runner.engine.trigger_button_option(name)

    panel.engine_profile_selected.connect(on_engine_profile_selected)
    panel.engine_profile_added.connect(on_engine_profile_added)
    panel.engine_profile_deleted.connect(on_engine_profile_deleted)
    panel.engine_path_selected.connect(on_engine_path)
    panel.engine_movetime_changed.connect(on_movetime)
    panel.engine_depth_changed.connect(on_depth)
    panel.uci_option_changed.connect(on_uci_option)
    panel.uci_button_triggered.connect(on_uci_button)

    prev_poll_thumb: Optional[np.ndarray] = None
    last_analyzed_thumb: Optional[np.ndarray] = None
    settled_frames: int = 0
    last_valid_board_ts: float = time.monotonic()
    last_auto_detect_ts: float = 0.0
    startup_auto_checked: bool = False

    def poll_screen() -> None:
        nonlocal prev_poll_thumb, last_analyzed_thumb, settled_frames
        nonlocal last_valid_board_ts, last_auto_detect_ts, startup_auto_checked, current_fen

        now = time.monotonic()

        # Silent startup auto-detect if saved region is missing/invalid
        if not current_rect.is_valid():
            if (now - last_auto_detect_ts) >= 3.0:
                last_auto_detect_ts = now
                on_auto_detect(silent=True)
            return

        if not classifier.pack.has_templates():
            if not startup_auto_checked and (now - last_auto_detect_ts) >= 0.4:
                startup_auto_checked = True
                last_auto_detect_ts = now
                on_auto_detect(silent=True)
            if current_fen is None:
                panel.set_fen_text(
                    "Calibrate: Open starting position & click 'Capture Start' in ⚙ → Board (or paste a FEN)."
                )
            return

        try:
            shot = grab_rect(current_rect)
            # Two-frame motion-settle gate (50ms poll):
            # - Skips classification while a piece is sliding (0% CPU waste on blurry frames)
            # - Locks in 1-shot ~50ms after the piece lands (catches instant premoves)
            thumb = shot[::6, ::6]
            if prev_poll_thumb is not None and thumb.shape == prev_poll_thumb.shape:
                motion_diff = float(np.max(np.abs(thumb.astype(np.int16) - prev_poll_thumb.astype(np.int16))))
                if motion_diff >= 4.0:
                    prev_poll_thumb = thumb.copy()
                    settled_frames = 0
                    return
                settled_frames += 1
            else:
                prev_poll_thumb = thumb.copy()
                settled_frames = 0
                return

            # If this exact settled frame was already successfully analyzed, stay idle at ~0% CPU
            if (
                last_analyzed_thumb is not None
                and thumb.shape == last_analyzed_thumb.shape
                and current_fen is not None
            ):
                if float(np.max(np.abs(thumb.astype(np.int16) - last_analyzed_thumb.astype(np.int16)))) < 4.0:
                    last_valid_board_ts = now
                    return

            # Wait for 1 settled poll (2 consecutive identical frames = 50ms) before classifying
            if settled_frames < 1:
                return

            local_rect = BoardRect(x=0, y=0, width=int(shot.shape[1]), height=int(shot.shape[0]))
            prev_grid = [row[:] for row in detector._last_grid] if detector._last_grid is not None else None
            det = detector.detect_from_frame(shot, local_rect, turn_override=turn_override)
            if det is not None:
                last_valid_board_ts = now
                startup_auto_checked = True
                if panel.flip_btn.isChecked() != det.flipped:
                    panel.set_flipped_state(det.flipped)
                    config.get_active_preset().flipped = det.flipped
                    refresh_overlay()
                fen = FenBuilder.build_fen(
                    det,
                    turn_override=turn_override,
                    prev_grid=prev_grid,
                    prev_fen=current_fen,
                )
                if fen != current_fen:
                    accepted = trigger_analysis(fen, is_manual=False)
                    if accepted:
                        last_analyzed_thumb = thumb.copy()
                else:
                    last_analyzed_thumb = thumb.copy()
            else:
                # Board not valid in current region (e.g. browser moved, resized, or switched tabs).
                # After 2.0s without a valid board, hide stale arrows and silently auto-detect every 3.0s.
                if (now - last_valid_board_ts) >= 2.0:
                    if overlay.isVisible() and stepper.lines:
                        stepper.set_lines([])
                        current_fen = None
                        refresh_overlay()
                    if (now - last_auto_detect_ts) >= 3.0:
                        last_auto_detect_ts = now
                        startup_auto_checked = True
                        on_auto_detect(silent=True)
                elif current_fen is None and detector.last_reject_reason:
                    panel.set_fen_text(
                        f"Waiting for valid board ({detector.last_reject_reason}) — ensure board was on starting position when capturing templates."
                    )
        except Exception as exc:
            panel.set_fen_text(f"Poll error: {exc}")

    timer = QTimer()
    timer.timeout.connect(poll_screen)
    timer.start(50)

    panel.show()
    start_engine_for_profile(config.get_active_engine())
    refresh_overlay()

    try:
        sys.exit(app.exec())
    finally:
        runner.shutdown()


if __name__ == "__main__":
    main()
