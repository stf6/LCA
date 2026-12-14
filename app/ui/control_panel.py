from __future__ import annotations

import sys
from typing import Dict, List, Optional
from PySide6.QtCore import QPoint, Qt, Signal
from PySide6.QtGui import QIcon
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMainWindow,
    QPushButton,
    QScrollArea,
    QSlider,
    QSpinBox,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from ..config import AppConfig
from ..engine.pv_stepper import StepMoveView
from ..models import BoardRect, PlayedMoveReview, PvLine, UciOptionSpec


def _build_qss(overlay_mode: bool, hud_opacity: float) -> str:
    alpha = int(max(0.30, min(1.0, hud_opacity)) * 255)
    bg_shell = f"rgba(11, 15, 24, {alpha})" if overlay_mode else "#0D111A"
    border_shell = "1px solid rgba(148, 163, 184, 0.22)" if overlay_mode else "none"
    radius_shell = "14px" if overlay_mode else "0px"
    return f"""
QMainWindow {{
    background: transparent;
}}
QFrame#AppShell {{
    background-color: {bg_shell};
    border: {border_shell};
    border-radius: {radius_shell};
}}
QWidget {{
    color: #EEF2F8;
    font-family: "Segoe UI Variable", "Segoe UI", "Inter", sans-serif;
    font-size: 12px;
}}
QLabel {{
    background: transparent;
}}
QLabel#BrandTitle {{
    font-size: 13px;
    font-weight: 700;
    color: #F8FAFC;
    letter-spacing: 0.3px;
}}
QLabel#MutedLabel {{
    color: #7E8CA6;
    font-size: 11px;
}}
QLabel#StatusBanner {{
    color: #BAE6FD;
    background-color: rgba(14, 165, 233, 0.13);
    border: 1px solid rgba(56, 189, 248, 0.28);
    border-radius: 8px;
    padding: 5px 9px;
    font-size: 11px;
}}
QLabel#PvDetail {{
    color: #94A3B8;
    font-size: 11px;
    padding: 2px 3px;
    font-family: "Cascadia Mono", "Consolas", "Segoe UI", monospace;
}}
QPushButton {{
    background-color: rgba(30, 41, 59, 0.85);
    border: 1px solid rgba(148, 163, 184, 0.18);
    border-radius: 7px;
    padding: 5px 10px;
    color: #E2E8F0;
    font-weight: 500;
}}
QPushButton:hover {{
    background-color: rgba(51, 65, 85, 0.95);
    border-color: rgba(148, 163, 184, 0.35);
    color: #FFFFFF;
}}
QPushButton:pressed {{
    background-color: rgba(15, 23, 42, 0.95);
}}
QPushButton:checked {{
    background-color: #1BADA6;
    color: #071217;
    border-color: #26D0CE;
    font-weight: 700;
}}
QPushButton#TopPill {{
    background-color: rgba(255, 255, 255, 0.06);
    border: 1px solid rgba(255, 255, 255, 0.11);
    border-radius: 11px;
    padding: 3px 10px;
    font-size: 11px;
    color: #CBD5E1;
}}
QPushButton#TopPill:hover {{
    background-color: rgba(255, 255, 255, 0.13);
    border-color: rgba(255, 255, 255, 0.22);
    color: #FFFFFF;
}}
QPushButton#TopPill:checked {{
    background-color: #1BADA6;
    border-color: #2DD4BF;
    color: #041316;
    font-weight: 700;
}}
QPushButton#WinBtn {{
    background-color: transparent;
    border: none;
    border-radius: 6px;
    padding: 2px 6px;
    color: #94A3B8;
    font-weight: 700;
}}
QPushButton#WinBtn:hover {{
    background-color: rgba(255, 255, 255, 0.12);
    color: #FFFFFF;
}}
QPushButton#WinCloseBtn {{
    background-color: transparent;
    border: none;
    border-radius: 6px;
    padding: 2px 6px;
    color: #94A3B8;
    font-weight: 700;
}}
QPushButton#WinCloseBtn:hover {{
    background-color: #CA3431;
    color: #FFFFFF;
}}
QPushButton#StepBtn {{
    background-color: rgba(255, 255, 255, 0.05);
    border: 1px solid rgba(255, 255, 255, 0.09);
    border-radius: 7px;
    padding: 3px 8px;
    font-size: 11px;
    color: #CBD5E1;
}}
QPushButton#StepBtn:hover {{
    background-color: rgba(255, 255, 255, 0.13);
    color: #FFFFFF;
}}
QLineEdit, QComboBox, QSpinBox {{
    background-color: rgba(15, 23, 42, 0.85);
    border: 1px solid rgba(148, 163, 184, 0.20);
    border-radius: 7px;
    padding: 4px 8px;
    color: #F1F5F9;
    selection-background-color: #1BADA6;
}}
QLineEdit:focus, QComboBox:focus, QSpinBox:focus {{
    border-color: #2DD4BF;
}}
QComboBox::drop-down {{
    border: none;
    width: 18px;
}}
QComboBox QAbstractItemView {{
    background-color: #111827;
    border: 1px solid #334155;
    selection-background-color: #1BADA6;
    selection-color: #071217;
}}
QTabWidget#SettingsTabs::pane {{
    border: 1px solid rgba(148, 163, 184, 0.14);
    border-radius: 10px;
    background-color: rgba(15, 23, 42, 0.72);
    padding: 6px;
}}
QTabBar::tab {{
    background-color: transparent;
    color: #7E8CA6;
    padding: 5px 14px;
    margin-right: 4px;
    border-top-left-radius: 7px;
    border-top-right-radius: 7px;
    font-weight: 600;
    font-size: 11px;
}}
QTabBar::tab:selected {{
    background-color: rgba(30, 41, 59, 0.90);
    color: #F8FAFC;
    border: 1px solid rgba(148, 163, 184, 0.18);
    border-bottom: none;
}}
QTabBar::tab:hover:!selected {{
    color: #CBD5E1;
}}
QScrollArea {{
    background: transparent;
    border: none;
}}
QCheckBox {{
    spacing: 7px;
    color: #CBD5E1;
}}
QSlider::groove:horizontal {{
    height: 4px;
    background: rgba(148, 163, 184, 0.22);
    border-radius: 2px;
}}
QSlider::handle:horizontal {{
    background: #2DD4BF;
    width: 13px;
    height: 13px;
    margin: -5px 0;
    border-radius: 6px;
}}
QFrame#Divider {{
    background-color: rgba(148, 163, 184, 0.12);
    max-height: 1px;
}}
"""


class ControlPanelWindow(QMainWindow):
    """Sleek compact chess HUD with Normal vs Frameless Overlay mode and collapsible tabbed Settings."""

    select_region_requested = Signal()
    auto_detect_board_requested = Signal()
    preset_selected = Signal(str)
    save_preset_requested = Signal(str)
    delete_preset_requested = Signal(str)
    flip_toggled = Signal(bool)
    turn_override_changed = Signal(str)
    manual_fen_submitted = Signal(str)

    capture_templates_requested = Signal(str, str)
    template_pack_selected = Signal(str)

    pv_selected = Signal(int)
    pv_step_prev = Signal()
    pv_step_next = Signal()
    pv_step_reset = Signal()
    show_all_pvs_toggled = Signal(bool)
    show_last_move_badge_toggled = Signal(bool)
    arrow_opacity_changed = Signal(float)
    overlay_mode_toggled = Signal(bool)
    hud_opacity_changed = Signal(float)

    engine_profile_selected = Signal(str)
    engine_profile_added = Signal(str)
    engine_profile_deleted = Signal(str)
    engine_path_selected = Signal(str)
    engine_movetime_changed = Signal(int)
    engine_depth_changed = Signal(int)
    uci_option_changed = Signal(str, object)
    uci_button_triggered = Signal(str)

    def __init__(self, config: AppConfig, template_packs: Optional[List[str]] = None, app_icon: Optional[QIcon] = None) -> None:
        super().__init__()
        self.config = config
        self._overlay_mode: bool = False
        self._hud_opacity: float = config.overlay.hud_opacity
        self._drag_offset: Optional[QPoint] = None
        self._base_flags = self.windowFlags()
        self._last_fen_text: str = ""
        self._alert_visible: bool = False

        self._app_icon: Optional[QIcon] = app_icon
        self.setWindowTitle("LCA — Live Chess Analyzer")
        if self._app_icon is not None and not self._app_icon.isNull():
            self.setWindowIcon(self._app_icon)

        # Outer shell frame allows rounded translucent glass styling in Overlay mode
        self._shell = QFrame()
        self._shell.setObjectName("AppShell")
        self.setCentralWidget(self._shell)

        outer = QVBoxLayout(self._shell)
        outer.setContentsMargins(10, 8, 10, 10)
        outer.setSpacing(7)

        # ── 1) Minimal Header / Drag Bar ─────────────────────────────────────
        header = QHBoxLayout()
        header.setSpacing(6)

        self._icon_badge = QLabel()
        self._icon_badge.setFixedSize(20, 20)
        if self._app_icon is not None and not self._app_icon.isNull():
            self._icon_badge.setPixmap(self._app_icon.pixmap(20, 20))
        else:
            self._icon_badge.hide()

        self._status_dot = QLabel("●")
        self._status_dot.setStyleSheet("color: #2DD4BF; font-size: 10px;")
        self._brand_label = QLabel("LCA")
        self._brand_label.setObjectName("BrandTitle")

        self.flip_btn = QPushButton("W")
        self.flip_btn.setObjectName("TopPill")
        self.flip_btn.setCheckable(True)
        self.flip_btn.setToolTip("Side perspective (auto-detected; click to manually flip)")
        self.flip_btn.clicked.connect(lambda checked: self.flip_toggled.emit(checked))

        self.turn_combo = QComboBox()
        self.turn_combo.addItems(["auto", "w", "b"])
        self.turn_combo.setFixedWidth(66)
        self.turn_combo.setToolTip("Side to move override")
        self.turn_combo.currentTextChanged.connect(self.turn_override_changed.emit)

        self.overlay_mode_btn = QPushButton("Overlay")
        self.overlay_mode_btn.setObjectName("TopPill")
        self.overlay_mode_btn.setCheckable(True)
        self.overlay_mode_btn.setToolTip("Toggle between Normal window and Minimal Floating Overlay HUD")
        self.overlay_mode_btn.clicked.connect(self._on_overlay_mode_clicked)

        self.settings_btn = QPushButton("⚙")
        self.settings_btn.setObjectName("TopPill")
        self.settings_btn.setCheckable(True)
        self.settings_btn.setToolTip("Show / Hide one-time Setup & Engine Settings")
        self.settings_btn.clicked.connect(self._on_settings_toggled)

        self._min_btn = QPushButton("–")
        self._min_btn.setObjectName("WinBtn")
        self._min_btn.setFixedWidth(22)
        self._min_btn.clicked.connect(self.showMinimized)

        self._close_btn = QPushButton("×")
        self._close_btn.setObjectName("WinCloseBtn")
        self._close_btn.setFixedWidth(22)
        self._close_btn.clicked.connect(self.close)

        header.addWidget(self._icon_badge)
        header.addWidget(self._status_dot)
        header.addWidget(self._brand_label)
        header.addStretch(1)
        header.addWidget(self.flip_btn)
        header.addWidget(self.turn_combo)
        header.addWidget(self.overlay_mode_btn)
        header.addWidget(self.settings_btn)
        header.addWidget(self._min_btn)
        header.addWidget(self._close_btn)
        outer.addLayout(header)

        # ── 2) Live Status Alert (auto-hides once board & engine are running) ─
        self.live_status_banner = QLabel("")
        self.live_status_banner.setObjectName("StatusBanner")
        self.live_status_banner.setWordWrap(True)
        self.live_status_banner.hide()
        outer.addWidget(self.live_status_banner)

        # ── 3) Always-Visible Compact PV Pills & Step-Through HUD ────────────
        self.pv_pills_container = QWidget()
        self.pv_pills_container.setStyleSheet("background: transparent;")
        self.pv_pills_layout = QHBoxLayout(self.pv_pills_container)
        self.pv_pills_layout.setContentsMargins(0, 0, 0, 0)
        self.pv_pills_layout.setSpacing(6)
        self._pv_pill_buttons: List[QPushButton] = []
        outer.addWidget(self.pv_pills_container)

        step_row = QHBoxLayout()
        step_row.setSpacing(5)
        self.reset_step_btn = QPushButton("⏮")
        self.reset_step_btn.setObjectName("StepBtn")
        self.reset_step_btn.setFixedWidth(30)
        self.prev_step_btn = QPushButton("◀")
        self.prev_step_btn.setObjectName("StepBtn")
        self.prev_step_btn.setFixedWidth(30)
        self.step_status_label = QLabel("Step 0/0")
        self.step_status_label.setObjectName("MutedLabel")
        self.step_status_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.next_step_btn = QPushButton("▶")
        self.next_step_btn.setObjectName("StepBtn")
        self.next_step_btn.setFixedWidth(30)

        self.last_move_banner = QLabel("")
        self.last_move_banner.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.last_move_banner.setStyleSheet("font-size: 11px; font-weight: 700;")

        self.reset_step_btn.clicked.connect(self.pv_step_reset.emit)
        self.prev_step_btn.clicked.connect(self.pv_step_prev.emit)
        self.next_step_btn.clicked.connect(self.pv_step_next.emit)

        step_row.addWidget(self.reset_step_btn)
        step_row.addWidget(self.prev_step_btn)
        step_row.addWidget(self.step_status_label)
        step_row.addWidget(self.next_step_btn)
        step_row.addStretch(1)
        step_row.addWidget(self.last_move_banner)
        outer.addLayout(step_row)

        self.pv_detail_label = QLabel("Waiting for engine lines...")
        self.pv_detail_label.setObjectName("PvDetail")
        self.pv_detail_label.setWordWrap(True)
        outer.addWidget(self.pv_detail_label)

        # ── 4) Collapsible Tabbed Settings Drawer (One-Time Setup) ───────────
        self.settings_drawer = QWidget()
        self.settings_drawer.setStyleSheet("background: transparent;")
        drawer_layout = QVBoxLayout(self.settings_drawer)
        drawer_layout.setContentsMargins(0, 4, 0, 0)
        drawer_layout.setSpacing(6)

        div = QFrame()
        div.setObjectName("Divider")
        drawer_layout.addWidget(div)

        self.tabs = QTabWidget()
        self.tabs.setObjectName("SettingsTabs")
        drawer_layout.addWidget(self.tabs)

        self.tabs.addTab(self._build_board_tab(template_packs or []), "Board")
        self.tabs.addTab(self._build_engine_tab(), "Engine")
        self.tabs.addTab(self._build_overlay_tab(), "Overlay")

        outer.addWidget(self.settings_drawer)

        # Populate saved config state
        self.refresh_presets(config)
        self.refresh_engine_profiles(config)

        # Open Settings automatically only on first-time setup (missing engine or template pack)
        active_eng = config.get_active_engine()
        active_preset = config.get_active_preset()
        needs_setup = (not active_eng.executable_path) or (not active_preset.template_pack)
        start_overlay = bool(config.overlay.window_overlay_mode) and not needs_setup

        self._set_drawer_visible(needs_setup and not start_overlay)
        self._apply_window_mode(start_overlay, emit_signal=False)

    # ── Settings Tab Builders ────────────────────────────────────────────────
    def _build_board_tab(self, template_packs: List[str]) -> QWidget:
        tab = QWidget()
        lay = QVBoxLayout(tab)
        lay.setContentsMargins(6, 6, 6, 6)
        lay.setSpacing(7)

        preset_row = QHBoxLayout()
        preset_row.addWidget(QLabel("Preset:"))
        self.preset_combo = QComboBox()
        self.preset_combo.currentTextChanged.connect(self.preset_selected.emit)
        save_preset_btn = QPushButton("Save")
        save_preset_btn.clicked.connect(self._prompt_save_preset)
        del_preset_btn = QPushButton("Del")
        del_preset_btn.clicked.connect(lambda: self.delete_preset_requested.emit(self.preset_combo.currentText()))
        preset_row.addWidget(self.preset_combo, 1)
        preset_row.addWidget(save_preset_btn)
        preset_row.addWidget(del_preset_btn)
        lay.addLayout(preset_row)

        cal_row = QHBoxLayout()
        auto_btn = QPushButton("Auto-Detect Board")
        auto_btn.clicked.connect(self.auto_detect_board_requested.emit)
        drag_btn = QPushButton("Select Region (Drag)")
        drag_btn.clicked.connect(self.select_region_requested.emit)
        cal_row.addWidget(auto_btn, 1)
        cal_row.addWidget(drag_btn, 1)
        lay.addLayout(cal_row)

        tmpl_row = QHBoxLayout()
        tmpl_row.addWidget(QLabel("Theme:"))
        self.template_combo = QComboBox()
        self.template_combo.currentTextChanged.connect(self.template_pack_selected.emit)
        cap_start_btn = QPushButton("Capture Start")
        cap_start_btn.setToolTip("Capture all 12 piece templates from a starting position on screen")
        cap_start_btn.clicked.connect(self._prompt_capture_start_templates)
        cap_fen_btn = QPushButton("From FEN")
        cap_fen_btn.setToolTip("Capture piece templates from any known FEN on screen")
        cap_fen_btn.clicked.connect(self._prompt_capture_fen_templates)
        tmpl_row.addWidget(self.template_combo, 1)
        tmpl_row.addWidget(cap_start_btn)
        tmpl_row.addWidget(cap_fen_btn)
        lay.addLayout(tmpl_row)
        self.refresh_template_packs(template_packs, self.config.get_active_preset().template_pack)

        self.rect_label = QLabel("Region: —")
        self.rect_label.setObjectName("MutedLabel")
        self.fen_label = QLabel("FEN: waiting for board...")
        self.fen_label.setObjectName("MutedLabel")
        self.fen_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.fen_label.setWordWrap(True)
        lay.addWidget(self.rect_label)
        lay.addWidget(self.fen_label)

        fen_row = QHBoxLayout()
        self.fen_input = QLineEdit()
        self.fen_input.setPlaceholderText("Paste FEN to analyze manually...")
        analyze_fen_btn = QPushButton("Analyze")
        analyze_fen_btn.clicked.connect(lambda: self.manual_fen_submitted.emit(self.fen_input.text().strip()))
        fen_row.addWidget(self.fen_input, 1)
        fen_row.addWidget(analyze_fen_btn)
        lay.addLayout(fen_row)

        lay.addStretch(1)
        return tab

    def _build_engine_tab(self) -> QWidget:
        tab = QWidget()
        lay = QVBoxLayout(tab)
        lay.setContentsMargins(6, 6, 6, 6)
        lay.setSpacing(7)

        prof_row = QHBoxLayout()
        prof_row.addWidget(QLabel("Profile:"))
        self.engine_profile_combo = QComboBox()
        self.engine_profile_combo.currentIndexChanged.connect(self._emit_engine_profile_changed)
        add_prof_btn = QPushButton("+ New")
        add_prof_btn.clicked.connect(self._prompt_new_engine_profile)
        del_prof_btn = QPushButton("Del")
        del_prof_btn.clicked.connect(self._emit_delete_profile)
        prof_row.addWidget(self.engine_profile_combo, 1)
        prof_row.addWidget(add_prof_btn)
        prof_row.addWidget(del_prof_btn)
        lay.addLayout(prof_row)

        path_row = QHBoxLayout()
        self.engine_path_edit = QLineEdit()
        self.engine_path_edit.setPlaceholderText("Select UCI engine .exe (Stockfish, Lc0, Maia)...")
        browse_btn = QPushButton("Browse...")
        browse_btn.clicked.connect(self._browse_engine)
        path_row.addWidget(self.engine_path_edit, 1)
        path_row.addWidget(browse_btn)
        lay.addLayout(path_row)

        limits_row = QHBoxLayout()
        limits_row.addWidget(QLabel("Time (ms):"))
        self.movetime_spin = QSpinBox()
        self.movetime_spin.setRange(50, 30000)
        self.movetime_spin.setSingleStep(50)
        self.movetime_spin.valueChanged.connect(self.engine_movetime_changed.emit)
        limits_row.addWidget(self.movetime_spin)

        limits_row.addWidget(QLabel("Depth:"))
        self.depth_spin = QSpinBox()
        self.depth_spin.setRange(0, 64)
        self.depth_spin.setSpecialValueText("auto")
        self.depth_spin.valueChanged.connect(self.engine_depth_changed.emit)
        limits_row.addWidget(self.depth_spin)
        lay.addLayout(limits_row)

        self._opts_scroll = QScrollArea()
        self._opts_scroll.setWidgetResizable(True)
        self._opts_scroll.setFixedHeight(175)
        self._opts_widget = QWidget()
        self._opts_widget.setStyleSheet("background: transparent;")
        self._opts_form = QFormLayout(self._opts_widget)
        self._opts_form.setContentsMargins(2, 2, 2, 2)
        self._opts_form.setSpacing(5)
        self._opts_scroll.setWidget(self._opts_widget)
        lay.addWidget(self._opts_scroll)
        return tab

    def _build_overlay_tab(self) -> QWidget:
        tab = QWidget()
        lay = QVBoxLayout(tab)
        lay.setContentsMargins(6, 6, 6, 6)
        lay.setSpacing(8)

        self.all_pvs_cb = QCheckBox("Show All Multi-PV Arrows on Board")
        self.all_pvs_cb.setChecked(self.config.overlay.show_all_lines)
        self.all_pvs_cb.toggled.connect(self.show_all_pvs_toggled.emit)
        lay.addWidget(self.all_pvs_cb)

        self.last_badge_cb = QCheckBox("Show Played-Move Classification Badge")
        self.last_badge_cb.setChecked(self.config.overlay.show_last_move_badge)
        self.last_badge_cb.toggled.connect(self.show_last_move_badge_toggled.emit)
        lay.addWidget(self.last_badge_cb)

        arrow_op_row = QHBoxLayout()
        arrow_op_row.addWidget(QLabel("Arrow Opacity:"))
        self.opacity_slider = QSlider(Qt.Orientation.Horizontal)
        self.opacity_slider.setRange(30, 100)
        self.opacity_slider.setValue(int(self.config.overlay.arrow_opacity * 100))
        self.opacity_slider.valueChanged.connect(lambda v: self.arrow_opacity_changed.emit(v / 100.0))
        arrow_op_row.addWidget(self.opacity_slider, 1)
        lay.addLayout(arrow_op_row)

        hud_op_row = QHBoxLayout()
        hud_op_row.addWidget(QLabel("Overlay HUD Opacity:"))
        self.hud_opacity_slider = QSlider(Qt.Orientation.Horizontal)
        self.hud_opacity_slider.setRange(35, 100)
        self.hud_opacity_slider.setValue(int(self.config.overlay.hud_opacity * 100))
        self.hud_opacity_slider.valueChanged.connect(self._on_hud_opacity_changed)
        hud_op_row.addWidget(self.hud_opacity_slider, 1)
        lay.addLayout(hud_op_row)

        hint = QLabel("Tip: In Overlay mode, drag the top bar to place the compact HUD anywhere over your screen.")
        hint.setObjectName("MutedLabel")
        hint.setWordWrap(True)
        lay.addWidget(hint)
        lay.addStretch(1)
        return tab

    # ── Compact / Overlay Mode Switching & Dragging ──────────────────────────
    def _set_drawer_visible(self, visible: bool) -> None:
        self.settings_drawer.setVisible(visible)
        self.settings_btn.blockSignals(True)
        self.settings_btn.setChecked(visible)
        self.settings_btn.blockSignals(False)
        self._fit_window_size()

    def _fit_window_size(self) -> None:
        target_w = max(435 if self._overlay_mode else 460, self.width() if self.isVisible() else 0)
        if self.settings_drawer.isVisible():
            self.setMinimumSize(410, 440)
            self.setMaximumSize(16777215, 16777215)
            self.resize(target_w, max(480, self.height()))
        else:
            self.setMinimumSize(390, 124)
            self.setMaximumSize(16777215, 260)
            target_h = 186 if self._alert_visible else 138
            self.resize(target_w, target_h)

    def _apply_window_mode(self, overlay_mode: bool, emit_signal: bool = True) -> None:
        was_visible = self.isVisible()
        old_pos = self.pos()
        self._overlay_mode = overlay_mode

        self.overlay_mode_btn.blockSignals(True)
        self.overlay_mode_btn.setChecked(overlay_mode)
        self.overlay_mode_btn.setText("Normal" if overlay_mode else "Overlay")
        self.overlay_mode_btn.blockSignals(False)

        self._min_btn.setVisible(overlay_mode)
        self._close_btn.setVisible(overlay_mode)

        if overlay_mode:
            # Collapse settings automatically when entering minimal floating HUD mode
            self.settings_drawer.setVisible(False)
            self.settings_btn.blockSignals(True)
            self.settings_btn.setChecked(False)
            self.settings_btn.blockSignals(False)
            flags = (
                Qt.WindowType.FramelessWindowHint
                | Qt.WindowType.WindowStaysOnTopHint
                | Qt.WindowType.Window
            )
            self.setWindowFlags(flags)
            self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        else:
            self.setWindowFlags(self._base_flags)
            self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, False)

        self.setStyleSheet(_build_qss(self._overlay_mode, self._hud_opacity))
        self._fit_window_size()
        if was_visible:
            self.move(old_pos)
            self.show()
            self.raise_()
            self.activateWindow()
        if self._app_icon is not None and not self._app_icon.isNull():
            self.setWindowIcon(self._app_icon)
        if not overlay_mode:
            self._apply_windows_dark_titlebar()
        if emit_signal:
            self.overlay_mode_toggled.emit(overlay_mode)

    def _apply_windows_dark_titlebar(self) -> None:
        if sys.platform != "win32":
            return
        try:
            import ctypes

            hwnd = int(self.winId())
            if hwnd:
                val = ctypes.c_int(1)
                # Attribute 20 (Win11 / Win10 20H1+) with fallback to 19 (older Win10)
                if ctypes.windll.dwmapi.DwmSetWindowAttribute(hwnd, 20, ctypes.byref(val), ctypes.sizeof(val)) != 0:
                    ctypes.windll.dwmapi.DwmSetWindowAttribute(hwnd, 19, ctypes.byref(val), ctypes.sizeof(val))
        except Exception:
            pass

    def showEvent(self, event) -> None:  # type: ignore[override]
        super().showEvent(event)
        if self._app_icon is not None and not self._app_icon.isNull():
            self.setWindowIcon(self._app_icon)
        if not self._overlay_mode:
            self._apply_windows_dark_titlebar()

    def _on_overlay_mode_clicked(self, checked: bool) -> None:
        self._apply_window_mode(checked, emit_signal=True)

    def _on_settings_toggled(self, checked: bool) -> None:
        self._set_drawer_visible(checked)

    def _on_hud_opacity_changed(self, value: int) -> None:
        self._hud_opacity = value / 100.0
        self.setStyleSheet(_build_qss(self._overlay_mode, self._hud_opacity))
        self.hud_opacity_changed.emit(self._hud_opacity)

    def mousePressEvent(self, event) -> None:  # type: ignore[override]
        if self._overlay_mode and event.button() == Qt.MouseButton.LeftButton:
            self._drag_offset = event.globalPosition().toPoint() - self.frameGeometry().topLeft()
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:  # type: ignore[override]
        if self._overlay_mode and self._drag_offset is not None and (event.buttons() & Qt.MouseButton.LeftButton):
            self.move(event.globalPosition().toPoint() - self._drag_offset)
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:  # type: ignore[override]
        self._drag_offset = None
        super().mouseReleaseEvent(event)

    # ── Prompt Helpers ───────────────────────────────────────────────────────
    def _prompt_save_preset(self) -> None:
        name, ok = QInputDialog.getText(
            self,
            "Save Board Preset",
            "Preset name (e.g. Lichess, Chess.com, TakeTakeTake):",
            text=self.preset_combo.currentText(),
        )
        if ok and name.strip():
            self.save_preset_requested.emit(name.strip())

    def _prompt_capture_start_templates(self) -> None:
        cur = self.template_combo.currentText()
        default_name = "chess_theme" if (not cur or cur.startswith("(")) else cur
        name, ok = QInputDialog.getText(
            self,
            "Capture Piece Templates (Starting Position)",
            "Save theme name (board must show standard starting position):",
            text=default_name,
        )
        if ok and name.strip():
            import chess
            self.capture_templates_requested.emit(name.strip(), chess.STARTING_FEN)

    def _prompt_capture_fen_templates(self) -> None:
        fen = self.fen_input.text().strip()
        if not fen:
            fen, ok = QInputDialog.getText(self, "Reference FEN", "Enter the exact FEN currently shown on screen:")
            if not ok or not fen.strip():
                return
        cur = self.template_combo.currentText()
        default_name = "custom_theme" if (not cur or cur.startswith("(")) else cur
        name, ok = QInputDialog.getText(
            self,
            "Theme Pack Name",
            "Save theme name:",
            text=default_name,
        )
        if ok and name.strip():
            self.capture_templates_requested.emit(name.strip(), fen.strip())

    def _prompt_new_engine_profile(self) -> None:
        name, ok = QInputDialog.getText(self, "New Engine Profile", "Profile name (e.g. Stockfish Deep, Maia 1500):")
        if ok and name.strip():
            self.engine_profile_added.emit(name.strip())

    def _emit_delete_profile(self) -> None:
        pid = self.engine_profile_combo.currentData()
        if pid:
            self.engine_profile_deleted.emit(str(pid))

    def _emit_engine_profile_changed(self, idx: int) -> None:
        pid = self.engine_profile_combo.itemData(idx)
        if pid:
            self.engine_profile_selected.emit(str(pid))

    def _browse_engine(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select UCI Chess Engine Executable",
            "",
            "Executables (*.exe *);;All Files (*)",
        )
        if path:
            self.engine_path_edit.setText(path)
            self.engine_path_selected.emit(path)

    # ── Public Refresh API (preserved 100% compatible with main.py) ──────────
    def refresh_presets(self, config: AppConfig) -> None:
        self.preset_combo.blockSignals(True)
        self.preset_combo.clear()
        for name in config.board_presets.keys():
            self.preset_combo.addItem(name)
        self.preset_combo.setCurrentText(config.active_preset)
        self.preset_combo.blockSignals(False)

        preset = config.get_active_preset()
        self.set_rect_status(preset.rect)
        self.set_flipped_state(preset.flipped)

    def refresh_template_packs(self, packs: List[str], active_pack: str) -> None:
        self.template_combo.blockSignals(True)
        self.template_combo.clear()
        self.template_combo.addItem("(none / heuristic)")
        for p in packs:
            self.template_combo.addItem(p)
        if active_pack in packs:
            self.template_combo.setCurrentText(active_pack)
        else:
            self.template_combo.setCurrentIndex(0)
        self.template_combo.blockSignals(False)

    def refresh_engine_profiles(self, config: AppConfig) -> None:
        self.engine_profile_combo.blockSignals(True)
        self.engine_profile_combo.clear()
        active_idx = 0
        for idx, prof in enumerate(config.engine_profiles):
            self.engine_profile_combo.addItem(prof.name, prof.id)
            if prof.id == config.active_engine_id:
                active_idx = idx
        self.engine_profile_combo.setCurrentIndex(active_idx)
        self.engine_profile_combo.blockSignals(False)

        prof = config.get_active_engine()
        self.engine_path_edit.setText(prof.executable_path)
        self.movetime_spin.blockSignals(True)
        self.movetime_spin.setValue(prof.movetime_ms)
        self.movetime_spin.blockSignals(False)
        self.depth_spin.blockSignals(True)
        self.depth_spin.setValue(prof.max_depth or 0)
        self.depth_spin.blockSignals(False)
        self._brand_label.setText(prof.name if prof.executable_path else "Live Chess")

    def set_rect_status(self, rect: BoardRect) -> None:
        self.rect_label.setText(f"Region: ({rect.x}, {rect.y}) {rect.width}x{rect.height}")

    def set_flipped_state(self, flipped: bool) -> None:
        self.flip_btn.blockSignals(True)
        self.flip_btn.setChecked(flipped)
        self.flip_btn.setText("Black" if flipped else "White")
        self.flip_btn.blockSignals(False)

    def set_fen_text(self, fen: str) -> None:
        if fen == self._last_fen_text:
            return
        self._last_fen_text = fen
        self.fen_label.setText(f"FEN: {fen}")
        lower = fen.lower()
        is_alert = any(
            k in lower
            for k in ("calibrate", "waiting for", "invalid", "error", "load a uci", "templates saved")
        )
        visibility_changed = is_alert != self._alert_visible
        self._alert_visible = is_alert
        if is_alert:
            self.live_status_banner.setText(fen)
            if not self.live_status_banner.isVisible():
                self.live_status_banner.show()
            self._status_dot.setStyleSheet("color: #F7C631; font-size: 11px;")
        else:
            if self.live_status_banner.isVisible():
                self.live_status_banner.hide()
            self._status_dot.setStyleSheet("color: #2DD4BF; font-size: 11px;")
        if visibility_changed and not self.settings_drawer.isVisible():
            self._fit_window_size()

    def set_last_move_review(self, review: Optional[PlayedMoveReview]) -> None:
        if review is None:
            self.last_move_banner.setText("")
            return
        self.last_move_banner.setText(
            f"{review.san_move} {review.classification.symbol} {review.classification.value}"
        )
        self.last_move_banner.setStyleSheet(
            f"color: {review.classification.color_hex}; font-size: 11px; font-weight: 700;"
        )

    def rebuild_uci_options(self, specs: Dict[str, UciOptionSpec], current_values: Dict[str, object]) -> None:
        while self._opts_form.rowCount() > 0:
            self._opts_form.removeRow(0)

        for name, spec in sorted(specs.items()):
            val = current_values.get(name, spec.default)
            if spec.opt_type == "spin":
                spin = QSpinBox()
                spin.setRange(
                    spec.min_val if spec.min_val is not None else -100000,
                    spec.max_val if spec.max_val is not None else 100000,
                )
                try:
                    spin.setValue(int(val))
                except (TypeError, ValueError):
                    spin.setValue(int(spec.default or 0))
                spin.valueChanged.connect(lambda v, opt=name: self.uci_option_changed.emit(opt, int(v)))
                self._opts_form.addRow(name, spin)
            elif spec.opt_type == "check":
                cb = QCheckBox()
                cb.setChecked(bool(val))
                cb.toggled.connect(lambda v, opt=name: self.uci_option_changed.emit(opt, bool(v)))
                self._opts_form.addRow(name, cb)
            elif spec.opt_type == "combo":
                combo = QComboBox()
                combo.addItems(spec.choices)
                if val is not None:
                    combo.setCurrentText(str(val))
                combo.currentTextChanged.connect(lambda v, opt=name: self.uci_option_changed.emit(opt, v))
                self._opts_form.addRow(name, combo)
            elif spec.opt_type == "string":
                edit = QLineEdit(str(val or ""))
                edit.editingFinished.connect(lambda e=edit, opt=name: self.uci_option_changed.emit(opt, e.text()))
                self._opts_form.addRow(name, edit)
            elif spec.opt_type == "button":
                btn = QPushButton(f"Run {name}")
                btn.clicked.connect(lambda _checked=False, opt=name: self.uci_button_triggered.emit(opt))
                self._opts_form.addRow(name, btn)

    def update_pv_lines(
        self,
        lines: List[PvLine],
        selected_idx: int = 0,
        ply_index: int = 0,
        step_views: Optional[List[StepMoveView]] = None,
    ) -> None:
        if not lines:
            for btn in self._pv_pill_buttons:
                btn.hide()
            self.step_status_label.setText("0/0")
            self.pv_detail_label.setText("No lines calculated yet.")
            return

        # Reuse pill buttons in-place to eliminate widget tear-down flicker on live depth updates
        while len(self._pv_pill_buttons) < len(lines):
            idx_new = len(self._pv_pill_buttons)
            btn = QPushButton()
            btn.setCheckable(True)
            btn.clicked.connect(lambda _checked=False, i=idx_new: self.pv_selected.emit(i))
            self.pv_pills_layout.addWidget(btn)
            self._pv_pill_buttons.append(btn)

        for idx, btn in enumerate(self._pv_pill_buttons):
            if idx >= len(lines):
                btn.hide()
                continue
            pv = lines[idx]
            first_move = pv.san_moves[0] if pv.san_moves else (pv.uci_moves[0] if pv.uci_moves else "—")
            pill_text = f"{pv.classification.symbol} {first_move}  {pv.score_label}"
            c_hex = pv.classification.color_hex
            is_sel = idx == selected_idx
            style = (
                f"background-color: {c_hex}; color: #0B0F17; border: 1px solid rgba(255,255,255,0.65); "
                f"border-radius: 8px; padding: 5px 8px; font-weight: 700;"
                if is_sel
                else f"background-color: rgba(255,255,255,0.05); color: {c_hex}; border: 1px solid {c_hex}; "
                f"border-radius: 8px; padding: 5px 8px; font-weight: 600;"
            )
            if btn.text() != pill_text:
                btn.setText(pill_text)
            btn.blockSignals(True)
            btn.setChecked(is_sel)
            btn.blockSignals(False)
            btn.setToolTip(f"PV {pv.multipv}: {pv.classification.value} · Depth {pv.depth}")
            if btn.styleSheet() != style:
                btn.setStyleSheet(style)
            if not btn.isVisible():
                btn.show()

        active = lines[max(0, min(selected_idx, len(lines) - 1))]
        total_plies = len(active.uci_moves)
        self.step_status_label.setText(f"{min(ply_index + 1, total_plies)}/{total_plies}")

        moves_list = active.san_moves if active.san_moves else active.uci_moves
        formatted_moves = [
            f"[{m}]" if i == ply_index else m
            for i, m in enumerate(moves_list[:10])
        ]
        self.pv_detail_label.setText(
            f"d{active.depth} · {' '.join(formatted_moves)}"
        )
