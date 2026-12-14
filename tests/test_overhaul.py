from pathlib import Path
import chess
import numpy as np

from app.config import AppConfig
from app.engine.classifier import MoveQualityClassifier, cp_to_win_prob
from app.engine.pv_stepper import PvStepper
from app.engine.uci_manager import parse_uci_option_line
from app.models import BoardPreset, BoardRect, EngineProfile, MoveClassification, PvLine
from app.vision.board_finder import find_board_in_frame
from app.vision.classifier import TemplatePieceClassifier
from app.vision.detector import AnyPositionBoardDetector
from app.vision.fen_builder import FenBuilder
from app.vision.template_extractor import TemplatePackManager


def _draw_synthetic_piece(sq: np.ndarray, symbol: str) -> None:
    h, w = sq.shape[:2]
    is_white = symbol.isupper()
    fg = np.array([245, 245, 245], dtype=np.uint8) if is_white else np.array([22, 22, 28], dtype=np.uint8)
    kind = symbol.lower()

    cy, cx = h // 2, w // 2
    if kind == "p":
        sq[cy - 4 : cy + 6, cx - 4 : cx + 4] = fg
    elif kind == "r":
        sq[cy - 9 : cy + 9, cx - 8 : cx + 8] = fg
        sq[cy - 9 : cy - 5, cx - 2 : cx + 2] = sq[0, 0]
    elif kind == "n":
        sq[cy - 8 : cy + 8, cx - 7 : cx + 2] = fg
        sq[cy - 8 : cy - 1, cx - 2 : cx + 8] = fg
    elif kind == "b":
        for d in range(-8, 9):
            span = max(1, 7 - abs(d) // 2)
            sq[cy + d, cx - span : cx + span] = fg
    elif kind == "q":
        sq[cy - 6 : cy + 9, cx - 9 : cx + 9] = fg
        sq[cy - 10 : cy - 6, cx - 9 : cx - 5] = fg
        sq[cy - 10 : cy - 6, cx - 2 : cx + 2] = fg
        sq[cy - 10 : cy - 6, cx + 5 : cx + 9] = fg
    elif kind == "k":
        sq[cy - 4 : cy + 9, cx - 7 : cx + 7] = fg
        sq[cy - 11 : cy - 3, cx - 2 : cx + 2] = fg
        sq[cy - 9 : cy - 6, cx - 6 : cx + 6] = fg


def _render_synthetic_board(
    fen: str,
    sq_size: int = 40,
    flipped: bool = False,
    highlight_squares: tuple[str, ...] = (),
) -> np.ndarray:
    board = chess.Board(fen)
    img = np.zeros((sq_size * 8, sq_size * 8, 3), dtype=np.uint8)
    light_col = np.array([210, 232, 238], dtype=np.uint8)
    dark_col = np.array([86, 150, 118], dtype=np.uint8)
    hi_col = np.array([70, 220, 240], dtype=np.uint8)

    for disp_r in range(8):
        for disp_c in range(8):
            rank_idx = 7 - disp_r if not flipped else disp_r
            file_idx = disp_c if not flipped else 7 - disp_c
            sq = chess.square(file_idx, rank_idx)
            sq_name = chess.square_name(sq)
            is_light = ((rank_idx + file_idx) % 2) == 1
            bg = hi_col if sq_name in highlight_squares else (light_col if is_light else dark_col)
            tile = np.full((sq_size, sq_size, 3), bg, dtype=np.uint8)
            piece = board.piece_at(sq)
            if piece is not None:
                _draw_synthetic_piece(tile, piece.symbol())
            img[disp_r * sq_size : (disp_r + 1) * sq_size, disp_c * sq_size : (disp_c + 1) * sq_size] = tile
    return img


def test_parse_uci_options_all_types():
    spin = parse_uci_option_line("option name Hash type spin default 16 min 1 max 33554432")
    assert spin is not None and spin.name == "Hash" and spin.default == 16 and spin.min_val == 1

    chk = parse_uci_option_line("option name UCI_LimitStrength type check default false")
    assert chk is not None and chk.opt_type == "check" and chk.default is False

    combo = parse_uci_option_line("option name Style type combo default Normal var Solid var Normal var Risky")
    assert combo is not None and combo.opt_type == "combo" and combo.choices == ["Solid", "Normal", "Risky"]

    string_opt = parse_uci_option_line("option name EvalFile type string default nn-1234.nnue")
    assert string_opt is not None and string_opt.opt_type == "string" and string_opt.default == "nn-1234.nnue"

    win_path_opt = parse_uci_option_line(r"option name WeightsFile type string default C:\Chess Engines\maia\weights.pb.gz")
    assert win_path_opt is not None and win_path_opt.default == r"C:\Chess Engines\maia\weights.pb.gz"

    btn = parse_uci_option_line("option name Clear Hash type button")
    assert btn is not None and btn.opt_type == "button"


def test_config_persistence_roundtrip(tmp_path: Path):
    cfg = AppConfig()
    cfg.board_presets["Lichess"] = BoardPreset(
        name="Lichess", rect=BoardRect(200, 120, 560, 560), flipped=True, template_pack="cburnett"
    )
    cfg.active_preset = "Lichess"
    cfg.upsert_engine_profile(
        EngineProfile(id="maia", name="Maia 1500", executable_path="/usr/bin/lc0", options={"MultiPV": 4}, movetime_ms=200)
    )
    cfg.active_engine_id = "maia"
    cfg.overlay.arrow_opacity = 0.72

    out_path = cfg.save(tmp_path / "config.json")
    loaded = AppConfig.load(out_path)
    assert loaded.active_preset == "Lichess"
    assert loaded.get_active_preset().rect == BoardRect(200, 120, 560, 560)
    assert loaded.get_active_preset().flipped is True
    assert loaded.get_active_engine().name == "Maia 1500"
    assert abs(loaded.overlay.arrow_opacity - 0.72) < 1e-6


def test_auto_board_finder_locates_board_in_desktop_screenshot():
    desktop = np.full((720, 1080, 3), 30, dtype=np.uint8)
    board_img = _render_synthetic_board("r1bq1rk1/ppp2ppp/2np1n2/2b1p3/2B1P3/2NP1N2/PPP2PPP/R1BQ1RK1 w - - 0 7", sq_size=40)
    ox, oy = 240, 140
    desktop[oy : oy + 320, ox : ox + 320] = board_img

    rect = find_board_in_frame(desktop)
    assert rect is not None
    assert abs(rect.x - ox) <= 4
    assert abs(rect.y - oy) <= 4
    assert abs(rect.width - 320) <= 6
    assert abs(rect.height - 320) <= 6


def test_template_extraction_and_any_position_detection_with_highlights(tmp_path: Path):
    mgr = TemplatePackManager(root_dir=tmp_path / "templates")
    start_img = _render_synthetic_board(chess.STARTING_FEN, sq_size=40, flipped=False)
    pack = mgr.extract_from_fen(start_img, BoardRect(0, 0, 320, 320), fen=chess.STARTING_FEN, pack_name="synth")
    mgr.save_pack(pack)

    reloaded = mgr.load_pack("synth")
    assert reloaded is not None and reloaded.has_templates()
    assert len(reloaded.piece_templates) == 12

    mid_fen = "r2q1rk1/ppp2ppp/2n1bn2/3pp3/2B1P3/2NP1N2/PPP2PPP/R1BQ1RK1 b - - 0 8"
    mid_img = _render_synthetic_board(mid_fen, sq_size=40, flipped=False, highlight_squares=("f1", "c4"))

    clf = TemplatePieceClassifier(template_pack=reloaded)
    detector = AnyPositionBoardDetector(classifier=clf, flipped=False, stability_polls=1, require_both_kings=True)
    det = detector.detect_from_frame(mid_img, BoardRect(0, 0, 320, 320))
    assert det is not None
    assert "c4" in det.highlighted_squares
    built_fen = FenBuilder.build_fen(det)
    assert built_fen.split()[0] == mid_fen.split()[0]
    assert built_fen.split()[1] == "b"


def test_move_classification_and_pv_stepper():
    board = chess.Board("r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3")
    pvs = [
        PvLine(multipv=1, uci_moves=["f1c4", "f8c5", "c2c3"], san_moves=["Bc4", "Bc5", "c3"], score_cp=195, depth=18),
        PvLine(multipv=2, uci_moves=["f1b5", "a7a6"], san_moves=["Bb5", "a6"], score_cp=10, depth=18),
        PvLine(multipv=3, uci_moves=["d2d4", "e5d4"], san_moves=["d4", "exd4"], score_cp=-190, depth=18),
    ]
    annotated = MoveQualityClassifier.annotate_pv_lines(board, pvs)
    assert annotated[0].classification == MoveClassification.GREAT
    assert annotated[1].classification in (MoveClassification.MISTAKE, MoveClassification.BLUNDER)
    assert annotated[2].classification == MoveClassification.BLUNDER
    assert cp_to_win_prob(195) > cp_to_win_prob(-190)

    stepper = PvStepper()
    stepper.set_lines(annotated)
    assert stepper.ply_index == 0
    assert stepper.step_next() == 1
    assert stepper.step_next() == 2
    assert stepper.step_next() == 2
    views = stepper.visible_continuation(max_ghosts=2)
    assert len(views) == 3
    assert views[-1].is_active and views[-1].san_move == "c3"
    assert stepper.step_prev() == 1
    assert stepper.reset_ply() == 0


def test_auto_board_finder_handles_cluttered_browser_and_rejects_empty():
    screen = np.full((1080, 1920, 3), [32, 34, 38], dtype=np.uint8)
    # Bright browser chrome, sharp left sidebar divider, and alternating right move-list sidebar
    screen[0:76, :] = [248, 248, 248]
    screen[76:79, :] = [10, 10, 10]
    screen[79:, 0:210] = [245, 245, 245]
    screen[79:, 210:214] = [0, 0, 0]
    screen[110:980, 1280:1860] = [240, 242, 245]
    for y in range(150, 950, 32):
        screen[y : y + 16, 1300:1840] = [215, 220, 226]
    screen[79:, 1276:1280] = [255, 255, 255]

    assert find_board_in_frame(screen) is None

    # Embed a non-multiple-of-8 587x587 board with highlighted squares & pieces
    ox, oy, side = 365, 162, 587
    board_img = _render_synthetic_board(
        "r1bq1rk1/ppp2ppp/2np1n2/2b1p3/2B1P3/2NP1N2/PPP2PPP/R1BQ1RK1 w - - 0 7",
        sq_size=74,
        highlight_squares=("f1", "c4"),
    )
    ys = np.linspace(0, board_img.shape[0] - 1, side).astype(int)
    xs = np.linspace(0, board_img.shape[1] - 1, side).astype(int)
    screen[oy : oy + side, ox : ox + side] = board_img[np.ix_(ys, xs)]

    found = find_board_in_frame(screen)
    assert found is not None
    assert abs(found.x - ox) <= 6
    assert abs(found.y - oy) <= 6
    assert abs(found.width - side) <= 8
    assert abs(found.height - side) <= 8


def test_fen_validation_blocks_kingless_and_auto_flips_opposite_check():
    # Kingless FEN (from uncalibrated heuristic) must be rejected before hitting Stockfish
    safe, err = FenBuilder.validate_fen_for_engine("pppppppp/pppppppp/8/8/8/8/PPPPPPPP/PPPPPPPP w - - 0 1")
    assert safe is None and err is not None

    # Black king on e8 is in check from White queen on e7, but turn mistakenly says 'w'
    # Auto-flip should correct turn to 'b' instead of crashing the engine
    fixed, err2 = FenBuilder.validate_fen_for_engine("4k3/4Q3/8/8/8/8/8/4K3 w - - 0 1", auto_flip_turn=True)
    assert err2 is None and fixed is not None
    assert fixed.split()[1] == "b"

    # Without auto-flip (manual mode), opposite check is reported as invalid
    bad, err3 = FenBuilder.validate_fen_for_engine("4k3/4Q3/8/8/8/8/8/4K3 w - - 0 1", auto_flip_turn=False)
    assert bad is None and err3 is not None


def test_auto_orientation_detects_playing_as_black_automatically(tmp_path: Path):
    mgr = TemplatePackManager(root_dir=tmp_path / "templates")
    start_img = _render_synthetic_board(chess.STARTING_FEN, sq_size=40, flipped=False)
    pack = mgr.extract_from_fen(start_img, BoardRect(0, 0, 320, 320), fen=chess.STARTING_FEN, pack_name="synth_flip")

    # Render a mid-game position FROM BLACK'S PERSPECTIVE (flipped=True on screen)
    black_pov_fen = "rnbqk1nr/pppp1ppp/5n2/4p3/3PP3/2N5/PPP2PPP/R1BQKBNR b KQkq - 0 4"
    black_pov_img = _render_synthetic_board(black_pov_fen, sq_size=40, flipped=True)

    clf = TemplatePieceClassifier(template_pack=pack)
    # Detector starts with flipped=False, auto_orientation=True — must flip itself automatically!
    detector = AnyPositionBoardDetector(
        classifier=clf,
        flipped=False,
        stability_polls=1,
        require_both_kings=True,
        auto_orientation=True,
    )
    det = detector.detect_from_frame(black_pov_img, BoardRect(0, 0, 320, 320))
    assert det is not None
    assert det.flipped is True
    assert detector.flipped is True
    built_fen = FenBuilder.build_fen(det)
    assert built_fen.split()[0] == black_pov_fen.split()[0]


def test_template_classifier_does_not_hallucinate_pawns_on_empty_square_border_bleed(tmp_path: Path):
    mgr = TemplatePackManager(root_dir=tmp_path / "templates")
    start_img = _render_synthetic_board(chess.STARTING_FEN, sq_size=40, flipped=False)
    pack = mgr.extract_from_fen(start_img, BoardRect(0, 0, 320, 320), fen=chess.STARTING_FEN, pack_name="synth_empty")
    clf = TemplatePieceClassifier(template_pack=pack)

    # Empty light square with a 3px dark adjacent-square strip bleeding into the left edge
    empty_with_bleed = np.full((40, 40, 3), [210, 232, 238], dtype=np.uint8)
    empty_with_bleed[:, :8] = [86, 150, 118]
    piece, _ = clf.classify_square(empty_with_bleed)
    assert piece == "."
