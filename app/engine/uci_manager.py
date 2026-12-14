from __future__ import annotations

from pathlib import Path
import queue
import subprocess
import sys
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple
import chess

from ..models import EngineProfile, PvLine, UciOptionSpec
from .classifier import MoveQualityClassifier


_UCI_OPTION_KEYWORDS = {"default", "min", "max", "var"}


def parse_uci_option_line(line: str) -> Optional[UciOptionSpec]:
    r"""Parse a standard UCI `option name ... type ...` declaration.

    Uses whitespace tokenization (per UCI spec) so Windows paths containing
    backslashes or spaces (e.g. `C:\Engines
n.nnue`) are preserved verbatim.
    """
    tokens = line.strip().split()
    if len(tokens) < 4 or tokens[0] != "option" or tokens[1] != "name":
        return None

    try:
        type_idx = tokens.index("type")
    except ValueError:
        return None
    if type_idx + 1 >= len(tokens):
        return None

    name = " ".join(tokens[2:type_idx])
    opt_type = tokens[type_idx + 1]
    rest = tokens[type_idx + 2 :]

    default: Any = None
    min_val: Optional[int] = None
    max_val: Optional[int] = None
    choices: List[str] = []

    i = 0
    while i < len(rest):
        tok = rest[i]
        if tok == "default":
            j = i + 1
            if opt_type == "string":
                raw_def = " ".join(rest[j:])
                j = len(rest)
            else:
                vals: List[str] = []
                while j < len(rest) and rest[j] not in _UCI_OPTION_KEYWORDS:
                    vals.append(rest[j])
                    j += 1
                raw_def = " ".join(vals)

            if opt_type == "spin" and raw_def:
                try:
                    default = int(raw_def)
                except ValueError:
                    default = 0
            elif opt_type == "check":
                default = raw_def.lower() == "true"
            elif opt_type == "string":
                default = "" if raw_def == "<empty>" else raw_def
            else:
                default = raw_def
            i = j
        elif tok == "min" and i + 1 < len(rest):
            try:
                min_val = int(rest[i + 1])
            except ValueError:
                pass
            i += 2
        elif tok == "max" and i + 1 < len(rest):
            try:
                max_val = int(rest[i + 1])
            except ValueError:
                pass
            i += 2
        elif tok == "var":
            j = i + 1
            vals = []
            while j < len(rest) and rest[j] not in _UCI_OPTION_KEYWORDS:
                vals.append(rest[j])
                j += 1
            if vals:
                choices.append(" ".join(vals))
            i = j
        else:
            i += 1

    return UciOptionSpec(
        name=name,
        opt_type=opt_type,
        default=default,
        min_val=min_val,
        max_val=max_val,
        choices=choices,
    )


class DynamicUciEngine:
    """Manages a UCI engine subprocess with non-blocking queue I/O, thread-safe stdin, and deadlock recovery."""

    def __init__(self, profile: EngineProfile) -> None:
        self.profile = profile
        self._proc: Optional[subprocess.Popen[str]] = None
        self._lock = threading.Lock()
        self._stdin_lock = threading.Lock()
        self._out_queue: queue.Queue[Optional[str]] = queue.Queue()
        self._reader_thread: Optional[threading.Thread] = None
        self.engine_id_name: str = profile.name
        self.options: Dict[str, UciOptionSpec] = {}

    def _spawn_reader(self, proc: subprocess.Popen[str]) -> None:
        q: queue.Queue[Optional[str]] = queue.Queue()
        self._out_queue = q

        def _pump() -> None:
            stdout = proc.stdout
            if stdout is None:
                q.put(None)
                return
            try:
                for raw in stdout:
                    q.put(raw.strip())
            except Exception:
                pass
            finally:
                q.put(None)

        t = threading.Thread(target=_pump, daemon=True)
        t.start()
        self._reader_thread = t

    def _read_line(self, timeout: float) -> Tuple[bool, Optional[str]]:
        """Read one line with timeout. Returns (got_item, line_or_None_on_EOF)."""
        try:
            item = self._out_queue.get(timeout=max(0.01, timeout))
            return True, item
        except queue.Empty:
            return False, None

    def _drain_queue(self) -> None:
        while True:
            try:
                self._out_queue.get_nowait()
            except queue.Empty:
                break

    def start(self, timeout: float = 5.0) -> Dict[str, UciOptionSpec]:
        with self._lock:
            return self._start_process_unlocked(timeout=timeout)

    def _send(self, cmd: str) -> None:
        with self._stdin_lock:
            proc = self._proc
            if proc and proc.stdin and proc.poll() is None:
                try:
                    proc.stdin.write(cmd + "\n")
                    proc.stdin.flush()
                except (BrokenPipeError, OSError, ValueError):
                    pass

    def _sync_ready(self, timeout: float = 3.0) -> bool:
        self._send("isready")
        deadline = time.monotonic() + timeout
        while True:
            rem = deadline - time.monotonic()
            if rem <= 0:
                return False
            got, line = self._read_line(rem)
            if not got:
                return False
            if line is None:
                return False
            if line == "readyok":
                return True

    def trigger_button_option(self, name: str) -> None:
        with self._lock:
            self._send(f"setoption name {name}")
            self._sync_ready()

    def set_option(self, name: str, value: Any) -> None:
        self.profile.options[name] = value
        if name in self.options and self.options[name].opt_type == "button":
            self.trigger_button_option(name)
            return
        val_str = ("true" if value else "false") if isinstance(value, bool) else str(value)
        with self._lock:
            self._send(f"setoption name {name} value {val_str}")
            self._sync_ready()

    def apply_options(self, options: Dict[str, Any]) -> None:
        for k, v in options.items():
            if not self.options or k in self.options:
                self.set_option(k, v)

    def interrupt(self) -> None:
        self._send("stop")

    @staticmethod
    def _is_engine_safe_board(board: chess.Board) -> bool:
        if len(board.pieces(chess.KING, chess.WHITE)) != 1:
            return False
        if len(board.pieces(chess.KING, chess.BLACK)) != 1:
            return False
        for color in (chess.WHITE, chess.BLACK):
            for sq in board.pieces(chess.PAWN, color):
                if chess.square_rank(sq) in (0, 7):
                    return False
        opp_king = board.king(not board.turn)
        if opp_king is not None and board.is_attacked_by(board.turn, opp_king):
            return False
        return True

    def _ensure_running_locked(self) -> bool:
        if self._proc is not None and self._proc.poll() is None and self._proc.stdout is not None:
            return True
        if not self.profile.executable_path:
            return False
        try:
            self._start_process_unlocked()
            return self._proc is not None and self._proc.poll() is None
        except Exception:
            return False

    def _start_process_unlocked(self, timeout: float = 5.0) -> Dict[str, UciOptionSpec]:
        self._stop_unlocked()
        creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform == "win32" else 0
        engine_dir = str(Path(self.profile.executable_path).resolve().parent)
        self._proc = subprocess.Popen(
            [self.profile.executable_path],
            cwd=engine_dir,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            creationflags=creation_flags,
        )
        self._spawn_reader(self._proc)
        self._send("uci")
        deadline = time.monotonic() + timeout
        discovered: Dict[str, UciOptionSpec] = {}
        while True:
            rem = deadline - time.monotonic()
            if rem <= 0:
                break
            got, line = self._read_line(rem)
            if not got or line is None:
                break
            if line.startswith("id name "):
                self.engine_id_name = line[len("id name ") :].strip()
            elif line.startswith("option "):
                spec = parse_uci_option_line(line)
                if spec is not None:
                    discovered[spec.name] = spec
            elif line == "uciok":
                break

        self.options = discovered
        for k, v in self.profile.options.items():
            if not self.options or k in self.options:
                if k in self.options and self.options[k].opt_type == "button":
                    continue
                val_str = ("true" if v else "false") if isinstance(v, bool) else str(v)
                self._send(f"setoption name {k} value {val_str}")
        self._sync_ready()
        return self.options

    def analyze_fen(
        self,
        fen: str,
        max_lines: int = 3,
        movetime_ms: Optional[int] = None,
        on_progress: Optional[Callable[[List[PvLine]], None]] = None,
        is_cancelled: Optional[Callable[[], bool]] = None,
    ) -> List[PvLine]:
        if is_cancelled and is_cancelled():
            return []
        try:
            board = chess.Board(fen)
        except ValueError:
            return []
        if not self._is_engine_safe_board(board):
            return []

        with self._lock:
            if is_cancelled and is_cancelled():
                return []
            if not self._ensure_running_locked():
                return []

            multipv_count = max(1, min(max_lines, int(self.profile.options.get("MultiPV", max_lines))))

            # Ensure engine is idle & responsive; if wedged, restart automatically
            self._send("stop")
            if not self._sync_ready(timeout=2.0):
                self._start_process_unlocked()

            self._drain_queue()
            if "MultiPV" in self.options:
                self.profile.options["MultiPV"] = multipv_count
                self._send(f"setoption name MultiPV value {multipv_count}")
                self._sync_ready(timeout=2.0)

            if is_cancelled and is_cancelled():
                return []
            self._send(f"position fen {board.fen()}")
            mt = movetime_ms if movetime_ms is not None else self.profile.movetime_ms
            if self.profile.max_depth:
                self._send(f"go depth {self.profile.max_depth} movetime {mt}")
            else:
                self._send(f"go movetime {mt}")

            latest_pvs: Dict[int, PvLine] = {}
            last_emit = 0.0
            last_diag_line = ""
            bestmove_uci: Optional[str] = None
            # Hard watchdog so analyze_fen can never hang forever even if an engine drops bestmove
            search_deadline = time.monotonic() + max(3.0, (mt / 1000.0) + 2.5)
            sent_watchdog_stop = False

            while True:
                if is_cancelled and is_cancelled():
                    self._send("stop")
                    return []
                rem = search_deadline - time.monotonic()
                if rem <= 0:
                    if not sent_watchdog_stop:
                        self._send("stop")
                        sent_watchdog_stop = True
                        search_deadline = time.monotonic() + 0.8
                        continue
                    # Engine completely wedged — restart for next position
                    self._start_process_unlocked()
                    break

                got, line = self._read_line(min(0.05, rem))
                if not got:
                    continue
                if line is None:
                    break
                if line.startswith("info ") and " pv " in line:
                    parsed = self._parse_info_pv(board, line)
                    if parsed is not None:
                        latest_pvs[parsed.multipv] = parsed
                        now = time.monotonic()
                        if on_progress and parsed.depth >= 4 and (now - last_emit) >= 0.14:
                            snapshot = [latest_pvs[k] for k in sorted(latest_pvs.keys())[:multipv_count]]
                            on_progress(MoveQualityClassifier.annotate_pv_lines(board, snapshot))
                            last_emit = now
                elif line.startswith("bestmove "):
                    parts = line.split()
                    if len(parts) >= 2 and parts[1] not in ("(none)", "0000"):
                        bestmove_uci = parts[1]
                    break
                elif line:
                    last_diag_line = line

            ordered = [latest_pvs[k] for k in sorted(latest_pvs.keys())[:multipv_count]]
            # Support engines that answer book moves with only `bestmove <uci>` and no `info pv` (e.g. AggroChess)
            if not ordered and bestmove_uci:
                fallback_pv = self._build_bestmove_fallback_pv(board, bestmove_uci)
                if fallback_pv is not None:
                    ordered = [fallback_pv]

            if not ordered and last_diag_line and (
                "error" in last_diag_line.lower()
                or "nnue" in last_diag_line.lower()
                or (self._proc is not None and self._proc.poll() is not None)
            ):
                raise RuntimeError(f"Engine returned no lines: {last_diag_line}")
            return MoveQualityClassifier.annotate_pv_lines(board, ordered)

    @staticmethod
    def _build_bestmove_fallback_pv(board: chess.Board, uci_move: str) -> Optional[PvLine]:
        """Construct a 1-move PvLine when an engine returns `bestmove` without `info pv` (e.g. opening book)."""
        try:
            mv = chess.Move.from_uci(uci_move)
            if mv not in board.legal_moves:
                return None
            san = board.san(mv)
        except ValueError:
            return None
        return PvLine(
            multipv=1,
            uci_moves=[uci_move],
            san_moves=[san],
            score_cp=0,
            mate_in=None,
            depth=1,
        )

    @staticmethod
    def _parse_info_pv(board: chess.Board, line: str) -> Optional[PvLine]:
        tokens = line.split()
        try:
            pv_idx = tokens.index("pv")
        except ValueError:
            return None

        multipv = 1
        depth = 0
        score_cp: Optional[int] = None
        mate_in: Optional[int] = None

        i = 0
        while i < pv_idx:
            tok = tokens[i]
            if tok == "multipv" and i + 1 < pv_idx:
                multipv = int(tokens[i + 1])
                i += 2
            elif tok == "depth" and i + 1 < pv_idx:
                depth = int(tokens[i + 1])
                i += 2
            elif tok == "score" and i + 2 < pv_idx:
                kind = tokens[i + 1]
                val = int(tokens[i + 2])
                if kind == "cp":
                    score_cp = val
                elif kind == "mate":
                    mate_in = val
                i += 3
            else:
                i += 1

        uci_moves = tokens[pv_idx + 1 :]
        san_moves: List[str] = []
        sim = board.copy()
        for uci_m in uci_moves:
            try:
                mv = chess.Move.from_uci(uci_m)
                if mv in sim.legal_moves:
                    san_moves.append(sim.san(mv))
                    sim.push(mv)
                else:
                    san_moves.append(uci_m)
            except ValueError:
                san_moves.append(uci_m)

        return PvLine(
            multipv=multipv,
            uci_moves=uci_moves,
            san_moves=san_moves,
            score_cp=score_cp,
            mate_in=mate_in,
            depth=depth,
        )

    def _stop_unlocked(self) -> None:
        if self._proc is not None:
            try:
                self._send("stop")
                self._send("quit")
                self._proc.terminate()
                self._proc.wait(timeout=1.5)
            except Exception:
                try:
                    self._proc.kill()
                except Exception:
                    pass
            self._proc = None

    def stop(self) -> None:
        with self._lock:
            self._stop_unlocked()


class AsyncEngineRunner:
    """Single-worker latest-wins async UCI runner.

    Eliminates thread pileups and skips obsolete intermediate positions automatically
    when moves happen rapidly on screen.
    """

    def __init__(self) -> None:
        self._engine: Optional[DynamicUciEngine] = None
        self._cond = threading.Condition()
        self._req_id: int = 0
        self._pending: Optional[
            Tuple[int, str, int, Callable[[str, List[PvLine], bool], None], Optional[Callable[[str], None]]]
        ] = None
        self._stopped: bool = False
        self._worker = threading.Thread(target=self._loop, daemon=True)
        self._worker.start()

    @property
    def engine(self) -> Optional[DynamicUciEngine]:
        return self._engine

    def load_profile(self, profile: EngineProfile) -> Dict[str, UciOptionSpec]:
        with self._cond:
            self._req_id += 1
            self._pending = None
            old = self._engine
            self._engine = None
        if old is not None:
            old.stop()
        eng = DynamicUciEngine(profile)
        specs = eng.start()
        with self._cond:
            self._engine = eng
        return specs

    def analyze_async(
        self,
        fen: str,
        max_lines: int,
        on_update: Callable[[str, List[PvLine], bool], None],
        on_error: Optional[Callable[[str], None]] = None,
    ) -> None:
        with self._cond:
            eng = self._engine
            if eng is None:
                return
            self._req_id += 1
            self._pending = (self._req_id, fen, max_lines, on_update, on_error)
            eng.interrupt()
            self._cond.notify_all()

    def _loop(self) -> None:
        while True:
            with self._cond:
                while self._pending is None and not self._stopped:
                    self._cond.wait()
                if self._stopped:
                    return
                job = self._pending
                self._pending = None
                eng = self._engine

            if job is None or eng is None:
                continue
            my_id, fen, max_lines, on_update, on_error = job
            try:
                def _progress(lines: List[PvLine]) -> None:
                    if my_id == self._req_id:
                        on_update(fen, lines, False)

                final_lines = eng.analyze_fen(
                    fen,
                    max_lines=max_lines,
                    on_progress=_progress,
                    is_cancelled=lambda: my_id != self._req_id,
                )
                if my_id == self._req_id:
                    on_update(fen, final_lines, True)
            except Exception as exc:
                if on_error and my_id == self._req_id:
                    on_error(str(exc))

    def shutdown(self) -> None:
        with self._cond:
            self._req_id += 1
            self._pending = None
            self._stopped = True
            eng = self._engine
            self._engine = None
            self._cond.notify_all()
        if eng is not None:
            eng.stop()
