# LCA — Live Chess Analyzer

High-performance, compact desktop chess analyzer built with **Python, PySide6 (Qt6), `python-chess`, and pure NumPy**. Automatically detects any chess board on your screen—live games, puzzles, studies, or videos—runs any local UCI engine (Stockfish, Patricia, AggroChess, Maia), and draws click-through translucent arrows and move-quality badges directly over the board.

## Download (Windows)

Grab the latest standalone **`LCA.exe`** from the **Releases** tab (built automatically by GitHub Actions on every push to `main`).

## Highlights

* **Automatic Board Detection & Fast Vision:** Silently locates your board on startup or after moving/resizing your browser, detects White/Black orientation automatically, uses 50 ms motion-settle gating + vectorized NumPy template matching, and tracks captures and premoves accurately.
* **Multi-Engine UCI Support:** Save multiple engine profiles (Stockfish, Patricia, AggroChess, etc.) with auto-generated controls for all UCI options and non-blocking async search cancellation.
* **Take Take Take–Style Overlay & Compact HUD:** Click-through transparent overlay excluded from Windows screen capture (`WDA_EXCLUDEFROMCAPTURE`), badge-matched arrow colors, borderless vector move badges (`!!`, `!`, `★`, `✓`, `?!`, `?`, `??`), interactive PV step-through, and a Normal vs. Minimal Floating Overlay HUD toggle.

## Run From Source

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate  |  macOS/Linux: source .venv/bin/activate
pip install -e ".[dev]"
pytest -v
python run_app.py
```
