@echo off
setlocal
cd /d "%~dp0"

echo [1/4] Creating virtual environment (.venv)...
if not exist ".venv\Scripts\python.exe" (
    python -m venv .venv
)

echo [2/4] Installing dependencies and PyInstaller...
".venv\Scripts\python.exe" -m pip install --upgrade pip
".venv\Scripts\python.exe" -m pip install -e . pyinstaller

echo [3/4] Building slim LCA.exe...
".venv\Scripts\pyinstaller.exe" --noconfirm --windowed --onefile --name LCA --icon=assets/lca_icon.ico --add-data "assets/lca_icon.ico;assets" --add-data "assets/lca_icon.png;assets" --collect-all chess --exclude-module PySide6.QtNetwork --exclude-module PySide6.QtQml --exclude-module PySide6.QtQuick --exclude-module PySide6.QtQuickWidgets --exclude-module PySide6.QtSql --exclude-module PySide6.QtOpenGL --exclude-module PySide6.QtOpenGLWidgets --exclude-module PySide6.QtPrintSupport --exclude-module PySide6.QtTest --exclude-module PySide6.QtXml --exclude-module PySide6.QtDBus --exclude-module PySide6.QtSvg --exclude-module PySide6.QtSvgWidgets --exclude-module PySide6.QtConcurrent --exclude-module PySide6.QtHelp --exclude-module PySide6.QtUiTools --exclude-module tkinter --exclude-module cv2 --exclude-module PIL run_app.py

echo [4/4] Done! Executable created at:
echo %~dp0dist\LCA.exe
pause
