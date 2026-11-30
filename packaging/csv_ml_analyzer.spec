# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller --onedir spec for CSV ML Analyzer desktop app on Windows."""

from pathlib import Path

from PyInstaller.utils.hooks import collect_submodules

PROJECT_ROOT = Path(SPECPATH).resolve().parent
ENTRY_SCRIPT = PROJECT_ROOT / "src" / "csv_ml_analyzer" / "gui" / "__main__.py"


def _collect_runtime_submodules(package_name: str) -> list[str]:
    return [m for m in collect_submodules(package_name) if ".tests" not in m and not m.endswith(".tests")]


hiddenimports = (
    _collect_runtime_submodules("sklearn")
    + _collect_runtime_submodules("scipy.stats")
    + _collect_runtime_submodules("scipy.special")
    + ["joblib", "matplotlib.backends.backend_qtagg", "matplotlib.backends.backend_agg"]
)

excludes = [
    "PySide6.QtWebEngineCore",
    "PySide6.QtWebEngineWidgets",
    "PySide6.QtWebEngineQuick",
    "PySide6.QtQuick",
    "PySide6.QtQuickWidgets",
    "PySide6.QtQml",
    "PySide6.Qt3DCore",
    "PySide6.Qt3DRender",
    "PySide6.QtMultimedia",
    "PySide6.QtBluetooth",
    "PySide6.QtSensors",
    "tkinter",
    "pytest",
    "pytestqt",
]

a = Analysis(
    [str(ENTRY_SCRIPT)],
    pathex=[str(PROJECT_ROOT / "src")],
    binaries=[],
    datas=[],
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="csv-ml-analyzer",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    name="csv-ml-analyzer",
)
