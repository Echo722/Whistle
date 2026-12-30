# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for AudioSearchTool standalone Windows desktop distribution."""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path

from PyInstaller.utils.hooks import collect_all, collect_data_files, collect_submodules, copy_metadata

ROOT = Path(SPECPATH).resolve().parent  # noqa: F821 - injected by PyInstaller
WITH_AI = os.environ.get("AUDIOSEARCH_BUILD_AI", "1").strip().lower() not in ("0", "false", "no")

datas: list[tuple[str, str]] = [
    (str(ROOT / "reaper" / "audiosearch_spot_bridge.lua"), "reaper"),
    (str(ROOT / "reaper" / "whistle_find_similar.lua"), "reaper"),
    (str(ROOT / "src" / "audiosearch" / "browser" / "resources"), "audiosearch/browser/resources"),
]
binaries: list[tuple[str, str]] = []
hiddenimports: list[str] = [
    *collect_submodules("audiosearch"),
    *collect_submodules("whistle_cli"),
    *collect_submodules("mutagen"),
]
datas += collect_data_files("whistle_cli")

for pkg in ("_sounddevice_data", "_soundfile_data", "pedalboard", "av"):
    d, b, h = collect_all(pkg)
    datas += d
    binaries += b
    hiddenimports += h

_av_spec = importlib.util.find_spec("av")
if _av_spec and _av_spec.origin:
    _av_libs_dir = Path(_av_spec.origin).resolve().parent.parent / "av.libs"
    if _av_libs_dir.is_dir():
        for _dll in sorted(_av_libs_dir.glob("*.dll")):
            binaries.append((str(_dll), "av.libs"))

if WITH_AI:
    for pkg in ("torch", "torchvision", "soxr", "tokenizers", "safetensors"):
        d, b, h = collect_all(pkg)
        datas += d
        binaries += b
        hiddenimports += h

    hiddenimports += ["httpx2", "httpcore2", "huggingface_hub"]
    datas += collect_data_files("open_clip")
    hiddenimports += collect_submodules("open_clip")

    datas += collect_data_files("transformers")
    hiddenimports += collect_submodules("transformers.models.qwen3")
    hiddenimports += collect_submodules("transformers.models.qwen2")

    for meta_pkg in (
        "transformers",
        "tokenizers",
        "huggingface-hub",
        "httpx2",
        "httpcore2",
        "safetensors",
        "torch",
        "torchvision",
        "open-clip-torch",
    ):
        datas += copy_metadata(meta_pkg)

excludes = [
    "fastapi",
    "uvicorn",
    "pytest",
    "ruff",
    "tkinter",
    "matplotlib",
    "IPython",
    "PySide6.QtWebEngineCore",
    "PySide6.QtWebEngineWidgets",
    "PySide6.Qt3DCore",
    "PySide6.QtQuick",
    "PySide6.QtQml",
]
if not WITH_AI:
    excludes += ["torch", "torchvision", "transformers", "open_clip", "soxr"]

a = Analysis(  # noqa: F821
    [str(ROOT / "packaging" / "launcher.py")],
    pathex=[str(ROOT), str(ROOT / "src"), str(ROOT / "tools" / "whistle-cli")],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
    optimize=0,
    module_collection_mode={
        "torch": "py",
        "torchvision": "py",
        "functorch": "py",
        "torchgen": "py",
    },
)

pyz = PYZ(a.pure)  # noqa: F821

icon_file = ROOT / "src" / "audiosearch" / "browser" / "resources" / "audiosearch.ico"

exe = EXE(  # noqa: F821
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="Whistle",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=str(icon_file) if icon_file.is_file() else None,
)

cli_a = Analysis(  # noqa: F821
    [str(ROOT / "packaging" / "cli_launcher.py")],
    pathex=[str(ROOT), str(ROOT / "src"), str(ROOT / "tools" / "whistle-cli")],
    binaries=[],
    datas=[],
    hiddenimports=[*collect_submodules("whistle_cli")],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
    optimize=0,
)
cli_pyz = PYZ(cli_a.pure)  # noqa: F821

cli_exe = EXE(  # noqa: F821
    cli_pyz,
    cli_a.scripts,
    [],
    exclude_binaries=True,
    name="whistle-cli",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=True,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=str(icon_file) if icon_file.is_file() else None,
)

coll = COLLECT(  # noqa: F821
    exe,
    cli_exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="Whistle",
)
