"""PyInstaller frozen console entry point for ``whistle-cli.exe`` with hot-patch support."""

from __future__ import annotations

import json
import multiprocessing
import os
import sys
from pathlib import Path

_RUNTIME_ABI = 2
_PATCH_DIR_NAME = "app_patch"
_MANIFEST_NAME = "patch_manifest.json"


def _activate_patch_read_only(exe_dir: Path, *, runtime_abi: int = _RUNTIME_ABI) -> Path | None:
    """Attach valid ``exe_dir/app_patch`` to ``sys.path`` without touching GUI boot sentinels."""
    os.environ.pop("WHISTLE_PATCH_DIR", None)
    os.environ["WHISTLE_LAUNCHER_TOUCHED_SENTINEL"] = "0"
    patch_dir = exe_dir / _PATCH_DIR_NAME
    if not patch_dir.is_dir():
        return None
    manifest_path = patch_dir / _MANIFEST_NAME
    has_pkg = (patch_dir / "whistle_cli" / "__init__.py").is_file() or (
        patch_dir / "audiosearch" / "__init__.py"
    ).is_file()
    if not has_pkg or not manifest_path.is_file():
        return None
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
        if int(manifest.get("min_runtime_abi") or 1) > runtime_abi:
            return None
    except (OSError, ValueError, TypeError):
        return None
    patch_str = str(patch_dir)
    if patch_str not in sys.path:
        sys.path.insert(0, patch_str)
    os.environ["WHISTLE_PATCH_DIR"] = patch_str
    return patch_dir


def _run_cli_with_patch_fallback() -> int:
    os.environ.pop("WHISTLE_PATCH_DIR", None)
    exe_dir = Path(sys.executable).resolve().parent if getattr(sys, "frozen", False) else Path.cwd()
    active_patch = (
        _activate_patch_read_only(exe_dir) if getattr(sys, "frozen", False) else None
    )
    try:
        from whistle_cli.cli import main
    except Exception:
        if active_patch is not None:
            patch_str = str(active_patch)
            while patch_str in sys.path:
                sys.path.remove(patch_str)
            for mod_name in [
                k
                for k in sys.modules
                if k in ("audiosearch", "whistle_cli")
                or k.startswith(("audiosearch.", "whistle_cli."))
            ]:
                sys.modules.pop(mod_name, None)
            os.environ.pop("WHISTLE_PATCH_DIR", None)
            from whistle_cli.cli import main
        else:
            raise
    return main(sys.argv[1:])


if __name__ == "__main__":
    multiprocessing.freeze_support()
    raise SystemExit(_run_cli_with_patch_fallback())
