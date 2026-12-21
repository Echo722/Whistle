"""PyInstaller frozen console entry point for ``whistle-cli.exe`` with hot-patch support."""

from __future__ import annotations

import multiprocessing
import os
import sys
from pathlib import Path

from packaging.launcher import _prepare_patch_sys_path


def _run_cli_with_patch_fallback() -> int:
    exe_dir = Path(sys.executable).resolve().parent if getattr(sys, "frozen", False) else Path.cwd()
    active_patch = (
        _prepare_patch_sys_path(exe_dir, touch_boot_sentinel=False)
        if getattr(sys, "frozen", False)
        else None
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
