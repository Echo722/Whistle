"""PyInstaller frozen console entry point for ``whistle-cli.exe`` with hot-patch support."""

from __future__ import annotations

import multiprocessing
import os
import sys
from pathlib import Path

from packaging.launcher import _prepare_patch_sys_path, _rollback_patch_dirs


def _run_cli_with_patch_fallback() -> int:
    exe_dir = Path(sys.executable).resolve().parent if getattr(sys, "frozen", False) else Path.cwd()
    active_patch = _prepare_patch_sys_path(exe_dir) if getattr(sys, "frozen", False) else None
    try:
        from whistle_cli.cli import main

        return main(sys.argv[1:])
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
            _rollback_patch_dirs(exe_dir)
            from whistle_cli.cli import main

            return main(sys.argv[1:])
        raise


if __name__ == "__main__":
    multiprocessing.freeze_support()
    raise SystemExit(_run_cli_with_patch_fallback())
