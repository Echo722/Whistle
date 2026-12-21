"""Standalone PySide6 audio browser package."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from audiosearch.browser.main_window import BrowserWindow

__all__ = ["BrowserWindow"]


def __getattr__(name: str):
    if name == "BrowserWindow":
        from audiosearch.browser.main_window import BrowserWindow

        return BrowserWindow
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
