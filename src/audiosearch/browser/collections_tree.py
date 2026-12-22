"""Sidebar quick-view constants and target descriptor shared by FolderTree and BrowserWindow."""

from __future__ import annotations

from dataclasses import dataclass

KIND_FAVORITES = "favorites"
KIND_RECENT = "recent"
KIND_DUPLICATES = "duplicates"
KIND_COLLECTIONS_HEADER = "collections_header"
KIND_COLLECTION = "collection"
KIND_COLLECTION_FOLDER = "collection_folder"


@dataclass(frozen=True, slots=True)
class SidebarViewTarget:
    kind: str  # "favorites" | "recent" | "duplicates" | "collection" | "collection_folder"
    collection_id: int | None = None
    root_id: int | None = None
    folder_id: int | None = None
    folder_rel_path: str = ""
    display_path: str = ""


__all__ = [
    "KIND_COLLECTION",
    "KIND_COLLECTION_FOLDER",
    "KIND_COLLECTIONS_HEADER",
    "KIND_DUPLICATES",
    "KIND_FAVORITES",
    "KIND_RECENT",
    "SidebarViewTarget",
]
