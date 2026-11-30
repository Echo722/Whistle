"""Lightweight standard-library error codes and query-plan models."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Literal


class ErrorCode(StrEnum):
    INVALID_REQUEST = "invalid_request"
    ASSET_NOT_FOUND = "asset_not_found"
    ASSET_OFFLINE = "asset_offline"
    ASSET_CHANGED = "asset_changed"
    MODEL_UNAVAILABLE = "model_unavailable"
    BRIDGE_UNAVAILABLE = "bridge_unavailable"
    REQUEST_EXPIRED = "request_expired"
    TARGET_CHANGED = "target_changed"
    CURSOR_INVALID = "cursor_invalid"
    EXECUTION_UNCERTAIN = "execution_uncertain"
    INTERNAL_ERROR = "internal_error"


@dataclass(slots=True)
class QueryPlan:
    original_text: str
    mode: Literal["natural", "exact"] = "natural"
    keyword_groups: list[list[str]] = field(default_factory=list)
    text_query: str | None = None
    audio_descriptions: list[str] = field(default_factory=list)
    interpretation: Literal["raw", "rules", "model", "fixture"] = "raw"
    interpretation_version: str = "none"
