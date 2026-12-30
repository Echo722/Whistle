"""Persistent UI & audition preferences saved alongside the library database."""

from __future__ import annotations

import json
import math
import os
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path

from audiosearch.browser.theme import normalize_ui_scale


@dataclass
class BrowserSettings:
    autoplay: bool = True
    loop: bool = False
    volume_db: float = 0.0
    preserve_pitch: bool = False
    reset_on_switch: bool = True
    bake_on_drag: bool = True
    inspector_visible: bool = True
    sort_column: str = "filename"
    sort_asc: bool = True
    window_width: int = 1360
    window_height: int = 840
    window_maximized: bool = False
    h_splitter_sizes: list[int] = field(default_factory=lambda: [230, 820, 300])
    v_splitter_sizes: list[int] = field(default_factory=lambda: [540, 200])
    column_widths: dict[str, int] = field(default_factory=dict)
    column_order: list[str] = field(default_factory=list)
    hidden_columns: list[str] = field(default_factory=list)
    ai_column_widths: dict[str, int] = field(default_factory=dict)
    ai_column_order: list[str] = field(default_factory=list)
    ai_hidden_columns: list[str] = field(default_factory=list)
    ai_result_limit: int = 500
    ai_profile: str = "large"
    exclude_same_package_similar: bool = False
    spectral_peaks: bool = False
    hide_offline: bool = False
    filter_bar_visible: bool = False
    global_scope: bool = False
    local_roots_expanded: bool = False
    collapsed_collections: list[int] = field(default_factory=list)
    sidebar_splitter_sizes: list[int] = field(default_factory=lambda: [210, 330])
    ui_scale: str = "standard"
    output_device_name: str = ""
    index_video_files: bool = True
    ai_warmup_on_startup: bool = True
    reaper_copy_tip_dismissed: bool = False
    reaper_resource_dir: str = ""
    reaper_similar_no_focus: bool = False


def settings_path_for_db(db_path: Path) -> Path:
    return db_path.parent / "browser-settings.json"


def _parse_finite_float(value: object, default: float) -> float:
    if value is None or isinstance(value, bool):
        return default
    try:
        num = float(value)
    except (TypeError, ValueError, OverflowError):
        return default
    return num if math.isfinite(num) else default


def _parse_finite_int(
    value: object,
    default: int,
    *,
    min_val: int | None = None,
    max_val: int | None = None,
) -> int:
    if value is None or isinstance(value, bool):
        return default
    if isinstance(value, float) and not math.isfinite(value):
        return default
    try:
        iv = int(value)
    except (TypeError, ValueError, OverflowError):
        return default
    if min_val is not None and iv < min_val:
        iv = min_val
    if max_val is not None and iv > max_val:
        iv = max_val
    return iv


def _parse_bool(value: object, default: bool) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, int) and value in (0, 1):
        return bool(value)
    return default


def _parse_str(
    value: object,
    default: str,
    *,
    strip: bool = False,
    allow_empty: bool = True,
) -> str:
    if not isinstance(value, str):
        return default
    text = value.strip() if strip else value
    if not allow_empty and not text:
        return default
    return text


def _int_id_list(value: object) -> list[int]:
    if not isinstance(value, list):
        return []
    out: set[int] = set()
    for item in value:
        if isinstance(item, bool):
            continue
        if isinstance(item, float) and not math.isfinite(item):
            continue
        try:
            out.add(int(item))
        except (TypeError, ValueError, OverflowError):
            continue
    return sorted(out)


def _clean_col_widths(raw_val: object) -> dict[str, int]:
    out: dict[str, int] = {}
    if isinstance(raw_val, dict):
        for k, v in raw_val.items():
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                continue
            if isinstance(v, float) and not math.isfinite(v):
                continue
            try:
                iv = int(v)
            except (TypeError, ValueError, OverflowError):
                continue
            if iv >= 24:
                out[str(k)] = iv
    return out


def _clean_col_list(raw_val: object, *, exclude: tuple[str, ...] = ()) -> list[str]:
    if not isinstance(raw_val, list):
        return []
    excluded = set(exclude)
    return [x for x in raw_val if isinstance(x, str) and x and x not in excluded]


def load_settings(path: Path) -> BrowserSettings:
    if not path.exists():
        return BrowserSettings()
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return BrowserSettings()
    if not isinstance(raw, dict):
        return BrowserSettings()

    defaults = BrowserSettings()
    try:
        ui_scale = normalize_ui_scale(raw.get("ui_scale", defaults.ui_scale))
    except Exception:
        ui_scale = defaults.ui_scale

    return BrowserSettings(
        autoplay=_parse_bool(raw.get("autoplay"), defaults.autoplay),
        loop=_parse_bool(raw.get("loop"), defaults.loop),
        volume_db=_parse_finite_float(raw.get("volume_db"), defaults.volume_db),
        preserve_pitch=_parse_bool(raw.get("preserve_pitch"), defaults.preserve_pitch),
        reset_on_switch=_parse_bool(raw.get("reset_on_switch"), defaults.reset_on_switch),
        bake_on_drag=_parse_bool(raw.get("bake_on_drag"), defaults.bake_on_drag),
        inspector_visible=_parse_bool(raw.get("inspector_visible"), defaults.inspector_visible),
        sort_column=_parse_str(
            raw.get("sort_column"), defaults.sort_column, strip=True, allow_empty=False
        ),
        sort_asc=_parse_bool(raw.get("sort_asc"), defaults.sort_asc),
        window_width=_parse_finite_int(
            raw.get("window_width"), defaults.window_width, min_val=640
        ),
        window_height=_parse_finite_int(
            raw.get("window_height"), defaults.window_height, min_val=480
        ),
        window_maximized=_parse_bool(raw.get("window_maximized"), defaults.window_maximized),
        h_splitter_sizes=_int_list(raw.get("h_splitter_sizes"), defaults.h_splitter_sizes, 3),
        v_splitter_sizes=_int_list(raw.get("v_splitter_sizes"), defaults.v_splitter_sizes, 2),
        column_widths=_clean_col_widths(raw.get("column_widths")),
        column_order=_clean_col_list(raw.get("column_order")),
        hidden_columns=_clean_col_list(raw.get("hidden_columns"), exclude=("filename",)),
        ai_column_widths=_clean_col_widths(raw.get("ai_column_widths")),
        ai_column_order=_clean_col_list(raw.get("ai_column_order")),
        ai_hidden_columns=_clean_col_list(raw.get("ai_hidden_columns"), exclude=("filename",)),
        ai_result_limit=_parse_finite_int(
            raw.get("ai_result_limit"),
            defaults.ai_result_limit,
            min_val=50,
            max_val=5000,
        ),
        ai_profile=_parse_str(
            raw.get("ai_profile"), defaults.ai_profile, strip=True, allow_empty=False
        ),
        exclude_same_package_similar=_parse_bool(
            raw.get("exclude_same_package_similar"), defaults.exclude_same_package_similar
        ),
        spectral_peaks=_parse_bool(raw.get("spectral_peaks"), defaults.spectral_peaks),
        hide_offline=_parse_bool(raw.get("hide_offline"), defaults.hide_offline),
        filter_bar_visible=_parse_bool(raw.get("filter_bar_visible"), defaults.filter_bar_visible),
        global_scope=_parse_bool(raw.get("global_scope"), defaults.global_scope),
        local_roots_expanded=_parse_bool(
            raw.get("local_roots_expanded"), defaults.local_roots_expanded
        ),
        collapsed_collections=_int_id_list(raw.get("collapsed_collections")),
        sidebar_splitter_sizes=_int_list(
            raw.get("sidebar_splitter_sizes"), defaults.sidebar_splitter_sizes, 2
        ),
        ui_scale=ui_scale,
        output_device_name=_parse_str(
            raw.get("output_device_name"), defaults.output_device_name, strip=True
        ),
        index_video_files=_parse_bool(raw.get("index_video_files"), defaults.index_video_files),
        ai_warmup_on_startup=_parse_bool(
            raw.get("ai_warmup_on_startup"), defaults.ai_warmup_on_startup
        ),
        reaper_copy_tip_dismissed=_parse_bool(
            raw.get("reaper_copy_tip_dismissed"), defaults.reaper_copy_tip_dismissed
        ),
        reaper_resource_dir=_parse_str(
            raw.get("reaper_resource_dir"), defaults.reaper_resource_dir, strip=True
        ),
        reaper_similar_no_focus=_parse_bool(
            raw.get("reaper_similar_no_focus"), defaults.reaper_similar_no_focus
        ),
    )


def save_settings(path: Path, settings: BrowserSettings) -> None:
    tmp = path.parent / f"{path.name}.tmp.{os.getpid()}.{uuid.uuid4().hex[:6]}"
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(asdict(settings), ensure_ascii=False, indent=2)
        tmp.write_text(payload, encoding="utf-8")
        os.replace(tmp, path)
    except OSError:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass


def _int_list(value: object, fallback: list[int], expected_len: int) -> list[int]:
    if not isinstance(value, list) or len(value) != expected_len:
        return list(fallback)
    out: list[int] = []
    for v in value:
        if isinstance(v, bool):
            return list(fallback)
        if isinstance(v, float) and not math.isfinite(v):
            return list(fallback)
        try:
            out.append(max(20, int(v)))
        except (TypeError, ValueError, OverflowError):
            return list(fallback)
    return out
