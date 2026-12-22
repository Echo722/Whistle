"""Console entry point for whistle-cli (100% Python stdlib, zero external dependencies).

Subcommands:
    doctor          Diagnose Whistle library DB, roots online status, vector coverage & worker.
    configure       Bind %APPDATA%/whistle-cli/config.json to a Whistle repo or portable folder.
    setup           One-step onboarding: bind config, add to User PATH, and install all Skills.
    install-skill   Install bundled SKILL.md for AI coding agents (reaper-cli compatible targets).
    status          Inspect library counts, roots, collections, vector coverage, and worker state.
    search          Single or multi-layer batch SFX search (hybrid/semantic/keyword + acoustics).
    similar         Audio-to-audio similarity (by library file_id or external audio file + range).
    inspect         Acoustic anatomy (multi-take split, peak_src_sec, YIN pitch, tonality).
    preview         Render lightweight 24 kHz audition WAV slices with un-truncated reaper_item.
    audition        Build loudness-matched concatenated audition WAV strips grouped by layer.
    worker          Manage background runtime worker (status / start / stop / unload).
"""

from __future__ import annotations

import argparse
import json
import math
import sqlite3
import sys
import time
from pathlib import Path
from typing import Any

from whistle_cli import __version__
from whistle_cli.installer import (
    SKILL_TARGETS,
    InstallError,
    configure_whistle,
    install_skill,
    setup_all,
)
from whistle_cli.ipc_client import (
    RuntimeConfig,
    WorkerError,
    call_worker,
    get_worker_heartbeat,
    resolve_runtime_config,
    spawn_headless_worker,
)
from whistle_cli.sqlite_fast import query_status_ro, search_keyword_ro

_ACOUSTIC_PAYLOAD_KEYS = (
    "tonality",
    "attack",
    "envelope",
    "decay",
    "low_energy",
    "texture",
    "match_subtake",
    "subtake_min_dur",
    "subtake_max_dur",
    "with_reaper_item",
    "exclude_slices",
)


def _ensure_utf8_stdio() -> None:
    for stream in (sys.stdin, sys.stdout, sys.stderr):
        reconf = getattr(stream, "reconfigure", None)
        if callable(reconf):
            try:
                reconf(encoding="utf-8", errors="replace")
            except Exception:
                pass


def _read_json_args_file(args_file: str | None) -> dict[str, Any]:
    if not args_file:
        return {}
    if args_file == "-":
        raw = sys.stdin.read()
    else:
        raw = Path(args_file).read_text(encoding="utf-8-sig")
    raw = raw.lstrip("\ufeff").strip()
    if not raw:
        return {}
    parsed = json.loads(raw)
    if not isinstance(parsed, dict):
        raise ValueError("--args-file content must be a JSON object")
    return parsed


def _emit_json(data: Any) -> None:
    print(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False))


def _parse_window_arg(raw: str | None) -> list[float | None] | None:
    if not raw:
        return None
    sep = ":" if ":" in raw else "-"
    if sep not in raw:
        raise ValueError(
            f"Invalid --window {raw!r}; expected 'start:end' in seconds (e.g. '0.5:3.2')"
        )
    left, right = raw.split(sep, 1)
    s0 = float(left.strip()) if left.strip() else 0.0
    s1 = float(right.strip()) if right.strip() else None
    if not math.isfinite(s0) or s0 < 0.0:
        raise ValueError(f"Invalid --window {raw!r}; start must be finite and >= 0")
    if s1 is not None and (not math.isfinite(s1) or s1 <= s0):
        raise ValueError(f"Invalid --window {raw!r}; expected start < end (got {s0} >= {s1})")
    return [s0, s1]


def _parse_preview_items_spec(raw: str) -> list[dict[str, Any]]:
    """Parse ``'482910:0.12-0.58,192034'`` into structured preview item dicts."""
    items: list[dict[str, Any]] = []
    for token in (t.strip() for t in raw.split(",") if t.strip()):
        if ":" in token:
            id_part, rng_part = token.split(":", 1)
            fid = int(id_part.strip())
            if "-" not in rng_part:
                raise ValueError(f"Invalid preview range in {token!r}; expected 'id:start-end'")
            s0_s, s1_s = rng_part.split("-", 1)
            s0 = float(s0_s.strip()) if s0_s.strip() else 0.0
            s1 = float(s1_s.strip()) if s1_s.strip() else None
            if not math.isfinite(s0) or s0 < 0.0:
                raise ValueError(f"Invalid preview range start in {token!r}")
            if s1 is not None and (not math.isfinite(s1) or s1 <= s0):
                raise ValueError(f"Invalid preview range in {token!r}; expected start < end")
            items.append(
                {
                    "file_id": fid,
                    "src_start_sec": s0,
                    "src_end_sec": s1,
                }
            )
        else:
            items.append({"file_id": int(token)})
    return items


def _spec_needs_worker_for_keyword(spec: dict[str, Any]) -> bool:
    """Return True if a keyword search requests audio decoding or sub-take slice exclusions."""
    for k in _ACOUSTIC_PAYLOAD_KEYS:
        val = spec.get(k)
        if val is None or val is False:
            continue
        if isinstance(val, list | tuple | set | dict) and not val:
            continue
        if str(val).strip().lower() in ("", "any"):
            continue
        return True
    for ex_key in ("exclude_ids", "exclude_file_ids"):
        raw = spec.get(ex_key)
        if raw is None:
            continue
        if isinstance(raw, list | tuple | set):
            if any(isinstance(x, dict) or ":" in str(x) for x in raw):
                return True
        elif ":" in str(raw):
            return True
    return False


def _collect_list_tokens(val: Any) -> list[Any]:
    if val is None:
        return []
    if isinstance(val, list | tuple | set):
        return list(val)
    if str(val).strip():
        return [val]
    return []


def merge_batch_layer_spec(top_payload: dict[str, Any], layer: dict[str, Any]) -> dict[str, Any]:
    """Merge batch defaults with a layer spec without leaking ``query`` or dropping exclusions."""
    top_base = {k: v for k, v in top_payload.items() if k not in ("layers", "items", "query")}
    merged = {**top_base, **layer}

    # Union-merge exclusion fields from top-level and layer-level specs.
    combined_ex_ids = [
        *_collect_list_tokens(top_payload.get("exclude_ids")),
        *_collect_list_tokens(top_payload.get("exclude_file_ids")),
        *_collect_list_tokens(layer.get("exclude_ids")),
        *_collect_list_tokens(layer.get("exclude_file_ids")),
    ]
    merged.pop("exclude_file_ids", None)
    if combined_ex_ids:
        merged["exclude_ids"] = combined_ex_ids
    else:
        merged.pop("exclude_ids", None)

    combined_slices = [
        *_collect_list_tokens(top_payload.get("exclude_slices")),
        *_collect_list_tokens(layer.get("exclude_slices")),
    ]
    if combined_slices:
        merged["exclude_slices"] = combined_slices
    else:
        merged.pop("exclude_slices", None)

    combined_roots = [
        *_collect_list_tokens(top_payload.get("exclude_roots")),
        *_collect_list_tokens(layer.get("exclude_roots")),
    ]
    if combined_roots:
        merged["exclude_roots"] = combined_roots
    else:
        merged.pop("exclude_roots", None)

    return merged


def _parse_whole_int_list(*raw_values: Any) -> list[int] | None:
    out: list[int] = []
    for raw in raw_values:
        if raw is None:
            continue
        if isinstance(raw, list | tuple | set):
            for item in raw:
                if item is None:
                    continue
                for tok in str(item).split(","):
                    if tok.strip():
                        out.append(int(tok.strip()))
        else:
            for tok in str(raw).split(","):
                if tok.strip():
                    out.append(int(tok.strip()))
    return sorted(set(out)) if out else None


def _apply_common_filter_args(args: argparse.Namespace, payload: dict[str, Any]) -> None:
    if getattr(args, "min_dur", None) is not None:
        payload["min_dur"] = args.min_dur
    if getattr(args, "max_dur", None) is not None:
        payload["max_dur"] = args.max_dur
    if getattr(args, "ext", None) is not None:
        payload["ext"] = args.ext
    if getattr(args, "collection", None) is not None:
        payload["collection"] = args.collection
    if getattr(args, "root", None) is not None:
        payload["root_id"] = args.root
    if getattr(args, "folder", None) is not None:
        payload["folder"] = args.folder
    if getattr(args, "favorites_only", False):
        payload["favorites_only"] = True
    if getattr(args, "include_offline", False):
        payload["online_only"] = False
    elif "online_only" not in payload:
        payload["online_only"] = True
    if getattr(args, "limit", None) is not None:
        payload["limit"] = args.limit

    # Diversity & cross-round exclusion options
    if getattr(args, "max_per_package", None) is not None:
        payload["max_per_package"] = args.max_per_package
    if getattr(args, "diversity", None) is not None:
        payload["diversity"] = args.diversity
    if getattr(args, "exclude_ids", None) is not None:
        existing = payload.get("exclude_ids")
        if isinstance(existing, list):
            payload["exclude_ids"] = [*existing, args.exclude_ids]
        elif existing:
            payload["exclude_ids"] = f"{existing},{args.exclude_ids}"
        else:
            payload["exclude_ids"] = args.exclude_ids
    if getattr(args, "exclude_roots", None) is not None:
        existing_roots = payload.get("exclude_roots")
        if isinstance(existing_roots, list):
            payload["exclude_roots"] = [*existing_roots, args.exclude_roots]
        elif existing_roots is not None and str(existing_roots).strip():
            payload["exclude_roots"] = f"{existing_roots},{args.exclude_roots}"
        else:
            payload["exclude_roots"] = args.exclude_roots

    # Acoustic & sub-take criteria
    for attr in (
        "tonality",
        "attack",
        "envelope",
        "decay",
        "low_energy",
        "texture",
        "subtake_min_dur",
        "subtake_max_dur",
        "cue_id",
        "layer_id",
    ):
        val = getattr(args, attr, None)
        if val is not None:
            payload[attr] = val
    if getattr(args, "match_subtake", False):
        payload["match_subtake"] = True
    if getattr(args, "with_reaper_item", False):
        payload["with_reaper_item"] = True


def _add_diversity_and_acoustic_flags(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--max-per-package",
        type=int,
        default=None,
        help="max hits returned per library package/folder",
    )
    p.add_argument(
        "--diversity",
        choices=["low", "medium", "high"],
        default=None,
        help="package spreading & CLAP2 acoustic MMR diversity level",
    )
    p.add_argument(
        "--exclude-ids",
        default=None,
        help="comma-separated excluded file_ids or 'file_id:start-end' slices",
    )
    p.add_argument(
        "--exclude-roots",
        default=None,
        help="comma-separated root_ids to exclude (e.g. export folders)",
    )
    p.add_argument(
        "--tonality",
        choices=["any", "low", "unpitched", "noise", "medium", "high", "tonal", "pitched"],
        default=None,
        help="filter by sustained tonal/harmonic prominence (e.g. 'low' rejects musical magic)",
    )
    p.add_argument(
        "--attack",
        choices=["any", "fast", "sharp", "medium", "slow", "swell"],
        default=None,
        help="filter by onset-to-peak attack speed",
    )
    p.add_argument(
        "--envelope",
        choices=["any", "transient", "one_shot", "whoosh_swell", "swell", "sustained"],
        default=None,
        help="filter by amplitude envelope shape",
    )
    p.add_argument(
        "--decay",
        choices=["any", "short", "tight", "medium", "long", "long_tail", "tail", "sustained"],
        default=None,
        help="filter by post-peak tail decay morphology",
    )
    p.add_argument(
        "--low-energy",
        choices=["any", "low", "thin", "medium", "high", "heavy"],
        default=None,
        help="filter by <200 Hz sub/low-frequency energy share",
    )
    p.add_argument(
        "--texture",
        choices=[
            "any",
            "noisy",
            "crisp",
            "bright",
            "high",
            "balanced",
            "smooth",
            "warm",
            "dark",
            "low",
        ],
        default=None,
        help="filter by >4 kHz high-frequency crispness / broadband texture",
    )
    p.add_argument(
        "--match-subtake",
        action="store_true",
        help="evaluate --min-dur/--max-dur against individual sub-takes inside multi-take WAVs",
    )
    p.add_argument("--subtake-min-dur", type=float, default=None, help="min sub-take duration (s)")
    p.add_argument("--subtake-max-dur", type=float, default=None, help="max sub-take duration (s)")
    p.add_argument(
        "--with-reaper-item",
        action="store_true",
        help="inspect matched candidates and attach exact sub-take reaper_item coordinates",
    )


# -- command handlers ------------------------------------------------------


def _cmd_doctor(args: argparse.Namespace) -> int:
    cfg = resolve_runtime_config(args.db)
    print(f"data dir        : {cfg.data_dir}")
    print(f"resolved via    : {cfg.resolved_via}")
    print(f"library db      : {cfg.db_path} (exists: {cfg.db_path.is_file()})")
    runner_ok = bool(cfg.runner_exe and cfg.runner_exe.is_file())
    print(
        f"runtime runner  : {cfg.runner_exe or '(not found)'} "
        f"({cfg.runtime_kind}, exists: {runner_ok})"
    )
    print(f"models dir      : {cfg.models_dir or '(auto/HF_HOME)'}")

    if not cfg.db_path.is_file():
        print()
        print("Checklist:")
        print("  - Launch Whistle Desktop once, OR bind manually:")
        print("    whistle-cli configure --dir <path-to-AudioSearchTool-or-Whistle>")
        return 1

    hb = get_worker_heartbeat(cfg)
    status = query_status_ro(cfg.db_path, worker_hb=hb, profile=cfg.profile)
    print(f"total files     : {status['total_files']:,}")
    for r in status["roots"]:
        tag = "ONLINE" if r["is_online"] else "OFFLINE"
        print(f"  root #{r['id']:<3}     : [{tag}] {r['path']} ({r['file_count']:,} files)")

    vec = status["vectors"]
    print(
        f"vector index    : {vec['coverage_pct']}% "
        f"(text={vec['text_indexed']:,}, audio={vec['audio_indexed']:,}, profile={vec['profile']})"
    )
    if hb is not None:
        models_str = ",".join(hb.get("models_loaded") or []) or "idle"
        print(
            f"worker running  : YES (owner={hb.get('owner')}, "
            f"pid={hb.get('pid')}, models={models_str})"
        )
    else:
        ready = "YES (auto-spawns on first AI/audio call)" if runner_ok else "NO (runner missing)"
        print(f"worker running  : NO | on-demand ready: {ready}")

    return 0 if runner_ok else 1


def _cmd_configure(args: argparse.Namespace) -> int:
    try:
        configure_whistle(
            whistle_dir=args.dir,
            db_path=args.db,
            models_dir=args.models_dir,
        )
    except InstallError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


def _cmd_setup(args: argparse.Namespace) -> int:
    try:
        setup_all(
            whistle_dir=args.dir,
            db_path=args.db,
            models_dir=args.models_dir,
        )
    except InstallError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


def _cmd_install_skill(args: argparse.Namespace) -> int:
    try:
        install_skill(target=args.target, skills_dir=args.dir)
    except InstallError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


def _cmd_status(args: argparse.Namespace) -> int:
    cfg = resolve_runtime_config(args.db)
    hb = get_worker_heartbeat(cfg)
    data = query_status_ro(cfg.db_path, worker_hb=hb, profile=cfg.profile)
    if args.json:
        _emit_json(data)
        return 0

    print(f"Library: {data['total_files']:,} files ({data['db_path']})")
    for r in data["roots"]:
        state = "ONLINE" if r["is_online"] else "OFFLINE"
        print(f"  [{state}] #{r['id']} {r['label']}: {r['path']} ({r['file_count']:,})")
    v = data["vectors"]
    print(
        f"Vectors ({v['profile']}): {v['coverage_pct']}% | "
        f"text={v['text_indexed']:,} | audio={v['audio_indexed']:,}"
    )
    if data["collections"]:
        cols = ", ".join(f"{c['name']}(id={c['id']})" for c in data["collections"])
        print(f"Collections: {cols}")
    w = data["worker"]
    print(
        f"Worker: {'RUNNING (' + str(w['owner']) + ')' if w['running'] else 'STOPPED (on-demand)'}"
    )
    return 0


def _print_hits_human(res: dict[str, Any], header_prefix: str = "") -> None:
    prefix = f"[{header_prefix}] " if header_prefix else ""
    print(
        f"{prefix}mode={res.get('mode')} query={res.get('query', '')!r} "
        f"hits={res.get('count')}/{res.get('total_candidates')} ({res.get('elapsed_ms')} ms)"
    )
    if res.get("note"):
        print(f"  note: {res['note']}")
    for h in res.get("hits", []):
        pct = f"{h['relevance_pct']}%" if h.get("relevance_pct") is not None else "kw"
        st = h.get("matched_sub_take")
        if st:
            win = (
                f" [take#{st['index']} {st['src_start_sec']:.2f}-{st['src_end_sec']:.2f}s "
                f"peak={st['peak_src_sec']:.2f}s]"
            )
        elif h.get("hit_window"):
            win = f" [{h['hit_window'][0]:.2f}-{h['hit_window'][1]:.2f}s]"
        else:
            win = ""
        print(
            f"  #{h['rank']:<2} id={h['file_id']:<8} {pct:<4} {h['duration_sec']:>6.2f}s "
            f"{h['sample_rate'] // 1000:>2}k/{h['channels']}ch  {h['path']}{win}"
        )
        if h.get("description"):
            print(f"      desc: {h['description']}")


def _run_keyword_fast_one(
    db_path: Path, spec: dict[str, Any], default_limit: int
) -> dict[str, Any]:
    ex_fids = _parse_whole_int_list(spec.get("exclude_ids"), spec.get("exclude_file_ids"))
    ex_roots = _parse_whole_int_list(spec.get("exclude_roots"))
    res = search_keyword_ro(
        db_path,
        str(spec.get("query") or ""),
        min_dur=float(spec["min_dur"]) if spec.get("min_dur") is not None else None,
        max_dur=float(spec["max_dur"]) if spec.get("max_dur") is not None else None,
        ext=spec.get("ext"),
        favorites_only=bool(spec.get("favorites_only", False)),
        online_only=bool(spec.get("online_only", True)),
        collection=spec.get("collection"),
        root_id=int(spec["root_id"]) if spec.get("root_id") is not None else None,
        exclude_roots=ex_roots,
        exclude_file_ids=ex_fids,
        max_per_package=int(spec["max_per_package"])
        if spec.get("max_per_package") is not None
        else None,
        diversity=str(spec["diversity"]) if spec.get("diversity") is not None else None,
        sort=str(spec.get("sort") or "diversified"),
        folder_rel_path=str(spec.get("folder") or ""),
        limit=int(spec.get("limit") or default_limit),
    )
    for k in ("cue_id", "layer_id"):
        if spec.get(k) is not None and str(spec.get(k)) != "":
            res[k] = spec[k]
    return res


def _run_keyword_fast_if_possible(
    cfg: RuntimeConfig, payload: dict[str, Any]
) -> dict[str, Any] | None:
    """Bypass IPC worker completely when search request is 100% metadata-only keyword mode."""
    mode = str(payload.get("mode") or "hybrid").strip().lower()
    layers = payload.get("layers")
    if layers is not None and not isinstance(layers, list):
        raise ValueError("'layers' must be a JSON array of layer objects")
    if isinstance(layers, list):
        if not layers:
            raise ValueError("'layers' array must not be empty")
        merged_layers: list[dict[str, Any]] = []
        for idx, it in enumerate(layers):
            if not isinstance(it, dict):
                raise ValueError(
                    f"Batch search layers[{idx}] must be a JSON object, got {type(it).__name__}"
                )
            l_id = str(it.get("layer_id") or it.get("id") or f"layer_{idx + 1}")
            if not str(it.get("query") or "").strip():
                raise ValueError(f"Batch search layer {l_id!r} requires a non-empty 'query'")
            m = merge_batch_layer_spec(payload, it)
            m["layer_id"] = l_id
            merged_layers.append(m)
        if not all(str(m.get("mode") or mode).strip().lower() == "keyword" for m in merged_layers):
            return None
        if any(_spec_needs_worker_for_keyword(m) for m in merged_layers):
            return None
        t_start = time.perf_counter()
        out_layers: list[dict[str, Any]] = []
        for merged in merged_layers:
            res = _run_keyword_fast_one(cfg.db_path, merged, default_limit=10)
            res["layer_id"] = merged["layer_id"]
            out_layers.append(res)
        elapsed = round((time.perf_counter() - t_start) * 1000.0, 1)
        out: dict[str, Any] = {
            "batch": True,
            "layer_count": len(out_layers),
            "elapsed_ms": elapsed,
            "layers": out_layers,
        }
        if payload.get("cue_id"):
            out["cue_id"] = payload["cue_id"]
        return out

    if mode != "keyword" or _spec_needs_worker_for_keyword(payload):
        return None
    return _run_keyword_fast_one(cfg.db_path, payload, default_limit=15)


def _cmd_search(args: argparse.Namespace) -> int:
    cfg = resolve_runtime_config(args.db)
    payload = _read_json_args_file(args.args_file)

    if args.query is not None:
        payload["query"] = args.query
    if args.mode is not None:
        payload["mode"] = args.mode
    elif "mode" not in payload:
        payload["mode"] = "hybrid"
    if args.sort is not None:
        payload["sort"] = args.sort
    _apply_common_filter_args(args, payload)

    if "layers" not in payload and not str(payload.get("query") or "").strip():
        raise ValueError("Pass a search QUERY or --args-file with 'query' / 'layers'")

    fast_res = _run_keyword_fast_if_possible(cfg, payload)
    res = fast_res if fast_res is not None else call_worker("search", payload, cfg=cfg)

    if args.json:
        _emit_json(res)
        return 0

    if res.get("batch"):
        for layer in res.get("layers", []):
            _print_hits_human(layer, header_prefix=str(layer.get("layer_id", "")))
    else:
        _print_hits_human(res)
    return 0


def _cmd_similar(args: argparse.Namespace) -> int:
    cfg = resolve_runtime_config(args.db)
    payload = _read_json_args_file(args.args_file)

    if args.id is not None:
        payload["file_id"] = args.id
    if args.path is not None:
        payload["path"] = args.path
    if args.start is not None:
        payload["src_start_sec"] = args.start
    if args.end is not None:
        payload["src_end_sec"] = args.end
    if args.sub_query is not None:
        payload["sub_query"] = args.sub_query
    if args.exclude_same_package:
        payload["exclude_same_package"] = True
    if args.min_score is not None:
        payload["min_score"] = args.min_score
    _apply_common_filter_args(args, payload)

    res = call_worker("similar", payload, cfg=cfg)
    if args.json:
        _emit_json(res)
        return 0
    _print_hits_human(res, header_prefix=f"seed={res.get('seed_label')}")
    return 0


def _batch_exit_code(res: dict[str, Any], *, strict: bool, ok_key: str = "count") -> int:
    errs = res.get("errors") or []
    ok_n = int(res.get(ok_key) or 0)
    if strict and errs:
        return 1
    if errs and ok_n == 0:
        return 1
    return 0


def _cmd_inspect(args: argparse.Namespace) -> int:
    cfg = resolve_runtime_config(args.db)
    payload = _read_json_args_file(args.args_file)

    if args.ids:
        parsed_ids = [int(tok.strip()) for tok in args.ids.split(",") if tok.strip()]
        existing_fids = payload.get("file_ids")
        if existing_fids is None:
            existing_fids = []
        elif not isinstance(existing_fids, list):
            raise ValueError("'file_ids' in --args-file must be a list or null")
        payload["file_ids"] = [*existing_fids, *parsed_ids]
    if args.path:
        existing_paths = payload.get("paths")
        if existing_paths is None:
            existing_paths = []
        elif not isinstance(existing_paths, list):
            raise ValueError("'paths' in --args-file must be a list or null")
        payload["paths"] = [*existing_paths, *args.path]
    if args.window:
        payload["window"] = _parse_window_arg(args.window)
    if args.no_split:
        payload["split_sub_takes"] = False
    if args.min_silence is not None:
        payload["min_silence_sec"] = args.min_silence

    if not payload.get("file_ids") and not payload.get("paths") and not payload.get("items"):
        raise ValueError("Pass --ids <id1,id2,...>, --path <file>, or --args-file")

    res = call_worker("inspect", payload, cfg=cfg)
    rc = _batch_exit_code(res, strict=bool(args.strict), ok_key="count")
    if args.json:
        _emit_json(res)
        return rc

    for item in res.get("items", []):
        print(
            f"[#{item.get('input_index', 0)}] id={item['file_id']} {item['filename']} "
            f"({item['duration_sec']:.3f}s, {item['sample_rate']}Hz, {item['channels']}ch) "
            f"sub_takes={item['sub_take_count']}"
        )
        for t in item.get("sub_takes", []):
            pitch_str = (
                f"{t['pitch_note']} ({t['pitch_hz']}Hz, midi={t['midi_note']})"
                if t["is_tonal"]
                else f"unpitched(tonality={t.get('tonality_score', 0.0):.2f})"
            )
            tail_flag = " [tonal_tail]" if t.get("has_tonal_tail") else ""
            print(
                f"  take #{t['index']}: [{t['src_start_sec']:.3f}, {t['src_end_sec']:.3f}) "
                f"peak_src={t['peak_src_sec']:.3f}s "
                f"env={t['envelope_type']}/{t.get('decay_type', '-')} "
                f"peak={t['peak_dbfs']}dB pitch={pitch_str}{tail_flag}"
            )
    for err in res.get("errors", []):
        print(f"  error [#{err.get('input_index', '?')}]: {err}", file=sys.stderr)
    return rc


def _print_audition_human(res: dict[str, Any]) -> None:
    print(
        f"Audition strips: {res.get('strip_count')} | total_slots={res.get('total_slots')} "
        f"| errors={res.get('error_count')} ({res.get('elapsed_ms')} ms)"
    )
    for strip in res.get("strips", []):
        cue_prefix = f"{strip['cue_id']} / " if strip.get("cue_id") else ""
        print(
            f"  [{cue_prefix}{strip['layer_id']}] {strip['audition_path']} "
            f"({strip['total_duration_sec']}s, slots={strip['slot_count']}, "
            f"match_loudness={strip['match_loudness']})"
        )
        for s in strip.get("slots", []):
            ri = s["reaper_item"]
            take_str = f"take#{s['sub_take_index']}" if s.get("sub_take_index") else "slice"
            print(
                f"    #{s['slot_number']:02d} "
                f"[{s['strip_start_sec']:>5.2f}-{s['strip_end_sec']:>5.2f}s] "
                f"id={str(s['file_id']):<8} {take_str:<7} gain={s['audition_gain_db']:+5.1f}dB "
                f"src=[{ri['src_start_sec']:.2f},{ri['src_end_sec']:.2f}) "
                f"peak={ri['peak_src_sec']:.2f}s {s['filename']}"
            )
        for err in strip.get("errors", []):
            print(f"    error [#{err.get('input_index', '?')}]: {err}", file=sys.stderr)


def _cmd_preview(args: argparse.Namespace) -> int:
    cfg = resolve_runtime_config(args.db)
    payload = _read_json_args_file(args.args_file)
    items: list[dict[str, Any]] = list(payload.get("items") or [])

    if args.items:
        items.extend(_parse_preview_items_spec(args.items))
    if args.id is not None or args.path is not None:
        single: dict[str, Any] = {}
        if args.id is not None:
            single["file_id"] = args.id
        if args.path is not None:
            single["path"] = args.path
        if args.start is not None:
            single["src_start_sec"] = args.start
        if args.end is not None:
            single["src_end_sec"] = args.end
        items.append(single)

    if not items and not payload.get("layers"):
        raise ValueError("Pass --items 'id:start-end,...' or --id / --path (or --args-file)")

    if items:
        payload["items"] = items
    if args.sr is not None:
        payload["sample_rate"] = args.sr
    if args.stereo:
        payload["mono"] = False
    if args.max_clip_sec is not None:
        payload["max_clip_sec"] = args.max_clip_sec
    if args.concat:
        payload["concat"] = True
    if bool(payload.get("concat", False)) and payload.get("mono") is False:
        raise ValueError(
            "preview --concat builds a mono loudness-matched audition strip "
            "and cannot be combined with --stereo"
        )

    res = call_worker("preview", payload, cfg=cfg)
    if res.get("strips") is not None:
        errs = int(res.get("error_count") or 0)
        slots_n = int(res.get("total_slots") or 0)
        rc = 1 if (args.strict and errs > 0) or (errs > 0 and slots_n == 0) else 0
        if args.json:
            _emit_json(res)
            return rc
        _print_audition_human(res)
        return rc

    rc = _batch_exit_code(res, strict=bool(args.strict), ok_key="count")
    if args.json:
        _emit_json(res)
        return rc

    for p in res.get("previews", []):
        ri = p["reaper_item"]
        trunc_note = (
            " [preview truncated, reaper_item full]" if p.get("truncated_to_max_clip_sec") else ""
        )
        print(
            f"[#{p.get('input_index', 0)}] preview: {p['preview_path']} "
            f"({p['preview_duration_sec']}s, cached={p['cached']}){trunc_note}"
        )
        print(
            f"  source: {ri['file_path']} [{ri['src_start_sec']}, {ri['src_end_sec']}) "
            f"peak_src_sec={ri['peak_src_sec']}"
        )
    for err in res.get("errors", []):
        print(f"  error [#{err.get('input_index', '?')}]: {err}", file=sys.stderr)
    return rc


def _cmd_audition(args: argparse.Namespace) -> int:
    cfg = resolve_runtime_config(args.db)
    payload = _read_json_args_file(args.args_file)

    if args.query is not None:
        payload["query"] = args.query
    if args.mode is not None:
        payload["mode"] = args.mode
    if args.items:
        existing_items = list(payload.get("items") or [])
        existing_items.extend(_parse_preview_items_spec(args.items))
        payload["items"] = existing_items

    _apply_common_filter_args(args, payload)

    if args.sr is not None:
        payload["sample_rate"] = args.sr
    if args.clip_max_sec is not None:
        payload["clip_max_sec"] = args.clip_max_sec
    if args.gap_sec is not None:
        payload["gap_sec"] = args.gap_sec
    if args.no_loudness_match:
        payload["match_loudness"] = False
    if args.target_rms is not None:
        payload["target_rms_dbfs"] = args.target_rms

    has_layers = isinstance(payload.get("layers"), list) and bool(payload["layers"])
    has_items = isinstance(payload.get("items"), list) and bool(payload["items"])
    has_query = bool(str(payload.get("query") or "").strip())
    if has_layers and has_items:
        raise ValueError(
            "audition cannot combine --items / top-level 'items' with multi-layer 'layers'"
        )
    if not (has_layers or has_items or has_query):
        raise ValueError(
            "Pass --items 'id1,id2,...', an inline search QUERY, "
            "or --args-file with 'items'/'layers'"
        )

    res = call_worker("audition", payload, cfg=cfg)
    errs = int(res.get("error_count") or 0)
    slots_n = int(res.get("total_slots") or 0)
    rc = 1 if (args.strict and errs > 0) or (errs > 0 and slots_n == 0) else 0
    if args.json:
        _emit_json(res)
        return rc
    _print_audition_human(res)
    return rc


def _cmd_worker(args: argparse.Namespace) -> int:
    cfg = resolve_runtime_config(args.db)
    act = args.worker_action
    hb = get_worker_heartbeat(cfg)

    if act == "status":
        info = hb if hb is not None else {"running": False}
        if hb is not None:
            info = {"running": True, **hb}
        _emit_json(info)
        return 0
    if act == "start":
        started = spawn_headless_worker(cfg)
        _emit_json({"running": True, **started})
        return 0
    if act == "unload":
        if hb is None:
            _emit_json({"unloaded": True, "note": "worker not running"})
            return 0
        res = call_worker("unload_models", {}, cfg=cfg, auto_spawn=False)
        _emit_json(res)
        return 0
    if act == "stop":
        if hb is None:
            _emit_json({"stopped": True, "note": "worker already stopped"})
            return 0
        res = call_worker("shutdown", {}, cfg=cfg, auto_spawn=False)
        _emit_json(res)
        return 0
    return 1


def _cmd_worker_daemon(args: argparse.Namespace) -> int:
    """Internal entry point used by frozen ``whistle-cli.exe`` to host the headless IPC worker."""
    from audiosearch.agent.ipc_worker import run_headless_worker_cli

    forwarded: list[str] = [
        "--db",
        str(args.db),
        "--profile",
        str(args.profile),
        "--idle-timeout",
        str(args.idle_timeout),
    ]
    if args.models_dir:
        forwarded.extend(["--models-dir", str(args.models_dir)])
    return run_headless_worker_cli(forwarded)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="whistle-cli",
        description=(
            "Zero-dependency CLI for Whistle 1M+ SFX search, "
            "acoustic screening, and loudness-matched audition strips."
        ),
    )
    parser.add_argument("-V", "--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command")

    # doctor
    p_doc = sub.add_parser("doctor", help="diagnose Whistle DB, online roots, vectors & worker")
    p_doc.add_argument("--db", help="explicit path to library.sqlite3")

    # configure
    p_cfg = sub.add_parser(
        "configure", help="bind whistle-cli to a Whistle repo or portable folder"
    )
    p_cfg.add_argument("--dir", help="path to AudioSearchTool repo or portable Whistle folder")
    p_cfg.add_argument("--db", help="explicit path to library.sqlite3")
    p_cfg.add_argument("--models-dir", help="explicit HuggingFace cache directory")

    # setup (one-command onboarding)
    p_setup = sub.add_parser(
        "setup", help="one-step onboarding: bind config, add to User PATH, and install all Skills"
    )
    p_setup.add_argument("--dir", help="path to AudioSearchTool repo or portable Whistle folder")
    p_setup.add_argument("--db", help="explicit path to library.sqlite3")
    p_setup.add_argument("--models-dir", help="explicit HuggingFace cache directory")

    # install-skill
    p_skill = sub.add_parser(
        "install-skill", help="install bundled SKILL.md into an agent's skills directory"
    )
    p_skill.add_argument("--target", choices=list(SKILL_TARGETS), default="agents")
    p_skill.add_argument("--dir", help="custom skills root directory (overrides --target)")

    # status
    p_stat = sub.add_parser(
        "status", help="show library roots, collections, vector coverage & worker state"
    )
    p_stat.add_argument("--db", help="explicit path to library.sqlite3")
    p_stat.add_argument("--json", action="store_true", help="output structured JSON")

    # search
    p_search = sub.add_parser(
        "search", help="single or multi-layer batch SFX search (hybrid/semantic/keyword)"
    )
    p_search.add_argument(
        "query", nargs="?", default=None, help="search query (omit when using --args-file)"
    )
    p_search.add_argument("--mode", choices=["hybrid", "semantic", "keyword"], default=None)
    p_search.add_argument(
        "--sort",
        choices=["diversified", "filename"],
        default=None,
        help="keyword sort order: 'diversified' (BM25 + cross-pack, default) or 'filename'",
    )
    p_search.add_argument("--min-dur", type=float, default=None, help="minimum duration in seconds")
    p_search.add_argument("--max-dur", type=float, default=None, help="maximum duration in seconds")
    p_search.add_argument("--ext", default=None, help="file extension filter (e.g. wav, flac)")
    p_search.add_argument("--collection", default=None, help="collection ID or name")
    p_search.add_argument("--root", type=int, default=None, help="restrict to root_id")
    p_search.add_argument("--folder", default=None, help="restrict to relative folder path")
    p_search.add_argument("--favorites-only", action="store_true")
    p_search.add_argument(
        "--include-offline", action="store_true", help="include files on offline drives"
    )
    p_search.add_argument(
        "--limit", type=int, default=None, help="max hits per query (default: 15)"
    )
    p_search.add_argument("--cue-id", default=None, help="optional cue identifier passthrough")
    p_search.add_argument("--layer-id", default=None, help="optional layer identifier passthrough")
    _add_diversity_and_acoustic_flags(p_search)
    p_search.add_argument(
        "--args-file", default=None, help="JSON file or '-' for stdin (supports batch 'layers')"
    )
    p_search.add_argument("--db", default=None)
    p_search.add_argument("--json", action="store_true", help="output structured JSON")

    # similar
    p_sim = sub.add_parser(
        "similar", help="find acoustically similar SFX from file_id or external audio path"
    )
    p_sim.add_argument("--id", type=int, default=None, help="library file_id")
    p_sim.add_argument("--path", default=None, help="external reference audio path")
    p_sim.add_argument("--start", type=float, default=None, help="reference slice start_sec")
    p_sim.add_argument("--end", type=float, default=None, help="reference slice end_sec")
    p_sim.add_argument(
        "--sub-query", default=None, help="refine similar pool with semantic/exclusion query"
    )
    p_sim.add_argument(
        "--exclude-same-package", action="store_true", help="exclude same folder & package"
    )
    p_sim.add_argument("--min-score", type=float, default=None)
    p_sim.add_argument("--min-dur", type=float, default=None)
    p_sim.add_argument("--max-dur", type=float, default=None)
    p_sim.add_argument("--ext", default=None)
    p_sim.add_argument("--collection", default=None)
    p_sim.add_argument("--root", type=int, default=None)
    p_sim.add_argument("--folder", default=None)
    p_sim.add_argument("--favorites-only", action="store_true")
    p_sim.add_argument("--include-offline", action="store_true")
    p_sim.add_argument("--limit", type=int, default=None)
    _add_diversity_and_acoustic_flags(p_sim)
    p_sim.add_argument("--args-file", default=None)
    p_sim.add_argument("--db", default=None)
    p_sim.add_argument("--json", action="store_true")

    # inspect
    p_insp = sub.add_parser(
        "inspect", help="extract sub-takes, peak_src_sec, YIN pitch & sustained tonality"
    )
    p_insp.add_argument(
        "--ids", default=None, help="comma-separated library file IDs (e.g. 482910,192034)"
    )
    p_insp.add_argument(
        "--path", action="append", default=None, help="explicit audio file path (repeatable)"
    )
    p_insp.add_argument(
        "--window", default=None, help="optional source range 'start:end' in seconds"
    )
    p_insp.add_argument(
        "--no-split", action="store_true", help="do not split multi-take sausage files"
    )
    p_insp.add_argument(
        "--min-silence",
        type=float,
        default=None,
        help="silence gap threshold in seconds (default 0.12)",
    )
    p_insp.add_argument(
        "--strict", action="store_true", help="exit non-zero if any requested item fails"
    )
    p_insp.add_argument("--args-file", default=None)
    p_insp.add_argument("--db", default=None)
    p_insp.add_argument("--json", action="store_true")

    # preview
    p_prev = sub.add_parser(
        "preview", help="export lightweight 24kHz mono WAV slices for AI audition"
    )
    p_prev.add_argument(
        "--items", default=None, help="comma-separated 'id' or 'id:start-end' specs"
    )
    p_prev.add_argument("--id", type=int, default=None, help="single library file_id")
    p_prev.add_argument("--path", default=None, help="single audio path")
    p_prev.add_argument("--start", type=float, default=None, help="slice start_sec")
    p_prev.add_argument("--end", type=float, default=None, help="slice end_sec")
    p_prev.add_argument("--sr", type=int, default=None, help="preview sample rate (default 24000)")
    p_prev.add_argument("--stereo", action="store_true", help="keep stereo instead of mono downmix")
    p_prev.add_argument(
        "--max-clip-sec",
        type=float,
        default=None,
        help="max seconds per preview clip (default 8.0; reaper_item keeps full range)",
    )
    p_prev.add_argument(
        "--concat",
        action="store_true",
        help="concatenate candidates into a single loudness-matched audition strip",
    )
    p_prev.add_argument(
        "--strict", action="store_true", help="exit non-zero if any requested item fails"
    )
    p_prev.add_argument("--args-file", default=None)
    p_prev.add_argument("--db", default=None)
    p_prev.add_argument("--json", action="store_true")

    # audition (first-class loudness-matched multi-candidate audition strip builder)
    p_aud = sub.add_parser(
        "audition",
        help="build loudness-matched concatenated audition WAV strip(s) grouped by layer",
    )
    p_aud.add_argument(
        "query",
        nargs="?",
        default=None,
        help="optional inline search query to retrieve & assemble audition candidates",
    )
    p_aud.add_argument(
        "--items", default=None, help="comma-separated candidate 'id' or 'id:start-end' specs"
    )
    p_aud.add_argument("--cue-id", default=None, help="optional cue identifier (e.g. arcane_impact)")
    p_aud.add_argument("--layer-id", default=None, help="layer identifier (default: 'candidates')")
    p_aud.add_argument("--mode", choices=["hybrid", "semantic", "keyword"], default=None)
    p_aud.add_argument("--min-dur", type=float, default=None)
    p_aud.add_argument("--max-dur", type=float, default=None)
    p_aud.add_argument("--ext", default=None)
    p_aud.add_argument("--collection", default=None)
    p_aud.add_argument("--root", type=int, default=None)
    p_aud.add_argument("--folder", default=None)
    p_aud.add_argument("--favorites-only", action="store_true")
    p_aud.add_argument("--include-offline", action="store_true")
    p_aud.add_argument("--limit", type=int, default=None, help="candidates per query (default 10)")
    _add_diversity_and_acoustic_flags(p_aud)
    p_aud.add_argument("--sr", type=int, default=None, help="audition sample rate (default 24000)")
    p_aud.add_argument(
        "--clip-max-sec",
        type=float,
        default=None,
        help="max audition seconds per candidate slot (default 3.5; reaper_item keeps full take)",
    )
    p_aud.add_argument(
        "--gap-sec", type=float, default=None, help="silence gap between slots (default 0.35s)"
    )
    p_aud.add_argument(
        "--no-loudness-match",
        action="store_true",
        help="disable loudness normalization on the audition strip",
    )
    p_aud.add_argument(
        "--target-rms",
        type=float,
        default=None,
        help="target gated RMS in dBFS for audition matching (default -18.0)",
    )
    p_aud.add_argument(
        "--strict", action="store_true", help="exit non-zero if any candidate fails to decode"
    )
    p_aud.add_argument(
        "--args-file",
        default=None,
        help="JSON file or '-' for stdin (supports multi-layer 'layers' with 'items' or 'query')",
    )
    p_aud.add_argument("--db", default=None)
    p_aud.add_argument("--json", action="store_true")

    # worker
    p_wrk = sub.add_parser(
        "worker", help="manage background runtime worker (status/start/stop/unload)"
    )
    p_wrk.add_argument("worker_action", choices=["status", "start", "stop", "unload"])
    p_wrk.add_argument("--db", default=None)

    # internal frozen daemon host
    p_daemon = sub.add_parser("worker-daemon")
    p_daemon.add_argument("--db", required=True)
    p_daemon.add_argument("--profile", default="large")
    p_daemon.add_argument("--models-dir", default=None)
    p_daemon.add_argument("--idle-timeout", type=float, default=1200.0)

    return parser


def main(argv: list[str] | None = None) -> int:
    _ensure_utf8_stdio()
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.command:
        parser.print_help()
        return 0

    handlers = {
        "doctor": _cmd_doctor,
        "configure": _cmd_configure,
        "setup": _cmd_setup,
        "install-skill": _cmd_install_skill,
        "status": _cmd_status,
        "search": _cmd_search,
        "similar": _cmd_similar,
        "inspect": _cmd_inspect,
        "preview": _cmd_preview,
        "audition": _cmd_audition,
        "worker": _cmd_worker,
        "worker-daemon": _cmd_worker_daemon,
    }
    try:
        rc = handlers[args.command](args)
    except (
        WorkerError,
        FileNotFoundError,
        OSError,
        sqlite3.Error,
        ValueError,
        json.JSONDecodeError,
    ) as exc:
        print(f"error: {exc}", file=sys.stderr)
        rc = 1
    if argv is None:
        raise SystemExit(rc)
    return rc


if __name__ == "__main__":
    main()
