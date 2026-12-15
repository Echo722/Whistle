"""Console entry point for whistle-cli (100% Python stdlib, zero external dependencies).

Subcommands:
    doctor          Diagnose Whistle library DB, roots online status, vector coverage & worker.
    configure       Bind %APPDATA%/whistle-cli/config.json to a Whistle repo or portable folder.
    install-skill   Install bundled SKILL.md for AI coding agents (reaper-cli compatible targets).
    status          Inspect library counts, roots, collections, vector coverage, and worker state.
    search          Single or multi-layer batch SFX search (hybrid / semantic / keyword).
    similar         Audio-to-audio similarity (by library file_id or external audio file + range).
    inspect         Acoustic anatomy (multi-take split, peak_src_sec, YIN pitch, spectral bands).
    preview         Render lightweight 24 kHz audition WAV slices with anti-insert safety guards.
    worker          Manage background runtime worker (status / start / stop / unload).
"""

from __future__ import annotations

import argparse
import json
import sys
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
    print(json.dumps(data, indent=2, ensure_ascii=False))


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
            items.append(
                {
                    "file_id": fid,
                    "src_start_sec": float(s0_s.strip()) if s0_s.strip() else 0.0,
                    "src_end_sec": float(s1_s.strip()) if s1_s.strip() else None,
                }
            )
        else:
            items.append({"file_id": int(token)})
    return items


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
    status = query_status_ro(cfg.db_path, worker_hb=hb)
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
    data = query_status_ro(cfg.db_path, worker_hb=hb)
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
        win = (
            f" [{h['hit_window'][0]:.2f}-{h['hit_window'][1]:.2f}s]" if h.get("hit_window") else ""
        )
        print(
            f"  #{h['rank']:<2} id={h['file_id']:<8} {pct:<4} {h['duration_sec']:>6.2f}s "
            f"{h['sample_rate'] // 1000:>2}k/{h['channels']}ch  {h['path']}{win}"
        )
        if h.get("description"):
            print(f"      desc: {h['description']}")


def _run_keyword_fast_if_possible(
    cfg: RuntimeConfig, payload: dict[str, Any]
) -> dict[str, Any] | None:
    """Bypass IPC worker completely when search request is 100% keyword mode."""
    mode = str(payload.get("mode") or "hybrid").strip().lower()
    layers = payload.get("layers")
    if isinstance(layers, list):
        if not layers:
            raise ValueError("'layers' array must not be empty")
        if not all(str(it.get("mode") or mode).strip().lower() == "keyword" for it in layers):
            return None
        t_start = __import__("time").perf_counter()
        out_layers: list[dict[str, Any]] = []
        for idx, layer in enumerate(layers):
            merged = {**payload, **layer}
            res = search_keyword_ro(
                cfg.db_path,
                str(merged.get("query") or ""),
                min_dur=float(merged["min_dur"]) if merged.get("min_dur") is not None else None,
                max_dur=float(merged["max_dur"]) if merged.get("max_dur") is not None else None,
                ext=merged.get("ext"),
                favorites_only=bool(merged.get("favorites_only", False)),
                online_only=bool(merged.get("online_only", True)),
                collection=merged.get("collection"),
                root_id=int(merged["root_id"]) if merged.get("root_id") is not None else None,
                folder_rel_path=str(merged.get("folder") or ""),
                limit=int(merged.get("limit") or 10),
            )
            res["layer_id"] = str(layer.get("layer_id") or layer.get("id") or f"layer_{idx + 1}")
            out_layers.append(res)
        elapsed = round((__import__("time").perf_counter() - t_start) * 1000.0, 1)
        return {
            "batch": True,
            "layer_count": len(out_layers),
            "elapsed_ms": elapsed,
            "layers": out_layers,
        }

    if mode != "keyword":
        return None
    return search_keyword_ro(
        cfg.db_path,
        str(payload.get("query") or ""),
        min_dur=float(payload["min_dur"]) if payload.get("min_dur") is not None else None,
        max_dur=float(payload["max_dur"]) if payload.get("max_dur") is not None else None,
        ext=payload.get("ext"),
        favorites_only=bool(payload.get("favorites_only", False)),
        online_only=bool(payload.get("online_only", True)),
        collection=payload.get("collection"),
        root_id=int(payload["root_id"]) if payload.get("root_id") is not None else None,
        folder_rel_path=str(payload.get("folder") or ""),
        limit=int(payload.get("limit") or 15),
    )


def _cmd_search(args: argparse.Namespace) -> int:
    cfg = resolve_runtime_config(args.db)
    payload = _read_json_args_file(args.args_file)

    if args.query is not None:
        payload["query"] = args.query
    if args.mode is not None:
        payload["mode"] = args.mode
    elif "mode" not in payload:
        payload["mode"] = "hybrid"
    if args.min_dur is not None:
        payload["min_dur"] = args.min_dur
    if args.max_dur is not None:
        payload["max_dur"] = args.max_dur
    if args.ext is not None:
        payload["ext"] = args.ext
    if args.collection is not None:
        payload["collection"] = args.collection
    if args.root is not None:
        payload["root_id"] = args.root
    if args.folder is not None:
        payload["folder"] = args.folder
    if args.favorites_only:
        payload["favorites_only"] = True
    if args.include_offline:
        payload["online_only"] = False
    elif "online_only" not in payload:
        payload["online_only"] = True
    if args.limit is not None:
        payload["limit"] = args.limit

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
    if args.min_dur is not None:
        payload["min_dur"] = args.min_dur
    if args.max_dur is not None:
        payload["max_dur"] = args.max_dur
    if args.ext is not None:
        payload["ext"] = args.ext
    if args.collection is not None:
        payload["collection"] = args.collection
    if args.root is not None:
        payload["root_id"] = args.root
    if args.folder is not None:
        payload["folder"] = args.folder
    if args.favorites_only:
        payload["favorites_only"] = True
    if args.include_offline:
        payload["online_only"] = False
    elif "online_only" not in payload:
        payload["online_only"] = True
    if args.limit is not None:
        payload["limit"] = args.limit

    res = call_worker("similar", payload, cfg=cfg)
    if args.json:
        _emit_json(res)
        return 0
    _print_hits_human(res, header_prefix=f"seed={res.get('seed_label')}")
    return 0


def _cmd_inspect(args: argparse.Namespace) -> int:
    cfg = resolve_runtime_config(args.db)
    payload = _read_json_args_file(args.args_file)

    if args.ids:
        parsed_ids = [int(tok.strip()) for tok in args.ids.split(",") if tok.strip()]
        payload["file_ids"] = [*payload.get("file_ids", []), *parsed_ids]
    if args.path:
        payload["paths"] = [*payload.get("paths", []), *args.path]
    if args.window:
        payload["window"] = _parse_window_arg(args.window)
    if args.no_split:
        payload["split_sub_takes"] = False
    if args.min_silence is not None:
        payload["min_silence_sec"] = args.min_silence

    if not payload.get("file_ids") and not payload.get("paths"):
        raise ValueError("Pass --ids <id1,id2,...>, --path <file>, or --args-file")

    res = call_worker("inspect", payload, cfg=cfg)
    if args.json:
        _emit_json(res)
        return 0

    for item in res.get("items", []):
        print(
            f"id={item['file_id']} {item['filename']} "
            f"({item['duration_sec']:.3f}s, {item['sample_rate']}Hz, {item['channels']}ch) "
            f"sub_takes={item['sub_take_count']}"
        )
        for t in item.get("sub_takes", []):
            pitch_str = (
                f"{t['pitch_note']} ({t['pitch_hz']}Hz, midi={t['midi_note']})"
                if t["is_tonal"]
                else "unpitched"
            )
            print(
                f"  take #{t['index']}: [{t['src_start_sec']:.3f}, {t['src_end_sec']:.3f}) "
                f"peak_src={t['peak_src_sec']:.3f}s (rel={t['peak_rel_sec']:.3f}s) "
                f"env={t['envelope_type']} peak={t['peak_dbfs']}dB pitch={pitch_str}"
            )
    for err in res.get("errors", []):
        print(f"  error: {err}", file=sys.stderr)
    return 0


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

    if not items:
        raise ValueError("Pass --items 'id:start-end,...' or --id / --path (or --args-file)")

    payload["items"] = items
    if args.sr is not None:
        payload["sample_rate"] = args.sr
    if args.stereo:
        payload["mono"] = False
    if args.max_clip_sec is not None:
        payload["max_clip_sec"] = args.max_clip_sec

    res = call_worker("preview", payload, cfg=cfg)
    if args.json:
        _emit_json(res)
        return 0

    for p in res.get("previews", []):
        ri = p["reaper_item"]
        print(f"preview : {p['preview_path']} ({p['preview_duration_sec']}s, cached={p['cached']})")
        print(
            f"  source: {ri['file_path']} [{ri['src_start_sec']}, {ri['src_end_sec']}) "
            f"peak_src_sec={ri['peak_src_sec']}"
        )
    for err in res.get("errors", []):
        print(f"  error: {err}", file=sys.stderr)
    return 0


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

    forwarded: list[str] = ["--db", str(args.db), "--idle-timeout", str(args.idle_timeout)]
    if args.models_dir:
        forwarded.extend(["--models-dir", str(args.models_dir)])
    return run_headless_worker_cli(forwarded)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="whistle-cli",
        description=(
            "Zero-dependency CLI for Whistle 1M+ SFX search, "
            "acoustic inspection, and AI audition previews."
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
    p_sim.add_argument("--args-file", default=None)
    p_sim.add_argument("--db", default=None)
    p_sim.add_argument("--json", action="store_true")

    # inspect
    p_insp = sub.add_parser(
        "inspect", help="extract sub-takes, peak_src_sec, YIN pitch & spectral bands"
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
        help="max seconds per preview clip (default 8.0)",
    )
    p_prev.add_argument("--args-file", default=None)
    p_prev.add_argument("--db", default=None)
    p_prev.add_argument("--json", action="store_true")

    # worker
    p_wrk = sub.add_parser(
        "worker", help="manage background runtime worker (status/start/stop/unload)"
    )
    p_wrk.add_argument("worker_action", choices=["status", "start", "stop", "unload"])
    p_wrk.add_argument("--db", default=None)

    # internal frozen daemon host
    p_daemon = sub.add_parser("worker-daemon")
    p_daemon.add_argument("--db", required=True)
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
        "worker": _cmd_worker,
        "worker-daemon": _cmd_worker_daemon,
    }
    try:
        rc = handlers[args.command](args)
    except (WorkerError, FileNotFoundError, ValueError, json.JSONDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        rc = 1
    if argv is None:
        raise SystemExit(rc)
    return rc


if __name__ == "__main__":
    main()
