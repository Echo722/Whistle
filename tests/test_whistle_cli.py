"""Behavioral tests for whistle-cli (SQLite fast-path, File IPC, batch search, inspect/preview)."""

from __future__ import annotations

import io
import json
import math
import wave
from contextlib import redirect_stdout
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from whistle_cli.cli import main as cli_main
from whistle_cli.installer import install_skill
from whistle_cli.ipc_client import RuntimeConfig, call_worker

from audiosearch.agent.acoustic import inspect_audio_file
from audiosearch.agent.ipc_worker import WhistleIpcServer, read_live_heartbeat
from audiosearch.agent.preview import prepare_preview_batch
from audiosearch.agent.search_service import WhistleAgentService
from audiosearch.ai.search_engine import AiSearchEngine
from audiosearch.ai.vector_store import LibraryVectorIndex, vector_dir_for_db
from audiosearch.library.scanner import LibraryScanner
from audiosearch.library.store import LibraryStore

# Exact keys allowed by reaper-cli's `insert_audio_items` validator.
_REAPER_CLI_ALLOWED_ITEM_KEYS = frozenset(
    {
        "file_path",
        "path",
        "track_index",
        "track_name",
        "pos_sec",
        "sync_at_sec",
        "offset_sec",
        "src_start_sec",
        "start_offs_sec",
        "src_end_sec",
        "peak_src_sec",
        "peak_rel_sec",
        "gain_db",
        "pan",
        "pitch_semitones",
        "rate",
        "preserve_pitch",
        "fade_in_sec",
        "fade_out_sec",
        "fade_in_shape",
        "fade_out_shape",
        "take_name",
        "name",
        "muted",
    }
)


def _write_wav(path: Path, samples: np.ndarray, sr: int = 48_000) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(samples, dtype=np.float32)
    clipped = np.clip(arr, -1.0, 1.0)
    pcm16 = np.round(clipped * 32767.0).astype("<i2")
    channels = 1 if pcm16.ndim == 1 else int(pcm16.shape[1])
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm16.tobytes())
    return path


def _synth_sausage_three_impacts(sr: int = 48_000) -> np.ndarray:
    """2.2 s mono WAV with 3 transient hits at 0.20s, 0.95s, and 1.70s separated by silence."""
    total = int(2.2 * sr)
    out = np.zeros(total, dtype=np.float32)
    rng = np.random.default_rng(42)
    for center_sec, amp in ((0.20, 0.90), (0.95, 0.75), (1.70, 0.85)):
        start = int(center_sec * sr)
        dur = int(0.14 * sr)
        t = np.linspace(0.0, 0.14, dur, endpoint=False, dtype=np.float32)
        env = np.exp(-t * 32.0)
        # Sharp 3ms ramp to peak so peak lands predictably ~3ms after start.
        attack_n = max(2, int(0.003 * sr))
        env[:attack_n] *= np.linspace(0.0, 1.0, attack_n, dtype=np.float32)
        burst = rng.standard_normal(dur).astype(np.float32)
        burst /= max(float(np.max(np.abs(burst))), 1e-6)
        out[start : start + dur] = amp * burst * env
    return out


def _synth_pitched_chime_c5(sr: int = 96_000) -> np.ndarray:
    """Stereo 96 kHz chime at C5 (523.25 Hz) with a 4 ms leading transient click."""
    dur_sec = 0.55
    n = int(dur_sec * sr)
    t = np.arange(n, dtype=np.float64) / float(sr)
    freq = 523.2511  # C5 = MIDI 72
    tone = 0.75 * np.sin(2.0 * math.pi * freq * t) + 0.18 * np.sin(2.0 * math.pi * 2.0 * freq * t)
    env = np.exp(-t * 5.5)
    attack = min(n, int(0.004 * sr))
    env[:attack] *= np.linspace(0.0, 1.0, attack)
    mono = (tone * env).astype(np.float32)
    stereo = np.stack([mono, mono * 0.92], axis=1)
    return stereo


def _synth_whoosh_swell(sr: int = 48_000) -> np.ndarray:
    """0.9 s filtered swell peaking slowly around 0.50 s (attack > 250 ms)."""
    n = int(0.90 * sr)
    t = np.arange(n, dtype=np.float32) / float(sr)
    rng = np.random.default_rng(7)
    # Smooth low-passed noise so envelope rises cleanly without ragged spikes
    raw = rng.standard_normal(n).astype(np.float32)
    kernel = np.hanning(64).astype(np.float32)
    kernel /= float(np.sum(kernel))
    smooth_noise = np.convolve(raw, kernel, mode="same")
    smooth_noise /= max(float(np.max(np.abs(smooth_noise))), 1e-6)
    env = np.exp(-0.5 * ((t - 0.50) / 0.14) ** 2).astype(np.float32)
    return 0.85 * smooth_noise * env


class _MockBatchTextEncoder:
    def __init__(self, dim: int = 512) -> None:
        self.dim = dim
        self.batch_calls: list[list[str]] = []

    def load(self) -> None:
        pass

    def encode_queries(self, texts: list[str]) -> np.ndarray:
        self.batch_calls.append(list(texts))
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, txt in enumerate(texts):
            low = txt.casefold()
            if "click" in low or "木块" in low:
                out[i, 0] = 1.0
            elif "bubble" in low or "气泡" in low:
                out[i, 1] = 1.0
            elif "chime" in low or "星光" in low:
                out[i, 2] = 1.0
            else:
                out[i, 3] = 1.0
        return out


class _MockBatchAudioEncoder:
    def __init__(self, dim: int = 960) -> None:
        self.dim = dim
        self.text_batch_calls: list[list[str]] = []

    def load(self) -> None:
        pass

    def encode_texts(self, prompts: list[str]) -> np.ndarray:
        self.text_batch_calls.append(list(prompts))
        out = np.zeros((len(prompts), self.dim), dtype=np.float32)
        for i, p in enumerate(prompts):
            low = p.casefold()
            if "click" in low or "wood" in low:
                out[i, 0] = 1.0
            elif "bubble" in low or "water" in low:
                out[i, 1] = 1.0
            elif "chime" in low or "sparkle" in low or "magic" in low:
                out[i, 2] = 1.0
            else:
                out[i, 3] = 1.0
        return out

    def encode_audio_items(
        self, items: list[tuple[np.ndarray, int]], batch_size: int = 1
    ) -> np.ndarray:
        out = np.zeros((len(items), self.dim), dtype=np.float32)
        for i, (samples, _sr) in enumerate(items):
            # Map deterministic synthetic energy to dimension 1 (bubble/chime bucket)
            rms = float(np.sqrt(np.mean(samples * samples) + 1e-12))
            out[i, 1] = 0.92
            out[i, 2] = min(0.35, rms)
            norm = float(np.linalg.norm(out[i]))
            if norm > 0:
                out[i] /= norm
        return out


def _run_cli_json(argv: list[str]) -> tuple[int, Any]:
    buf = io.StringIO()
    with redirect_stdout(buf):
        rc = cli_main([*argv, "--json"])
    text = buf.getvalue().strip()
    return rc, (json.loads(text) if text else None)


def test_acoustic_inspect_sausage_chime_and_whoosh(tmp_path: Path) -> None:
    sausage_wav = _write_wav(tmp_path / "Impact_Wood_Vars.wav", _synth_sausage_three_impacts())
    chime_wav = _write_wav(tmp_path / "UI_Chime_C5.wav", _synth_pitched_chime_c5(), sr=96_000)
    whoosh_wav = _write_wav(tmp_path / "Magic_Whoosh_Swell.wav", _synth_whoosh_swell())

    # 1. Sausage multi-take segmentation & transient peak accuracy
    s_info = inspect_audio_file(sausage_wav)
    assert s_info["is_multi_take"] is True
    assert s_info["sub_take_count"] == 3
    takes = s_info["sub_takes"]
    expected_peaks = (0.203, 0.953, 1.703)
    for take, exp_peak in zip(takes, expected_peaks, strict=True):
        assert take["src_start_sec"] <= exp_peak <= take["src_end_sec"]
        assert abs(take["peak_src_sec"] - exp_peak) < 0.015
        assert abs(take["peak_rel_sec"] - (take["peak_src_sec"] - take["src_start_sec"])) < 1e-3
        assert take["is_tonal"] is False

    # 2. 96 kHz stereo tonal chime pitch detection (C5 ~= 523.25 Hz, MIDI 72)
    c_info = inspect_audio_file(chime_wav)
    assert c_info["sample_rate"] == 96_000
    assert c_info["channels"] == 2
    c_sum = c_info["summary"]
    assert c_sum["is_tonal"] is True
    assert c_sum["pitch_note"] == "C5"
    assert c_sum["midi_note"] is not None and abs(c_sum["midi_note"] - 72.0) < 0.25

    # 3. Slow pre-whoosh swell classification
    w_info = inspect_audio_file(whoosh_wav)
    w_sum = w_info["summary"]
    assert w_sum["envelope_type"] == "whoosh_swell"
    assert w_sum["attack_ms"] >= 150.0
    assert 0.38 <= w_sum["peak_src_sec"] <= 0.62


def test_preview_slicing_caching_and_reaper_cli_contract(tmp_path: Path) -> None:
    db_path = tmp_path / "data" / "library.sqlite3"
    sfx_root = tmp_path / "sfx"
    _write_wav(sfx_root / "PackA" / "Sausage_Vars.wav", _synth_sausage_three_impacts(), sr=48_000)
    _write_wav(sfx_root / "PackA" / "UI_Chime_96k.wav", _synth_pitched_chime_c5(), sr=96_000)

    store = LibraryStore(db_path)
    root = store.add_root(sfx_root)
    LibraryScanner(db_path).scan_root(root.id)
    recs = store.query_page(offset=0, limit=10)
    by_name = {r.filename: r for r in recs}

    res1 = prepare_preview_batch(
        [
            {"file_id": by_name["Sausage_Vars.wav"].id, "src_start_sec": 0.92, "src_end_sec": 1.15},
            {"file_id": by_name["UI_Chime_96k.wav"].id},
        ],
        store=store,
        data_dir=db_path.parent,
        max_cached_files=10,
    )
    assert res1["count"] == 2
    assert not res1["errors"]

    p0 = res1["previews"][0]
    prev_file = Path(p0["preview_path"])
    assert prev_file.is_file()
    assert "__PREVIEW_24K_DO_NOT_INSERT.wav" in prev_file.name
    assert p0["cached"] is False

    with wave.open(str(prev_file), "rb") as wf:
        assert wf.getframerate() == 24_000
        assert wf.getnchannels() == 1
        assert wf.getsampwidth() == 2

    # Contract check: reaper_item must drop directly into reaper-cli `insert_audio_items`
    ri = p0["reaper_item"]
    assert set(ri.keys()) <= _REAPER_CLI_ALLOWED_ITEM_KEYS
    assert not ("peak_src_sec" in ri and "peak_rel_sec" in ri)
    assert ri["file_path"] == str(by_name["Sausage_Vars.wav"].full_path)
    assert 0.92 <= ri["peak_src_sec"] <= 1.15

    # Second render of identical slice hits cache without re-encoding
    res2 = prepare_preview_batch(
        [{"file_id": by_name["Sausage_Vars.wav"].id, "src_start_sec": 0.92, "src_end_sec": 1.15}],
        store=store,
        data_dir=db_path.parent,
    )
    assert res2["previews"][0]["cached"] is True
    store.close()


def test_stdlib_fast_path_and_zero_port_ipc_batch_workflow(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_dir = tmp_path / ".local"
    db_path = data_dir / "library.sqlite3"
    online_root_dir = tmp_path / "online_sfx"
    offline_root_dir = tmp_path / "offline_sfx"

    _write_wav(
        online_root_dir / "Wood" / "UI_Wood_Click_01.wav", _synth_sausage_three_impacts()[:8000]
    )
    _write_wav(
        online_root_dir / "Water" / "Cute_Bubble_Pop_01.wav",
        _synth_pitched_chime_c5()[:24000],
        sr=96_000,
    )
    _write_wav(
        online_root_dir / "Metal" / "Heavy_Metal_Clang.wav", _synth_sausage_three_impacts()[:12000]
    )
    _write_wav(
        offline_root_dir / "Ghost" / "Offline_Bubble_99.wav", _synth_sausage_three_impacts()[:8000]
    )

    store = LibraryStore(db_path)
    r_on = store.add_root(online_root_dir, label="OnlineLib")
    r_off = store.add_root(offline_root_dir, label="OfflineLib")
    scanner = LibraryScanner(db_path)
    scanner.scan_root(r_on.id)
    scanner.scan_root(r_off.id)

    # Simulate unplugging offline_root_dir
    for p in sorted(offline_root_dir.rglob("*"), reverse=True):
        if p.is_file():
            p.unlink()
        else:
            p.rmdir()
    offline_root_dir.rmdir()
    store.refresh_roots_online()

    col = store.create_collection("CasualUI")
    store.add_folder_to_collection(col.id, r_on.id, None, "Water", label="Water")

    all_recs = store.query_page(offset=0, limit=20)
    by_name = {r.filename: r for r in all_recs}

    # Build deterministic vector index for the 3 online files
    vec_dir = vector_dir_for_db(db_path, "large")
    v_index = LibraryVectorIndex(vec_dir, profile="large")
    t_dim = v_index.profile.text_dim
    a_dim = v_index.profile.audio_dim

    def _unit(dim: int, idx: int) -> np.ndarray:
        v = np.zeros(dim, dtype=np.float32)
        v[idx] = 1.0
        return v

    for fname, bucket in (
        ("UI_Wood_Click_01.wav", 0),
        ("Cute_Bubble_Pop_01.wav", 1),
        ("Heavy_Metal_Clang.wav", 3),
    ):
        rec = by_name[fname]
        v_index.append_text_batch(
            [(rec.id, rec.mtime_ns, f"h:{rec.id}")],
            _unit(t_dim, bucket)[np.newaxis, :],
        )
        v_index.append_audio_batch(
            [(rec.id, rec.mtime_ns)],
            [(rec.id, rec.mtime_ns, 0.0, rec.duration_sec)],
            _unit(a_dim, bucket)[np.newaxis, :],
        )

    monkeypatch.setenv("WHISTLE_CLI_DATA_DIR", str(data_dir))

    # --- Phase A: Test 100% stdlib fast-path BEFORE starting any IPC worker ---
    rc, stat_data = _run_cli_json(["status"])
    assert rc == 0
    assert stat_data["total_files"] == 4
    assert stat_data["worker"]["running"] is False
    assert stat_data["vectors"]["text_indexed"] == 3

    # Keyword search excludes offline drive by default and honors `-Metal` negation
    rc, kw_data = _run_cli_json(["search", "Bubble -Metal", "--mode", "keyword"])
    assert rc == 0
    assert [h["filename"] for h in kw_data["hits"]] == ["Cute_Bubble_Pop_01.wav"]

    # Collection scoping in stdlib fast-path
    rc, col_kw = _run_cli_json(["search", "Pop", "--mode", "keyword", "--collection", "CasualUI"])
    assert rc == 0
    assert col_kw["count"] == 1
    assert col_kw["hits"][0]["filename"] == "Cute_Bubble_Pop_01.wav"

    # --- Phase B: Start zero-port File IPC server & test batch GPU + external similar ---
    mock_t = _MockBatchTextEncoder(dim=t_dim)
    mock_a = _MockBatchAudioEncoder(dim=a_dim)
    ai_engine = AiSearchEngine(store, v_index, text_encoder=mock_t, audio_encoder=mock_a)
    service = WhistleAgentService(
        db_path,
        store=store,
        engine_getter=lambda: ai_engine,
        index_getter=lambda: v_index,
        owner="desktop",
    )
    server = WhistleIpcServer(service)
    server.start_background()
    try:
        hb = read_live_heartbeat(server.ipc_dir)
        assert hb is not None and hb["owner"] == "desktop"

        batch_file = tmp_path / "batch_layers.json"
        batch_file.write_text(
            json.dumps(
                {
                    "mode": "hybrid",
                    "layers": [
                        {"layer_id": "click", "query": "清脆木块 wood click -Metal", "limit": 5},
                        {"layer_id": "body", "query": "Q弹气泡 bubble water", "limit": 5},
                    ],
                },
                ensure_ascii=False,
            ),
            encoding="utf-8-sig",  # Also verifies UTF-8 BOM stripping!
        )

        rc, batch_res = _run_cli_json(["search", "--args-file", str(batch_file)])
        assert rc == 0
        assert batch_res["batch"] is True
        assert batch_res["layer_count"] == 2
        # Both layers were primed in ONE single Qwen3 batch call!
        assert len(mock_t.batch_calls) == 1
        assert len(mock_t.batch_calls[0]) == 2
        assert batch_res["layers"][0]["hits"][0]["filename"] == "UI_Wood_Click_01.wav"
        assert batch_res["layers"][1]["hits"][0]["filename"] == "Cute_Bubble_Pop_01.wav"

        # External reference audio similarity search
        ext_ref = _write_wav(
            tmp_path / "external_ref.wav", _synth_pitched_chime_c5()[:24000], sr=96_000
        )
        rc, sim_res = _run_cli_json(["similar", "--path", str(ext_ref), "--limit", "5"])
        assert rc == 0
        assert sim_res["count"] >= 1
        assert sim_res["hits"][0]["filename"] == "Cute_Bubble_Pop_01.wav"

        # CLI inspect & preview over File IPC
        bubble_id = by_name["Cute_Bubble_Pop_01.wav"].id
        rc, insp_res = _run_cli_json(["inspect", "--ids", str(bubble_id)])
        assert rc == 0
        assert insp_res["count"] == 1
        assert insp_res["items"][0]["summary"]["pitch_note"] == "C5"

        rc, prev_res = _run_cli_json(["preview", "--items", f"{bubble_id}:0.00-0.20"])
        assert rc == 0
        assert prev_res["count"] == 1
        assert Path(prev_res["previews"][0]["preview_path"]).is_file()

        # Direct IPC ping sanity check
        cfg = RuntimeConfig(
            data_dir=data_dir,
            db_path=db_path,
            models_dir=None,
            runtime_kind="venv",
            runner_exe=None,
            resolved_via="test",
        )
        pong = call_worker("ping", {}, cfg=cfg, auto_spawn=False)
        assert pong["pong"] is True
    finally:
        server.stop()
        ai_engine.close()
        v_index.close()
        store.close()


def test_install_skill_to_custom_dir(tmp_path: Path) -> None:
    dst = install_skill(skills_dir=str(tmp_path / "skills"))
    assert dst == (tmp_path / "skills" / "whistle-cli" / "SKILL.md").resolve()
    content = dst.read_text(encoding="utf-8")
    assert "name: whistle-cli" in content
    assert "insert_audio_items" in content
    assert "peak_src_sec" in content


def test_one_click_setup_helper_portable_move_and_skill_autodetect(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from audiosearch.agent.setup_helper import (
        deploy_cli_and_skills,
        inspect_cli_integration_status,
    )

    fake_home = tmp_path / "home"
    fake_appdata = tmp_path / "appdata"
    (fake_home / ".codex").mkdir(parents=True)
    (fake_home / ".claude").mkdir(parents=True)

    # Simulate persistent Windows User PATH (REG_EXPAND_SZ = 2)
    reg_state: dict[str, Any] = {"path": r"%USERPROFILE%\bin;C:\Tools", "type": 2}

    def _read_path() -> tuple[str, int]:
        return str(reg_state["path"]), int(reg_state["type"])

    def _write_path(val: str, rtype: int) -> None:
        reg_state["path"] = val
        reg_state["type"] = rtype

    cli_name = "whistle-cli.exe" if __import__("os").name == "nt" else "whistle-cli"
    monkeypatch.setenv("PATH", "")

    # 1. Initial portable folder at D_drive/Whistle
    app_v1 = tmp_path / "D_drive" / "Whistle"
    app_v1.mkdir(parents=True)
    (app_v1 / cli_name).write_bytes(b"MZ-stub")
    db_v1 = app_v1 / "data" / "library.sqlite3"
    LibraryStore(db_v1).close()

    st0 = inspect_cli_integration_status(
        db_v1, home_dir=fake_home, appdata_dir=fake_appdata, read_user_path=_read_path
    )
    assert st0.needs_repair is True

    rep1 = deploy_cli_and_skills(
        db_v1,
        home_dir=fake_home,
        appdata_dir=fake_appdata,
        frozen_exe_dir=app_v1,
        read_user_path=_read_path,
        write_user_path=_write_path,
    )
    assert str(app_v1.resolve()) in reg_state["path"].split(";")
    assert reg_state["type"] == 2  # Preserved REG_EXPAND_SZ!
    target_names = [t for t, _ in rep1.installed_skills]
    assert target_names == ["agents", "codex", "claude"]
    assert not (fake_home / ".cursor").exists()

    st1 = inspect_cli_integration_status(
        db_v1, home_dir=fake_home, appdata_dir=fake_appdata, read_user_path=_read_path
    )
    assert st1.needs_repair is False
    assert "已就绪" in st1.summary_text

    # 2. Simulate user moving portable Whistle folder from D_drive to E_drive
    app_v2 = tmp_path / "E_drive" / "Whistle"
    app_v2.parent.mkdir(parents=True)
    app_v1.rename(app_v2)
    db_v2 = app_v2 / "data" / "library.sqlite3"
    monkeypatch.setenv("PATH", "")

    st_moved = inspect_cli_integration_status(
        db_v2, home_dir=fake_home, appdata_dir=fake_appdata, read_user_path=_read_path
    )
    assert st_moved.needs_repair is True
    assert "目录变更" in st_moved.summary_text

    deploy_cli_and_skills(
        db_v2,
        home_dir=fake_home,
        appdata_dir=fake_appdata,
        frozen_exe_dir=app_v2,
        read_user_path=_read_path,
        write_user_path=_write_path,
    )
    path_parts = reg_state["path"].split(";")
    assert str(app_v2.resolve()) in path_parts
    assert str(app_v1.resolve()) not in path_parts  # Stale moved directory pruned!

    st2 = inspect_cli_integration_status(
        db_v2, home_dir=fake_home, appdata_dir=fake_appdata, read_user_path=_read_path
    )
    assert st2.needs_repair is False


def test_settings_dialog_renders_whistle_cli_card(tmp_path: Path) -> None:
    from audiosearch.browser.main_window import BrowserWindow, create_app
    from audiosearch.browser.settings_dialog import SettingsDialog

    create_app([])
    db_path = tmp_path / "ui" / "library.sqlite3"
    win = BrowserWindow(db_path=db_path, enable_agent_ipc=False)
    try:
        dlg = SettingsDialog(win, initial_tab="search")
        try:
            assert "当前状态：" in dlg.cli_status_label.text()
            assert dlg.cli_deploy_btn.text() in (
                "一键安装 AI 命令行与 Skill",
                "重新部署 / 更新 Skill",
            )
        finally:
            dlg.close()
    finally:
        win.close()
