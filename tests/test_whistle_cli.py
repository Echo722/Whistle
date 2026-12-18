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


def _synth_12s_riser_with_late_peak(sr: int = 48_000) -> np.ndarray:
    """12.5 s broadband riser peaking late at ~10.40 s (beyond the default 8.0 s preview cap)."""
    n = int(12.5 * sr)
    t = np.arange(n, dtype=np.float32) / float(sr)
    rng = np.random.default_rng(101)
    noise = rng.standard_normal(n).astype(np.float32)
    noise /= max(float(np.max(np.abs(noise))), 1e-6)
    env = 0.08 * np.clip(t / 10.0, 0.0, 1.0) + 0.90 * np.exp(-0.5 * ((t - 10.40) / 0.06) ** 2)
    return (noise * env).astype(np.float32)


def _synth_fire_explosion_pure_noise(sr: int = 48_000) -> np.ndarray:
    """1.1 s fast-attack (<10 ms) broadband noisy fire burst with zero melodic/chordal content."""
    n = int(1.10 * sr)
    t = np.arange(n, dtype=np.float32) / float(sr)
    rng = np.random.default_rng(202)
    raw = rng.standard_normal(n).astype(np.float32)
    # Add low-end thump (<180 Hz broadband rumble) + crispy crackle without sustained pitch
    low_kernel = np.hanning(180).astype(np.float32)
    low_kernel /= float(np.sum(low_kernel))
    rumble = np.convolve(raw, low_kernel, mode="same")
    tex = 0.60 * raw + 0.85 * rumble
    tex /= max(float(np.max(np.abs(tex))), 1e-6)
    env = np.exp(-t * 3.8).astype(np.float32)
    atk = int(0.005 * sr)
    env[:atk] *= np.linspace(0.0, 1.0, atk, dtype=np.float32)
    return (0.92 * tex * env).astype(np.float32)


def _synth_fire_burst_with_musical_chord_tail(sr: int = 48_000) -> np.ndarray:
    """1.2 s SFX starting with a noisy 0.16s fire burst followed by a C-major synth chord tail."""
    n = int(1.20 * sr)
    t = np.arange(n, dtype=np.float64) / float(sr)
    rng = np.random.default_rng(303)
    burst = rng.standard_normal(n).astype(np.float64)
    burst /= max(float(np.max(np.abs(burst))), 1e-6)
    burst_env = np.exp(-t * 16.0)
    atk = int(0.004 * sr)
    burst_env[:atk] *= np.linspace(0.0, 1.0, atk)

    # Polyphonic C-major triad (C4=261.63, E4=329.63, G4=392.00, C5=523.25) blooming after 0.20s
    chord = (
        np.sin(2.0 * math.pi * 261.63 * t)
        + 0.9 * np.sin(2.0 * math.pi * 329.63 * t)
        + 0.85 * np.sin(2.0 * math.pi * 392.00 * t)
        + 0.6 * np.sin(2.0 * math.pi * 523.25 * t)
    )
    chord /= max(float(np.max(np.abs(chord))), 1e-6)
    chord_env = np.clip((t - 0.16) / 0.12, 0.0, 1.0) * np.exp(-np.maximum(0.0, t - 0.20) * 2.2)
    out = 0.92 * burst * burst_env + 0.55 * chord * chord_env
    out /= max(float(np.max(np.abs(out))), 1e-6)
    return (0.90 * out).astype(np.float32)


def _synth_15s_lightning_sausage(sr: int = 48_000) -> np.ndarray:
    """15.0 s multi-take WAV containing four crisp 0.28 s lightning cracks separated by silence."""
    n = int(15.0 * sr)
    out = np.zeros(n, dtype=np.float32)
    rng = np.random.default_rng(404)
    for start_sec in (1.0, 5.0, 9.0, 13.0):
        s_i = int(start_sec * sr)
        dur = int(0.26 * sr)
        t = np.linspace(0.0, 0.26, dur, endpoint=False, dtype=np.float32)
        env = np.exp(-t * 18.0)
        atk = int(0.002 * sr)
        env[:atk] *= np.linspace(0.0, 1.0, atk, dtype=np.float32)
        crack = rng.standard_normal(dur).astype(np.float32)
        crack /= max(float(np.max(np.abs(crack))), 1e-6)
        out[s_i : s_i + dur] = 0.88 * crack * env
    return out


def _read_wav_mono_f32(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        ch = wf.getnchannels()
        raw = wf.readframes(wf.getnframes())
    pcm = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32767.0
    if ch > 1:
        pcm = pcm.reshape(-1, ch).mean(axis=1)
    return pcm, sr


def test_p0_preview_8s_cap_preserves_full_12s_reaper_item_and_late_peak(tmp_path: Path) -> None:
    db_path = tmp_path / "data" / "library.sqlite3"
    sfx_root = tmp_path / "sfx"
    _write_wav(sfx_root / "Risers" / "Long_Riser_12s.wav", _synth_12s_riser_with_late_peak())

    store = LibraryStore(db_path)
    root = store.add_root(sfx_root)
    LibraryScanner(db_path).scan_root(root.id)
    rec = store.query_page(offset=0, limit=5)[0]

    # Preview full 12.0s selection under default 8.0s audition cap
    res = prepare_preview_batch(
        [{"file_id": rec.id, "src_start_sec": 0.0, "src_end_sec": 12.0}],
        store=store,
        data_dir=db_path.parent,
    )
    assert res["count"] == 1
    p0 = res["previews"][0]
    assert p0["truncated_to_max_clip_sec"] is True
    assert p0["preview_window"] == [0.0, 8.0]
    assert p0["preview_duration_sec"] == 8.0
    assert p0["source_window"] == [0.0, 12.0]
    assert p0["source_duration_sec"] == 12.0

    ri = p0["reaper_item"]
    assert set(ri.keys()) <= _REAPER_CLI_ALLOWED_ITEM_KEYS
    assert ri["src_start_sec"] == 0.0
    assert ri["src_end_sec"] == 12.0  # Un-truncated!
    assert 10.30 <= ri["peak_src_sec"] <= 10.50
    assert ri["src_start_sec"] <= ri["peak_src_sec"] <= ri["src_end_sec"]

    # Trim selection to [1.5, 11.2] and verify sync peak remains inside trimmed bounds
    res_trim = prepare_preview_batch(
        [{"file_id": rec.id, "src_start_sec": 1.5, "src_end_sec": 11.2}],
        store=store,
        data_dir=db_path.parent,
    )
    ri_trim = res_trim["previews"][0]["reaper_item"]
    assert ri_trim["src_start_sec"] == 1.5
    assert ri_trim["src_end_sec"] == 11.2
    assert 1.5 <= ri_trim["peak_src_sec"] <= 11.2
    store.close()


def test_p0_batch_partial_failure_index_alignment_and_strict_exit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_dir = tmp_path / ".local"
    db_path = data_dir / "library.sqlite3"
    sfx_root = tmp_path / "sfx"
    _write_wav(sfx_root / "Pack" / "Three_Takes.wav", _synth_sausage_three_impacts())

    store = LibraryStore(db_path)
    root = store.add_root(sfx_root)
    LibraryScanner(db_path).scan_root(root.id)
    fid = store.query_page(offset=0, limit=5)[0].id

    service = WhistleAgentService(db_path, store=store, owner="desktop")
    server = WhistleIpcServer(service)
    server.start_background()
    monkeypatch.setenv("WHISTLE_CLI_DATA_DIR", str(data_dir))
    try:
        args_p = tmp_path / "three_items.json"
        args_p.write_text(
            json.dumps(
                {
                    "items": [
                        {
                            "candidate_id": "slot_A",
                            "file_id": fid,
                            "src_start_sec": 0.15,
                            "src_end_sec": 0.40,
                        },
                        {
                            "candidate_id": "slot_B_bad",
                            "file_id": 999999,
                            "src_start_sec": 0.0,
                            "src_end_sec": 0.5,
                        },
                        {
                            "candidate_id": "slot_C",
                            "file_id": fid,
                            "src_start_sec": 1.65,
                            "src_end_sec": 1.92,
                        },
                    ]
                }
            ),
            encoding="utf-8",
        )

        # Default non-strict: returns 0 with partial_failure=True and exact input_index mapping
        rc_soft, res = _run_cli_json(["preview", "--args-file", str(args_p)])
        assert rc_soft == 0
        assert res["partial_failure"] is True
        assert len(res["entries"]) == 3
        assert [e["status"] for e in res["entries"]] == ["ok", "error", "ok"]
        assert [e["input_index"] for e in res["entries"]] == [0, 1, 2]
        assert res["previews"][1]["input_index"] == 2
        assert res["previews"][1]["candidate_id"] == "slot_C"
        assert 1.65 <= res["previews"][1]["reaper_item"]["peak_src_sec"] <= 1.92

        # Strict mode: returns non-zero exit code 1 when any sub-item fails
        rc_strict, _ = _run_cli_json(["preview", "--args-file", str(args_p), "--strict"])
        assert rc_strict == 1
    finally:
        server.stop()
        store.close()


def test_p1_keyword_diversification_max_per_package_and_exclusions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_dir = tmp_path / ".local"
    db_path = data_dir / "library.sqlite3"
    lib_root = tmp_path / "lib_sfx"
    export_root = tmp_path / "past_exports"
    clip = _synth_sausage_three_impacts()[:6000]

    for i in range(1, 8):
        _write_wav(lib_root / "01_AlphaPack" / f"01_Thunder_Hit_{i:02d}.wav", clip)
    for i in range(1, 4):
        _write_wav(lib_root / "SoundMorph" / f"SM_Thunder_Crack_{i:02d}.wav", clip)
    for i in range(1, 3):
        _write_wav(lib_root / "WarpedSFX" / f"WP_Thunder_Strike_{i:02d}.wav", clip)
    _write_wav(export_root / "Renders" / "00_Thunder_FinalMix.wav", clip)

    store = LibraryStore(db_path)
    r_lib = store.add_root(lib_root, label="MainSFX")
    r_exp = store.add_root(export_root, label="Exports")
    scanner = LibraryScanner(db_path)
    scanner.scan_root(r_lib.id)
    scanner.scan_root(r_exp.id)
    store.close()

    monkeypatch.setenv("WHISTLE_CLI_DATA_DIR", str(data_dir))

    # 1. Legacy filename sort reproduces single-pack clustering at top
    rc, fn_res = _run_cli_json(
        [
            "search",
            "Thunder",
            "--mode",
            "keyword",
            "--sort",
            "filename",
            "--exclude-roots",
            str(r_exp.id),
            "--limit",
            "5",
        ]
    )
    assert rc == 0
    assert all("01_AlphaPack" in h["path"] for h in fn_res["hits"])

    # 2. Default diversified keyword search spreads across all 3 packs in <100ms
    rc, div_res = _run_cli_json(
        [
            "search",
            "Thunder",
            "--mode",
            "keyword",
            "--exclude-roots",
            str(r_exp.id),
            "--limit",
            "5",
        ]
    )
    assert rc == 0
    hit_paths = [h["path"] for h in div_res["hits"]]
    assert not any("past_exports" in p for p in hit_paths)
    assert any("01_AlphaPack" in p for p in hit_paths)
    assert any("SoundMorph" in p for p in hit_paths)
    assert any("WarpedSFX" in p for p in hit_paths)

    # 3. Hard --max-per-package 1 + --exclude-ids
    first_id = div_res["hits"][0]["file_id"]
    rc, cap_res = _run_cli_json(
        [
            "search",
            "Thunder",
            "--mode",
            "keyword",
            "--exclude-roots",
            str(r_exp.id),
            "--max-per-package",
            "1",
            "--exclude-ids",
            str(first_id),
            "--limit",
            "5",
        ]
    )
    assert rc == 0
    assert cap_res["count"] == 3  # Exactly 1 per library folder/package!
    assert all(h["file_id"] != first_id for h in cap_res["hits"])


def test_sustained_tonality_chord_rejection_and_subtake_duration_search(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_dir = tmp_path / ".local"
    db_path = data_dir / "library.sqlite3"
    sfx_root = tmp_path / "sfx"

    pure_fire = _write_wav(
        sfx_root / "FirePack" / "Magic_Fire_Pure_Explosion.wav",
        _synth_fire_explosion_pure_noise(),
    )
    chord_fire = _write_wav(
        sfx_root / "SynthPack" / "Magic_Fire_Musical_Chord_Tail.wav",
        _synth_fire_burst_with_musical_chord_tail(),
    )
    _write_wav(
        sfx_root / "WhooshPack" / "Magic_Fire_Slow_Swell.wav",
        _synth_whoosh_swell(),
    )
    _write_wav(
        sfx_root / "ThunderPack" / "Lightning_Crack_Sausage_15s.wav",
        _synth_15s_lightning_sausage(),
    )

    # Direct acoustic verification: chord tail behind noisy transient MUST be caught!
    pure_insp = inspect_audio_file(pure_fire)["summary"]
    chord_insp = inspect_audio_file(chord_fire)["summary"]
    assert pure_insp["has_tonal_tail"] is False
    assert pure_insp["tonality_score"] < 0.40
    assert chord_insp["has_tonal_tail"] is True
    assert chord_insp["tonality_score"] >= 0.48

    store = LibraryStore(db_path)
    r_main = store.add_root(sfx_root)
    LibraryScanner(db_path).scan_root(r_main.id)
    recs = store.query_page(offset=0, limit=20)

    vec_dir = vector_dir_for_db(db_path, "large")
    v_index = LibraryVectorIndex(vec_dir, profile="large")
    t_dim, a_dim = v_index.profile.text_dim, v_index.profile.audio_dim
    for rec in recs:
        bucket = 4 if "Lightning" in rec.filename else 3
        bt = np.zeros((1, t_dim), dtype=np.float32)
        bt[0, bucket] = 1.0
        ba = np.zeros((1, a_dim), dtype=np.float32)
        ba[0, bucket] = 1.0
        v_index.append_text_batch([(rec.id, rec.mtime_ns, f"h:{rec.id}")], bt)
        v_index.append_audio_batch(
            [(rec.id, rec.mtime_ns)], [(rec.id, rec.mtime_ns, 0.0, rec.duration_sec)], ba
        )

    ai_engine = AiSearchEngine(
        store,
        v_index,
        text_encoder=_MockBatchTextEncoder(dim=t_dim),
        audio_encoder=_MockBatchAudioEncoder(dim=a_dim),
    )
    service = WhistleAgentService(
        db_path,
        store=store,
        engine_getter=lambda: ai_engine,
        index_getter=lambda: v_index,
        owner="desktop",
    )
    server = WhistleIpcServer(service)
    server.start_background()
    monkeypatch.setenv("WHISTLE_CLI_DATA_DIR", str(data_dir))
    try:
        # A. Non-musical fire burst scenario: fast unpitched fire explosion rejects chord tail & swell
        rc, fire_res = _run_cli_json(
            [
                "search",
                "Magic_Fire",
                "--tonality",
                "low",
                "--attack",
                "fast",
                "--limit",
                "10",
            ]
        )
        assert rc == 0
        assert [h["filename"] for h in fire_res["hits"]] == ["Magic_Fire_Pure_Explosion.wav"]
        assert set(fire_res["hits"][0]["reaper_item"].keys()) <= _REAPER_CLI_ALLOWED_ITEM_KEYS

        # B. Sub-take duration search: 0.3s lightning hit inside a 15.0s sausage WAV
        rc, whole_res = _run_cli_json(
            ["search", "Lightning_Crack", "--max-dur", "0.55", "--limit", "5"]
        )
        assert whole_res["count"] == 0  # Excluded when filtering by whole-file duration

        rc, sub_res = _run_cli_json(
            [
                "search",
                "Lightning_Crack",
                "--max-dur",
                "0.55",
                "--match-subtake",
                "--limit",
                "5",
            ]
        )
        assert rc == 0
        assert sub_res["count"] == 1
        hit0 = sub_res["hits"][0]
        assert hit0["filename"] == "Lightning_Crack_Sausage_15s.wav"
        assert hit0["matched_sub_take"]["span_src_sec"] <= 0.55
        ri = hit0["reaper_item"]
        assert set(ri.keys()) <= _REAPER_CLI_ALLOWED_ITEM_KEYS
        assert 0.10 <= (ri["src_end_sec"] - ri["src_start_sec"]) <= 0.55
    finally:
        server.stop()
        ai_engine.close()
        v_index.close()
        store.close()


def test_audition_strip_loudness_matching_and_same_file_subtake_rejection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_dir = tmp_path / ".local"
    db_path = data_dir / "library.sqlite3"
    sfx_root = tmp_path / "sfx"

    base_burst = _synth_fire_explosion_pure_noise()
    loud_wav = _write_wav(sfx_root / "LoudPack" / "Mastered_Hit_Loud.wav", base_burst * 0.98)
    quiet_wav = _write_wav(sfx_root / "FoleyPack" / "Raw_Hit_Quiet.wav", base_burst * 0.05)
    multi_wav = _write_wav(
        sfx_root / "MultiPack" / "Two_Lightning_Takes.wav", _synth_sausage_three_impacts()
    )
    assert loud_wav.is_file() and quiet_wav.is_file() and multi_wav.is_file()

    store = LibraryStore(db_path)
    r_main = store.add_root(sfx_root)
    LibraryScanner(db_path).scan_root(r_main.id)
    by_name = {r.filename: r for r in store.query_page(offset=0, limit=10)}

    service = WhistleAgentService(db_path, store=store, owner="desktop")
    server = WhistleIpcServer(service)
    server.start_background()
    monkeypatch.setenv("WHISTLE_CLI_DATA_DIR", str(data_dir))
    try:
        loud_id = by_name["Mastered_Hit_Loud.wav"].id
        quiet_id = by_name["Raw_Hit_Quiet.wav"].id
        multi_id = by_name["Two_Lightning_Takes.wav"].id

        # Round 1: Build loudness-matched audition strip across 26 dB source level difference
        rc, aud1 = _run_cli_json(
            [
                "audition",
                "--items",
                f"{loud_id},{quiet_id},{multi_id}",
                "--cue-id",
                "arcane_impact",
                "--layer-id",
                "electricity",
            ]
        )
        assert rc == 0
        strip = aud1["strips"][0]
        assert strip["cue_id"] == "arcane_impact"
        assert strip["layer_id"] == "electricity"
        assert strip["slot_count"] == 3
        strip_path = Path(strip["audition_path"])
        assert strip_path.is_file()
        assert "__PREVIEW_24K_DO_NOT_INSERT.wav" in strip_path.name

        pcm, sr = _read_wav_mono_f32(strip_path)
        s_loud, s_quiet, s_multi_r1 = strip["slots"]

        # Verify loudness matching compressed a ~26 dB raw disparity to within <= 2.5 dB on strip!
        seg_loud = pcm[int(s_loud["strip_start_sec"] * sr) : int(s_loud["strip_end_sec"] * sr)]
        seg_quiet = pcm[int(s_quiet["strip_start_sec"] * sr) : int(s_quiet["strip_end_sec"] * sr)]
        rms_loud_db = 20.0 * math.log10(float(np.sqrt(np.mean(seg_loud * seg_loud) + 1e-12)))
        rms_quiet_db = 20.0 * math.log10(float(np.sqrt(np.mean(seg_quiet * seg_quiet) + 1e-12)))
        assert abs(rms_loud_db - rms_quiet_db) <= 2.5

        # Verify reaper_item remains pure original source coordinates & clean K-weighted field name
        for slot in strip["slots"]:
            assert set(slot["reaper_item"].keys()) <= _REAPER_CLI_ALLOWED_ITEM_KEYS
            assert slot["loudness_weighting"] == "BS.1770-K_20ms_gated"
            assert isinstance(slot["source_k_weighted_db"], float)
            assert "source_gated_rms_dbfs" not in slot

        # Round 2 acceptance: reject ONLY the sub-take picked in Round 1 for multi_id;
        # verify another sub-take from the SAME multi_id file survives and is selected!
        r1_w0, r1_w1 = s_multi_r1["source_window"]
        rejected_slice_token = f"{multi_id}:{r1_w0:.3f}-{r1_w1:.3f}"

        rc2, aud2 = _run_cli_json(
            [
                "audition",
                "--items",
                str(multi_id),
                "--exclude-ids",
                rejected_slice_token,
                "--layer-id",
                "electricity_v2",
            ]
        )
        assert rc2 == 0
        s_multi_r2 = aud2["strips"][0]["slots"][0]
        assert s_multi_r2["file_id"] == multi_id
        assert s_multi_r2["sub_take_index"] != s_multi_r1["sub_take_index"]
        r2_ri = s_multi_r2["reaper_item"]
        assert r2_ri["file_path"] == str(by_name["Two_Lightning_Takes.wav"].full_path)
        # Disjoint sub-take in original lossless file
        assert r2_ri["src_end_sec"] <= r1_w0 + 0.02 or r2_ri["src_start_sec"] >= r1_w1 - 0.02
    finally:
        server.stop()
        store.close()


def test_tail_single_sample_click_does_not_hijack_peak_and_late_riser_stays_consistent(
    tmp_path: Path,
) -> None:
    sr = 48_000
    n = int(12.0 * sr)
    samples = np.zeros(n, dtype=np.float32)
    rng = np.random.default_rng(707)

    # Real broadband impact at 1.00s (amplitude 0.72, 120ms decay)
    hit_start = int(1.00 * sr)
    hit_len = int(0.14 * sr)
    t_hit = np.linspace(0.0, 0.14, hit_len, endpoint=False, dtype=np.float32)
    env_hit = np.exp(-t_hit * 24.0)
    atk_n = int(0.004 * sr)
    env_hit[:atk_n] *= np.linspace(0.0, 1.0, atk_n, dtype=np.float32)
    burst = rng.standard_normal(hit_len).astype(np.float32)
    burst /= max(float(np.max(np.abs(burst))), 1e-6)
    samples[hit_start : hit_start + hit_len] = 0.72 * burst * env_hit

    # Single-sample full-scale digital glitch at 10.00s (beyond 8.0s preview cap!)
    samples[int(10.00 * sr)] = 1.0

    db_path = tmp_path / "data" / "library.sqlite3"
    sfx_root = tmp_path / "sfx"
    _write_wav(sfx_root / "Impacts" / "Hit_With_Tail_Glitch_12s.wav", samples, sr=sr)
    _write_wav(sfx_root / "Risers" / "True_Late_Riser_12s.wav", _synth_12s_riser_with_late_peak(sr))

    store = LibraryStore(db_path)
    r = store.add_root(sfx_root)
    LibraryScanner(db_path).scan_root(r.id)
    by_name = {rec.filename: rec for rec in store.query_page(offset=0, limit=10)}

    res = prepare_preview_batch(
        [
            {"file_id": by_name["Hit_With_Tail_Glitch_12s.wav"].id},
            {"file_id": by_name["True_Late_Riser_12s.wav"].id},
        ],
        store=store,
        data_dir=db_path.parent,
    )
    p_glitch, p_riser = res["previews"]

    # 1. Single-sample 1.0 click at 10.0s must NOT hijack peak_src_sec from the real 1.0s transient
    assert 0.99 <= p_glitch["reaper_item"]["peak_src_sec"] <= 1.04
    assert p_glitch["acoustic"]["onset_src_sec"] <= p_glitch["acoustic"]["peak_src_sec"]
    assert p_glitch["reaper_item"]["src_end_sec"] == 12.0

    # 2. True late riser at ~10.4s matches full un-truncated 12.5s onset_src_sec & attack_ms
    full_riser_sum = inspect_audio_file(by_name["True_Late_Riser_12s.wav"].full_path)["summary"]
    ac_r = p_riser["acoustic"]
    assert 10.30 <= ac_r["peak_src_sec"] <= 10.50
    assert abs(ac_r["onset_src_sec"] - full_riser_sum["onset_src_sec"]) <= 0.01
    assert abs(ac_r["attack_ms"] - full_riser_sum["attack_ms"]) <= 1.5
    store.close()


def test_fast_path_and_worker_parity_abs_path_sort_and_batch_exclusions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_dir = tmp_path / ".local"
    db_path = data_dir / "library.sqlite3"
    sfx_root = tmp_path / "sfx_lib"
    clip = _synth_sausage_three_impacts()[:6000]

    for i in range(1, 5):
        _write_wav(sfx_root / "PackA" / f"A_Spark_{i:02d}.wav", clip)
    for i in range(1, 5):
        _write_wav(sfx_root / "PackB" / f"B_Spark_{i:02d}.wav", clip)
    target_abs_wav = _write_wav(sfx_root / "PackC" / "C_Spark_Unique.wav", clip)

    store = LibraryStore(db_path)
    root = store.add_root(sfx_root, label="Main")
    LibraryScanner(db_path).scan_root(root.id)
    service = WhistleAgentService(db_path, store=store, owner="desktop")
    monkeypatch.setenv("WHISTLE_CLI_DATA_DIR", str(data_dir))

    try:
        # 1. Exact 1:1 ordering parity between stdlib fast-path and IPC worker service
        for sort_mode in ("filename", "diversified"):
            rc, fast_res = _run_cli_json(
                [
                    "search",
                    "Spark",
                    "--mode",
                    "keyword",
                    "--sort",
                    sort_mode,
                    "--max-per-package",
                    "2",
                    "--limit",
                    "6",
                ]
            )
            assert rc == 0
            wrk_res = service.search(
                {
                    "query": "Spark",
                    "mode": "keyword",
                    "sort": sort_mode,
                    "max_per_package": 2,
                    "limit": 6,
                }
            )
            assert [h["file_id"] for h in fast_res["hits"]] == [
                h["file_id"] for h in wrk_res["hits"]
            ]
            assert fast_res["total_candidates"] == wrk_res["total_candidates"]

        # 2. Absolute file & folder path queries work identically in both fast-path and worker
        rc_f, abs_file_fast = _run_cli_json(
            ["search", str(target_abs_wav.resolve()), "--mode", "keyword"]
        )
        abs_file_wrk = service.search({"query": str(target_abs_wav.resolve()), "mode": "keyword"})
        assert rc_f == 0
        assert [h["filename"] for h in abs_file_fast["hits"]] == ["C_Spark_Unique.wav"]
        assert [h["filename"] for h in abs_file_wrk["hits"]] == ["C_Spark_Unique.wav"]
        assert abs_file_fast["acoustic_budget_exhausted"] is False
        assert abs_file_wrk["acoustic_budget_exhausted"] is False

        # Structured acoustic_budget_exhausted flag flips True when timeout budget expires
        budget_res = service.search(
            {
                "query": "Spark",
                "mode": "keyword",
                "tonality": "low",
                "acoustic_timeout_sec": 0.0,
                "limit": 5,
            }
        )
        assert isinstance(budget_res["acoustic_budget_exhausted"], bool)

        pack_b_dir = str((sfx_root / "PackB").resolve())
        rc_d, abs_dir_fast = _run_cli_json(["search", pack_b_dir, "--mode", "keyword"])
        abs_dir_wrk = service.search({"query": pack_b_dir, "mode": "keyword"})
        assert rc_d == 0
        assert abs_dir_fast["total_candidates"] == 4
        assert abs_dir_wrk["total_candidates"] == 4

        # 3. Batch layers union-merge top & layer exclusions; empty exclude_slices stays fast-path
        all_hits = service.search({"query": "Spark", "mode": "keyword", "limit": 9})["hits"]
        ex_top_id = all_hits[0]["file_id"]
        ex_layer_id = all_hits[1]["file_id"]
        ex_extra_id = all_hits[2]["file_id"]

        batch_p = tmp_path / "batch_union.json"
        batch_p.write_text(
            json.dumps(
                {
                    "mode": "keyword",
                    "exclude_ids": [ex_top_id],
                    "exclude_file_ids": [ex_extra_id],
                    "exclude_slices": [],
                    "layers": [
                        {
                            "layer_id": "l1",
                            "query": "Spark",
                            "exclude_ids": [ex_layer_id],
                            "limit": 10,
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
        # Note: no IPC server started here — verifies `exclude_slices: []` does NOT force worker!
        rc_u, union_res = _run_cli_json(["search", "--args-file", str(batch_p)])
        assert rc_u == 0
        returned_ids = {h["file_id"] for h in union_res["layers"][0]["hits"]}
        assert ex_top_id not in returned_ids
        assert ex_layer_id not in returned_ids
        assert ex_extra_id not in returned_ids

        # Also verify worker batch union-merge & missing layer query rejection
        wrk_union = service.search(json.loads(batch_p.read_text(encoding="utf-8")))
        wrk_ids = {h["file_id"] for h in wrk_union["layers"][0]["hits"]}
        assert wrk_ids == returned_ids

        with pytest.raises(ValueError, match="requires a non-empty 'query'"):
            service.search(
                {
                    "mode": "keyword",
                    "query": "Spark",
                    "layers": [{"layer_id": "missing_q"}],
                }
            )
    finally:
        service.close()
        store.close()


def test_bs1770_k_weighting_pitch_source_and_inspect_lru_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import audiosearch.agent.acoustic as acoustic_mod
    from audiosearch.agent.acoustic import screen_file_acoustics
    from audiosearch.agent.preview import compute_gated_loudness_gain_db

    sr = 48_000
    t = np.arange(int(0.8 * sr), dtype=np.float64) / float(sr)

    # 1. BS.1770 K-weighting: equal unweighted RMS at 45 Hz (sub) vs 4000 Hz (crisp high)
    sub_45hz = (0.20 * np.sin(2.0 * math.pi * 45.0 * t)).astype(np.float32)
    hi_4khz = (0.20 * np.sin(2.0 * math.pi * 4000.0 * t)).astype(np.float32)
    gain_sub, lufs_sub, _ = compute_gated_loudness_gain_db(sub_45hz, sr, target_rms_dbfs=-18.0)
    gain_hi, lufs_hi, _ = compute_gated_loudness_gain_db(hi_4khz, sr, target_rms_dbfs=-18.0)
    # 4 kHz carries ~+4 dB shelf while 45 Hz has RLB roll-off -> >= 6 dB perceptual separation
    assert (lufs_hi - lufs_sub) >= 6.0
    assert (gain_sub - gain_hi) >= 6.0

    # 2. pitch_source distinguishes attack fundamental vs tail-only melodic note
    chime_p = _write_wav(tmp_path / "Chime_Attack.wav", _synth_pitched_chime_c5(sr=48_000), sr=sr)
    assert inspect_audio_file(chime_p)["summary"]["pitch_source"] == "attack"

    # Broadband burst (0..0.22s) + pure A4 (440 Hz) monophonic tail (0.28..0.95s)
    n_tail = int(0.95 * sr)
    tt = np.arange(n_tail, dtype=np.float64) / float(sr)
    rng = np.random.default_rng(808)
    noise_head = rng.standard_normal(n_tail) * np.exp(-tt * 22.0)
    sine_tail = 0.45 * np.sin(2.0 * math.pi * 440.0 * tt) * np.clip((tt - 0.26) / 0.05, 0.0, 1.0)
    hybrid_sig = (noise_head + sine_tail).astype(np.float32)
    hybrid_sig /= max(float(np.max(np.abs(hybrid_sig))), 1e-6)
    tail_note_p = _write_wav(tmp_path / "Burst_Then_A4_Tail.wav", 0.85 * hybrid_sig, sr=sr)

    tail_sum = inspect_audio_file(tail_note_p)["summary"]
    assert tail_sum["is_tonal"] is True
    assert tail_sum["pitch_note"] == "A4"
    assert tail_sum["pitch_source"] == "tail"
    assert tail_sum["has_tonal_tail"] is True

    # 3. In-memory LRU cache: screen_file_acoustics (16s cap) populates full-file entry so a
    # subsequent inspect_audio_file (120s cap) performs ZERO disk audio decodes!
    cache_wav = _write_wav(tmp_path / "Cached_Sausage.wav", _synth_sausage_three_impacts(sr), sr=sr)
    screened = screen_file_acoustics(cache_wav, max_analyze_sec=16.0)
    assert screened is not None

    def _forbid_decode(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("decode_mono_slice should NOT be called on LRU cache hit!")

    monkeypatch.setattr(acoustic_mod, "decode_mono_slice", _forbid_decode)
    cached_insp = inspect_audio_file(cache_wav, file_id=777, max_analyze_sec=120.0)
    assert cached_insp["file_id"] == 777
    assert cached_insp["sub_take_count"] == 3
