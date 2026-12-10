"""Behavioral tests for loop_src=1, spot_multitrack, legacy bridge fallback, and lab settings."""

from __future__ import annotations

import threading
import time
from pathlib import Path

from audiosearch.browser.reaper_spot import SPOT_PROTOCOL, ReaperSpotClient
from audiosearch.browser.settings import BrowserSettings, load_settings, save_settings
from audiosearch.integrations.reaper.channel import atomic_write, decode_message, encode_message


def _start_mock_bridge(
    channel_dir: Path,
    *,
    support_multitrack: bool,
    received_commands: list[dict[str, str]],
    stop_event: threading.Event,
) -> threading.Thread:
    inbox = channel_dir / "inbox"
    outbox = channel_dir / "outbox"
    inbox.mkdir(parents=True, exist_ok=True)
    outbox.mkdir(parents=True, exist_ok=True)
    atomic_write(
        channel_dir / "heartbeat.txt",
        encode_message(
            {
                "protocol": SPOT_PROTOCOL,
                "caps": "loop_src,multitrack" if support_multitrack else "",
                "epoch": int(time.time()),
                "project": "Test.rpp",
                "track_name": "SFX",
                "cursor": 1.25,
            }
        ),
    )

    def _worker() -> None:
        while not stop_event.is_set():
            for cmd_file in sorted(inbox.glob("*.cmd")):
                msg = decode_message(cmd_file.read_bytes())
                if not msg:
                    continue
                cmd_file.unlink(missing_ok=True)
                received_commands.append(msg)
                rid = msg["request_id"]
                cmd = msg.get("command", "")
                if cmd == "spot":
                    raw_p = msg.get("path", "")
                    if not raw_p or not Path(raw_p).is_absolute() or not Path(raw_p).exists():
                        atomic_write(
                            outbox / f"{rid}.rcpt",
                            encode_message(
                                {
                                    "protocol": SPOT_PROTOCOL,
                                    "request_id": rid,
                                    "ok": False,
                                    "message": "源文件不存在或不可读",
                                }
                            ),
                        )
                        continue
                    atomic_write(
                        outbox / f"{rid}.rcpt",
                        encode_message(
                            {
                                "protocol": SPOT_PROTOCOL,
                                "request_id": rid,
                                "ok": True,
                                "message": "ok",
                                "track_name": "SFX",
                                "position": 1.25,
                                "length": 2.4,
                            }
                        ),
                    )
                elif cmd == "spot_multitrack" and support_multitrack:
                    mp = msg.get("master_path", "")
                    if not mp or not Path(mp).is_absolute() or not Path(mp).exists():
                        atomic_write(
                            outbox / f"{rid}.rcpt",
                            encode_message(
                                {
                                    "protocol": SPOT_PROTOCOL,
                                    "request_id": rid,
                                    "ok": False,
                                    "message": "合成总轨文件不存在或不可读",
                                }
                            ),
                        )
                        continue
                    sc = msg.get("stem_count", "0")
                    atomic_write(
                        outbox / f"{rid}.rcpt",
                        encode_message(
                            {
                                "protocol": SPOT_PROTOCOL,
                                "request_id": rid,
                                "ok": True,
                                "message": "ok",
                                "track_name": f"[Mix] {msg.get('group_name', '')} (+{sc} 分轨)",
                                "position": 1.25,
                                "length": 1.8,
                            }
                        ),
                    )
                else:
                    atomic_write(
                        outbox / f"{rid}.rcpt",
                        encode_message(
                            {
                                "protocol": SPOT_PROTOCOL,
                                "request_id": rid,
                                "ok": False,
                                "message": "无效命令",
                            }
                        ),
                    )
            time.sleep(0.01)

    th = threading.Thread(target=_worker, daemon=True)
    th.start()
    return th


def test_spot_loop_src_and_multitrack_protocol(tmp_path: Path) -> None:
    chan = tmp_path / "spot"
    received: list[dict[str, str]] = []
    stop_ev = threading.Event()
    th = _start_mock_bridge(
        chan, support_multitrack=True, received_commands=received, stop_event=stop_ev
    )
    try:
        client = ReaperSpotClient(chan)
        st = client.status()
        assert st.connected
        assert st.supports_multitrack

        loop_wav = tmp_path / "wind_loop.wav"
        loop_wav.write_bytes(b"RIFF")
        r_loop = client.spot(loop_wav, apply_tone=False, loop_src=True)
        assert r_loop.ok
        assert received[-1]["loop_src"] == "1"

        master = tmp_path / "whoosh_001.wav"
        s1 = tmp_path / "whoosh_001_L01_blade.wav"
        s2 = tmp_path / "whoosh_001_L02_wind.wav"
        for f in (master, s1, s2):
            f.write_bytes(b"RIFF")

        r_mt = client.spot_multitrack(
            master,
            [("L01_blade", s1), ("L02_wind", s2)],
            group_name="whoosh_001",
            mute_stems=True,
        )
        assert r_mt.ok
        assert not r_mt.legacy_fallback
        assert "+2 分轨" in r_mt.track_name
        last = received[-1]
        assert last["command"] == "spot_multitrack"
        assert last["stem_count"] == "2"
        assert last["mute_stems"] == "1"
        assert last["stem_name_1"] == "L01_blade"
        assert last["stem_name_2"] == "L02_wind"
    finally:
        stop_ev.set()
        th.join(timeout=0.5)


def test_spot_multitrack_gracefully_falls_back_on_legacy_bridge(tmp_path: Path) -> None:
    chan = tmp_path / "legacy_spot"
    received: list[dict[str, str]] = []
    stop_ev = threading.Event()
    th = _start_mock_bridge(
        chan, support_multitrack=False, received_commands=received, stop_event=stop_ev
    )
    try:
        client = ReaperSpotClient(chan)
        assert not client.status().supports_multitrack

        master = tmp_path / "whoosh_001.wav"
        s1 = tmp_path / "whoosh_001_L01_blade.wav"
        master.write_bytes(b"RIFF")
        s1.write_bytes(b"RIFF")

        res = client.spot_multitrack(master, [("L01_blade", s1)], group_name="whoosh_001")
        assert res.ok
        assert res.legacy_fallback
        assert [c["command"] for c in received] == ["spot_multitrack", "spot"]
    finally:
        stop_ev.set()
        th.join(timeout=0.5)


def test_lab_settings_roundtrip(tmp_path: Path) -> None:
    cfg_path = tmp_path / "browser-settings.json"
    s = BrowserSettings(
        lab_dock_width=540,
        lab_export_dir="D:/Exports",
        pad_export_stems=False,
        pad_auto_trim=False,
    )
    save_settings(cfg_path, s)
    loaded = load_settings(cfg_path)
    assert loaded.lab_dock_width == 540
    assert loaded.lab_export_dir == "D:/Exports"
    assert loaded.pad_export_stems is False
    assert loaded.pad_auto_trim is False


def test_spot_resolves_relative_export_paths_for_reaper_process(
    tmp_path: Path, monkeypatch
) -> None:
    """Relative .local/exports/... paths must resolve to absolute paths before crossing IPC."""
    monkeypatch.chdir(tmp_path)
    rel_dir = Path(".local") / "exports" / "loop"
    rel_dir.mkdir(parents=True, exist_ok=True)
    rel_loop = rel_dir / "laser_loop_001.wav"
    rel_stem = rel_dir / "laser_stem_001.wav"
    rel_loop.write_bytes(b"RIFF")
    rel_stem.write_bytes(b"RIFF")
    assert not rel_loop.is_absolute()

    chan = tmp_path / "spot_rel"
    received: list[dict[str, str]] = []
    stop_ev = threading.Event()
    th = _start_mock_bridge(
        chan, support_multitrack=True, received_commands=received, stop_event=stop_ev
    )
    try:
        client = ReaperSpotClient(chan)
        r1 = client.spot(rel_loop, apply_tone=False, loop_src=True)
        assert r1.ok, r1.message
        assert Path(received[-1]["path"]).is_absolute()

        r2 = client.spot_multitrack(rel_loop, [("L01", rel_stem)], group_name="laser")
        assert r2.ok, r2.message
        assert Path(received[-1]["master_path"]).is_absolute()
        assert Path(received[-1]["stem_path_1"]).is_absolute()
    finally:
        stop_ev.set()
        th.join(timeout=0.5)
