"""Behavioral tests for ReaperSpotClient file-channel protocol."""

from __future__ import annotations

import threading
import time
from pathlib import Path

from audiosearch.browser.reaper_spot import SPOT_PROTOCOL, ReaperSpotClient
from audiosearch.integrations.reaper.channel import atomic_write, decode_message, encode_message


def test_reaper_spot_status_fresh_stale_and_closed(tmp_path: Path):
    client = ReaperSpotClient(tmp_path / "spot", heartbeat_ttl=2.0)
    assert client.status().connected is False

    client.channel_dir.mkdir(parents=True, exist_ok=True)
    atomic_write(
        client.heartbeat_path,
        encode_message(
            {
                "protocol": SPOT_PROTOCOL,
                "epoch": time.time(),
                "project": "测试工程.rpp",
                "track_name": "SFX_01",
                "cursor": 12.5,
            }
        ),
    )
    st = client.status()
    assert st.connected is True
    assert st.project_name == "测试工程.rpp"
    assert st.track_name == "SFX_01"
    assert abs(st.cursor_sec - 12.5) < 1e-6
    assert st.copyimpmedia is None
    assert st.miscopts is None

    # Live media copy config vars in heartbeat are parsed tolerantly
    atomic_write(
        client.heartbeat_path,
        encode_message(
            {
                "protocol": SPOT_PROTOCOL,
                "epoch": time.time(),
                "project": "Demo.rpp",
                "track_name": "SFX_02",
                "cursor": 3.0,
                "copyimpmedia": "17",
                "miscopts": "4",
            }
        ),
    )
    st_cfg = client.status()
    assert st_cfg.connected is True
    assert st_cfg.copyimpmedia == 17
    assert st_cfg.miscopts == 4

    atomic_write(
        client.heartbeat_path,
        encode_message(
            {
                "protocol": SPOT_PROTOCOL,
                "epoch": time.time(),
                "project": "Demo.rpp",
                "track_name": "SFX_02",
                "cursor": 3.0,
                "copyimpmedia": "invalid",
                "miscopts": "",
            }
        ),
    )
    st_bad = client.status()
    assert st_bad.connected is True
    assert st_bad.copyimpmedia is None
    assert st_bad.miscopts is None

    # Closed protocol or stale timestamp => disconnected
    atomic_write(
        client.heartbeat_path,
        encode_message({"protocol": "closed", "epoch": time.time()}),
    )
    assert client.status().connected is False

    atomic_write(
        client.heartbeat_path,
        encode_message({"protocol": SPOT_PROTOCOL, "epoch": time.time() - 30.0}),
    )
    # Also backdate mtime so mtime fallback sees it as stale
    old = time.time() - 30.0
    import os

    os.utime(client.heartbeat_path, (old, old))
    assert client.status().connected is False


def test_reaper_spot_roundtrip_chinese_path_and_timeout_cleanup(tmp_path: Path):
    channel = tmp_path / "spot"
    client = ReaperSpotClient(channel, heartbeat_ttl=2.0)
    wav = tmp_path / "中文音效_火球.wav"
    wav.write_bytes(b"RIFF")

    captured: list[dict[str, str]] = []
    stop_flag = threading.Event()

    def fake_lua_worker() -> None:
        inbox = channel / "inbox"
        outbox = channel / "outbox"
        while not stop_flag.is_set():
            if inbox.exists():
                for cmd_file in sorted(inbox.glob("*.cmd")):
                    fields = decode_message(cmd_file.read_bytes())
                    if fields is None:
                        continue
                    cmd_file.unlink(missing_ok=True)
                    captured.append(fields)
                    rid = fields["request_id"]
                    atomic_write(
                        outbox / f"{rid}.rcpt",
                        encode_message(
                            {
                                "protocol": SPOT_PROTOCOL,
                                "request_id": rid,
                                "ok": "1",
                                "message": "ok",
                                "track_name": "SFX Main",
                                "position": 4.25,
                                "length": 0.8,
                            }
                        ),
                    )
            time.sleep(0.01)

    worker = threading.Thread(target=fake_lua_worker, daemon=True)
    worker.start()
    try:
        res = client.spot(
            wav,
            start_sec=0.1,
            end_sec=0.9,
            pitch_semitones=-3.5,
            rate=1.25,
            preserve_pitch=True,
            apply_tone=True,
            move_cursor=True,
            timeout=1.5,
        )
    finally:
        stop_flag.set()
        worker.join(timeout=1.0)

    assert res.ok is True
    assert res.track_name == "SFX Main"
    assert abs(res.position - 4.25) < 1e-6
    assert len(captured) == 1
    cmd = captured[0]
    assert cmd["path"] == str(wav)
    assert float(cmd["start_sec"]) == 0.1
    assert float(cmd["end_sec"]) == 0.9
    assert float(cmd["pitch_semitones"]) == -3.5
    assert float(cmd["rate"]) == 1.25
    assert cmd["preserve_pitch"] == "1"
    assert cmd["apply_tone"] == "1"
    assert cmd["take_name"] == "中文音效_火球.wav"

    # Without a worker running, timeout cleans up the .cmd file cleanly
    res_timeout = client.spot(wav, timeout=0.08)
    assert res_timeout.ok is False
    assert list((channel / "inbox").glob("*.cmd")) == []


def test_reaper_spot_handles_permission_error_gracefully(tmp_path: Path, monkeypatch):
    from audiosearch.browser import reaper_spot

    client = reaper_spot.ReaperSpotClient(tmp_path / "spot", heartbeat_ttl=2.0)
    wav = tmp_path / "kick.wav"
    wav.write_bytes(b"RIFF")

    def _deny(*_args, **_kwargs):
        raise PermissionError(13, "Permission denied", str(tmp_path / "cmd.tmp"))

    monkeypatch.setattr(reaper_spot, "atomic_write", _deny)
    res = client.spot(wav)
    assert res.ok is False
    assert "无权限写入" in res.message


def test_reaper_presence_and_poll_similar_requests(tmp_path: Path):
    channel = tmp_path / "spot"
    client = ReaperSpotClient(channel)
    client.publish_whistle_presence(alive=True, pid=1234, hwnd=5678, no_focus=True)
    fields = decode_message(client.whistle_presence_path.read_bytes())
    assert fields is not None
    assert fields["protocol"] == SPOT_PROTOCOL
    assert fields["pid"] == "1234"
    assert fields["hwnd"] == "5678"
    assert fields["no_focus"] == "1"

    client.publish_whistle_presence(alive=False)
    closed = decode_message(client.whistle_presence_path.read_bytes())
    assert closed is not None and closed["protocol"] == "closed"

    req_dir = client.to_whistle_dir
    req_dir.mkdir(parents=True, exist_ok=True)
    now = time.time()
    # Valid slice request with Chinese path
    atomic_write(
        req_dir / "001.req",
        encode_message(
            {
                "protocol": SPOT_PROTOCOL,
                "command": "find_similar",
                "request_id": "slice-1",
                "epoch": now,
                "mode": "slice",
                "path": "D:/项目/火球冲击.wav",
                "start_sec": 0.25,
                "end_sec": 0.85,
                "label": "火球切片",
            }
        ),
    )
    # Valid bounce request with empty range
    atomic_write(
        req_dir / "002.req",
        encode_message(
            {
                "protocol": SPOT_PROTOCOL,
                "command": "find_similar",
                "request_id": "bounce-1",
                "epoch": now,
                "mode": "bounce",
                "path": "D:/tmp/reaper_sim_1.wav",
                "start_sec": "",
                "end_sec": "",
                "label": "Post-FX 叠层",
            }
        ),
    )
    # Incomplete request (no end=1) must be left untouched while fresh
    partial = req_dir / "003.req"
    partial.write_text("protocol=spot1\ncommand=find_similar\n", encoding="utf-8")

    # Stale request must be dropped silently
    stale = req_dir / "004.req"
    atomic_write(
        stale,
        encode_message(
            {
                "protocol": SPOT_PROTOCOL,
                "command": "find_similar",
                "request_id": "stale-1",
                "epoch": now - 120.0,
                "mode": "slice",
                "path": "D:/old.wav",
            }
        ),
    )
    import os

    old_ts = now - 120.0
    os.utime(stale, (old_ts, old_ts))

    reqs = client.poll_similar_requests(max_age_sec=30.0)
    assert [r.request_id for r in reqs] == ["slice-1", "bounce-1"]
    assert reqs[0].mode == "slice"
    assert reqs[0].path == Path("D:/项目/火球冲击.wav")
    assert reqs[0].start_sec == 0.25
    assert reqs[0].end_sec == 0.85
    assert reqs[1].mode == "bounce"
    assert reqs[1].start_sec is None and reqs[1].end_sec is None
    assert partial.exists()
    assert not stale.exists()
    assert not (req_dir / "001.req").exists()
