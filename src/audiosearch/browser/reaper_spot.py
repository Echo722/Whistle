"""Lightweight client for non-destructive Spot-to-REAPER insertion via audiosearch_spot_bridge.lua."""

from __future__ import annotations

import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

from audiosearch.browser.reaper_setup import default_reaper_resource_dir
from audiosearch.integrations.reaper.channel import atomic_write, decode_message, encode_message

SPOT_PROTOCOL = "spot1"


@dataclass(frozen=True, slots=True)
class SpotBridgeStatus:
    connected: bool
    project_name: str = ""
    track_name: str = ""
    cursor_sec: float = 0.0
    copyimpmedia: int | None = None
    miscopts: int | None = None


def _parse_optional_int(raw: str | None) -> int | None:
    text = (raw or "").strip()
    if not text:
        return None
    try:
        return int(text)
    except ValueError:
        return None


@dataclass(frozen=True, slots=True)
class SpotResult:
    ok: bool
    message: str
    track_name: str = ""
    position: float = 0.0
    length: float = 0.0


@dataclass(frozen=True, slots=True)
class ReaperSimilarRequest:
    request_id: str
    path: Path
    start_sec: float | None = None
    end_sec: float | None = None
    label: str = ""
    mode: str = "slice"  # "slice" | "bounce"


def _parse_optional_float(raw: str | None) -> float | None:
    text = (raw or "").strip()
    if not text:
        return None
    try:
        val = float(text)
    except ValueError:
        return None
    return val if (val == val and val not in (float("inf"), float("-inf"))) else None


def default_spot_channel_dir() -> Path:
    local = os.environ.get("LOCALAPPDATA", "").strip()
    if local:
        return Path(local) / "AudioSearchTool" / "reaper-spot"
    return default_reaper_resource_dir() / "AudioSearchTool" / "reaper-spot"


class ReaperSpotClient:
    """File-channel client talking to REAPER's deferred ``audiosearch_spot_bridge.lua``."""

    def __init__(
        self,
        channel_dir: Path | None = None,
        *,
        heartbeat_ttl: float = 3.5,
    ) -> None:
        self._dir = Path(channel_dir) if channel_dir is not None else default_spot_channel_dir()
        self._heartbeat_ttl = max(0.5, float(heartbeat_ttl))
        self._seq = 0
        self._seq_lock = threading.Lock()
        self._last_outbox_sweep = 0.0

    @property
    def channel_dir(self) -> Path:
        return self._dir

    @property
    def heartbeat_path(self) -> Path:
        return self._dir / "heartbeat.txt"

    @property
    def to_whistle_dir(self) -> Path:
        return self._dir / "to_whistle"

    @property
    def whistle_presence_path(self) -> Path:
        return self._dir / "whistle_gui.txt"

    def publish_whistle_presence(
        self,
        *,
        alive: bool,
        pid: int = 0,
        hwnd: int = 0,
        no_focus: bool = False,
    ) -> None:
        """Atomically advertise Whistle GUI status for REAPER companion scripts."""
        try:
            self._dir.mkdir(parents=True, exist_ok=True)
            atomic_write(
                self.whistle_presence_path,
                encode_message(
                    {
                        "protocol": SPOT_PROTOCOL if alive else "closed",
                        "epoch": time.time(),
                        "pid": int(pid),
                        "hwnd": int(hwnd),
                        "no_focus": bool(no_focus),
                    }
                ),
            )
        except OSError:
            pass

    def poll_similar_requests(self, *, max_age_sec: float = 30.0) -> list[ReaperSimilarRequest]:
        """Consume pending ``find_similar`` requests sent from REAPER scripts."""
        req_dir = self.to_whistle_dir
        if not req_dir.is_dir():
            return []
        try:
            entries = sorted(req_dir.iterdir(), key=lambda p: p.name)
        except OSError:
            return []

        now = time.time()
        max_age = max(1.0, float(max_age_sec))
        results: list[ReaperSimilarRequest] = []
        for entry in entries:
            if entry.suffix == ".tmp":
                try:
                    if (now - entry.stat().st_mtime) > 60.0:
                        entry.unlink(missing_ok=True)
                except OSError:
                    pass
                continue
            if entry.suffix != ".req":
                continue
            try:
                stat = entry.stat()
                raw = entry.read_bytes()
            except OSError:
                continue
            fields = decode_message(raw)
            if fields is None:
                if (now - stat.st_mtime) > max_age:
                    try:
                        entry.unlink(missing_ok=True)
                    except OSError:
                        pass
                continue
            try:
                entry.unlink(missing_ok=True)
            except OSError:
                continue

            if fields.get("protocol") != SPOT_PROTOCOL or fields.get("command") != "find_similar":
                continue
            epoch = _parse_optional_float(fields.get("epoch"))
            fresh = (
                (epoch is not None and abs(now - epoch) <= max_age)
                or abs(now - stat.st_mtime) <= max_age
            )
            if not fresh:
                continue
            raw_path = (fields.get("path") or "").strip()
            if not raw_path:
                continue
            start_sec = _parse_optional_float(fields.get("start_sec"))
            end_sec = _parse_optional_float(fields.get("end_sec"))
            if start_sec is not None and start_sec < 0.0:
                start_sec = 0.0
            if start_sec is not None and end_sec is not None and end_sec <= start_sec:
                start_sec = None
                end_sec = None
            raw_mode = (fields.get("mode") or "slice").strip().lower()
            mode = raw_mode if raw_mode in ("slice", "bounce") else "slice"
            results.append(
                ReaperSimilarRequest(
                    request_id=(fields.get("request_id") or entry.stem).strip(),
                    path=Path(raw_path),
                    start_sec=start_sec,
                    end_sec=end_sec,
                    label=(fields.get("label") or "").strip(),
                    mode=mode,
                )
            )
        return results

    def _sweep_stale_outbox(self, outbox: Path, *, max_age_sec: float = 60.0) -> None:
        now_mono = time.monotonic()
        if (now_mono - self._last_outbox_sweep) < 30.0:
            return
        self._last_outbox_sweep = now_mono
        if not outbox.is_dir():
            return
        now_wall = time.time()
        try:
            entries = list(outbox.iterdir())
        except OSError:
            return
        for entry in entries:
            if entry.suffix not in (".rcpt", ".tmp"):
                continue
            try:
                if (now_wall - entry.stat().st_mtime) > max_age_sec:
                    entry.unlink(missing_ok=True)
            except OSError:
                pass

    def status(self, *, retries: int = 3, retry_pause_sec: float = 0.01) -> SpotBridgeStatus:
        hb = self.heartbeat_path
        if not self._dir.is_dir():
            return SpotBridgeStatus(connected=False)

        stat = None
        fields: dict[str, str] | None = None
        attempts = max(1, int(retries))
        for attempt in range(attempts):
            try:
                stat = hb.stat()
                fields = decode_message(hb.read_bytes())
            except OSError:
                stat = None
                fields = None
            if fields is not None:
                break
            if attempt + 1 < attempts:
                time.sleep(retry_pause_sec)

        if stat is None or not fields or fields.get("protocol") != SPOT_PROTOCOL:
            return SpotBridgeStatus(connected=False)

        now = time.time()
        try:
            hb_epoch = float(fields.get("epoch", "0"))
        except ValueError:
            hb_epoch = 0.0
        fresh = (
            abs(now - hb_epoch) <= self._heartbeat_ttl
            or abs(now - stat.st_mtime) <= self._heartbeat_ttl
        )
        if not fresh:
            return SpotBridgeStatus(connected=False)

        try:
            cursor = float(fields.get("cursor", "0"))
        except ValueError:
            cursor = 0.0
        return SpotBridgeStatus(
            connected=True,
            project_name=fields.get("project", ""),
            track_name=fields.get("track_name", ""),
            cursor_sec=cursor,
            copyimpmedia=_parse_optional_int(fields.get("copyimpmedia")),
            miscopts=_parse_optional_int(fields.get("miscopts")),
        )

    @staticmethod
    def _consume_receipt(rcpt_path: Path) -> SpotResult | None:
        if not rcpt_path.exists():
            return None
        try:
            data = decode_message(rcpt_path.read_bytes())
        except OSError:
            return None
        if data is None:
            return None
        try:
            rcpt_path.unlink(missing_ok=True)
        except OSError:
            pass
        ok = data.get("ok") == "1"
        try:
            pos = float(data.get("position", "0"))
        except ValueError:
            pos = 0.0
        try:
            length = float(data.get("length", "0"))
        except ValueError:
            length = 0.0
        return SpotResult(
            ok=ok,
            message=data.get("message", ""),
            track_name=data.get("track_name", ""),
            position=pos,
            length=length,
        )

    def spot(
        self,
        path: Path,
        *,
        start_sec: float = 0.0,
        end_sec: float | None = None,
        pitch_semitones: float = 0.0,
        rate: float = 1.0,
        preserve_pitch: bool = False,
        apply_tone: bool = True,
        move_cursor: bool = True,
        take_name: str | None = None,
        timeout: float = 1.5,
    ) -> SpotResult:
        src = Path(path)
        if not src.exists():
            return SpotResult(ok=False, message=f"文件不存在：{src}")

        inbox = self._dir / "inbox"
        outbox = self._dir / "outbox"
        self._sweep_stale_outbox(outbox)
        req_id = uuid4().hex
        with self._seq_lock:
            self._seq += 1
            seq = self._seq
        cmd_path = inbox / f"{time.time_ns():020d}-{seq:06d}-{req_id}.cmd"
        rcpt_path = outbox / f"{req_id}.rcpt"

        fields: dict[str, object] = {
            "protocol": SPOT_PROTOCOL,
            "command": "spot",
            "request_id": req_id,
            "path": str(src),
            "start_sec": max(0.0, float(start_sec)),
            "end_sec": "" if end_sec is None else max(0.0, float(end_sec)),
            "pitch_semitones": max(-24.0, min(24.0, float(pitch_semitones))),
            "rate": max(0.25, min(4.0, float(rate))),
            "preserve_pitch": bool(preserve_pitch),
            "apply_tone": bool(apply_tone),
            "move_cursor": bool(move_cursor),
            "take_name": take_name or src.name,
        }
        try:
            inbox.mkdir(parents=True, exist_ok=True)
            outbox.mkdir(parents=True, exist_ok=True)
            atomic_write(cmd_path, encode_message(fields))
        except PermissionError as exc:
            return SpotResult(
                ok=False,
                message=(
                    "无权限写入 REAPER 通道目录（可能是当前进程处于低完整性/沙箱权限）："
                    f"{exc.filename or self._dir}"
                ),
            )
        except OSError as exc:
            return SpotResult(ok=False, message=f"写入 REAPER 通道失败：{exc}")

        deadline = time.monotonic() + max(0.05, float(timeout))
        while time.monotonic() < deadline:
            res = self._consume_receipt(rcpt_path)
            if res is not None:
                return res
            time.sleep(0.015)

        claimed_by_bridge = False
        try:
            cmd_path.unlink()
        except FileNotFoundError:
            claimed_by_bridge = True
        except OSError:
            claimed_by_bridge = True

        if claimed_by_bridge:
            grace_deadline = time.monotonic() + 0.18
            while time.monotonic() < grace_deadline:
                res = self._consume_receipt(rcpt_path)
                if res is not None:
                    return res
                time.sleep(0.015)

        return SpotResult(
            ok=False,
            message="未检测到 REAPER 响应（请确认 REAPER 已启动并加载 audiosearch_spot_bridge.lua）",
        )


__all__ = [
    "ReaperSimilarRequest",
    "ReaperSpotClient",
    "SPOT_PROTOCOL",
    "SpotBridgeStatus",
    "SpotResult",
    "default_spot_channel_dir",
]
