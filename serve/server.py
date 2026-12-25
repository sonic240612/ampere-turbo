"""Ampere Turbo Dashboard & Reverse-Proxy Server (Basalt-compatible Web UI).

Zero external dependencies (Python 3.10+ stdlib only).
Manages `llama-server.exe`, proxies OpenAI/llama.cpp endpoints with streaming
telemetry capture, polls GPU/CPU/RAM hardware stats, and serves the Basalt-style
real-time dashboard UI.
"""
from __future__ import annotations

import argparse
import atexit
import base64
import collections
import ctypes
import faulthandler
import http.client
import json
import mimetypes
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import traceback
import urllib.request
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit

ROOT = Path(__file__).resolve().parent.parent
WEB_DIR = Path(__file__).resolve().parent / "web"
TOTALS_FILE = ROOT / "ampere_totals.json"
LOG_FILE = ROOT / "ampere_dashboard.log"

ENGINE_VERSION = "0.1.0"
ENGINE_COMMIT = "ampere-turbo"
HISTORY_LEN = 60
LOG_MAX = 2000
MONITOR_CAPACITY = 100
CHARS_LIMIT = 131072
BEST_MIN_OUT = 64
BEST_MIN_READ = 512
_SCHEME = "http"

mimetypes.add_type("font/woff2", ".woff2")
mimetypes.add_type("image/webp", ".webp")
mimetypes.add_type("image/svg+xml", ".svg")
mimetypes.add_type("application/javascript", ".js")

VIDEO_MAX_LOCAL_BYTES = 256 * 1024 * 1024
_DATA_URI_B64_RE = re.compile(r"^data:((?:image|video|audio)/[a-z0-9.+-]+);base64,(.+)$", re.IGNORECASE | re.DOTALL)


def _detect_ffmpeg_dir(configured: str | None = None) -> str | None:
    """Return directory containing both ffmpeg and ffprobe, or None."""
    ext = ".exe" if os.name == "nt" else ""
    candidates: list[Path] = []
    for raw in (configured, os.environ.get("LLAMA_ARG_VIDEO_FFMPEG_DIR"), os.environ.get("VIDEO_FFMPEG_DIR")):
        if raw:
            candidates.append(Path(raw))
    which_ffmpeg = shutil.which("ffmpeg")
    if which_ffmpeg:
        candidates.append(Path(which_ffmpeg).resolve().parent)
    for cand in candidates:
        try:
            d = cand if cand.is_dir() else cand.parent
            if (d / f"ffmpeg{ext}").is_file() and (d / f"ffprobe{ext}").is_file():
                return str(d)
        except OSError:
            continue
    return None


def _fmt_bytes(n: int) -> str:
    if n >= 1024 * 1024:
        return f"{n / (1024 * 1024):.2f} MiB"
    if n >= 1024:
        return f"{n / 1024:.1f} KiB"
    return f"{n} B"


def _sanitize_for_monitor(obj, key: str | None = None):
    """Replace huge base64 media payloads with compact placeholders for /api-monitor."""
    if isinstance(obj, dict):
        return {k: _sanitize_for_monitor(v, k) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_for_monitor(v, key) for v in obj]
    if isinstance(obj, str):
        m = _DATA_URI_B64_RE.match(obj)
        if m:
            mime, payload = m.group(1), m.group(2)
            est = (len(payload) * 3) // 4
            return f"<data:{mime};base64, ... {_fmt_bytes(est)}>"
        if key in ("url", "data") and len(obj) > 4096 and not obj.startswith(("http://", "https://", "file://")):
            est = (len(obj) * 3) // 4
            return f"<base64 payload ... {_fmt_bytes(est)}>"
    return obj


def _inline_local_video_url(url: str, is_loopback: bool) -> str:
    """Convert a local filesystem video path to a data: URL for loopback clients."""
    if not url or url.startswith(("http://", "https://", "data:", "file://")):
        return url
    # Looks like a filesystem path (absolute, relative with slash/backslash, or Windows drive)
    looks_like_path = (
        os.path.isabs(url)
        or "/" in url
        or "\\" in url
        or (len(url) >= 2 and url[1] == ":")
        or os.path.splitext(url)[1].lower() in (".mp4", ".mkv", ".webm", ".mov", ".avi", ".m4v", ".ts", ".flv", ".wmv", ".ogv", ".mpg", ".mpeg")
    )
    if not looks_like_path:
        return url
    if not is_loopback:
        raise ValueError("Local video file paths are only allowed from loopback clients; use a data: or http(s): URL.")
    p = Path(os.path.expanduser(url))
    if not p.exists() or not p.is_file():
        raise ValueError(f"Video file not found: {url}")
    size = p.stat().st_size
    if size > VIDEO_MAX_LOCAL_BYTES:
        raise ValueError(f"Video file exceeds {_fmt_bytes(VIDEO_MAX_LOCAL_BYTES)} limit: {_fmt_bytes(size)}")
    mime, _ = mimetypes.guess_type(str(p))
    if not mime or not mime.startswith("video/"):
        mime = "video/mp4"
    b64 = base64.b64encode(p.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def _normalize_video_content_list(content: list, is_loopback: bool) -> bool:
    """Normalize Responses/Anthropic/local-path video parts into OpenAI video_url parts."""
    mutated = False
    for i, part in enumerate(content):
        if not isinstance(part, dict):
            continue
        ptype = part.get("type")
        if ptype == "video_url":
            vu = part.get("video_url")
            if isinstance(vu, str):
                url = _inline_local_video_url(vu, is_loopback)
                content[i] = {"type": "video_url", "video_url": {"url": url}}
                mutated = True
            elif isinstance(vu, dict) and isinstance(vu.get("url"), str):
                url = _inline_local_video_url(vu["url"], is_loopback)
                if url != vu["url"]:
                    vu["url"] = url
                    mutated = True
        elif ptype == "input_video":
            iv = part.get("input_video")
            if isinstance(part.get("video_url"), str) and not isinstance(iv, dict):
                url = _inline_local_video_url(part["video_url"], is_loopback)
                content[i] = {"type": "video_url", "video_url": {"url": url}}
                mutated = True
            elif isinstance(iv, dict):
                raw_url = iv.get("url") or iv.get("data")
                if isinstance(raw_url, str):
                    url = _inline_local_video_url(raw_url, is_loopback)
                    content[i] = {"type": "video_url", "video_url": {"url": url}}
                    mutated = True
        elif ptype == "video":
            src = part.get("source")
            if isinstance(src, dict):
                stype = src.get("type")
                if stype == "base64" and isinstance(src.get("data"), str):
                    media_type = str(src.get("media_type") or "video/mp4")
                    content[i] = {
                        "type": "video_url",
                        "video_url": {"url": f"data:{media_type};base64,{src['data']}"},
                    }
                    mutated = True
                elif stype == "url" and isinstance(src.get("url"), str):
                    url = _inline_local_video_url(src["url"], is_loopback)
                    content[i] = {"type": "video_url", "video_url": {"url": url}}
                    mutated = True
    return mutated


def _normalize_video_requests(req_obj: dict, is_loopback: bool) -> bool:
    """Walk messages/input arrays and normalize video parts for llama-server."""
    mutated = False
    for key in ("messages", "input"):
        items = req_obj.get(key)
        if not isinstance(items, list):
            continue
        for item in items:
            if not isinstance(item, dict):
                continue
            content = item.get("content")
            if isinstance(content, list):
                if _normalize_video_content_list(content, is_loopback):
                    mutated = True
    return mutated


# ---------------------------------------------------------------------------
# Windows CPU / RAM helpers (zero external deps)
# ---------------------------------------------------------------------------
class _MEMORYSTATUSEX(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_ulong),
        ("dwMemoryLoad", ctypes.c_ulong),
        ("ullTotalPhys", ctypes.c_ulonglong),
        ("ullAvailPhys", ctypes.c_ulonglong),
        ("ullTotalPageFile", ctypes.c_ulonglong),
        ("ullAvailPageFile", ctypes.c_ulonglong),
        ("ullTotalVirtual", ctypes.c_ulonglong),
        ("ullAvailVirtual", ctypes.c_ulonglong),
        ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
    ]


class _FILETIME(ctypes.Structure):
    _fields_ = [("dwLowDateTime", ctypes.c_uint32), ("dwHighDateTime", ctypes.c_uint32)]


def _ft_to_int(ft: _FILETIME) -> int:
    return (ft.dwHighDateTime << 32) | ft.dwLowDateTime


_K32 = None
if os.name == "nt":
    try:
        _K32 = ctypes.WinDLL("kernel32", use_last_error=True)
        _K32.GlobalMemoryStatusEx.argtypes = [ctypes.POINTER(_MEMORYSTATUSEX)]
        _K32.GlobalMemoryStatusEx.restype = ctypes.c_int
        _K32.GetSystemTimes.argtypes = [
            ctypes.POINTER(_FILETIME),
            ctypes.POINTER(_FILETIME),
            ctypes.POINTER(_FILETIME),
        ]
        _K32.GetSystemTimes.restype = ctypes.c_int
        _K32.CreateJobObjectW.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p]
        _K32.CreateJobObjectW.restype = ctypes.c_void_p
        _K32.SetInformationJobObject.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_uint32,
        ]
        _K32.SetInformationJobObject.restype = ctypes.c_int
        _K32.AssignProcessToJobObject.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        _K32.AssignProcessToJobObject.restype = ctypes.c_int
        _K32.CloseHandle.argtypes = [ctypes.c_void_p]
        _K32.CloseHandle.restype = ctypes.c_int
    except Exception:
        _K32 = None


def _get_ram_bytes() -> tuple[int, int]:
    if _K32 is None:
        return 0, 0
    try:
        st = _MEMORYSTATUSEX()
        st.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
        if _K32.GlobalMemoryStatusEx(ctypes.byref(st)):
            total = int(st.ullTotalPhys)
            used = max(0, total - int(st.ullAvailPhys))
            return used, total
    except Exception:
        pass
    return 0, 0


def _get_cpu_name() -> str:
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                            r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as k:
            val, _ = winreg.QueryValueEx(k, "ProcessorNameString")
            return str(val).strip()
    except Exception:
        return os.environ.get("PROCESSOR_IDENTIFIER", "CPU")


class _CpuSampler:
    def __init__(self) -> None:
        self._prev: tuple[int, int, int] | None = None

    def sample(self) -> float | None:
        if _K32 is None:
            return None
        try:
            idle, kernel, user = _FILETIME(), _FILETIME(), _FILETIME()
            if not _K32.GetSystemTimes(
                ctypes.byref(idle), ctypes.byref(kernel), ctypes.byref(user)
            ):
                return None
            cur = (_ft_to_int(idle), _ft_to_int(kernel), _ft_to_int(user))
            if self._prev is None:
                self._prev = cur
                return 0.0
            d_idle = cur[0] - self._prev[0]
            d_sys = (cur[1] - self._prev[1]) + (cur[2] - self._prev[2])
            self._prev = cur
            if d_sys <= 0:
                return 0.0
            return round(max(0.0, min(100.0, (1.0 - d_idle / d_sys) * 100.0)), 1)
        except Exception:
            return None


# ---------------------------------------------------------------------------
# Windows Job Object: guarantees child llama-server dies when cmd/python closes
# ---------------------------------------------------------------------------
class _JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
    _fields_ = [
        ("PerProcessUserTimeLimit", ctypes.c_int64),
        ("PerJobUserTimeLimit", ctypes.c_int64),
        ("LimitFlags", ctypes.c_uint32),
        ("MinimumWorkingSetSize", ctypes.c_size_t),
        ("MaximumWorkingSetSize", ctypes.c_size_t),
        ("ActiveProcessLimit", ctypes.c_uint32),
        ("Affinity", ctypes.c_size_t),
        ("PriorityClass", ctypes.c_uint32),
        ("SchedulingClass", ctypes.c_uint32),
    ]


class _IO_COUNTERS(ctypes.Structure):
    _fields_ = [(f"c{i}", ctypes.c_uint64) for i in range(6)]


class _JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
    _fields_ = [
        ("BasicLimitInformation", _JOBOBJECT_BASIC_LIMIT_INFORMATION),
        ("IoInfo", _IO_COUNTERS),
        ("ProcessMemoryLimit", ctypes.c_size_t),
        ("JobMemoryLimit", ctypes.c_size_t),
        ("PeakProcessMemoryUsed", ctypes.c_size_t),
        ("PeakJobMemoryUsed", ctypes.c_size_t),
    ]


def _create_kill_on_close_job() -> int | None:
    if _K32 is None:
        return None
    try:
        job = _K32.CreateJobObjectW(None, None)
        if not job:
            return None
        info = _JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
        info.BasicLimitInformation.LimitFlags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        ok = _K32.SetInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info))
        if not ok:
            _K32.CloseHandle(ctypes.c_void_p(job))
            return None
        return int(job)
    except Exception:
        return None


def _assign_to_job(job: int | None, proc: subprocess.Popen) -> None:
    if not job or _K32 is None:
        return
    try:
        _K32.AssignProcessToJobObject(ctypes.c_void_p(job), ctypes.c_void_p(int(proc._handle)))
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Log Ring Buffer (Basalt SSE compatible + persistent file log)
# ---------------------------------------------------------------------------
_IO_LOCK = threading.Lock()
_LOG_FP = None


def _open_log_file():
    global _LOG_FP
    if _LOG_FP is not None:
        return _LOG_FP
    try:
        _LOG_FP = open(LOG_FILE, "a", encoding="utf-8", errors="replace", buffering=1)
    except Exception:
        _LOG_FP = None
    return _LOG_FP


def _write_log_line(line: str) -> None:
    with _IO_LOCK:
        try:
            sys.stdout.write(line + "\n")
            sys.stdout.flush()
        except UnicodeEncodeError:
            try:
                enc = getattr(sys.stdout, "encoding", None) or "utf-8"
                sys.stdout.write(line.encode(enc, errors="replace").decode(enc, errors="replace") + "\n")
                sys.stdout.flush()
            except Exception:
                pass
        except Exception:
            pass
        fp = _open_log_file()
        if fp is not None:
            try:
                fp.write(line + "\n")
                fp.flush()
            except Exception:
                pass


class LogRing:
    def __init__(self, maxlen: int = LOG_MAX) -> None:
        self.instance_id = uuid.uuid4().hex[:12]
        self.lock = threading.Lock()
        self.lines: collections.deque[dict] = collections.deque(maxlen=maxlen)
        self.seq = 0
        self.clients = threading.Semaphore(16)

    def add(self, src: str, msg: str, lvl: str | None = None) -> None:
        msg = msg.rstrip("\r\n")
        if not msg:
            return
        if lvl is None:
            low = msg.lower()
            if "error" in low or "failed" in low or "fatal" in low:
                lvl = "err"
            elif "warn" in low or "throttle" in low:
                lvl = "warn"
            else:
                lvl = "info"
        now = time.time()
        with self.lock:
            self.seq += 1
            self.lines.append({
                "id": self.seq,
                "t": now,
                "src": src,
                "lvl": lvl,
                "msg": msg,
            })
        ts = time.strftime("%H:%M:%S", time.localtime(now))
        _write_log_line(f"[{ts}] [{src}] {msg}")

    def since(self, after: int, limit: int = 300) -> tuple[list[dict], int]:
        with self.lock:
            items = [x for x in self.lines if x["id"] > after]
            if len(items) > limit:
                items = items[-limit:]
            return items, self.seq

    def snapshot(self, after: int | None, limit: int, instance: str | None) -> dict:
        with self.lock:
            reset = instance is not None and instance != self.instance_id
            if reset or after is None:
                items = list(self.lines)[-limit:]
                dropped = False
            else:
                oldest = self.lines[0]["id"] if self.lines else self.seq + 1
                dropped = after > 0 and after < oldest - 1
                items = [x for x in self.lines if x["id"] > after][:limit]
            nxt = items[-1]["id"] if items else (self.seq if after is None or reset else after)
            return {
                "instance_id": self.instance_id,
                "reset": reset,
                "dropped": dropped,
                "lines": items,
                "next": nxt,
            }


# ---------------------------------------------------------------------------
# Request Monitor (Basalt /api/monitor compatible)
# ---------------------------------------------------------------------------
def _truncate(text: str) -> tuple[str, bool]:
    if len(text) > CHARS_LIMIT:
        return text[:CHARS_LIMIT], True
    return text, False


def _offered_tools(tools) -> list[dict]:
    out = []
    if not isinstance(tools, list):
        return out
    for t in tools[:128]:
        if not isinstance(t, dict):
            continue
        fn = t.get("function") if isinstance(t.get("function"), dict) else t
        name = fn.get("name") or t.get("type")
        if not name:
            continue
        schema = fn.get("parameters") or fn.get("input_schema") or {}
        props = schema.get("properties") if isinstance(schema, dict) else {}
        req = schema.get("required") if isinstance(schema, dict) else []
        req = req if isinstance(req, list) else []
        params = []
        if isinstance(props, dict):
            for k, spec in list(props.items())[:64]:
                spec = spec if isinstance(spec, dict) else {}
                params.append({
                    "name": str(k),
                    "type": str(spec.get("type") or ""),
                    "required": k in req,
                    "description": str(spec.get("description") or "")[:240],
                })
        out.append({
            "name": str(name),
            "description": str(fn.get("description") or "")[:240],
            "params": params,
        })
    return out


_SUMMARY_SKIP = frozenset(("input", "output", "reasoning", "response", "tools", "tool_calls"))


class RequestMonitor:
    def __init__(self, capacity: int = MONITOR_CAPACITY) -> None:
        self.capacity = capacity
        self.lock = threading.Lock()
        self.records: collections.deque[dict] = collections.deque(maxlen=capacity)

    def begin(self, path: str, req_obj: dict, model: str) -> dict:
        try:
            raw = json.dumps(_sanitize_for_monitor(req_obj), ensure_ascii=False, indent=2)
        except Exception:
            raw = str(req_obj)
        text, cut = _truncate(raw)
        fmt = req_obj.get("response_format")
        rec = {
            "id": uuid.uuid4().hex[:12],
            "path": path,
            "model": req_obj.get("model") or model,
            "started_at": time.time(),
            "finished_at": None,
            "state": "generating",
            "stream": bool(req_obj.get("stream")),
            "response_format": fmt.get("type") if isinstance(fmt, dict) else None,
            "input": text,
            "input_truncated": cut,
            "output": "",
            "output_truncated": False,
            "reasoning": "",
            "reasoning_truncated": False,
            "response": "",
            "response_truncated": False,
            "tools": _offered_tools(req_obj.get("tools")),
            "tool_calls": [],
            "tool_calls_truncated": False,
            "error": None,
            "http_status": None,
            "usage": {},
            "timings": {},
            "wallclock_s": None,
            "first_token_s": None,
            "_clock": time.perf_counter(),
            "_tc_map": {},
        }
        with self.lock:
            self.records.append(rec)
        return rec

    def append_delta(self, rec: dict, chunk: dict) -> tuple[int, bool]:
        got_first = False
        new_tok = 0
        with self.lock:
            choices = chunk.get("choices") or []
            if choices and isinstance(choices[0], dict):
                delta = choices[0].get("delta") or {}
                c = delta.get("content") or ""
                r = delta.get("reasoning_content") or delta.get("reasoning") or ""
                if c:
                    if rec["first_token_s"] is None:
                        rec["first_token_s"] = round(time.perf_counter() - rec["_clock"], 3)
                        got_first = True
                    if len(rec["output"]) < CHARS_LIMIT:
                        rec["output"] += c[: CHARS_LIMIT - len(rec["output"])]
                    else:
                        rec["output_truncated"] = True
                    new_tok = 1
                if r:
                    if rec["first_token_s"] is None:
                        rec["first_token_s"] = round(time.perf_counter() - rec["_clock"], 3)
                        got_first = True
                    if len(rec["reasoning"]) < CHARS_LIMIT:
                        rec["reasoning"] += r[: CHARS_LIMIT - len(rec["reasoning"])]
                    else:
                        rec["reasoning_truncated"] = True
                    new_tok = 1
                for part in delta.get("tool_calls") or []:
                    idx = part.get("index", 0)
                    fn = part.get("function") or {}
                    tc = rec["_tc_map"].get(idx)
                    if tc is None:
                        tc = {"id": part.get("id") or "", "name": fn.get("name") or "", "arguments": ""}
                        rec["_tc_map"][idx] = tc
                        rec["tool_calls"].append(tc)
                    if part.get("id"):
                        tc["id"] = part["id"]
                    if fn.get("name"):
                        tc["name"] = fn["name"]
                    arg = fn.get("arguments") or ""
                    if arg:
                        if rec["first_token_s"] is None:
                            rec["first_token_s"] = round(time.perf_counter() - rec["_clock"], 3)
                            got_first = True
                        if len(tc["arguments"]) < CHARS_LIMIT:
                            tc["arguments"] += arg[: CHARS_LIMIT - len(tc["arguments"])]
                        else:
                            rec["tool_calls_truncated"] = True
                        new_tok = 1
            elif isinstance(chunk.get("content"), str):
                c = chunk["content"]
                if c:
                    if rec["first_token_s"] is None:
                        rec["first_token_s"] = round(time.perf_counter() - rec["_clock"], 3)
                        got_first = True
                    if len(rec["output"]) < CHARS_LIMIT:
                        rec["output"] += c[: CHARS_LIMIT - len(rec["output"])]
                    new_tok = 1

            if isinstance(chunk.get("usage"), dict):
                rec["usage"] = dict(chunk["usage"])
            if isinstance(chunk.get("timings"), dict):
                rec["timings"] = dict(chunk["timings"])
        return new_tok, got_first

    def set_json_response(self, rec: dict, status: int, body_bytes: bytes) -> None:
        with self.lock:
            rec["http_status"] = status
            raw = body_bytes.decode("utf-8", errors="replace")
            rec["response"], rec["response_truncated"] = _truncate(raw)
            try:
                obj = json.loads(raw)
            except Exception:
                obj = None
            if isinstance(obj, dict):
                if status >= 400:
                    rec["state"] = "error"
                    err = obj.get("error")
                    rec["error"] = err if isinstance(err, dict) else {"message": str(err or raw[:300])}
                else:
                    if isinstance(obj.get("usage"), dict):
                        rec["usage"] = dict(obj["usage"])
                    if isinstance(obj.get("timings"), dict):
                        rec["timings"] = dict(obj["timings"])
                    choices = obj.get("choices") or []
                    if choices and isinstance(choices[0], dict):
                        msg = choices[0].get("message") or {}
                        if msg.get("content"):
                            rec["output"], rec["output_truncated"] = _truncate(str(msg["content"]))
                        rc = msg.get("reasoning_content") or msg.get("reasoning")
                        if rc:
                            rec["reasoning"], rec["reasoning_truncated"] = _truncate(str(rc))
                        for tc in msg.get("tool_calls") or []:
                            fn = tc.get("function") or {}
                            rec["tool_calls"].append({
                                "id": tc.get("id") or "",
                                "name": fn.get("name") or "",
                                "arguments": str(fn.get("arguments") or ""),
                            })
                    elif isinstance(obj.get("content"), str):
                        rec["output"], rec["output_truncated"] = _truncate(obj["content"])

    def finish(self, rec: dict, status: int = 200, error: str | None = None) -> dict:
        with self.lock:
            rec["finished_at"] = time.time()
            rec["wallclock_s"] = round(time.perf_counter() - rec["_clock"], 3)
            if error:
                rec["state"] = "error"
                rec["error"] = {"message": error}
                rec["http_status"] = status if status >= 400 else 502
            elif rec["state"] != "error":
                rec["state"] = "completed"
                if rec["http_status"] is None:
                    rec["http_status"] = status
            return self._clean(rec)

    @staticmethod
    def _clean(rec: dict, summary: bool = False) -> dict:
        out = {}
        for k, v in rec.items():
            if k.startswith("_"):
                continue
            if summary and k in _SUMMARY_SKIP:
                continue
            out[k] = v
        return out

    def list_payload(self) -> dict:
        with self.lock:
            recs = [self._clean(r, summary=True) for r in reversed(self.records)]
            in_flight = sum(1 for r in self.records if r["finished_at"] is None)
            return {"requests": recs, "capacity": self.capacity, "in_flight": in_flight}

    def get_record(self, rid: str) -> dict | None:
        with self.lock:
            for r in self.records:
                if r["id"] == rid:
                    return self._clean(r, summary=False)
        return None

    def clear(self) -> int:
        with self.lock:
            running = [r for r in self.records if r["finished_at"] is None]
            self.records.clear()
            self.records.extend(running)
            return len(running)


# ---------------------------------------------------------------------------
# Hardware Telemetry Sampler (nvidia-smi + Windows CPU/RAM)
# ---------------------------------------------------------------------------
class HardwareSampler:
    def __init__(self, get_live_rates) -> None:
        self.get_live_rates = get_live_rates
        self.lock = threading.Lock()
        self.stop_ev = threading.Event()
        self.cpu_sampler = _CpuSampler()
        self.static: dict = {
            "gpus": [],
            "cpu_name": _get_cpu_name(),
            "driver": "",
            "cuda": "",
        }
        self.now: dict = {"gpus": [], "cpu": 0.0, "ram_used": 0, "ram_total": 0}
        self.hist_tok_s: collections.deque[float] = collections.deque(maxlen=HISTORY_LEN)
        self.hist_prefill: collections.deque[float] = collections.deque(maxlen=HISTORY_LEN)
        self.hist_gpu: dict[int, dict[str, collections.deque]] = {}
        self._init_cuda_version()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def _init_cuda_version(self) -> None:
        try:
            out = subprocess.check_output(
                ["nvidia-smi"], stderr=subprocess.DEVNULL, text=True, timeout=3,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            m = re.search(r"CUDA Version:\s*([0-9.]+)", out)
            if m:
                self.static["cuda"] = m.group(1)
        except Exception:
            pass

    def start(self) -> None:
        self._sample_once()
        self._thread.start()

    def stop(self) -> None:
        self.stop_ev.set()

    def _query_gpus(self) -> list[dict]:
        fields = [
            "index", "name", "driver_version", "utilization.gpu", "temperature.gpu",
            "power.draw", "power.limit", "memory.used", "memory.total",
            "clocks.sm", "clocks.mem", "pcie.link.gen.current", "pcie.link.width.current",
        ]
        try:
            out = subprocess.check_output(
                ["nvidia-smi", f"--query-gpu={','.join(fields)}", "--format=csv,noheader,nounits"],
                stderr=subprocess.DEVNULL, text=True, timeout=3,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except Exception:
            return []

        def fnum(s: str) -> float | None:
            s = s.strip()
            if not s or s.upper() in ("N/A", "[N/A]", "[NOT SUPPORTED]"):
                return None
            try:
                return float(s)
            except ValueError:
                return None

        gpus = []
        static_gpus = []
        driver = ""
        for line in out.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < len(fields):
                continue
            idx = int(fnum(parts[0]) or 0)
            name = parts[1]
            driver = parts[2] or driver
            mem_used_mib = fnum(parts[7])
            mem_total_mib = fnum(parts[8])
            gpus.append({
                "index": idx,
                "util": fnum(parts[3]),
                "temp": fnum(parts[4]),
                "power": fnum(parts[5]),
                "power_limit": fnum(parts[6]),
                "mem_used": int(mem_used_mib * 1024 * 1024) if mem_used_mib is not None else 0,
                "mem_total": int(mem_total_mib * 1024 * 1024) if mem_total_mib is not None else 0,
                "sm_clock": fnum(parts[9]),
                "mem_clock": fnum(parts[10]),
                "pcie_gen": int(fnum(parts[11]) or 0) or None,
                "pcie_width": int(fnum(parts[12]) or 0) or None,
            })
            static_gpus.append({"index": idx, "name": name})
        if static_gpus:
            self.static["gpus"] = static_gpus
        if driver:
            self.static["driver"] = driver
        return gpus

    def _sample_once(self) -> None:
        gpus = self._query_gpus()
        cpu = self.cpu_sampler.sample()
        ram_used, ram_total = _get_ram_bytes()
        dec_rate, pre_rate = self.get_live_rates()
        with self.lock:
            self.now = {
                "gpus": gpus,
                "cpu": cpu,
                "ram_used": ram_used,
                "ram_total": ram_total,
            }
            self.hist_tok_s.append(round(dec_rate, 1) if dec_rate else 0.0)
            self.hist_prefill.append(round(pre_rate, 1) if pre_rate else 0.0)
            for g in gpus:
                h = self.hist_gpu.setdefault(g["index"], {
                    "util": collections.deque(maxlen=HISTORY_LEN),
                    "power": collections.deque(maxlen=HISTORY_LEN),
                    "temp": collections.deque(maxlen=HISTORY_LEN),
                })
                h["util"].append(g["util"])
                h["power"].append(g["power"])
                h["temp"].append(g["temp"])

    def _loop(self) -> None:
        while not self.stop_ev.wait(1.0):
            self._sample_once()

    def snapshot(self) -> tuple[dict, dict, dict]:
        with self.lock:
            hw = dict(self.now)
            st = dict(self.static)
            hist = {
                "tok_s": list(self.hist_tok_s),
                "prefill_tok_s_mean": list(self.hist_prefill),
                "gpus": [
                    {
                        "index": idx,
                        "util": list(h["util"]),
                        "power": list(h["power"]),
                        "temp": list(h["temp"]),
                    }
                    for idx, h in sorted(self.hist_gpu.items())
                ],
            }
            return hw, st, hist


# ---------------------------------------------------------------------------
# Engine Controller & State Coordinator
# ---------------------------------------------------------------------------
class AmpereTurboService:
    def __init__(self, cfg: dict, backend_host: str, backend_port: int, attach_url: str | None = None) -> None:
        self.cfg = cfg
        self.backend_host = backend_host
        self.backend_port = backend_port
        self.attach_url = attach_url.rstrip("/") if attach_url else None
        self.started_at = int(time.time())
        self.logs = LogRing()
        self.monitor = RequestMonitor()
        self.lock = threading.Lock()
        self.state_cv = threading.Condition()

        self.models_cfg: list[dict] = list(cfg.get("models") or [])
        self.model_map: dict[str, dict] = {m["id"]: m for m in self.models_cfg}
        self.current_model_id: str = cfg.get("default_model") or (self.models_cfg[0]["id"] if self.models_cfg else "")
        self.model_status: dict[str, dict] = {
            m["id"]: {"value": "unloaded"} for m in self.models_cfg
        }
        self.proc: subprocess.Popen | None = None
        self.backend_ready = False
        self.loading = False
        self.load_percent: int | None = None
        self.asleep = False
        self.props_cache: dict = {}
        self.last_slots: list[dict] = []

        self.active_reqs: dict[str, dict] = {}
        self.recent_requests: collections.deque[dict] = collections.deque(maxlen=24)
        self.best: dict = {}
        self.totals = self._load_totals()
        self.last_draft_stats: dict = {"accepted": None, "offered": None, "draft_len": None}

        self.hw = HardwareSampler(self._live_rates)
        self.hw.start()

        self._poll_stop = threading.Event()
        self._poll_thread = threading.Thread(target=self._poll_backend_loop, daemon=True)
        self._poll_thread.start()

    def _load_totals(self) -> dict:
        base = {
            "since": self.started_at,
            "requests": 0,
            "prompt": 0,
            "reused": 0,
            "written": 0,
            "prompt_ms": 0.0,
            "decode_ms": 0.0,
            "cost_usd": 0.0,
            "cost_input_per_million": 0.0,
            "cost_output_per_million": 0.0,
            "cost_cache_write_per_million": 0.0,
            "cost_cache_hit_per_million": 0.0,
        }
        try:
            if TOTALS_FILE.exists():
                data = json.loads(TOTALS_FILE.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    base.update(data)
        except Exception:
            pass
        return base

    def _save_totals(self) -> None:
        try:
            TOTALS_FILE.write_text(json.dumps(self.totals, indent=2), encoding="utf-8")
        except Exception:
            pass

    def _recalc_cost(self) -> None:
        t = self.totals
        ci = float(t.get("cost_input_per_million") or 0)
        co = float(t.get("cost_output_per_million") or 0)
        ch = float(t.get("cost_cache_hit_per_million") or ci)
        new_p = max(0, (t.get("prompt") or 0) - (t.get("reused") or 0))
        reused = max(0, t.get("reused") or 0)
        written = max(0, t.get("written") or 0)
        t["cost_usd"] = round((new_p * ci + reused * ch + written * co) / 1_000_000.0, 6)

    def update_pricing(self, body: dict) -> dict:
        with self.lock:
            for k in ("cost_input_per_million", "cost_output_per_million",
                      "cost_cache_write_per_million", "cost_cache_hit_per_million"):
                if k in body and body[k] is not None:
                    self.totals[k] = float(body[k])
            if body.get("reset"):
                self.totals.update(since=int(time.time()), requests=0, prompt=0,
                                   reused=0, written=0, prompt_ms=0.0, decode_ms=0.0)
            self._recalc_cost()
            self._save_totals()
            return dict(self.totals)

    def _notify(self) -> None:
        with self.state_cv:
            self.state_cv.notify_all()

    def _backend_base(self) -> str:
        if self.attach_url:
            return self.attach_url
        return f"{_SCHEME}://{self.backend_host}:{self.backend_port}"

    def _ffmpeg_dir_for(self, m: dict) -> str | None:
        return _detect_ffmpeg_dir(m.get("video_ffmpeg_dir") or self.cfg.get("video_ffmpeg_dir"))

    def _has_video(self, m: dict, has_vis: bool) -> bool:
        if not has_vis or not bool(m.get("video", True)):
            return False
        mid = m.get("id")
        if mid and mid == self.current_model_id and self.props_cache:
            mods = self.props_cache.get("modalities")
            if isinstance(mods, dict) and isinstance(mods.get("video"), bool):
                return mods["video"]
        return bool(self._ffmpeg_dir_for(m))

    @staticmethod
    def _estimate_prompt_tokens(req_obj: dict, image_max_tokens: int = 4096, video_max_tokens: int = 8192) -> int:
        chars = 0
        images = 0
        videos = 0
        for msg in req_obj.get("messages") or []:
            if not isinstance(msg, dict):
                continue
            content = msg.get("content")
            if isinstance(content, str):
                chars += len(content)
            elif isinstance(content, list):
                for part in content:
                    if not isinstance(part, dict):
                        continue
                    ptype = part.get("type")
                    if ptype in ("image_url", "input_image", "image"):
                        images += 1
                    elif ptype in ("video_url", "input_video", "video"):
                        videos += 1
                    else:
                        txt = part.get("text")
                        if isinstance(txt, str):
                            chars += len(txt)
            if msg.get("tool_calls"):
                try:
                    chars += len(json.dumps(msg["tool_calls"], ensure_ascii=False))
                except Exception:
                    pass
        if req_obj.get("tools"):
            try:
                chars += len(json.dumps(req_obj["tools"], ensure_ascii=False))
            except Exception:
                pass
        return max(16, (chars // 3) + images * image_max_tokens + videos * video_max_tokens + 64)

    def apply_dynamic_reasoning_budget(self, req_obj: dict) -> bool:
        """Amperite-style dynamic reasoning budget (answer_room='auto', fit_max_tokens) up to full context."""
        m = self.model_map.get(self.current_model_id) or {}
        ctx_limit = int(m.get("context", 262144))
        img_toks = int(m.get("image_max_tokens", 4096))
        vid_toks = int(m.get("video_max_tokens", 8192))
        answer_room = m.get("answer_room", "auto")
        fit_max = bool(m.get("fit_max_tokens", True))
        cfg_rb = m.get("reasoning_budget", "auto")

        prompt_est = self._estimate_prompt_tokens(req_obj, img_toks, vid_toks)
        remaining = max(64, ctx_limit - prompt_est)
        mutated = False

        max_key = None
        req_max = None
        for k in ("max_completion_tokens", "max_tokens"):
            v = req_obj.get(k)
            if isinstance(v, int) and not isinstance(v, bool) and v > 0:
                max_key = k
                req_max = v
                break

        if fit_max and max_key is not None and req_max > remaining:
            req_obj[max_key] = remaining
            req_max = remaining
            mutated = True

        max_new = min(req_max, remaining) if req_max is not None else remaining

        # Respect explicit per-request reasoning budget or opt-out
        thinking = req_obj.get("thinking")
        explicit = any(req_obj.get(k) is not None for k in ("reasoning_budget_tokens", "thinking_budget_tokens", "reasoning_budget")) \
            or (isinstance(thinking, dict) and thinking.get("budget_tokens") is not None) \
            or str(req_obj.get("reasoning_effort") or "").lower() == "none"
        if explicit:
            return mutated

        # Amperite answer_room reserve formula: max(512, cap // 4) capped at cap // 2
        if answer_room == "auto":
            reserve = 0 if max_new < 32 else min(max(512, max_new // 4), max_new // 2)
        elif isinstance(answer_room, int) and answer_room > 0:
            reserve = min(answer_room, max(0, max_new - 1))
        else:
            reserve = 0

        wrap_cost = 16
        if reserve > 0:
            room = max_new - reserve
            if room > wrap_cost:
                room -= wrap_cost
            budget = max(1, room)
        else:
            budget = max_new

        if isinstance(cfg_rb, int) and not isinstance(cfg_rb, bool) and cfg_rb > 0:
            budget = min(budget, cfg_rb)

        req_obj["reasoning_budget_tokens"] = int(budget)
        req_obj.setdefault(
            "reasoning_budget_message",
            str(m.get("reasoning_budget_message") or "I have enough information; answer now."),
        )
        self.logs.add(
            "srv",
            f"Dynamic reasoning budget: {budget} tok (cap={max_new}, prompt~={prompt_est}, answer_room={answer_room})",
        )
        return True

    def _resolve_llama_bin(self) -> Path:
        raw = self.cfg.get("llama_bin") or "llama.cpp/build-z7/bin/llama-server.exe"
        p = Path(raw)
        if not p.is_absolute():
            p = ROOT / p
        if p.exists():
            return p
        for cand in [
            ROOT / "llama.cpp/build-z7/bin/llama-server.exe",
            ROOT / "llama.cpp/build/bin/Release/llama-server.exe",
            ROOT / "llama.cpp/build/bin/llama-server.exe",
        ]:
            if cand.exists():
                return cand
        return p

    def load_model(self, model_id: str) -> None:
        if self.attach_url:
            self.logs.add("srv", f"Attached mode ({self.attach_url}): skipping local spawn")
            return
        m = self.model_map.get(model_id)
        if not m:
            raise ValueError(f"Unknown model: {model_id}")
        llama_bin = self._resolve_llama_bin()
        if not llama_bin.exists():
            raise FileNotFoundError(f"llama-server.exe not found: {llama_bin}")
        if not Path(m["model_file"]).exists():
            raise FileNotFoundError(f"Model file not found: {m['model_file']}")

        self.unload_model()

        with self.lock:
            self.current_model_id = model_id
            for mid in self.model_status:
                self.model_status[mid] = {"value": "loading" if mid == model_id else "unloaded"}
            self.loading = True
            self.load_percent = 5
            self.backend_ready = False
            self.asleep = False
            self.props_cache = {}
        self._notify()

        env = os.environ.copy()
        cuda_path = env.get("CUDA_PATH", "")
        if cuda_path:
            for sub in ("bin\\x64", "bin"):
                cdir = os.path.join(cuda_path, sub)
                if os.path.isdir(cdir):
                    env["PATH"] = cdir + os.pathsep + env.get("PATH", "")
        env["SPEC_TREE_N"] = str(m.get("spec_tree_n", 32))
        env["SPEC_TREE_GROW"] = str(m.get("spec_tree_grow", "0.01,0.25,0.5"))
        env["GGML_CUDA_U4_PREFETCH"] = str(m.get("u4_prefetch", 2048))
        env["AMPERE_PREFILL_BITS"] = str(m.get("prefill_bits", 4))
        env["AMPERE_PREFILL_MIN_N"] = str(m.get("prefill_min_n", 64))

        cmd = [
            str(llama_bin),
            "-m", str(m["model_file"]),
            "-ngl", "999", "-fa", "on", "-np", "1",
            "-c", str(m.get("context", 262144)),
            "-b", str(m.get("batch", 2048)),
            "-ub", str(m.get("ubatch", 1024)),
            "-ctk", str(m.get("kv", "q8_0")),
            "-ctv", str(m.get("kv", "q8_0")),
            "-n", "-1", "--no-context-shift", "--ctx-checkpoints", "32", "--cache-idle-slots",
            "--metrics", "--slots",
            "--jinja",
            "--temp", str(m.get("temp", 1.0)),
            "--top-p", str(m.get("top_p", 0.95)),
            "--top-k", str(m.get("top_k", 64)),
            "--alias", str(m["id"]),
            "--host", self.backend_host,
            "--port", str(self.backend_port),
        ]
        if m.get("min_p") is not None:
            cmd += ["--min-p", str(m["min_p"])]
        if m.get("presence_penalty") is not None:
            cmd += ["--presence-penalty", str(m["presence_penalty"])]
        if m.get("draft_file") and Path(m["draft_file"]).exists():
            cmd += [
                "--model-draft", str(m["draft_file"]),
                "-ngld", "999",
                "--spec-type", "draft-dflash",
                "--spec-draft-n-max", "15",
            ]
        video_flag = "off"
        if m.get("mmproj_file") and Path(m["mmproj_file"]).exists():
            cmd += [
                "--mmproj", str(m["mmproj_file"]),
                "--image-max-tokens", str(m.get("image_max_tokens", 4096)),
            ]
            if m.get("video", True):
                cmd += ["--video-fps", str(m.get("video_fps", 2.0))]
                if m.get("video_timestamp_interval") is not None:
                    cmd += ["--video-timestamp-interval", str(m["video_timestamp_interval"])]
                ffdir = self._ffmpeg_dir_for(m)
                if ffdir:
                    cmd += ["--video-ffmpeg-dir", ffdir]
                    video_flag = "on"
            media_path = m.get("media_path") or self.cfg.get("media_path")
            if media_path:
                cmd += ["--media-path", str(media_path)]
            if m.get("media_allow_private_urls") or self.cfg.get("media_allow_private_urls"):
                cmd += ["--media-allow-private-urls"]
        lora_raw = m.get("lora_file")
        lora_name = ""
        if lora_raw:
            lora_p = Path(lora_raw)
            if not lora_p.is_absolute():
                lora_p = ROOT / lora_p
            if lora_p.exists():
                cmd += ["--lora", str(lora_p)]
                lora_name = f", lora={lora_p.name}"
        rb = m.get("reasoning_budget", "auto")
        rb_cli = -1 if rb in (None, "auto", "") else int(rb)
        cmd += [
            "--reasoning-budget", str(rb_cli),
            "--reasoning-budget-message", str(m.get("reasoning_budget_message") or "I have enough information; answer now."),
        ]

        if not hasattr(self, "_job_handle"):
            self._job_handle = _create_kill_on_close_job()
        self.logs.add("srv", f"Starting llama-server for {model_id} (W4A{env['AMPERE_PREFILL_BITS']}, ctx={m.get('context')}, kv={m.get('kv')}, video={video_flag}{lora_name})")
        proc = subprocess.Popen(
            cmd,
            cwd=str(ROOT),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        _assign_to_job(self._job_handle, proc)
        with self.lock:
            self.proc = proc
        threading.Thread(target=self._read_proc_output, args=(proc, model_id), daemon=True).start()

    def unload_model(self) -> None:
        if self.attach_url:
            return
        with self.lock:
            proc = self.proc
            self.proc = None
            self.backend_ready = False
            self.loading = False
            self.load_percent = None
            for mid in self.model_status:
                self.model_status[mid] = {"value": "unloaded"}
        if proc is not None and proc.poll() is None:
            self.logs.add("srv", "Stopping llama-server...")
            try:
                proc.terminate()
                proc.wait(timeout=5)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
        self._notify()

    def _read_proc_output(self, proc: subprocess.Popen, model_id: str) -> None:
        assert proc.stdout is not None
        for line in proc.stdout:
            s = line.rstrip("\r\n")
            if not s:
                continue
            self.logs.add("eng", s)
            if self.loading:
                if "loading model" in s.lower():
                    self.load_percent = 25
                elif "kv buffer" in s.lower() or "offloaded" in s.lower():
                    self.load_percent = 65
                elif "server is listening" in s.lower() or "starting the main loop" in s.lower():
                    self.load_percent = 100
            m_acc = re.search(r"drafted\s*=\s*(\d+).*?accepted\s*=\s*(\d+)", s, re.I)
            if m_acc:
                offered, accepted = int(m_acc.group(1)), int(m_acc.group(2))
                with self.lock:
                    self.last_draft_stats["offered"] = offered
                    self.last_draft_stats["accepted"] = accepted
        rc = proc.wait()
        with self.lock:
            if self.proc is proc:
                self.proc = None
                self.backend_ready = False
                self.loading = False
                self.load_percent = None
                if rc != 0:
                    self.model_status[model_id] = {"value": "failed", "error": f"llama-server exited with code {rc}"}
                    self.logs.add("srv", f"llama-server exited unexpectedly (code {rc})", "err")
                else:
                    self.model_status[model_id] = {"value": "unloaded"}
        self._notify()

    def _poll_backend_loop(self) -> None:
        while not self._poll_stop.wait(1.0):
            ready = False
            try:
                with urllib.request.urlopen(f"{self._backend_base()}/health", timeout=1.5) as r:
                    if r.status == 200:
                        data = json.loads(r.read().decode("utf-8", errors="replace"))
                        ready = data.get("status") in ("ok", "no slot available")
            except Exception:
                ready = False

            was_ready = self.backend_ready
            if ready and not was_ready:
                props = {}
                try:
                    with urllib.request.urlopen(f"{self._backend_base()}/props", timeout=2.0) as r:
                        if r.status == 200:
                            props = json.loads(r.read().decode("utf-8", errors="replace"))
                except Exception:
                    pass
                with self.lock:
                    self.backend_ready = True
                    self.loading = False
                    self.load_percent = None
                    self.props_cache = props
                    if self.current_model_id in self.model_status:
                        self.model_status[self.current_model_id] = {"value": "loaded"}
                self.logs.add("srv", f"Engine ready: {self.current_model_id}")
                self._notify()
            elif not ready and was_ready and self.attach_url:
                with self.lock:
                    self.backend_ready = False
                    if self.current_model_id in self.model_status:
                        self.model_status[self.current_model_id] = {"value": "unloaded"}
                self._notify()

            if ready:
                try:
                    with urllib.request.urlopen(f"{self._backend_base()}/slots", timeout=1.5) as r:
                        if r.status == 200:
                            slots = json.loads(r.read().decode("utf-8", errors="replace"))
                            if isinstance(slots, list):
                                with self.lock:
                                    self.last_slots = slots
                except Exception:
                    pass

    def req_start(self, rid: str, path: str, model: str, max_tokens: int | None) -> None:
        with self.lock:
            self.active_reqs[rid] = {
                "id": rid,
                "path": path,
                "api": "anthropic" if "/messages" in path else "openai",
                "model": model,
                "started": time.time(),
                "clock": time.perf_counter(),
                "first_token": None,
                "generated": 0,
                "max_tokens": max_tokens,
                "prompt_tokens": 0,
                "reused": 0,
                "samples": collections.deque(maxlen=512),
            }
        self._notify()

    def req_token(self, rid: str, n: int = 1) -> None:
        now = time.time()
        with self.lock:
            st = self.active_reqs.get(rid)
            if not st:
                return
            if st["first_token"] is None:
                st["first_token"] = now
            st["generated"] += n
            st["samples"].append((now, st["generated"]))

    def req_end(self, rid: str, rec: dict) -> None:
        with self.lock:
            st = self.active_reqs.pop(rid, None)
            usage = rec.get("usage") or {}
            timings = rec.get("timings") or {}

            prompt_n = int(timings.get("prompt_n") or 0)
            cache_n = int(timings.get("cache_n") or 0)
            prompt_tokens = int(usage.get("prompt_tokens") or (prompt_n + cache_n) or 0)
            reused = cache_n or int((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
            output_tokens = int(usage.get("completion_tokens") or timings.get("predicted_n") or (st["generated"] if st else 0))

            prompt_ms = float(timings.get("prompt_ms") or 0.0)
            decode_ms = float(timings.get("predicted_ms") or 0.0)
            decode_tok_s = timings.get("predicted_per_second")
            if decode_tok_s is None and decode_ms > 0 and output_tokens > 0:
                decode_tok_s = round(output_tokens / (decode_ms / 1000.0), 1)
            elif decode_tok_s is None and st and st["first_token"] and output_tokens >= 4:
                span = max(0.05, time.time() - st["first_token"])
                decode_tok_s = round(output_tokens / span, 1)
                decode_ms = span * 1000.0
            elif isinstance(decode_tok_s, (int, float)):
                decode_tok_s = round(float(decode_tok_s), 1)

            ttft_s = rec.get("first_token_s")
            if ttft_s is None and prompt_ms > 0:
                ttft_s = round(prompt_ms / 1000.0, 2)

            draft_offered = timings.get("draft_n") or self.last_draft_stats.get("offered")
            draft_accepted = timings.get("draft_n_accepted") or self.last_draft_stats.get("accepted")

            entry = {
                "id": rec["id"],
                "time": rec.get("started_at") or time.time(),
                "path": rec.get("path"),
                "api": "anthropic" if "/messages" in str(rec.get("path")) else "openai",
                "model": rec.get("model") or self.current_model_id,
                "slot": 0,
                "prompt_tokens": prompt_tokens,
                "reused": reused,
                "output_tokens": output_tokens,
                "prompt_ms": round(prompt_ms, 1) if prompt_ms else None,
                "decode_ms": round(decode_ms, 1) if decode_ms else None,
                "duration_s": rec.get("wallclock_s"),
                "ttft_s": ttft_s,
                "decode_tok_s": decode_tok_s,
                "draft_len": None,
                "drafts_offered": draft_offered,
                "drafts_accepted": draft_accepted,
            }
            if rec.get("state") == "completed":
                self.recent_requests.appendleft(entry)
                self.totals["requests"] += 1
                self.totals["prompt"] += prompt_tokens
                self.totals["reused"] += reused
                self.totals["written"] += output_tokens
                self.totals["prompt_ms"] += prompt_ms
                self.totals["decode_ms"] += decode_ms
                self._recalc_cost()
                self._save_totals()

                if output_tokens >= BEST_MIN_OUT and decode_tok_s:
                    if decode_tok_s > self.best.get("decode", {}).get("tok_s", 0):
                        self.best["decode"] = {
                            "tok_s": decode_tok_s,
                            "id": entry["id"],
                            "time": entry["time"],
                            "output_tokens": output_tokens,
                        }
                new_read = max(0, prompt_tokens - reused)
                if new_read >= BEST_MIN_READ and prompt_ms > 0:
                    prate = round(new_read / (prompt_ms / 1000.0), 1)
                    if prate < 200000 and prate > self.best.get("prefill", {}).get("tok_s", 0):
                        self.best["prefill"] = {
                            "tok_s": prate,
                            "id": entry["id"],
                            "time": entry["time"],
                            "read_tokens": new_read,
                        }
        rate_s = f"{decode_tok_s:.1f} tok/s" if decode_tok_s else "-"
        self.logs.add("api", f"{entry['path']} {rec.get('http_status', 200)} · in={prompt_tokens} (cached={reused}) out={output_tokens} · {rate_s}")
        self._notify()

    def _live_rates(self) -> tuple[float, float]:
        now = time.time()
        with self.lock:
            dec = 0.0
            for st in self.active_reqs.values():
                if st["first_token"] is None:
                    continue
                samp = st["samples"]
                if len(samp) >= 2:
                    newest = samp[-1]
                    oldest = next(((t, g) for t, g in samp if now - t <= 2.0), samp[0])
                    dt = newest[0] - oldest[0]
                    if dt >= 0.2:
                        dec += max(0.0, (newest[1] - oldest[1]) / dt)
                        continue
                dt = max(0.25, now - st["first_token"])
                dec += st["generated"] / dt
            return dec, 0.0

    def models_list(self) -> list[dict]:
        out = []
        with self.lock:
            for m in self.models_cfg:
                mid = m["id"]
                st = dict(self.model_status.get(mid, {"value": "unloaded"}))
                p = Path(m["model_file"])
                sz = p.stat().st_size if p.exists() else 0
                has_vis = bool(m.get("mmproj_file") and Path(m["mmproj_file"]).exists())
                has_vid = self._has_video(m, has_vis)
                input_modalities = ["text"] + (["image"] if has_vis else []) + (["video"] if has_vid else [])
                out.append({
                    "id": mid,
                    "object": "model",
                    "created": self.started_at,
                    "owned_by": "ampere-turbo",
                    "status": st,
                    "asleep": self.asleep if mid == self.current_model_id else False,
                    "context_length": int(m.get("context", 262144)),
                    "n_ctx": int(m.get("context", 262144)),
                    "modalities": {"vision": has_vis, "video": has_vid},
                    "architecture": {"input_modalities": input_modalities},
                    "basalt": {"vision": has_vis, "video": has_vid},
                    "size_bytes": sz,
                    "gpus": 1,
                })
        return out

    def state_snapshot(self) -> dict:
        hw, hw_static, hist = self.hw.snapshot()
        dec_rate, pre_rate = self._live_rates()
        with self.lock:
            cur_cfg = self.model_map.get(self.current_model_id, {})
            n_ctx = int(cur_cfg.get("context", 262144))
            active = list(self.active_reqs.values())
            busy = len(active) > 0
            if self.loading:
                state = "loading"
            elif busy and all(a["first_token"] is None for a in active):
                state = "reading"
            elif busy:
                state = "generating"
            elif not self.backend_ready:
                state = "unloaded"
            elif self.asleep:
                state = "asleep"
            else:
                state = "idle"

            st0 = active[-1] if active else None
            ls = self.last_slots[0] if self.last_slots else {}
            ctx_used = int(ls.get("n_past") or 0)
            if st0:
                ctx_used = max(ctx_used, (st0.get("prompt_tokens") or 0) + (st0.get("generated") or 0))

            slot_row = {
                "id": 0,
                "n_ctx": int(ls.get("n_ctx") or n_ctx),
                "is_processing": bool(busy or ls.get("is_processing")),
                "state": "decoding" if (st0 and st0["first_token"]) else ("prefill" if busy else "idle"),
                "api": st0["api"] if st0 else None,
                "model": self.current_model_id if self.backend_ready else None,
                "tok_s": round(dec_rate, 1) if state == "generating" else 0.0,
                "generated": st0["generated"] if st0 else 0,
                "max_tokens": st0["max_tokens"] if st0 else None,
                "prompt_tokens": st0["prompt_tokens"] if st0 else 0,
                "prefill_done": 0,
                "ctx_used": ctx_used,
                "reused": st0["reused"] if st0 else None,
                "ttft_s": round(st0["first_token"] - st0["started"], 2) if (st0 and st0["first_token"]) else None,
                "draft_len": None,
                "drafts_offered": self.last_draft_stats.get("offered"),
                "drafts_accepted": self.last_draft_stats.get("accepted"),
                "started": st0["started"] if st0 else None,
                "path": st0["path"] if st0 else None,
                "prompt_ms": None,
                "accept_pos": None,
                "accept_hist": None,
                "hit": None,
            }

            live = {
                "state": state,
                "prompt_tokens": st0["prompt_tokens"] if st0 else None,
                "generated": st0["generated"] if st0 else None,
                "elapsed_s": round(time.time() - st0["started"], 1) if st0 else None,
                "tok_s": round(dec_rate, 1) if state == "generating" else None,
                "prefill_tok_s_mean": round(pre_rate, 1) if state == "reading" and pre_rate > 0 else None,
                "load": {"kind": "weights", "percent": self.load_percent} if self.loading else None,
                "queued": max(0, len(active) - 1),
                "slots": {"total": 1, "active": 1 if busy else 0, "queue_depth": max(0, len(active) - 1)},
                "queue": [],
                "kv": {"used_tokens": ctx_used, "capacity_tokens": n_ctx},
                "preempted": None,
            }

            model_path = Path(cur_cfg["model_file"]) if cur_cfg.get("model_file") else None
            size_bytes = model_path.stat().st_size if (model_path and model_path.exists()) else 0
            experts_map = None
            if self.backend_ready and size_bytes > 0:
                experts_map = {
                    "kind": "weights",
                    "total": size_bytes,
                    "tier": [0] * 576,
                    "rate": [0.0] * 576,
                }

            engine = {
                "model": self.current_model_id if (self.backend_ready or self.loading) else "",
                "max_context": n_ctx,
                "version": f"W4A{cur_cfg.get('prefill_bits', 4)} · {ENGINE_VERSION}",
                "commit": ENGINE_COMMIT,
                "kv_type": cur_cfg.get("kv", "q8_0"),
                "gpu_weight_bytes": size_bytes if self.backend_ready else 0,
                "host_weight_bytes": 0,
                "spill": None,
                "expert_total": None,
            }

            reqs = list(self.recent_requests)[:12]
            best = {k: dict(v) for k, v in self.best.items()}
            totals = dict(self.totals)

        return {
            "started": self.started_at,
            "engine": engine,
            "models": self.models_list(),
            "live": live,
            "slots": [slot_row] if self.backend_ready else [],
            "requests": reqs,
            "best": best,
            "totals": totals,
            "conversation": {},
            "experts_map": experts_map,
            "gaps": None,
            "hardware": hw,
            "hardware_static": hw_static,
            "history": hist,
            "swap": None,
        }

    def shutdown(self) -> None:
        self._poll_stop.set()
        self.hw.stop()
        self.unload_model()


# ---------------------------------------------------------------------------
# HTTP Request Handler
# ---------------------------------------------------------------------------
def make_handler(svc: AmpereTurboService):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        timeout = 30

        def log_message(self, fmt: str, *args) -> None:
            pass

        def _cors(self) -> None:
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS, DELETE")
            self.send_header("Access-Control-Allow-Headers", "Authorization, Content-Type")

        def _json(self, code: int, obj) -> None:
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self._cors()
            self.end_headers()
            self.wfile.write(body)

        def _serve_file(self, path: Path) -> None:
            if not path.exists() or not path.is_file():
                self._json(404, {"error": {"message": "Not found"}})
                return
            try:
                path.resolve().relative_to(WEB_DIR.resolve())
            except ValueError:
                self._json(403, {"error": {"message": "Forbidden"}})
                return
            data = path.read_bytes()
            ctype, _ = mimetypes.guess_type(str(path))
            self.send_response(200)
            self.send_header("Content-Type", ctype or "application/octet-stream")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-cache" if path.suffix in (".html", ".js", ".css") else "public, max-age=3600")
            self.end_headers()
            self.wfile.write(data)

        def _read_body(self) -> bytes:
            length = int(self.headers.get("Content-Length") or "0")
            return self.rfile.read(length) if length > 0 else b""

        def do_OPTIONS(self) -> None:
            self.send_response(204)
            self.send_header("Content-Length", "0")
            self._cors()
            self.end_headers()

        def do_GET(self) -> None:
            parsed = urlsplit(self.path)
            path = parsed.path

            if path in ("/", "/index.html", "/api-monitor", "/api-monitor/"):
                return self._serve_file(WEB_DIR / "index.html")
            if path.startswith("/web/"):
                return self._serve_file(WEB_DIR / unquote(path[5:]))
            if path.startswith("/fonts/"):
                return self._serve_file(WEB_DIR / "fonts" / unquote(path[7:]))

            if path in ("/health", "/api/health"):
                return self._json(200, {
                    "status": "ok" if svc.backend_ready else ("loading" if svc.loading else "idle"),
                    "service": "ampere-turbo",
                    "model": svc.current_model_id,
                    "loaded": svc.backend_ready,
                    "loading": svc.loading,
                    "percent": svc.load_percent,
                    "api_key": False,
                })

            if path == "/api/state/stream":
                return self._stream_state()
            if path == "/api/logs/stream":
                return self._stream_logs(parsed.query)
            if path == "/api/logs":
                q = parse_qs(parsed.query)
                after = int(q.get("after", ["0"])[0])
                limit = min(500, max(1, int(q.get("limit", ["300"])[0])))
                lines, last = svc.logs.since(after, limit)
                return self._json(200, {"lines": lines, "last": last})
            if path == "/api/monitor":
                q = parse_qs(parsed.query)
                if "id" in q:
                    rec = svc.monitor.get_record(q["id"][0])
                    if rec is None:
                        return self._json(404, {"error": {"message": "Request not found"}})
                    return self._json(200, rec)
                return self._json(200, svc.monitor.list_payload())
            if path in ("/v1/models", "/models"):
                models = svc.models_list()
                return self._json(200, {"object": "list", "data": models, "models": models})
            if path.startswith("/v1/models/") or path.startswith("/models/"):
                mid = unquote(path.split("/models/", 1)[1]).strip("/")
                row = next((m for m in svc.models_list() if m["id"] == mid), None)
                return self._json(200, row) if row else self._json(404, {"error": {"message": f"Model '{mid}' not found"}})
            if path == "/metrics":
                return self._json(200, svc.state_snapshot())
            if path == "/slots":
                return self._json(200, svc.state_snapshot()["slots"])
            if path == "/props":
                return self._serve_props()
            if path == "/v1/status":
                st = svc.state_snapshot()
                return self._json(200, {
                    "service": "ampere-turbo",
                    "model": svc.current_model_id,
                    "loaded": svc.backend_ready,
                    "loading": svc.loading,
                    "started": svc.started_at,
                    "uptime_s": int(time.time()) - svc.started_at,
                    "live": st["live"],
                })

            self._proxy_request("GET")

        def do_POST(self) -> None:
            parsed = urlsplit(self.path)
            path = parsed.path

            if path == "/api/monitor/clear":
                self._read_body()
                rem = svc.monitor.clear()
                return self._json(200, {"remaining": rem})

            if path == "/api/pricing":
                raw = self._read_body()
                body = json.loads(raw.decode("utf-8")) if raw else {}
                return self._json(200, svc.update_pricing(body))

            if path == "/v1/load":
                raw = self._read_body()
                body = json.loads(raw.decode("utf-8")) if raw else {}
                mid = body.get("model") or svc.current_model_id
                try:
                    threading.Thread(target=svc.load_model, args=(mid,), daemon=True).start()
                    return self._json(200, {"status": "loading", "model": mid})
                except Exception as e:
                    return self._json(400, {"error": {"message": str(e)}})

            if path == "/v1/unload":
                self._read_body()
                threading.Thread(target=svc.unload_model, daemon=True).start()
                return self._json(200, {"status": "unloaded"})

            if path == "/sleep":
                self._read_body()
                svc.asleep = True
                threading.Thread(target=svc.unload_model, daemon=True).start()
                return self._json(200, {"status": "asleep"})

            if path == "/wake":
                raw = self._read_body()
                body = json.loads(raw.decode("utf-8")) if raw else {}
                mid = body.get("model") or svc.current_model_id
                svc.asleep = False
                threading.Thread(target=svc.load_model, args=(mid,), daemon=True).start()
                return self._json(200, {"status": "waking", "model": mid})

            self._proxy_request("POST")

        def _serve_props(self) -> None:
            cur = svc.model_map.get(svc.current_model_id, {})
            has_vis = bool(cur.get("mmproj_file") and Path(cur["mmproj_file"]).exists())
            props = dict(svc.props_cache) if svc.props_cache else {}
            props.setdefault("default_generation_settings", {
                "n_ctx": int(cur.get("context", 262144)),
                "params": {
                    "temperature": cur.get("temp", 1.0),
                    "top_p": cur.get("top_p", 0.95),
                    "top_k": cur.get("top_k", 64),
                    "n_predict": -1,
                },
            })
            props["total_slots"] = 1
            props["model_alias"] = svc.current_model_id
            props["modalities"] = {"vision": has_vis, "video": svc._has_video(cur, has_vis)}
            props["models_autoload"] = True
            props["is_sleeping"] = not svc.backend_ready
            props["build_info"] = f"ampere-turbo {ENGINE_VERSION}"
            self._json(200, props)

        def _stream_state(self) -> None:
            self.connection.settimeout(None)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("X-Accel-Buffering", "no")
            self._cors()
            self.end_headers()
            self.close_connection = True
            try:
                while not self.server.stop_event.is_set():
                    snap = svc.state_snapshot()
                    payload = b"data: " + json.dumps(snap, ensure_ascii=False).encode("utf-8") + b"\n\n"
                    self.wfile.write(payload)
                    self.wfile.flush()
                    with svc.state_cv:
                        svc.state_cv.wait(timeout=1.0)
            except (OSError, BrokenPipeError, ConnectionResetError):
                pass

        def _stream_logs(self, query_str: str) -> None:
            q = parse_qs(query_str, keep_blank_values=True)
            after = int(q["after"][0]) if "after" in q and q["after"][0].isdigit() else None
            limit = min(500, max(1, int(q.get("limit", ["300" if after is None else "500"])[0])))
            instance = q.get("instance", [None])[0]
            if not svc.logs.clients.acquire(blocking=False):
                return self._json(503, {"error": {"message": "Too many log streams"}})
            try:
                self.connection.settimeout(None)
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("X-Accel-Buffering", "no")
                self._cors()
                self.end_headers()
                self.close_connection = True
                initial, hb = True, time.monotonic()
                while not self.server.stop_event.is_set():
                    data = svc.logs.snapshot(after, limit, instance)
                    if initial or data["lines"] or data["reset"]:
                        self.wfile.write(b"event: logs\ndata: " + json.dumps(data, ensure_ascii=False).encode("utf-8") + b"\n\n")
                        self.wfile.flush()
                        after, instance = data["next"], data["instance_id"]
                        initial, hb = False, time.monotonic()
                    elif time.monotonic() - hb >= 10:
                        self.wfile.write(b": heartbeat\n\n")
                        self.wfile.flush()
                        hb = time.monotonic()
                    self.server.stop_event.wait(0.25)
            except (OSError, BrokenPipeError, ConnectionResetError):
                pass
            finally:
                svc.logs.clients.release()

        def _proxy_request(self, method: str) -> None:
            self.connection.settimeout(None)
            if not svc.backend_ready:
                self._read_body()
                return self._json(503, {"error": {"message": "Ampere Turbo engine is not loaded yet"}})

            body = self._read_body() if method == "POST" else b""
            parsed = urlsplit(self.path)
            is_inference = method == "POST" and parsed.path in (
                "/v1/chat/completions", "/v1/completions", "/v1/responses",
                "/chat/completions", "/completion", "/v1/messages",
            )

            rec = None
            req_obj = None
            if is_inference and body:
                try:
                    req_obj = json.loads(body.decode("utf-8"))
                    if isinstance(req_obj, dict):
                        mutated = False
                        client_ip = self.client_address[0] if self.client_address else ""
                        is_loopback = client_ip in ("127.0.0.1", "::1", "localhost")
                        try:
                            if _normalize_video_requests(req_obj, is_loopback):
                                mutated = True
                        except ValueError as ve:
                            return self._json(400, {"error": {"message": str(ve)}})
                        if req_obj.get("stream") and "stream_options" not in req_obj and "chat/completions" in parsed.path:
                            req_obj["stream_options"] = {"include_usage": True}
                            mutated = True
                        if "chat/completions" in parsed.path:
                            if svc.apply_dynamic_reasoning_budget(req_obj):
                                mutated = True
                        if mutated:
                            body = json.dumps(req_obj, ensure_ascii=False).encode("utf-8")
                        rec = svc.monitor.begin(parsed.path, req_obj, svc.current_model_id)
                        svc.req_start(rec["id"], parsed.path, rec["model"], req_obj.get("max_tokens") or req_obj.get("max_completion_tokens"))
                except Exception:
                    rec = None

            target = urlsplit(svc._backend_base())
            conn = http.client.HTTPConnection(target.hostname, target.port, timeout=3600)
            fwd_headers = {}
            for k, v in self.headers.items():
                lk = k.lower()
                if lk in ("host", "connection", "content-length", "transfer-encoding", "accept-encoding"):
                    continue
                fwd_headers[k] = v
            if body:
                fwd_headers["Content-Length"] = str(len(body))
                fwd_headers.setdefault("Content-Type", "application/json")

            try:
                conn.request(method, self.path, body=body if body else None, headers=fwd_headers)
                resp = conn.getresponse()
            except Exception as e:
                conn.close()
                if rec is not None:
                    svc.monitor.finish(rec, status=502, error=str(e))
                    svc.req_end(rec["id"], rec)
                return self._json(502, {"error": {"message": f"Backend error: {e}"}})

            ctype = resp.getheader("Content-Type") or ""
            is_sse = "text/event-stream" in ctype.lower()

            if is_sse:
                self.send_response(resp.status)
                self.send_header("Content-Type", ctype)
                self.send_header("Cache-Control", "no-cache")
                self.send_header("X-Accel-Buffering", "no")
                self._cors()
                self.end_headers()
                self.close_connection = True
                buf = ""
                try:
                    while True:
                        chunk = resp.read1(4096) if hasattr(resp, "read1") else resp.read(256)
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                        self.wfile.flush()
                        if rec is not None:
                            buf += chunk.decode("utf-8", errors="replace")
                            while "\n" in buf:
                                line, buf = buf.split("\n", 1)
                                line = line.strip()
                                if line.startswith("data:"):
                                    d = line[5:].strip()
                                    if d and d != "[DONE]":
                                        try:
                                            obj = json.loads(d)
                                            ntok, _ = svc.monitor.append_delta(rec, obj)
                                            if ntok:
                                                svc.req_token(rec["id"], ntok)
                                        except Exception:
                                            pass
                except (OSError, BrokenPipeError, ConnectionResetError):
                    pass
                finally:
                    conn.close()
                    if rec is not None:
                        svc.monitor.finish(rec, status=resp.status)
                        svc.req_end(rec["id"], rec)
            else:
                data = resp.read()
                conn.close()
                if rec is not None:
                    svc.monitor.set_json_response(rec, resp.status, data)
                    svc.monitor.finish(rec, status=resp.status)
                    svc.req_end(rec["id"], rec)
                self.send_response(resp.status)
                self.send_header("Content-Type", ctype or "application/json")
                self.send_header("Content-Length", str(len(data)))
                self._cors()
                self.end_headers()
                self.wfile.write(data)

    return Handler


class DashboardServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, addr, handler_cls) -> None:
        self.stop_event = threading.Event()
        super().__init__(addr, handler_cls)

    def handle_error(self, request, client_address) -> None:
        exc = sys.exc_info()[1]
        if isinstance(exc, (ConnectionError, TimeoutError, socket.timeout)):
            return
        tb = traceback.format_exc()
        _write_log_line(f"[{time.strftime('%H:%M:%S')}] [err] request error from {client_address}: {exc}\n{tb.rstrip()}")


def main() -> None:
    fp = _open_log_file()
    if fp is not None:
        try:
            faulthandler.enable(file=fp, all_threads=True)
        except Exception:
            pass
    else:
        try:
            faulthandler.enable(all_threads=True)
        except Exception:
            pass

    ap = argparse.ArgumentParser(description="Ampere Turbo Dashboard Server")
    ap.add_argument("--config", default=str(ROOT / "ampere_config.json"))
    ap.add_argument("--host", default=None)
    ap.add_argument("--port", type=int, default=None)
    ap.add_argument("--backend-port", type=int, default=None)
    ap.add_argument("--model", default=None, help="Initial model ID to load")
    ap.add_argument("--lazy", action="store_true", help="Start dashboard without preloading a model")
    ap.add_argument("--attach", default=None, help="Attach to an already-running llama-server base URL")
    args = ap.parse_args()

    cfg_path = Path(args.config)
    cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}
    host = args.host or cfg.get("host") or "127.0.0.1"
    port = args.port or int(cfg.get("port") or 8080)
    backend_port = args.backend_port or int(cfg.get("backend_port") or (port + 1))

    if args.model:
        cfg["default_model"] = args.model

    svc = AmpereTurboService(cfg, "127.0.0.1", backend_port, attach_url=args.attach)
    httpd = DashboardServer((host, port), make_handler(svc))

    _cleaned = threading.Event()

    def _cleanup():
        if _cleaned.is_set():
            return
        _cleaned.set()
        httpd.stop_event.set()
        svc.shutdown()

    atexit.register(_cleanup)

    def _handle_sig(signum, *_):
        svc.logs.add("srv", f"Received signal {signum}, shutting down...")
        _cleanup()
        threading.Thread(target=httpd.shutdown, daemon=True).start()

    signal.signal(signal.SIGINT, _handle_sig)
    signal.signal(signal.SIGTERM, _handle_sig)
    if hasattr(signal, "SIGBREAK"):
        signal.signal(signal.SIGBREAK, _handle_sig)

    url_disp = f"{_SCHEME}://{host}:{port}"
    _write_log_line(f"=== Ampere Turbo Dashboard started {time.strftime('%Y-%m-%d %H:%M:%S')} (pid={os.getpid()}) ===")
    svc.logs.add("srv", f"Ampere Turbo Dashboard listening on {url_disp}")
    if not args.lazy and not args.attach and svc.current_model_id:
        threading.Thread(target=svc.load_model, args=(svc.current_model_id,), daemon=True).start()

    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        svc.logs.add("srv", "Interrupted by user (Ctrl+C).")
    except BaseException as exc:
        tb = traceback.format_exc()
        _write_log_line(f"[{time.strftime('%H:%M:%S')}] [fatal] Unhandled {type(exc).__name__}: {exc}\n{tb.rstrip()}")
        raise
    finally:
        _cleanup()
        httpd.server_close()
        _write_log_line(f"=== Ampere Turbo Dashboard stopped {time.strftime('%Y-%m-%d %H:%M:%S')} ===")


if __name__ == "__main__":
    main()
