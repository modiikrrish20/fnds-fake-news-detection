"""
main.py — FastAPI backend for the Hybrid Fake News Detection System.

Responsibilities:
  - App lifespan (Playwright browser startup/shutdown)
  - REST API endpoints (sessions, messages, feedback, upload, export, model-status, retrain)
  - WebSocket handler with real-time progress streaming, heartbeat, stop button, per-session lock
  - Sliding window rate limiter (configurable via .env)
  - Genuineness scoring for anti-poisoning feedback validation
"""

from __future__ import annotations

import sys
import asyncio
if sys.platform == 'win32' and sys.version_info < (3, 14):
    set_policy = getattr(asyncio, "set_event_loop_policy", None)
    proactor_policy = getattr(asyncio, "WindowsProactorEventLoopPolicy", None)
    if callable(set_policy) and callable(proactor_policy):
        set_policy(proactor_policy())

import hmac
import io
import math
import re
import json
import os
import sqlite3
import threading
import time
import uuid
import logging
from datetime import datetime, timezone
from contextlib import asynccontextmanager
from urllib.parse import urlparse

from fastapi import (
    FastAPI, Request, WebSocket, WebSocketDisconnect,
    UploadFile, File, Form, Query, HTTPException,
    BackgroundTasks,
)
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from fastapi.middleware.cors import CORSMiddleware
from dotenv import load_dotenv

# ── Load Environment ──────────────────────────────────────────────────────────
load_dotenv()

import database
import sanitizer
import extractor
import cache
import retriever
import ml_engine
import fusion
import retrain

# ── Configuration ─────────────────────────────────────────────────────────────

def _env_int(name: str, default: int, min_val: int = 1) -> int:
    raw = (os.getenv(name) or "").strip()
    if not raw:
        return default
    try:
        val = int(raw)
        return val if val >= min_val else default
    except ValueError:
        return default


def _env_float(name: str, default: float, min_val: float = 0.0, max_val: float | None = None) -> float:
    raw = (os.getenv(name) or "").strip()
    if not raw:
        return default
    try:
        val = float(raw)
        if not math.isfinite(val) or val < min_val:
            return default
        if max_val is not None and val > max_val:
            return default
        return val
    except ValueError:
        return default


HOST = (os.getenv("HOST") or "127.0.0.1").strip() or "127.0.0.1"
PORT = _env_int("PORT", 8000, min_val=1)
ENABLE_API_DOCS = os.getenv("ENABLE_API_DOCS", "false").strip().lower() in ("1", "true", "yes")
MAX_REQUESTS_PER_MINUTE = _env_int("MAX_REQUESTS_PER_MINUTE", 10, min_val=1)
REST_SESSIONS_RPM = _env_int("REST_SESSIONS_RPM", 120, min_val=1)
REST_UPLOAD_RPM = _env_int("REST_UPLOAD_RPM", 60, min_val=1)
REST_FEEDBACK_RPM = _env_int("REST_FEEDBACK_RPM", 120, min_val=1)
REST_RETRAIN_RPM = _env_int("REST_RETRAIN_RPM", 10, min_val=1)
REST_READ_RPM = _env_int("REST_READ_RPM", 120, min_val=1)
REST_EXPORT_RPM = _env_int("REST_EXPORT_RPM", 60, min_val=1)
WS_FRAMES_RPM = _env_int("WS_FRAMES_RPM", 120, min_val=1)
MAX_WS_PAYLOAD_BYTES = _env_int("MAX_WS_PAYLOAD_BYTES", 65536, min_val=1024)
MAX_WS_CONNECTIONS_PER_SESSION = _env_int("MAX_WS_CONNECTIONS_PER_SESSION", 5, min_val=1)
MAX_WS_CONNECTIONS_PER_IP = _env_int("MAX_WS_CONNECTIONS_PER_IP", 15, min_val=1)
MAX_WS_TOTAL_CONNECTIONS = _env_int("MAX_WS_TOTAL_CONNECTIONS", 100, min_val=1)
MAX_UPLOAD_REQUEST_BYTES = 12 * 1024 * 1024  # 12 MB pre-multipart ceiling (10 MB file + headers)
MAX_IMAGE_PIXELS = 25_000_000
MAX_IMAGE_DIMENSION = 5000
RETRAIN_THRESHOLD = _env_int("RETRAIN_THRESHOLD", 50, min_val=1)
RETRAIN_MIN_GENUINENESS = _env_float("RETRAIN_MIN_GENUINENESS", 0.5, min_val=0.0, max_val=1.0)
_TRUSTED_PROXY_IPS = frozenset(
    ip.strip() for ip in os.getenv("TRUSTED_PROXY_IPS", "").split(",") if ip.strip()
)
_PILLOW_SEMAPHORE = asyncio.Semaphore(4)


def _playwright_launch_args() -> list[str]:
    """Docker-safe Chromium launch flags (sandbox stays enabled unless explicitly opted out)."""
    args = ["--disable-dev-shm-usage"]
    if os.getenv("FNDS_PLAYWRIGHT_NO_SANDBOX", "").strip().lower() in ("1", "true", "yes"):
        args.append("--no-sandbox")
    return args


def _is_auto_retrain_enabled() -> bool:
    """Auto-retraining from untrusted user feedback is disabled by default (anti-poisoning)."""
    return os.getenv("AUTO_RETRAIN_ENABLED", "false").strip().lower() in ("1", "true", "yes")


def _get_admin_api_key() -> str:
    return (os.getenv("ADMIN_API_KEY") or "").strip()


def _get_fnds_api_key() -> str:
    return (os.getenv("FNDS_API_KEY") or "").strip()


def _is_loopback_host(host: str) -> bool:
    return (host or "").strip().lower() in ("127.0.0.1", "localhost", "::1")


def _extract_bearer_or_header(headers, header_name: str) -> str:
    direct = (headers.get(header_name) or "").strip()
    if direct:
        return direct
    auth = (headers.get("authorization") or "").strip()
    if auth.lower().startswith("bearer "):
        return auth[7:].strip()
    return ""


def _verify_admin_auth(request: Request) -> None:
    """
    Protect privileged admin actions (e.g. POST /api/retrain):
      - If ADMIN_API_KEY is configured, require matching X-Admin-Key or Bearer token (constant-time).
      - If ADMIN_API_KEY is unset, require BOTH loopback bind host AND loopback client IP
        (prevents bypass via `uvicorn --host 0.0.0.0` or reverse proxy).
    """
    expected = _get_admin_api_key()
    if expected:
        provided = _extract_bearer_or_header(request.headers, "x-admin-key")
        if not provided:
            raise HTTPException(status_code=401, detail="Admin authentication required.")
        if not hmac.compare_digest(provided, expected):
            raise HTTPException(status_code=403, detail="Invalid admin credentials.")
        return
    configured_host = (os.getenv("HOST") or HOST).strip()
    if not _is_loopback_host(configured_host):
        raise HTTPException(
            status_code=403,
            detail="ADMIN_API_KEY must be configured when HOST is non-loopback.",
        )
    if _TRUSTED_PROXY_IPS:
        raise HTTPException(
            status_code=403,
            detail="ADMIN_API_KEY must be configured when TRUSTED_PROXY_IPS is set.",
        )
    direct_peer = getattr(getattr(request, "client", None), "host", None) or "unknown"
    client_ip = _get_client_ip(request)
    # Starlette TestClient uses direct socket peer == "testclient" in local unit tests
    if direct_peer != "testclient" and not _is_loopback_host(client_ip):
        raise HTTPException(
            status_code=403,
            detail="Admin endpoint restricted to loopback clients unless ADMIN_API_KEY is configured.",
        )


def _get_client_ip(conn) -> str:
    """Extract client IP safely; walk X-Forwarded-For right-to-left skipping only trusted proxy IPs."""
    peer = getattr(getattr(conn, "client", None), "host", None) or "unknown"
    if peer in _TRUSTED_PROXY_IPS:
        xff = (conn.headers.get("x-forwarded-for") or "").strip()
        if xff:
            hops = [h.strip() for h in xff.split(",") if h.strip()]
            for hop in reversed(hops):
                if hop not in _TRUSTED_PROXY_IPS:
                    return hop
            if hops:
                return hops[0]
    return peer


def _get_effective_scheme(conn) -> str:
    """Return effective http/https scheme, trusting X-Forwarded-Proto ONLY from _TRUSTED_PROXY_IPS."""
    raw_scheme = (getattr(getattr(conn, "url", None), "scheme", "") or "http").lower()
    peer = getattr(getattr(conn, "client", None), "host", None) or "unknown"
    if peer in _TRUSTED_PROXY_IPS:
        xfp = (conn.headers.get("x-forwarded-proto") or "").split(",", 1)[0].strip().lower()
        if xfp in ("http", "https"):
            return xfp
    if raw_scheme == "wss":
        return "https"
    if raw_scheme == "ws":
        return "http"
    return raw_scheme


def _format_checked_date_from_iso(iso_ts: str | None) -> str | None:
    """Format an ISO-8601 DB timestamp into a compact display date (e.g., 'Jan 2, 2027')."""
    if not iso_ts or not isinstance(iso_ts, str):
        return None
    try:
        dt = datetime.fromisoformat(iso_ts.replace("Z", "+00:00"))
        return f"{dt.strftime('%b')} {dt.day}, {dt.year}"
    except ValueError:
        return None

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FRONTEND_DIR = os.path.join(BASE_DIR, "frontend")
UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")

# Ensure runtime upload directory exists (exports are streamed in-memory via HTMLResponse)
os.makedirs(UPLOAD_DIR, exist_ok=True)

# ── Logging ───────────────────────────────────────────────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s │ %(levelname)-7s │ %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("fnds")

# ── Global State ──────────────────────────────────────────────────────────────

# Playwright browser instance (shared across all URL extractions, with crash recovery lock)
browser = None
playwright_instance = None
_browser_lock = asyncio.Lock()


async def _get_browser():
    """Return a healthy Playwright browser instance, relaunching automatically if Chromium crashed."""
    global browser, playwright_instance
    if browser is not None:
        try:
            if not hasattr(browser, "is_connected") or browser.is_connected():
                return browser
        except Exception:
            pass
    async with _browser_lock:
        if browser is not None:
            try:
                if not hasattr(browser, "is_connected") or browser.is_connected():
                    return browser
            except Exception:
                pass
            logger.warning("⚠️ Playwright browser disconnected — attempting automatic relaunch...")
            try:
                await browser.close()
            except Exception:
                pass
            browser = None
        if playwright_instance is None:
            return None
        try:
            browser = await playwright_instance.chromium.launch(headless=True, args=_playwright_launch_args())
            logger.info("✅ Playwright browser relaunched successfully")
            return browser
        except Exception as e:
            logger.warning(f"⚠️ Playwright relaunch failed: {e}")
            return None


def _cleanup_orphan_uploads(max_age_seconds: float = 86400.0) -> int:
    """Remove stale files in UPLOAD_DIR older than max_age_seconds that are not referenced in DB."""
    if not os.path.isdir(UPLOAD_DIR):
        return 0
    try:
        referenced = database.get_referenced_image_basenames()
    except Exception:
        return 0
    now = time.time()
    removed = 0
    for entry in os.scandir(UPLOAD_DIR):
        if not entry.is_file() or entry.name.startswith("."):
            continue
        if entry.name in referenced:
            continue
        try:
            if (now - entry.stat().st_mtime) >= max_age_seconds:
                os.unlink(entry.path)
                removed += 1
        except OSError:
            pass
    return removed

# [Fix #8] All shared pipeline state wrapped in a thread-safe container.
# asyncio is single-threaded, but retrain runs via to_thread() and future
# refactors could introduce more threads. Defensive by default.

class _PipelineState:
    """Thread-safe container for per-session pipeline state dicts."""
    def __init__(self):
        self._lock = threading.Lock()
        self.rate_limits: dict[str, list[float]] = {}
        self.active_pipelines: dict[str, bool] = {}
        self.cancel_flags: dict[str, bool] = {}
        self.last_ping: dict[str, float] = {}
        self.pipeline_tasks: dict[str, asyncio.Task] = {}
        self.cancel_events: dict[str, threading.Event] = {}
        self.session_progress: dict[str, dict] = {}
        self._run_gens: dict[str, int] = {}
        self._ws_sockets: dict[str, dict[str, WebSocket]] = {}
        self._ws_conns: dict[str, set[str]] = {}
        self._ws_ip_conns: dict[str, set[str]] = {}
        self._ws_conn_ip: dict[str, str] = {}

    def _prune_stale_rate_keys_locked(self, now: float, max_keys: int = 1000) -> None:
        if len(self.rate_limits) <= max_keys:
            return
        stale = [k for k, ts in self.rate_limits.items() if not ts or (now - ts[-1]) > 120.0]
        for k in stale:
            self.rate_limits.pop(k, None)
        # Hard cap: evict least-active / oldest entries first so saturated/blocked buckets aren't evicted
        if len(self.rate_limits) > max_keys:
            overflow = len(self.rate_limits) - max_keys
            evict_candidates = sorted(
                self.rate_limits.items(),
                key=lambda kv: (len(kv[1]), kv[1][-1] if kv[1] else 0.0),
            )[:overflow]
            for k, _ in evict_candidates:
                self.rate_limits.pop(k, None)

    def get_rate_timestamps(self, key: str) -> list[float]:
        with self._lock:
            return list(self.rate_limits.get(key, []))

    def set_rate_timestamps(self, key: str, timestamps: list[float]):
        with self._lock:
            if timestamps:
                self.rate_limits[key] = timestamps
            else:
                self.rate_limits.pop(key, None)
            self._prune_stale_rate_keys_locked(time.time())

    def check_and_record_rate(self, key: str, max_requests: int, window_s: float = 60.0) -> bool:
        """Atomically prune, check, and record a sliding-window rate-limit timestamp under lock."""
        now = time.time()
        with self._lock:
            ts = [t for t in self.rate_limits.get(key, []) if now - t < window_s]
            if len(ts) >= max_requests:
                if ts:
                    self.rate_limits[key] = ts
                else:
                    self.rate_limits.pop(key, None)
                self._prune_stale_rate_keys_locked(now)
                return False
            ts.append(now)
            self.rate_limits[key] = ts
            self._prune_stale_rate_keys_locked(now)
            return True

    def count_and_record_rate(self, key: str, window_s: float = 60.0) -> int:
        """Atomically count recent timestamps in window and append current timestamp; returns pre-append count."""
        now = time.time()
        with self._lock:
            ts = [t for t in self.rate_limits.get(key, []) if now - t < window_s]
            prior_count = len(ts)
            ts.append(now)
            self.rate_limits[key] = ts
            self._prune_stale_rate_keys_locked(now)
            return prior_count

    def claim_pipeline_token(self, session_id: str) -> int | None:
        """Atomically claim active pipeline slot and return a unique monotonic run token (or None if busy)."""
        with self._lock:
            if self.active_pipelines.get(session_id, False):
                return None
            gen = self._run_gens.get(session_id, 0) + 1
            self._run_gens[session_id] = gen
            self.active_pipelines[session_id] = True
            self.cancel_flags[session_id] = False
            self.last_ping[session_id] = time.time()
            return gen

    def try_claim_pipeline(self, session_id: str) -> bool:
        """Atomically claim active pipeline slot for session_id (prevents create_task TOCTOU)."""
        return self.claim_pipeline_token(session_id) is not None

    def finish_pipeline_terminal(self, session_id: str, run_token: int | None = None):
        """Atomically clear active & progress state when broadcasting a terminal frame for the owning run."""
        with self._lock:
            if run_token is not None and self._run_gens.get(session_id) != run_token:
                return
            self.session_progress.pop(session_id, None)
            self.active_pipelines.pop(session_id, None)

    def is_active(self, session_id: str) -> bool:
        with self._lock:
            return self.active_pipelines.get(session_id, False)

    def set_active(self, session_id: str, value: bool):
        with self._lock:
            self.active_pipelines[session_id] = value

    def pop_active(self, session_id: str, run_token: int | None = None):
        with self._lock:
            if run_token is not None and self._run_gens.get(session_id) != run_token:
                return
            self.active_pipelines.pop(session_id, None)

    def get_cancel(self, session_id: str) -> bool:
        with self._lock:
            return self.cancel_flags.get(session_id, False)

    def set_cancel(self, session_id: str, value: bool):
        with self._lock:
            self.cancel_flags[session_id] = value

    def pop_cancel(self, session_id: str):
        with self._lock:
            self.cancel_flags.pop(session_id, None)

    def register_pipeline_task(
        self,
        session_id: str,
        task: asyncio.Task | None,
        cancel_event: threading.Event,
        run_token: int | None = None,
    ):
        with self._lock:
            if run_token is not None and self._run_gens.get(session_id) != run_token:
                return
            if task is not None:
                self.pipeline_tasks[session_id] = task
            self.cancel_events[session_id] = cancel_event

    def unregister_pipeline_task(
        self,
        session_id: str,
        task: asyncio.Task | None = None,
        run_token: int | None = None,
    ):
        with self._lock:
            if run_token is not None and self._run_gens.get(session_id) != run_token:
                return
            if task is None or self.pipeline_tasks.get(session_id) is task:
                self.pipeline_tasks.pop(session_id, None)
                self.cancel_events.pop(session_id, None)

    def release_pipeline_if_owner(
        self,
        session_id: str,
        task: asyncio.Task | None,
        run_token: int | None = None,
    ) -> bool:
        """Release pipeline state ONLY if this run/task still owns the session (prevents stale finally clobber)."""
        with self._lock:
            if run_token is not None and self._run_gens.get(session_id) != run_token:
                return False
            owner = self.pipeline_tasks.get(session_id)
            if owner is not None and task is not None and owner is not task:
                return False
            self.pipeline_tasks.pop(session_id, None)
            self.cancel_events.pop(session_id, None)
            self.active_pipelines.pop(session_id, None)
            self.cancel_flags.pop(session_id, None)
            self.session_progress.pop(session_id, None)
            return True

    def cancel_session_pipeline(self, session_id: str) -> bool:
        """Mark session cancelled and immediately interrupt any running asyncio pipeline task (keeping task ownership intact)."""
        with self._lock:
            already = self.cancel_flags.get(session_id, False)
            self.cancel_flags[session_id] = True
            ev = self.cancel_events.get(session_id)
            task = self.pipeline_tasks.get(session_id)
        if ev is not None:
            ev.set()
        if task is not None and not task.done():
            task.cancel()
            return True
        return not already

    def get_ping(self, session_id: str) -> float:
        with self._lock:
            return self.last_ping.get(session_id, 0)

    def set_ping(self, session_id: str, value: float):
        with self._lock:
            self.last_ping[session_id] = value

    def pop_ping(self, session_id: str):
        with self._lock:
            self.last_ping.pop(session_id, None)

    def set_progress(self, session_id: str, payload: dict):
        with self._lock:
            self.session_progress[session_id] = dict(payload)

    def get_progress(self, session_id: str) -> dict | None:
        with self._lock:
            p = self.session_progress.get(session_id)
            return dict(p) if p else None

    def pop_progress(self, session_id: str):
        with self._lock:
            self.session_progress.pop(session_id, None)

    def bind_socket(self, session_id: str, conn_id: str, websocket: WebSocket):
        with self._lock:
            self._ws_sockets.setdefault(session_id, {})[conn_id] = websocket

    def bind_socket_and_snapshot(self, session_id: str, conn_id: str, websocket: WebSocket) -> tuple[bool, dict | None]:
        """Bind socket and atomically snapshot (is_active, latest_progress) to avoid post-terminal races."""
        with self._lock:
            self._ws_sockets.setdefault(session_id, {})[conn_id] = websocket
            active = bool(self.active_pipelines.get(session_id, False))
            p = self.session_progress.get(session_id)
            return active, (dict(p) if p else None)

    def get_sockets(self, session_id: str) -> list[WebSocket]:
        with self._lock:
            return list(self._ws_sockets.get(session_id, {}).values())

    def session_connections(self, session_id: str) -> int:
        with self._lock:
            conns = getattr(self, "_ws_conns", {})
            return len(conns.get(session_id, ()))

    def try_add_connection(
        self,
        session_id: str,
        conn_id: str,
        max_total: int,
        max_per_session: int,
        client_ip: str | None = None,
        max_per_ip: int | None = None,
    ) -> bool:
        """Atomically check global + per-session + per-IP WS caps and register a connection."""
        with self._lock:
            conns = getattr(self, "_ws_conns", None)
            if conns is None:
                self._ws_conns = {}
                conns = self._ws_conns
            total = sum(len(v) for v in conns.values())
            if total >= max_total or len(conns.get(session_id, ())) >= max_per_session:
                return False
            if client_ip and max_per_ip is not None and max_per_ip > 0:
                if len(self._ws_ip_conns.get(client_ip, ())) >= max_per_ip:
                    return False
                self._ws_ip_conns.setdefault(client_ip, set()).add(conn_id)
                self._ws_conn_ip[conn_id] = client_ip
            conns.setdefault(session_id, set()).add(conn_id)
            return True

    def remove_connection(self, session_id: str, conn_id: str) -> int:
        with self._lock:
            sock_map = self._ws_sockets.get(session_id)
            if sock_map is not None:
                sock_map.pop(conn_id, None)
                if not sock_map:
                    self._ws_sockets.pop(session_id, None)
            ip = self._ws_conn_ip.pop(conn_id, None)
            if ip and ip in self._ws_ip_conns:
                self._ws_ip_conns[ip].discard(conn_id)
                if not self._ws_ip_conns[ip]:
                    self._ws_ip_conns.pop(ip, None)
            conns = getattr(self, "_ws_conns", {})
            if session_id in conns:
                conns[session_id].discard(conn_id)
                if not conns[session_id]:
                    conns.pop(session_id, None)
                    return 0
                return len(conns[session_id])
            return 0

    def cleanup_session(self, session_id: str) -> list[WebSocket]:
        """Remove all state for a session and return any previously bound WebSockets for closing."""
        with self._lock:
            self.active_pipelines.pop(session_id, None)
            self.cancel_flags.pop(session_id, None)
            self.last_ping.pop(session_id, None)
            self.session_progress.pop(session_id, None)
            self.pipeline_tasks.pop(session_id, None)
            ev = self.cancel_events.pop(session_id, None)
            sock_map = self._ws_sockets.pop(session_id, None) or {}
            self.rate_limits.pop(session_id, None)
            self.rate_limits.pop(f"feedback_{session_id}", None)
            removed_conns = self._ws_conns.pop(session_id, None) or set()
            for cid in removed_conns:
                ip = self._ws_conn_ip.pop(cid, None)
                if ip and ip in self._ws_ip_conns:
                    self._ws_ip_conns[ip].discard(cid)
                    if not self._ws_ip_conns[ip]:
                        self._ws_ip_conns.pop(ip, None)
        if ev is not None:
            ev.set()
        return list(sock_map.values())

_state = _PipelineState()

# Strong references for fire-and-forget asyncio tasks so GC cannot cancel them early
_background_tasks: set[asyncio.Task] = set()


def _track_task(task: asyncio.Task, label: str = "task") -> asyncio.Task:
    """Retain a strong reference to an asyncio task until completion and log errors."""
    _background_tasks.add(task)

    def _on_done(t: asyncio.Task):
        _background_tasks.discard(t)
        if not t.cancelled():
            exc = t.exception()
            if exc is not None:
                logger.error("Background %s exception: %s", label, exc)

    task.add_done_callback(_on_done)
    return task

# Backward-compatible references for test imports
rate_limits = _state.rate_limits

# Retrain state — [Fix #9] use asyncio.Lock to prevent TOCTOU races
_retrain_lock = asyncio.Lock()
retrain_in_progress: bool = False
_last_auto_retrain_fail_ts: float = 0.0
_AUTO_RETRAIN_FAIL_COOLDOWN_S = 300.0


# ── App Lifespan (Startup / Shutdown) ─────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Manage application lifecycle.
    STARTUP: Launch shared Playwright browser for JS-heavy URL extraction.
    SHUTDOWN: Close browser and clean up resources.
    """
    global playwright_instance, browser

    # ── STARTUP ──
    logger.info("🚀 Starting Fake News Detection System...")

    # Launch Playwright browser (graceful degradation if not installed)
    try:
        from playwright.async_api import async_playwright
        playwright_instance = await async_playwright().start()
        browser = await playwright_instance.chromium.launch(headless=True, args=_playwright_launch_args())
        logger.info("✅ Playwright browser launched (JS-heavy URL support enabled)")
    except ImportError:
        logger.warning("⚠️  Playwright not installed — run: playwright install chromium")
        logger.warning("   URL extraction will use trafilatura only")
    except Exception as e:
        logger.warning(f"⚠️  Playwright launch failed: {e}")
        logger.warning("   URL extraction will use trafilatura only")
        if playwright_instance is not None:
            try:
                await playwright_instance.stop()
            except Exception:
                pass
            playwright_instance = None
            browser = None

    # Initialize database (creates tables if not exist)
    database.init_db()
    logger.info("✅ Database initialized")

    # Garbage-collect abandoned orphan uploads on startup and periodically every 6h
    orphans_removed = _cleanup_orphan_uploads(max_age_seconds=86400.0)
    if orphans_removed:
        logger.info(f"🧹 Cleaned {orphans_removed} orphaned upload file(s) on startup")

    async def _periodic_cleanup_loop():
        while True:
            await asyncio.sleep(6 * 3600)
            try:
                n_orphans = await asyncio.to_thread(_cleanup_orphan_uploads, 86400.0)
                n_cache = await asyncio.to_thread(cache.clear_expired)
                if n_orphans or n_cache:
                    logger.info(f"🧹 Periodic cleanup: {n_orphans} orphan upload(s), {n_cache} expired cache row(s)")
            except Exception as exc:
                logger.debug(f"Periodic cleanup skipped: {exc}")

    cleanup_task = asyncio.create_task(_periodic_cleanup_loop())

    # Clear expired cache entries on startup
    cleared_cache = cache.clear_expired()
    if cleared_cache:
        logger.info(f"🧹 Purged {cleared_cache} expired claim cache entries on startup")

    # Pre-load Option A ML Ensemble (lazy singleton — first call loads it)
    logger.info("🤖 Loading Option A ML Ensemble (RoBERTa-Large + XLM-RoBERTa-Large)...")
    if ml_engine.load_model():
        logger.info("✅ Option A ML Ensemble ready")
    else:
        logger.warning(f"⚠️  ML models not available: {ml_engine.get_load_error()}")
        logger.warning("   ML classification will be skipped (search-only mode)")

    logger.info(f"✅ Rate limit: {MAX_REQUESTS_PER_MINUTE} requests/minute per session")
    logger.info(f"🟢 System ready — http://{HOST}:{PORT}")

    yield

    # ── SHUTDOWN ──
    logger.info("🔴 Shutting down...")
    cleanup_task.cancel()
    try:
        await cleanup_task
    except asyncio.CancelledError:
        pass
    await retriever.close_http_client()
    if browser is not None:
        try:
            await browser.close()
        except Exception as e:
            logger.debug(f"Playwright browser close error during shutdown: {e}")
        browser = None
    if playwright_instance is not None:
        try:
            await playwright_instance.stop()
        except Exception as e:
            logger.debug(f"Playwright driver stop error during shutdown: {e}")
        playwright_instance = None
    extractor.close_clients()
    logger.info("👋 Goodbye")


# ── App Initialization ────────────────────────────────────────────────────────

app = FastAPI(
    title="Fake News Detection System",
    description="Hybrid AI-powered fact-checking with DuckDuckGo Search + Vision Forensics + Calibrated Option A ML Ensemble",
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/docs" if ENABLE_API_DOCS else None,
    redoc_url="/redoc" if ENABLE_API_DOCS else None,
    openapi_url="/openapi.json" if ENABLE_API_DOCS else None,
)

# [Fix #4] CORS — derive default origins from configured PORT (including IPv6 loopback)
_DEFAULT_CORS_ORIGINS = f"http://localhost:{PORT},http://127.0.0.1:{PORT},http://[::1]:{PORT}"
_cors_raw = (os.getenv("CORS_ORIGINS") or "").strip() or _DEFAULT_CORS_ORIGINS
_allowed_cors_origins = [o.strip().rstrip("/") for o in _cors_raw.split(",") if o.strip()]
_allowed_cors_origins_lower = {o.lower() for o in _allowed_cors_origins}


def _is_origin_allowed(origin: str, host_header: str, scheme: str) -> bool:
    """Allow explicitly configured CORS origins or exact same-origin requests matching Host."""
    norm_origin = origin.strip().rstrip("/").lower()
    if not norm_origin:
        return True
    if "*" in _allowed_cors_origins_lower or norm_origin in _allowed_cors_origins_lower:
        return True
    norm_host = (host_header or "").strip().lower()
    if norm_host:
        http_scheme = "https" if scheme in ("https", "wss") else "http"
        if norm_origin == f"{http_scheme}://{norm_host}":
            return True
    return False
app.add_middleware(
    CORSMiddleware,
    allow_origins=_allowed_cors_origins,
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["Content-Type", "Authorization", "X-API-Key", "X-Admin-Key"],
)

def _build_app_csp(request: Request) -> str:
    """Build per-request CSP narrowing connect-src to same-origin (no wildcard ws:/wss:)."""
    host = (request.headers.get("host") or "").strip()
    ws_scheme = "wss" if _get_effective_scheme(request) == "https" else "ws"
    # Validate host contains only safe RFC 3986 host[:port] characters before interpolating into header
    if host and re.fullmatch(r"[A-Za-z0-9.\-:\[\]]+", host):
        connect_src = f"'self' {ws_scheme}://{host}"
    else:
        connect_src = "'self'"
    return (
        "default-src 'self'; "
        "script-src 'self'; "
        "style-src 'self' 'unsafe-inline' https://fonts.googleapis.com https://cdnjs.cloudflare.com; "
        "font-src 'self' https://fonts.gstatic.com https://cdnjs.cloudflare.com; "
        "img-src 'self' data: blob:; "
        f"connect-src {connect_src}; "
        "object-src 'none'; "
        "base-uri 'self'; "
        "frame-ancestors 'none'"
    )


def _apply_security_headers(request: Request, response) -> None:
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault("Referrer-Policy", "no-referrer")
    response.headers.setdefault("Permissions-Policy", "camera=(), microphone=(), geolocation=(), payment=()")

    if request.url.path.startswith("/uploads"):
        response.headers["Content-Security-Policy"] = "default-src 'none'; sandbox"
        response.headers["Cache-Control"] = "private, no-store"
    elif request.url.path.startswith("/api/export/"):
        response.headers.setdefault(
            "Content-Security-Policy",
            "default-src 'none'; style-src 'unsafe-inline'; frame-ancestors 'none'",
        )
    else:
        response.headers.setdefault("Content-Security-Policy", _build_app_csp(request))

    if _get_effective_scheme(request) == "https":
        response.headers.setdefault("Strict-Transport-Security", "max-age=31536000; includeSubDomains")

    if request.url.path.startswith("/static"):
        response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
        response.headers["Pragma"] = "no-cache"
        response.headers["Expires"] = "0"


# Global security headers, CSRF guard, optional API-key enforcement, and static cache control
@app.middleware("http")
async def add_security_and_cache_headers(request: Request, call_next):
    path = request.url.path

    # CSRF guard on state-changing browser requests (blocks cross-site form/fetch POSTs to localhost)
    if request.method in ("POST", "PUT", "PATCH", "DELETE") and path != "/healthz":
        sec_fetch_site = (request.headers.get("sec-fetch-site") or "").strip().lower()
        origin = (request.headers.get("origin") or "").strip().rstrip("/").lower()
        host_header = request.headers.get("host") or ""
        if sec_fetch_site == "cross-site":
            # Permit cross-site fetch ONLY when Origin is explicitly allowlisted in CORS_ORIGINS
            if not origin or (
                "*" not in _allowed_cors_origins_lower
                and origin not in _allowed_cors_origins_lower
            ):
                resp = JSONResponse(status_code=403, content={"detail": "Cross-site request blocked."})
                _apply_security_headers(request, resp)
                return resp
        if origin and not _is_origin_allowed(origin, host_header, _get_effective_scheme(request)):
            resp = JSONResponse(status_code=403, content={"detail": "Disallowed request origin."})
            _apply_security_headers(request, resp)
            return resp

    expected_api_key = _get_fnds_api_key()
    is_protected_path = (
        path.startswith("/api/")
        or path.startswith("/uploads/")
        or path in ("/docs", "/redoc", "/openapi.json")
    )
    if expected_api_key and is_protected_path and request.method != "OPTIONS":
        provided_key = _extract_bearer_or_header(request.headers, "x-api-key")
        if not provided_key or not hmac.compare_digest(provided_key, expected_api_key):
            resp = JSONResponse(status_code=401, content={"detail": "Valid API key required."})
            _apply_security_headers(request, resp)
            return resp

    # Fast-reject oversized upload requests before Starlette multipart parsing spools to /tmp
    if path == "/api/upload-image" and request.method == "POST":
        raw_cl = (request.headers.get("content-length") or "").strip()
        if raw_cl:
            try:
                if int(raw_cl) > MAX_UPLOAD_REQUEST_BYTES:
                    resp = JSONResponse(
                        status_code=413,
                        content={"detail": "Upload payload too large. Max 10MB image file allowed."},
                    )
                    _apply_security_headers(request, resp)
                    return resp
            except ValueError:
                pass

    response = await call_next(request)
    _apply_security_headers(request, response)
    return response

# Mount frontend static files
if os.path.isdir(FRONTEND_DIR):
    app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")

# Mount uploads directory for image previews
if os.path.isdir(UPLOAD_DIR):
    app.mount("/uploads", StaticFiles(directory=UPLOAD_DIR), name="uploads")


# ══════════════════════════════════════════════════════════════════════════════
# RATE LIMITER
# ══════════════════════════════════════════════════════════════════════════════

def check_rate_limit(session_id: str) -> bool:
    """
    Sliding window rate limiter — max N requests per 60 seconds per session.
    Returns True if request is allowed, False if rate-limited.
    """
    return _state.check_and_record_rate(session_id, MAX_REQUESTS_PER_MINUTE, 60.0)


def check_ip_rate_limit(client_ip: str, bucket: str, max_requests: int, window_s: int = 60) -> bool:
    """Sliding window per-client-IP rate limiter (cannot be bypassed by creating new sessions)."""
    key = f"ip:{bucket}:{client_ip}"
    return _state.check_and_record_rate(key, max_requests, float(window_s))


# ══════════════════════════════════════════════════════════════════════════════
# PIPELINE STATE MANAGEMENT
# ══════════════════════════════════════════════════════════════════════════════

def is_pipeline_active(session_id: str) -> bool:
    """Check if a pipeline is currently running for this session."""
    return _state.is_active(session_id)


# ══════════════════════════════════════════════════════════════════════════════
# GENUINENESS SCORING (Anti-Poisoning)
# ══════════════════════════════════════════════════════════════════════════════

def compute_genuineness_score(
    session_message_count: int,
    session_duration_seconds: int,
    feedback_type: str,
    corrected_verdict: str | None,
    feedback_note: str | None,
    session_id: str,
) -> float:
    """
    Compute a genuineness score (0.0 - 1.0) for user feedback.

    Scoring criteria:
      + session has >= 3 messages         (+0.30)
      + session lasted >= 60 seconds      (+0.20)
      + user wrote a feedback note        (+0.20)
      + feedback_type matches pattern     (+0.15)
        (negative + provided correction)
      + not a burst (>5 feedbacks/minute) (+0.15)

    Only feedback with score >= 0.5 is used for retraining.
    """
    score = 0.0

    # Session engagement: did the user actually interact?
    if session_message_count >= 3:
        score += 0.30

    # Session duration: has the user been around for at least a minute?
    if session_duration_seconds >= 60:
        score += 0.20

    # Feedback note: did the user explain their reasoning?
    if feedback_note and len(feedback_note.strip()) > 0:
        score += 0.20

    # Pattern match: negative feedback with a corrected verdict is more genuine
    if feedback_type == "negative" and corrected_verdict:
        score += 0.15
    elif feedback_type == "positive":
        # Positive feedback is slightly less informative but still valid
        score += 0.10

    # Burst detection: atomically check if this session submitted <5 feedbacks in last 60s
    feedback_key = f"feedback_{session_id}"
    if _state.count_and_record_rate(feedback_key, 60.0) < 5:
        score += 0.15

    # Anti-poisoning engagement gate: brand-new / zero-interaction sessions
    # cannot cross the 0.50 retraining threshold via notes/corrections alone.
    if session_message_count < 2:
        score = min(score, 0.35)
    elif session_message_count < 3 and session_duration_seconds < 30:
        score = min(score, 0.45)

    return min(score, 1.0)


# ══════════════════════════════════════════════════════════════════════════════
# REST ENDPOINTS
# ══════════════════════════════════════════════════════════════════════════════

# ── Serve Frontend ────────────────────────────────────────────────────────────

@app.get("/healthz")
async def healthz():
    """Unauthenticated liveness probe for container orchestrators."""
    return {"status": "ok"}


@app.get("/", response_class=HTMLResponse)
async def serve_index():
    """Serve the main SPA page (no-cache so browsers always pick up versioned static assets)."""
    index_path = os.path.join(FRONTEND_DIR, "index.html")
    if os.path.exists(index_path):
        return FileResponse(
            index_path,
            media_type="text/html",
            headers={"Cache-Control": "no-cache"},
        )
    return HTMLResponse(
        "<h1>Frontend not found</h1>"
        "<p>Create <code>frontend/index.html</code> to get started.</p>",
        status_code=200,
    )


@app.get("/favicon.ico", include_in_schema=False)
async def serve_favicon():
    """Serve the SVG shield icon cleanly to avoid /favicon.ico 404 console noise."""
    icon_path = os.path.join(FRONTEND_DIR, "favicon.svg")
    if os.path.exists(icon_path):
        return FileResponse(icon_path, media_type="image/svg+xml")
    return Response(status_code=204)


# ── Session Endpoints ────────────────────────────────────────────────────────

@app.get("/api/sessions")
async def list_sessions(request: Request):
    """List all sessions ordered by most recently updated."""
    if not check_ip_rate_limit(_get_client_ip(request), "sessions_list", REST_READ_RPM):
        raise HTTPException(status_code=429, detail="Too many requests. Please slow down.")
    sessions = await asyncio.to_thread(database.get_all_sessions)
    for s in sessions:
        s["is_active"] = _state.is_active(s["id"])
    return {"sessions": sessions}


@app.get("/api/sessions/search")
async def search_sessions(
    request: Request,
    q: str = Query(..., min_length=1, max_length=200, description="Search query"),
):
    """Search sessions by title substring (case-insensitive)."""
    if not check_ip_rate_limit(_get_client_ip(request), "search", REST_READ_RPM):
        raise HTTPException(status_code=429, detail="Too many search requests. Please slow down.")
    sessions = await asyncio.to_thread(database.search_sessions, q)
    for s in sessions:
        s["is_active"] = _state.is_active(s["id"])
    return {"sessions": sessions}


@app.post("/api/sessions", status_code=201)
async def create_session(request: Request):
    """Create a new chat session with a default title."""
    if not check_ip_rate_limit(_get_client_ip(request), "sessions", REST_SESSIONS_RPM):
        raise HTTPException(status_code=429, detail="Too many session creation requests. Please slow down.")
    session_id = str(uuid.uuid4())
    title = "New Chat"
    session = await asyncio.to_thread(database.create_session, session_id, title)
    return session


@app.delete("/api/sessions/{session_id}")
async def delete_session(request: Request, session_id: str):
    """Delete a session, cancel any active pipeline, close open sockets, and clean up state."""
    if not check_ip_rate_limit(_get_client_ip(request), "sessions_delete", REST_SESSIONS_RPM):
        raise HTTPException(status_code=429, detail="Too many delete requests. Please slow down.")
    session = await asyncio.to_thread(database.get_session, session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")

    # Signal cancellation before unlinking uploaded images so active vision tasks stop cleanly
    _state.cancel_session_pipeline(session_id)
    await asyncio.to_thread(database.delete_session, session_id)
    open_sockets = _state.cleanup_session(session_id)
    for sock in open_sockets:
        try:
            await sock.close(code=1000)
        except Exception:
            pass

    return {"status": "deleted", "session_id": session_id}


# ── Message Endpoints ────────────────────────────────────────────────────────

@app.get("/api/sessions/{session_id}/messages")
async def get_messages(request: Request, session_id: str):
    """Get all messages for a session, ordered chronologically."""
    if not check_ip_rate_limit(_get_client_ip(request), "messages_read", REST_READ_RPM):
        raise HTTPException(status_code=429, detail="Too many message requests. Please slow down.")
    session = await asyncio.to_thread(database.get_session, session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")

    messages = await asyncio.to_thread(database.get_session_messages, session_id)
    feedback_map = await asyncio.to_thread(database.get_session_feedback_map, session_id)
    # Parse JSON fields defensively, attach checked_at freshness date, and attach persisted feedback state
    for msg in messages:
        for field in ("claims_json", "sources_json", "highlights_json"):
            raw_val = msg.get(field)
            if raw_val:
                try:
                    parsed = json.loads(raw_val) if isinstance(raw_val, str) else raw_val
                    msg[field] = parsed if isinstance(parsed, list) else []
                except (json.JSONDecodeError, TypeError):
                    msg[field] = []
        raw_fa = msg.get("forensic_json")
        if raw_fa:
            try:
                parsed_fa = json.loads(raw_fa) if isinstance(raw_fa, str) else raw_fa
                msg["forensic_json"] = parsed_fa if isinstance(parsed_fa, dict) else None
            except (json.JSONDecodeError, TypeError):
                msg["forensic_json"] = None
        if isinstance(msg.get("forensic_json"), dict) and not msg.get("forensic_analysis"):
            msg["forensic_analysis"] = msg["forensic_json"]
        if (
            msg.get("role") == "assistant"
            and not msg.get("cancelled")
            and str(msg.get("verdict") or "").upper() not in ("", "CHAT", "NOT_A_CLAIM")
            and not msg.get("checked_at")
        ):
            checked_lbl = _format_checked_date_from_iso(msg.get("timestamp"))
            if checked_lbl:
                msg["checked_at"] = checked_lbl
        if msg.get("id") in feedback_map:
            msg["user_feedback"] = feedback_map[msg["id"]]
    return {"messages": messages, "is_active": is_pipeline_active(session_id)}


# ── Image Upload ──────────────────────────────────────────────────────────────

def _matches_image_magic(data: bytes, content_type: str) -> bool:
    """Verify actual leading magic bytes match the declared image MIME type."""
    if len(data) < 8:
        return False
    if content_type == "image/png":
        return data.startswith(b"\x89PNG\r\n\x1a\n")
    if content_type == "image/jpeg":
        return data.startswith(b"\xff\xd8\xff")
    if content_type == "image/gif":
        return data.startswith(b"GIF87a") or data.startswith(b"GIF89a")
    if content_type == "image/webp":
        return len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP"
    return False


def _validate_upload_image_path(image_path: str) -> str:
    """Verify a client-supplied image_path resolves strictly inside UPLOAD_DIR and is an existing file."""
    if not image_path or not isinstance(image_path, str):
        raise ValueError("Invalid image_path.")
    uploads_real = os.path.realpath(UPLOAD_DIR)
    clean_rel = image_path.strip().replace("\\", os.sep).replace("/", os.sep)
    if not clean_rel or os.path.isabs(clean_rel):
        raise ValueError("Invalid image path: absolute paths are not allowed.")
    # Resolve relative to BASE_DIR (for 'uploads/abc.png') or UPLOAD_DIR directly
    if clean_rel.startswith("uploads" + os.sep):
        rel_sub = clean_rel[len("uploads" + os.sep):]
        candidate = os.path.realpath(os.path.join(uploads_real, rel_sub))
    else:
        candidate = os.path.realpath(os.path.join(BASE_DIR, clean_rel))
    try:
        inside = os.path.commonpath([uploads_real, candidate]) == uploads_real and candidate != uploads_real
    except ValueError:
        inside = False
    if not inside or not os.path.isfile(candidate):
        raise ValueError("Invalid or inaccessible image attachment path.")
    return f"uploads/{os.path.relpath(candidate, uploads_real).replace(os.sep, '/')}"


def _validate_and_reencode_image(raw_bytes: bytes, content_type: str) -> bytes:
    """
    Decode uploaded image via Pillow under strict pixel/dimension caps to defeat
    decompression bombs, reject corrupt/polyglot files, and re-encode cleanly to
    strip EXIF/GPS metadata and trailing polyglot payloads.
    """
    from PIL import Image, ImageOps

    format_map = {
        "image/jpeg": ("JPEG", "JPEG"),
        "image/png": ("PNG", "PNG"),
        "image/gif": ("GIF", "GIF"),
        "image/webp": ("WEBP", "WEBP"),
    }
    expected_fmt, save_fmt = format_map[content_type]
    Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS

    try:
        with Image.open(io.BytesIO(raw_bytes)) as probe:
            if (probe.format or "").upper() != expected_fmt:
                raise ValueError("Image format mismatch.")
            width, height = probe.size
            if width <= 0 or height <= 0 or width > MAX_IMAGE_DIMENSION or height > MAX_IMAGE_DIMENSION:
                raise ValueError(f"Image dimensions exceed {MAX_IMAGE_DIMENSION}x{MAX_IMAGE_DIMENSION} limit.")
            if width * height > MAX_IMAGE_PIXELS:
                raise ValueError("Image pixel count exceeds safe limit.")
            probe.verify()

        with Image.open(io.BytesIO(raw_bytes)) as img:
            img = ImageOps.exif_transpose(img)
            out = io.BytesIO()
            if save_fmt == "JPEG":
                img.convert("RGB").save(out, format="JPEG", quality=92, optimize=True)
            elif save_fmt == "PNG":
                img.save(out, format="PNG")
            elif save_fmt == "GIF":
                img.info.pop("comment", None)
                img.save(out, format="GIF", comment=b"")
            else:
                img.save(out, format="WEBP", quality=90)
            return out.getvalue()
    except Image.DecompressionBombError as exc:
        raise ValueError("Image exceeds decompression bomb safety limit.") from exc
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f"Invalid or corrupted image file: {exc}") from exc


@app.post("/api/upload-image")
async def upload_image(request: Request, file: UploadFile = File(...)):
    """
    Upload an image for analysis.
    Streams with a strict 10MB ceiling (prevents OOM DoS), verifies magic bytes,
    decodes under Pillow decompression-bomb caps, and re-encodes to strip EXIF/polyglots.
    """
    if not check_ip_rate_limit(_get_client_ip(request), "upload", REST_UPLOAD_RPM):
        raise HTTPException(status_code=429, detail="Too many image uploads. Please slow down.")

    ALLOWED_EXT_MAP = {
        "image/jpeg": ".jpg",
        "image/png": ".png",
        "image/gif": ".gif",
        "image/webp": ".webp",
    }
    if file.content_type not in ALLOWED_EXT_MAP:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid file type: {file.content_type}. Allowed: {', '.join(ALLOWED_EXT_MAP.keys())}",
        )

    # Stream in 64KB chunks so oversized payloads abort immediately without exhausting RAM
    max_bytes = 10 * 1024 * 1024
    chunks: list[bytes] = []
    total_bytes = 0
    while True:
        chunk = await file.read(64 * 1024)
        if not chunk:
            break
        total_bytes += len(chunk)
        if total_bytes > max_bytes:
            raise HTTPException(status_code=400, detail="File too large. Max 10MB.")
        chunks.append(chunk)

    contents = b"".join(chunks)
    if not _matches_image_magic(contents, file.content_type):
        raise HTTPException(
            status_code=400,
            detail="Uploaded file bytes do not match declared image format.",
        )

    try:
        async with _PILLOW_SEMAPHORE:
            clean_bytes = await asyncio.to_thread(_validate_and_reencode_image, contents, file.content_type)
    except ValueError as img_err:
        raise HTTPException(status_code=400, detail=str(img_err))

    ext = ALLOWED_EXT_MAP[file.content_type]
    unique_name = f"{uuid.uuid4().hex}{ext}"
    save_path = os.path.join(UPLOAD_DIR, unique_name)

    def _write_file():
        os.makedirs(UPLOAD_DIR, exist_ok=True)
        with open(save_path, "wb") as f:
            f.write(clean_bytes)

    await asyncio.to_thread(_write_file)

    relative_path = f"uploads/{unique_name}"
    logger.info(f"📎 Image uploaded: {relative_path} ({len(clean_bytes)} bytes, EXIF stripped)")

    return {"image_path": relative_path, "filename": file.filename}


# ── Feedback Endpoint ─────────────────────────────────────────────────────────

async def auto_retrain_model():
    """Background task to automatically trigger model retraining."""
    global retrain_in_progress, _last_auto_retrain_fail_ts
    # [Fix #9] Lock prevents two concurrent retrain triggers
    async with _retrain_lock:
        if retrain_in_progress:
            return
        retrain_in_progress = True
    try:
        # Fetch genuine unused feedback
        unused_feedback = await asyncio.to_thread(
            database.get_genuine_unused_feedback,
            RETRAIN_MIN_GENUINENESS,
            RETRAIN_THRESHOLD,
        )
        if not unused_feedback:
            _last_auto_retrain_fail_ts = time.time()
            logger.info("🔄 Auto-retrain: not enough qualifying genuine feedback yet")
            return

        unused_count = len(unused_feedback)
        logger.info(f"🔄 Automatic background retraining started with {unused_count} genuine feedback entries...")

        # Run retraining in a background thread (CPU-bound)
        result = await asyncio.to_thread(retrain.run_retrain, unused_feedback)
        logger.info(f"🔄 Retrain result: {result.get('status')}")

        bad_ids = result.get("unprocessable_ids") or []
        if bad_ids:
            await asyncio.to_thread(database.mark_feedback_used, bad_ids)

        if result.get("status") == "success":
            fb_ids = result.get("used_feedback_ids") or [fb["id"] for fb in unused_feedback]
            await asyncio.to_thread(database.mark_feedback_used, fb_ids)
            _last_auto_retrain_fail_ts = 0.0
            logger.info(f"✅ Automatic retraining completed. Marked {len(fb_ids)} entries as used.")
        else:
            _last_auto_retrain_fail_ts = time.time()
            logger.warning(
                "⚠️ Auto-retrain did not succeed; cooling down %ds (retired %d unprocessable): %s",
                int(_AUTO_RETRAIN_FAIL_COOLDOWN_S),
                len(bad_ids),
                result.get("reason", result.get("status")),
            )
    except Exception as e:
        _last_auto_retrain_fail_ts = time.time()
        logger.error(f"❌ Automatic background retraining failed: {e}", exc_info=True)
    finally:
        async with _retrain_lock:
            retrain_in_progress = False


@app.post("/api/feedback")
async def submit_feedback(
    request: Request,
    background_tasks: BackgroundTasks,
    message_id: int = Form(...),
    session_id: str = Form(...),
    feedback_type: str = Form(...),  # "positive" or "negative"
    corrected_verdict: str | None = Form(None),
    feedback_note: str | None = Form(None, max_length=1000),
):
    """
    Submit user feedback (👍/👎) on an assistant verdict message.
    Computes genuineness score automatically for anti-poisoning.
    Auto-retraining only fires when AUTO_RETRAIN_ENABLED=true (disabled by default to prevent poisoning).
    """
    if not check_ip_rate_limit(_get_client_ip(request), "feedback", REST_FEEDBACK_RPM):
        raise HTTPException(status_code=429, detail="Too many feedback submissions. Please slow down.")
    if feedback_type not in ("positive", "negative"):
        raise HTTPException(status_code=400, detail="feedback_type must be 'positive' or 'negative'")

    if feedback_type == "negative" and not corrected_verdict:
        raise HTTPException(status_code=400, detail="Negative feedback must include corrected_verdict")

    if corrected_verdict and corrected_verdict not in ("REAL", "FAKE"):
        raise HTTPException(status_code=400, detail="corrected_verdict must be 'REAL' or 'FAKE'")

    session = await asyncio.to_thread(database.get_session, session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")

    message = await asyncio.to_thread(database.get_message, message_id)
    if not message:
        raise HTTPException(status_code=404, detail="Message not found")

    if message.get("session_id") != session_id:
        raise HTTPException(status_code=400, detail="Message does not belong to the provided session")

    if message.get("role") != "assistant" or message.get("cancelled"):
        raise HTTPException(status_code=400, detail="Feedback can only be submitted on completed assistant verdicts")

    orig_verdict_upper = str(message.get("verdict") or "").strip().upper()
    if orig_verdict_upper in ("CHAT", "NOT_A_CLAIM"):
        raise HTTPException(status_code=400, detail="Feedback can only be submitted on fact-check verdicts")
    if (
        feedback_type == "positive"
        and corrected_verdict
        and orig_verdict_upper in ("REAL", "FAKE")
        and corrected_verdict != orig_verdict_upper
    ):
        raise HTTPException(
            status_code=400,
            detail="Positive feedback cannot specify a corrected_verdict that conflicts with the original verdict",
        )
    if (
        feedback_type == "negative"
        and orig_verdict_upper in ("REAL", "FAKE")
        and corrected_verdict == orig_verdict_upper
    ):
        raise HTTPException(
            status_code=400,
            detail="Negative feedback corrected_verdict must differ from the original verdict",
        )

    if await asyncio.to_thread(database.has_feedback_for_message, session_id, message_id):
        raise HTTPException(status_code=409, detail="Feedback already submitted for this message")

    stats = await asyncio.to_thread(database.get_session_stats, session_id)

    genuineness = compute_genuineness_score(
        session_message_count=stats["message_count"],
        session_duration_seconds=stats["duration_seconds"],
        feedback_type=feedback_type,
        corrected_verdict=corrected_verdict,
        feedback_note=feedback_note,
        session_id=session_id,
    )

    raw_content_text = (message.get("content_text") or "").strip()
    extracted_claims_text = ""
    if message.get("claims_json"):
        try:
            parsed_claims = (
                json.loads(message["claims_json"])
                if isinstance(message["claims_json"], str)
                else message["claims_json"]
            )
            if isinstance(parsed_claims, list):
                extracted = [
                    str(c.get("claim", "")).strip()
                    for c in parsed_claims
                    if isinstance(c, dict) and c.get("claim")
                ]
                extracted_claims_text = " ".join(extracted).strip()
        except (json.JSONDecodeError, TypeError):
            pass

    # Prefer extracted claims whenever input was URL-scraped or image-OCR so RoBERTa never retrains on raw URLs/questions
    is_url_or_image_msg = bool(
        message.get("url")
        or message.get("image_path")
        or message.get("forensic_json")
        or (raw_content_text and sanitizer.detect_input_type(raw_content_text) == "url")
    )
    if is_url_or_image_msg and extracted_claims_text:
        retrain_text = extracted_claims_text
    else:
        retrain_text = raw_content_text or extracted_claims_text or None

    # Store feedback (catch IntegrityError for concurrent duplicate submission TOCTOU)
    try:
        fb_id = await asyncio.to_thread(
            database.add_feedback,
            message_id=message_id,
            session_id=session_id,
            feedback_type=feedback_type,
            corrected_verdict=corrected_verdict,
            original_verdict=message.get("verdict"),
            original_confidence=message.get("confidence"),
            content_text=retrain_text,
            feedback_note=feedback_note,
            session_message_count=stats["message_count"],
            session_duration_seconds=stats["duration_seconds"],
            genuineness_score=genuineness,
        )
    except sqlite3.IntegrityError:
        raise HTTPException(status_code=409, detail="Feedback already submitted for this message")

    logger.info(
        f"📝 Feedback #{fb_id}: {feedback_type} on msg #{message_id} "
        f"(genuineness: {genuineness:.2f})"
    )

    unused_count = await asyncio.to_thread(
        database.get_qualifying_unused_feedback_count,
        RETRAIN_MIN_GENUINENESS,
        max(200, RETRAIN_THRESHOLD),
    )

    # Trigger background retraining ONLY when explicitly enabled (anti-poisoning default: off)
    cooldown_ok = (time.time() - _last_auto_retrain_fail_ts) >= _AUTO_RETRAIN_FAIL_COOLDOWN_S
    if _is_auto_retrain_enabled() and unused_count >= RETRAIN_THRESHOLD and not retrain_in_progress and cooldown_ok:
        background_tasks.add_task(auto_retrain_model)

    return {
        "feedback_id": fb_id,
        "genuineness_score": round(genuineness, 2),
        "unused_feedback_count": unused_count,
        "retrain_available": unused_count >= RETRAIN_THRESHOLD,
    }


# ── Export Endpoint ───────────────────────────────────────────────────────────

@app.post("/api/export/{message_id}")
async def export_result(request: Request, message_id: int):
    """
    Generate a self-contained HTML file with the fact-check result.
    Includes verdict banner, per-claim table, conclusion, and clickable source links.
    All CSS embedded inline — no external dependencies.
    """
    if not check_ip_rate_limit(_get_client_ip(request), "export", REST_EXPORT_RPM):
        raise HTTPException(status_code=429, detail="Too many export requests. Please slow down.")
    message = await asyncio.to_thread(database.get_message, message_id)
    if not message:
        raise HTTPException(status_code=404, detail="Message not found")

    if message["role"] != "assistant" or message.get("cancelled"):
        raise HTTPException(status_code=400, detail="Can only export assistant verdict messages")
    if str(message.get("verdict") or "").strip().upper() in ("CHAT", "NOT_A_CLAIM"):
        raise HTTPException(status_code=400, detail="Cannot export conversational or non-claim replies")

    # Parse JSON fields defensively (guard against malformed non-list/non-dict payloads)
    claims = []
    sources = []
    highlights = []
    forensic_data = None
    if message.get("claims_json"):
        try:
            parsed_claims = json.loads(message["claims_json"]) if isinstance(message["claims_json"], str) else message["claims_json"]
            if isinstance(parsed_claims, list):
                claims = parsed_claims
        except (json.JSONDecodeError, TypeError):
            pass
    if message.get("sources_json"):
        try:
            parsed_sources = json.loads(message["sources_json"]) if isinstance(message["sources_json"], str) else message["sources_json"]
            if isinstance(parsed_sources, list):
                sources = parsed_sources
        except (json.JSONDecodeError, TypeError):
            pass
    if message.get("highlights_json"):
        try:
            parsed_hl = json.loads(message["highlights_json"]) if isinstance(message["highlights_json"], str) else message["highlights_json"]
            if isinstance(parsed_hl, list):
                highlights = parsed_hl
        except (json.JSONDecodeError, TypeError):
            pass
    if message.get("forensic_json"):
        try:
            parsed_fa = json.loads(message["forensic_json"]) if isinstance(message["forensic_json"], str) else message["forensic_json"]
            if isinstance(parsed_fa, dict) and parsed_fa:
                forensic_data = parsed_fa
        except (json.JSONDecodeError, TypeError):
            pass

    # Determine verdict color
    verdict = str(message.get("verdict") or "UNVERIFIED")
    verdict_escaped = _escape_html(verdict)
    verdict_colors = {
        "REAL": ("#10b981", "🟢"),
        "FAKE": ("#ef4444", "🔴"),
        "MIXED": ("#f59e0b", "🟡"),
        "UNVERIFIED": ("#6b7280", "⚪"),
    }
    color, icon = verdict_colors.get(verdict, ("#6b7280", "⚪"))
    confidence = message.get("confidence")
    confidence_pct = "N/A"
    if confidence is not None:
        try:
            conf_num = float(confidence)
            if math.isfinite(conf_num):
                confidence_pct = f"{max(0.0, min(1.0, conf_num)) * 100:.0f}%"
        except (TypeError, ValueError):
            confidence_pct = "N/A"

    # Build per-claim HTML rows (hiding internal ML/fusion-case telemetry to match the UI contract)
    claims_html = ""
    if claims:
        claims_rows = ""
        for i, c in enumerate(claims, 1):
            if not isinstance(c, dict):
                continue
            c_verdict = str(c.get("verdict") or "?")
            c_verdict_escaped = _escape_html(c_verdict)
            c_color, c_icon = verdict_colors.get(c_verdict, ("#6b7280", "⚪"))
            try:
                raw_c_conf = float(c.get("confidence")) if c.get("confidence") is not None else 0.0
                c_conf = max(0.0, min(1.0, raw_c_conf)) if math.isfinite(raw_c_conf) else 0.0
            except (TypeError, ValueError):
                c_conf = 0.0
            c_search_stance = _escape_html(str(c.get("search_stance") or "—"))
            c_search_evidence = _escape_html(str(c.get("search_evidence_level") or "—"))
            try:
                raw_sc = float(c.get("search_confidence")) if c.get("search_confidence") is not None else None
                c_search_conf = f"{max(0.0, min(1.0, raw_sc)) * 100:.0f}%" if (raw_sc is not None and math.isfinite(raw_sc)) else "—"
            except (TypeError, ValueError):
                c_search_conf = "—"

            # Style badges
            features = c.get("features") if isinstance(c.get("features"), dict) else {}
            style_badges = ""
            if features.get("caps_flag"):
                style_badges += '<span style="background:#fef2f2;color:#dc2626;padding:2px 6px;border-radius:4px;font-size:0.75em;font-weight:600;margin-right:4px;">🔠 HIGH CAPS</span>'
            if features.get("exclamation_flag"):
                excl_count = _escape_html(str(features.get("exclamation_count", "3+")))
                style_badges += f'<span style="background:#fffbeb;color:#d97706;padding:2px 6px;border-radius:4px;font-size:0.75em;font-weight:600;margin-right:4px;">❗ {excl_count} excl.</span>'
            if features.get("clickbait_matches"):
                style_badges += '<span style="background:#fdf2f8;color:#db2777;padding:2px 6px;border-radius:4px;font-size:0.75em;font-weight:600;">🎣 Clickbait</span>'

            claims_rows += f"""
            <tr>
                <td style="padding:8px;border-bottom:1px solid #e5e7eb;">{i}</td>
                <td style="padding:8px;border-bottom:1px solid #e5e7eb;">{_escape_html(str(c.get("claim") or ""))}</td>
                <td style="padding:8px;border-bottom:1px solid #e5e7eb;text-align:center;">
                    <span style="background:{c_color};color:white;padding:2px 10px;border-radius:12px;font-weight:600;font-size:0.85em;">
                        {c_icon} {c_verdict_escaped}
                    </span>
                </td>
                <td style="padding:8px;border-bottom:1px solid #e5e7eb;text-align:center;">{c_conf * 100:.0f}%</td>
            </tr>
            <tr>
                <td colspan="4" style="padding:4px 8px 10px;border-bottom:1px solid #e5e7eb;background:#f9fafb;">
                    <div style="font-size:0.8em;color:#6b7280;">
                        <span style="background:#dbeafe;color:#2563eb;padding:1px 6px;border-radius:4px;font-size:0.85em;font-weight:600;">
                            🔍 Search: {c_search_stance} · {c_search_evidence} · {c_search_conf}
                        </span>
                        {f'<div style="margin-top:4px;">{style_badges}</div>' if style_badges else ''}
                    </div>
                </td>
            </tr>"""
        claims_html = f"""
        <h3 style="margin-top:24px;color:#374151;">Per-Claim Breakdown</h3>
        <table style="width:100%;border-collapse:collapse;margin-top:8px;background:white;border-radius:8px;overflow:hidden;box-shadow:0 1px 3px rgba(0,0,0,0.1);">
            <thead>
                <tr style="background:#f9fafb;">
                    <th style="padding:10px;text-align:left;border-bottom:2px solid #e5e7eb;">#</th>
                    <th style="padding:10px;text-align:left;border-bottom:2px solid #e5e7eb;">Claim</th>
                    <th style="padding:10px;text-align:center;border-bottom:2px solid #e5e7eb;">Verdict</th>
                    <th style="padding:10px;text-align:center;border-bottom:2px solid #e5e7eb;">Confidence</th>
                </tr>
            </thead>
            <tbody>{claims_rows}</tbody>
        </table>"""

    # Build sources HTML (strictly allow http/https href to block javascript:/data: XSS)
    sources_html = ""
    if sources:
        source_links = ""
        for s in sources:
            if not isinstance(s, dict):
                continue
            title = _escape_html(str(s.get("title") or s.get("url") or "Source"))
            raw_url = str(s.get("url") or "").strip()
            parsed_u = urlparse(raw_url)
            pub_lbl = _escape_html(str(s.get("published_label") or s.get("published_at") or "").strip())
            date_suffix = f' <span style="color:#6b7280;font-size:12px;">({pub_lbl})</span>' if pub_lbl else ""
            if parsed_u.scheme.lower() in ("http", "https") and bool(parsed_u.netloc):
                source_links += (
                    f'<li style="margin-bottom:6px;"><a href="{_escape_html(raw_url)}" '
                    f'target="_blank" rel="noopener noreferrer" '
                    f'style="color:#2563eb;text-decoration:underline;">{title}</a>{date_suffix}</li>'
                )
            else:
                source_links += f'<li style="margin-bottom:6px;color:#374151;">{title}{date_suffix}</li>'
        if source_links:
            sources_html = f"""
        <h3 style="margin-top:24px;color:#374151;">Sources</h3>
        <ul style="padding-left:20px;">{source_links}</ul>"""

    # Build Visual Forensics HTML when available
    forensic_html = ""
    if forensic_data:
        f_verdict = _escape_html(str(forensic_data.get("verdict") or "UNVERIFIABLE").upper())
        try:
            f_conf_val = float(forensic_data.get("confidence"))
            f_conf_str = f"{f_conf_val * 100:.0f}%" if math.isfinite(f_conf_val) else "—"
        except (TypeError, ValueError):
            f_conf_str = "—"
        f_summary = _escape_html(str(forensic_data.get("summary") or ""))
        f_flags = forensic_data.get("red_flags") if isinstance(forensic_data.get("red_flags"), list) else []
        f_flags_html = ""
        if f_flags:
            flag_items = "".join(f"<li>{_escape_html(str(flg))}</li>" for flg in f_flags if flg)
            if flag_items:
                f_flags_html = f'<ul style="padding-left:20px;margin-top:6px;color:#b91c1c;">{flag_items}</ul>'
        forensic_html = f"""
        <h3 style="margin-top:24px;color:#374151;">Visual Forensic Investigation</h3>
        <p style="margin-top:6px;"><strong>Verdict:</strong> {f_verdict} ({f_conf_str})</p>
        {f'<p style="margin-top:4px;color:#4b5563;">{f_summary}</p>' if f_summary else ''}
        {f_flags_html}"""

    # Build highlights HTML
    highlights_html = ""
    if highlights:
        words = ", ".join(f'<span style="background:#fef3c7;padding:2px 6px;border-radius:4px;font-weight:600;">{_escape_html(str(w))}</span>' for w in highlights)
        highlights_html = f"""
        <h3 style="margin-top:24px;color:#374151;">Sensationalist Language Detected</h3>
        <p>{words}</p>"""

    # Format conclusion markdown bolding and preserve paragraph breaks
    raw_conclusion = message.get("conclusion") or "No conclusion available."
    escaped_conclusion = _escape_html(str(raw_conclusion))
    formatted_conclusion = re.sub(r'\*\*(.*?)\*\*', r'<strong class="highlight-sweep">\1</strong>', escaped_conclusion)
    formatted_conclusion = formatted_conclusion.replace("\n", "<br>")

    evidence_card_html = (
        f'<div class="card">{forensic_html}{sources_html}{highlights_html}</div>'
        if (forensic_html or sources_html or highlights_html)
        else ""
    )

    # Generate timestamp
    ts = _escape_html(str(message.get("timestamp") or datetime.now(timezone.utc).isoformat()))

    # Assemble self-contained HTML
    html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline';">
    <title>Fact-Check Result — {verdict_escaped}</title>
    <style>
        * {{ margin: 0; padding: 0; box-sizing: border-box; }}
        body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
               background: #f3f4f6; color: #1f2937; padding: 32px; line-height: 1.6; }}
        .container {{ max-width: 720px; margin: 0 auto; }}
        .verdict-banner {{ background: {color}; color: white; padding: 24px; border-radius: 12px;
                          text-align: center; margin-bottom: 24px; box-shadow: 0 4px 12px rgba(0,0,0,0.15); }}
        .verdict-banner h1 {{ font-size: 2em; margin-bottom: 4px; }}
        .verdict-banner .confidence {{ font-size: 1.2em; opacity: 0.9; }}
        .card {{ background: white; border-radius: 12px; padding: 24px; margin-bottom: 16px;
                box-shadow: 0 1px 3px rgba(0,0,0,0.1); }}
        .highlight-sweep {{ background: linear-gradient(120deg, rgba(255, 214, 10, 0.5) 0%, rgba(255, 159, 10, 0.4) 100%);
                            border-radius: 4px; padding: 2px 5px; font-weight: 700; color: #111; }}
        .footer {{ text-align: center; padding: 24px; color: #9ca3af; font-size: 0.85em; }}
    </style>
</head>
<body>
    <div class="container">
        <div class="verdict-banner">
            <h1>{icon} {verdict_escaped}</h1>
            <div class="confidence">Confidence: {confidence_pct}</div>
        </div>
        <div class="card">
            <h3 style="color:#374151;margin-bottom:12px;">Conclusion</h3>
            <p>{formatted_conclusion}</p>
        </div>
        {claims_html}
        {evidence_card_html}
        <div class="footer">
            <p>Generated on {ts}</p>
            <p>Powered by <strong>FNDS</strong> — Fake News Detection System</p>
            <p style="margin-top:8px;font-size:0.8em;">Click source links above to verify the evidence yourself.</p>
        </div>
    </div>
</body>
</html>"""

    export_name = f"factcheck_{message_id}_{uuid.uuid4().hex[:8]}.html"
    logger.info(f"📤 Export generated: {export_name}")

    return HTMLResponse(
        content=html_content,
        media_type="text/html",
        headers={"Content-Disposition": f'attachment; filename="{export_name}"'},
    )


def _escape_html(text: str) -> str:
    """Escape HTML special characters to prevent XSS."""
    if not text:
        return ""
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
        .replace("'", "&#x27;")
    )


# ── Model Status Endpoint ────────────────────────────────────────────────────

@app.get("/api/model-status")
async def model_status(request: Request):
    """
    Check the status of the ML model and feedback/retrain system.
    Returns: model loaded?, feedback count, retrain available?, retrain in progress?
    """
    if not check_ip_rate_limit(_get_client_ip(request), "model_status", REST_READ_RPM):
        raise HTTPException(status_code=429, detail="Too many status requests. Please slow down.")
    unused_count = await asyncio.to_thread(
        database.get_qualifying_unused_feedback_count,
        RETRAIN_MIN_GENUINENESS,
        max(200, RETRAIN_THRESHOLD),
    )

    # Offload get_model_info() off the asyncio event loop so model reload locks never freeze /healthz or WS
    model_loaded = ml_engine.is_model_loaded()
    ensemble_info = (
        await asyncio.to_thread(ml_engine.get_model_info)
        if hasattr(ml_engine, "get_model_info")
        else None
    )

    return {
        "model_loaded": model_loaded,
        "unused_feedback_count": unused_count,
        "retrain_threshold": RETRAIN_THRESHOLD,
        "retrain_available": unused_count >= RETRAIN_THRESHOLD,
        "retrain_in_progress": retrain_in_progress,
        "ensemble_info": ensemble_info,
    }


# ── Retrain Endpoint ─────────────────────────────────────────────────────────

@app.post("/api/retrain")
async def trigger_retrain(request: Request):
    """
    Trigger model retraining in a background thread.
    Protected by admin auth (ADMIN_API_KEY) and IP rate limiting.
    Checks prerequisites before starting; never deadlocks retrain_in_progress on error.
    """
    global retrain_in_progress

    _verify_admin_auth(request)
    if not check_ip_rate_limit(_get_client_ip(request), "retrain", REST_RETRAIN_RPM):
        raise HTTPException(status_code=429, detail="Too many retrain requests. Please wait.")

    async with _retrain_lock:
        if retrain_in_progress:
            raise HTTPException(status_code=409, detail="Retraining is already in progress")
        retrain_in_progress = True

    try:
        qualifying_feedback = await asyncio.to_thread(
            database.get_genuine_unused_feedback,
            RETRAIN_MIN_GENUINENESS,
            RETRAIN_THRESHOLD,
        )
        unused_count = len(qualifying_feedback)
        if unused_count < RETRAIN_THRESHOLD:
            actual_qualifying = await asyncio.to_thread(
                database.get_qualifying_unused_feedback_count,
                RETRAIN_MIN_GENUINENESS,
                max(200, RETRAIN_THRESHOLD),
            )
            raise HTTPException(
                status_code=400,
                detail=f"Not enough feedback for retraining. Have {actual_qualifying}, need {RETRAIN_THRESHOLD}.",
            )

        logger.info(f"🔄 Retrain triggered with {unused_count} qualifying feedback entries")

        async def _do_retrain():
            global retrain_in_progress
            try:
                result = await asyncio.to_thread(retrain.run_retrain, qualifying_feedback)
                logger.info(f"✅ Manual retrain completed: {result.get('status')}")

                bad_ids = result.get("unprocessable_ids") or []
                if bad_ids:
                    await asyncio.to_thread(database.mark_feedback_used, bad_ids)

                if result.get("status") == "success":
                    fb_ids = result.get("used_feedback_ids") or [fb["id"] for fb in qualifying_feedback]
                    await asyncio.to_thread(database.mark_feedback_used, fb_ids)
                else:
                    logger.warning(
                        "⚠️ Manual retraining did not succeed; preserving feedback: %s",
                        result.get("reason", result.get("status")),
                    )
            except Exception as e:
                logger.error(f"❌ Manual retrain failed: {e}", exc_info=True)
            finally:
                async with _retrain_lock:
                    retrain_in_progress = False

        _track_task(asyncio.create_task(_do_retrain()), label="manual_retrain")
    except Exception:
        async with _retrain_lock:
            retrain_in_progress = False
        raise

    return {
        "status": "Retraining started in background",
        "feedback_count": unused_count,
    }


# ══════════════════════════════════════════════════════════════════════════════
# WEBSOCKET HANDLER
# ══════════════════════════════════════════════════════════════════════════════

async def _safe_ws_send(websocket: WebSocket, payload: dict) -> bool:
    """Send JSON over WebSocket without raising on closed sockets."""
    try:
        await websocket.send_json(payload)
        return True
    except (WebSocketDisconnect, RuntimeError, Exception):
        return False


async def _broadcast_session(
    session_id: str,
    payload: dict,
    fallback_ws: WebSocket | None = None,
    run_token: int | None = None,
) -> None:
    """Send pipeline event to all live WebSockets for session_id and atomically sync state."""
    msg_type = payload.get("type")
    if msg_type == "progress":
        _state.set_progress(session_id, payload)
    elif msg_type in ("result", "cancelled", "error"):
        _state.finish_pipeline_terminal(session_id, run_token=run_token)

    sockets = _state.get_sockets(session_id)
    if not sockets and fallback_ws is not None:
        sockets = [fallback_ws]
    for sock in sockets:
        await _safe_ws_send(sock, payload)


async def heartbeat_watchdog(session_id: str):
    """
    Monitor client heartbeat while connected and enforce a hard 300s safety ceiling
    so background pipelines continue cleanly across session switches without leaking.
    """
    started_at = time.time()
    while _state.is_active(session_id):
        await asyncio.sleep(5)
        now = time.time()
        if (now - started_at) > 300:
            logger.warning(f"⏰ Session {session_id[:8]}... exceeded 300s max pipeline ceiling — cancelling")
            _state.cancel_session_pipeline(session_id)
            break
        if _state.session_connections(session_id) > 0:
            last_ping = _state.get_ping(session_id)
            if last_ping > 0 and (now - last_ping) > 120:
                logger.warning(f"💔 Session {session_id[:8]}... heartbeat timeout (120s) — auto-cancelling pipeline")
                _state.cancel_session_pipeline(session_id)
                break


def _extract_embedded_url(text: str) -> str | None:
    """Extract first http(s) URL from prose while preserving balanced parentheses (e.g. Wikipedia links)."""
    m = re.search(r"https?://[^\s<>\"']+", text or "")
    if not m:
        return None
    candidate = m.group(0).rstrip(".,;!?")
    while candidate.endswith(")") and candidate.count(")") > candidate.count("("):
        candidate = candidate[:-1].rstrip(".,;!?")
    return candidate or None


_TIME_SENSITIVE_QUERY_RE = re.compile(
    r"(?:\b("
    r"today|yesterday|tonight|tomorrow|last\s+week|this\s+week|next\s+week|"
    r"last\s+month|this\s+month|this\s+year|recently|just\s+now|just\s+released|"
    r"just\s+launched|latest|newest|currently|right\s+now|now|breaking|ongoing|going\s+on|"
    r"upcoming|live|update|released?|launched?|announced?|new\s+release|drop|dropped|"
    r"available|on\s+sale|out\s+now|is\s+out|came\s+out|yet|"
    r"iphone|galaxy|gpt|ios|gta|ps6|"
    r"banned?|approved|passed|signed|recalled?|bankrupt|acquired|merged|fired|resigned|"
    r"elections?|elected|sworn\s+in|arrested|convicted|died|dead|killed|still\s+alive|"
    r"war|conflict|ceasefire|strike|tariffs?|sanctions|earthquake|flood|cyclone|outbreak|"
    r"winner|won|win|beat|defeated|champion|match|score|finals?|world\s+cup|ipl|olympics|fifa|"
    r"premier\s+league|nba|nfl|ucl|cricket|wimbledon|f1|"
    r"price|rate|inflation|gdp|stock|bitcoin|crypto|gold|oil|tax|budget|repo\s+rate|"
    r"ruling|supreme\s+court|president|prime\s+minister|chief\s+minister|pm|cm|governor|"
    r"minister|mayor|pope|chancellor|chairman|ceo|captain|coach|richest|billionaire|"
    r"ranking|box\s+office|trailer|season|series|model|version|"
    r"abhi|aaj|kal|haal\s+hi|taza|naya|nayi|chal\s+raha|chal\s+rahi|"
    r"202[4-9]|203\d"
    r")\b|(?:आज|अभी|कल|ताज़ा|ताजा|नया|नई))",
    re.IGNORECASE,
)


def _is_time_sensitive_query(text: str) -> bool:
    """Return True for breaking/current-event/recent-release queries that should bypass extraction cache."""
    if not text or not isinstance(text, str):
        return False
    return bool(_TIME_SENSITIVE_QUERY_RE.search(text))


def _build_recent_history(session_id: str, max_messages: int = 6) -> list[dict]:
    """Load recent non-cancelled messages from a session for context-aware follow-ups."""
    try:
        rows = database.get_session_messages(session_id, limit=max_messages * 3)
    except Exception:
        return []
    history: list[dict] = []
    for row in rows:
        if row.get("cancelled"):
            # Drop the immediately preceding orphaned user prompt whose analysis was cancelled
            if history and history[-1].get("role") == "user":
                history.pop()
            continue
        role = str(row.get("role") or "").lower()
        if role == "user":
            u_text = str(row.get("content_text") or row.get("url") or "").strip()
            if u_text:
                history.append({"role": "user", "text": u_text[:240]})
        elif role == "assistant":
            claims_out: list[str] = []
            raw_claims = row.get("claims_json")
            if raw_claims:
                try:
                    parsed_c = json.loads(raw_claims) if isinstance(raw_claims, str) else raw_claims
                    if isinstance(parsed_c, list):
                        for item in parsed_c[:4]:
                            if isinstance(item, dict) and item.get("claim"):
                                claims_out.append(str(item["claim"]).strip()[:140])
                except (ValueError, TypeError):
                    pass
            sources_out: list[str] = []
            raw_sources = row.get("sources_json")
            if raw_sources:
                try:
                    parsed_s = json.loads(raw_sources) if isinstance(raw_sources, str) else raw_sources
                    if isinstance(parsed_s, list):
                        seen_s: set[str] = set()
                        for src in parsed_s[:5]:
                            if not isinstance(src, dict):
                                continue
                            label = str(src.get("title") or "").strip()
                            if not label and src.get("url"):
                                try:
                                    label = (urlparse(str(src["url"])).hostname or "").replace("www.", "")
                                except Exception:
                                    label = ""
                            if label and label not in seen_s:
                                seen_s.add(label)
                                sources_out.append(label[:70])
                except (ValueError, TypeError):
                    pass
            history.append({
                "role": "assistant",
                "verdict": row.get("verdict"),
                "confidence": row.get("confidence"),
                "conclusion": str(row.get("conclusion") or "").strip()[:320],
                "claims": claims_out,
                "sources": sources_out,
            })
    return history[-max_messages:]


_GENERIC_SESSION_TITLES = frozenset({
    "new chat",
    "greeting",
    "about fnds assistant",
    "conversation",
})


async def run_pipeline(
    session_id: str,
    input_data: dict,
    websocket: WebSocket,
    *,
    preclaimed: bool = False,
    run_token: int | None = None,
):
    """
    Execute the full analysis pipeline with real-time progress updates.

    Pipeline steps:
      1. Extract claims (+ generate session title)
      2-3. Verify each claim via DuckDuckGo Search + Deep Reading + LLM/NLI
      4. Run calibrated Option A ML Ensemble per claim (in parallel with search)
      5. Fuse search + ML + vision forensics per claim (cascading decision tree)
      6. Aggregate all claims into final verdict

    Supports cancellation at every step boundary.
    """
    if not preclaimed:
        run_token = _state.claim_pipeline_token(session_id)
        if run_token is None:
            await _safe_ws_send(websocket, {
                "type": "already_running",
                "message": "An analysis is already running for this session. Please wait.",
            })
            return

    if not check_rate_limit(session_id):
        _state.pop_active(session_id, run_token=run_token)
        await _safe_ws_send(websocket, {
            "type": "rate_limited",
            "message": f"Slow down! Max {MAX_REQUESTS_PER_MINUTE} analyses per minute.",
        })
        return

    run_cancel_event = threading.Event()
    current_task = asyncio.current_task()
    _state.register_pipeline_task(session_id, current_task, run_cancel_event, run_token=run_token)
    watchdog_task = asyncio.create_task(heartbeat_watchdog(session_id))
    ml_task: asyncio.Task | None = None
    cancel_handled = False

    def _is_cancelled() -> bool:
        if _state.get_cancel(session_id):
            run_cancel_event.set()
            return True
        return run_cancel_event.is_set()

    try:
        # Early cancel guard: closes the first-tick window between task claim and registration
        if _is_cancelled():
            cancel_handled = True
            await _handle_cancel(session_id, websocket, run_token=run_token)
            return
        raw_text = input_data.get("text")
        raw_image_path = input_data.get("image_path")
        raw_url = input_data.get("url")

        # Strict type checks prevent AttributeError/TypeError on malformed JSON payloads
        if raw_text is not None and not isinstance(raw_text, str):
            await _broadcast_session(session_id, {"type": "error", "message": "Invalid text input type."}, fallback_ws=websocket, run_token=run_token)
            return
        if raw_image_path is not None and not isinstance(raw_image_path, str):
            await _broadcast_session(session_id, {"type": "error", "message": "Invalid image_path type."}, fallback_ws=websocket, run_token=run_token)
            return
        if raw_url is not None and not isinstance(raw_url, str):
            await _broadcast_session(session_id, {"type": "error", "message": "Invalid url type."}, fallback_ws=websocket, run_token=run_token)
            return

        # Validate image_path strictly inside UPLOAD_DIR (blocks arbitrary file read / exfiltration)
        image_path = None
        if raw_image_path and raw_image_path.strip():
            try:
                image_path = _validate_upload_image_path(raw_image_path)
            except ValueError as e:
                await _broadcast_session(session_id, {"type": "error", "message": str(e)}, fallback_ws=websocket, run_token=run_token)
                return

        url = raw_url.strip() if (raw_url and raw_url.strip()) else None
        text = raw_text if (raw_text and raw_text.strip()) else None

        logger.info(
            f"🔍 Pipeline input → text={sanitizer.redact_secrets(text or '')!r:.80} | "
            f"image_path={image_path!r} | url={sanitizer.redact_secrets(url or '')!r}"
        )

        # Sanitize text (if whitespace-only alongside an image/URL, keep text=None instead of aborting)
        try:
            if text:
                text = sanitizer.sanitize_input(text)
            elif not image_path and not url:
                raise ValueError("Input text cannot be empty.")
        except ValueError as e:
            await _broadcast_session(session_id, {"type": "error", "message": str(e)}, fallback_ws=websocket, run_token=run_token)
            return

        # Pre-validate explicit/detected URL against SSRF before persisting or fetching
        input_type = sanitizer.detect_input_type(text) if text else "text"
        target_url = None
        if input_type == "url" and text:
            target_url = sanitizer.normalize_http_url(text)
        elif url:
            target_url = sanitizer.normalize_http_url(url)
        elif text:
            target_url = _extract_embedded_url(text)

        if target_url:
            try:
                target_url = await asyncio.to_thread(sanitizer.validate_public_url, target_url, True, True)
            except ValueError as ssrf_err:
                logger.warning(f"🚫 SSRF guard rejected pipeline URL {sanitizer.redact_secrets(target_url)!r}: {ssrf_err}")
                if url or (input_type == "url" and not image_path):
                    await _broadcast_session(
                        session_id,
                        {"type": "error", "message": "Invalid or disallowed URL. Only public http(s) URLs are allowed."},
                        fallback_ws=websocket,
                        run_token=run_token,
                    )
                    return
                # Embedded unsafe URL inside normal text: ignore the URL and analyze the text only
                target_url = None

        # Capture recent session history BEFORE saving the new user message (for follow-ups like "are you sure?")
        recent_history = await asyncio.to_thread(_build_recent_history, session_id)

        # Save user message to database (guard against concurrent session deletion)
        try:
            await asyncio.to_thread(
                database.add_message,
                session_id=session_id,
                role="user",
                content_text=text,
                image_path=image_path,
                url=target_url if (url or input_type == "url") else None,
            )
        except sqlite3.IntegrityError:
            logger.warning(f"Session {session_id} was deleted before user message save; aborting pipeline.")
            return

        total_steps = 6

        # ── Step 1: Extract claims ──
        await _broadcast_session(session_id, {
            "type": "progress",
            "step": 1,
            "total": total_steps,
            "step_title": "Extracting Claims & Visual OCR" if image_path else "Deconstructing Core Claims",
            "message": "📝 Extracting claims...",
        }, fallback_ws=websocket, run_token=run_token)

        if target_url and not image_path:
            await _broadcast_session(session_id, {
                "type": "progress",
                "step": 1,
                "total": total_steps,
                "step_title": "Fetching Article Content",
                "message": "🌐 Fetching URL content...",
            }, fallback_ws=websocket, run_token=run_token)
            active_browser = await _get_browser()
            scraped_text = await retriever.extract_article_text(target_url, active_browser)
            if scraped_text:
                combined_source = (
                    f"{text}\n\n[Scraped URL Content]\n{scraped_text}"
                    if text and input_type != "url"
                    else scraped_text
                )
                extraction = await extractor.extract_claims_from_url_content(target_url, combined_source)
            else:
                logger.warning(f"URL scraping failed for {sanitizer.redact_secrets(target_url[:60])}, falling back to raw extraction")
                extraction = await extractor.extract_claims(text=text or target_url, image_path=image_path)
        else:
            cached_result = None
            is_instant_chat = bool(
                text and not image_path and not target_url and extractor._detect_instant_chat_intent(text, recent_history)
            )
            is_followup_chat = bool(
                text and not image_path and not target_url and extractor._detect_followup_chat_intent(text, recent_history)
            )
            is_time_sensitive = bool(text and _is_time_sensitive_query(text))
            if (
                text
                and not image_path
                and not target_url
                and not recent_history
                and not is_instant_chat
                and not is_followup_chat
                and not is_time_sensitive
            ):
                cached_result = await asyncio.to_thread(cache.get_cached, text)

            if cached_result:
                extraction = cached_result
                logger.info(f"📦 Cache hit for input in session {session_id[:8]}...")
            else:
                # Preserve target_url context even when text + url + image are all submitted together
                effective_text = text
                if target_url:
                    if effective_text and target_url not in effective_text:
                        effective_text = f"{effective_text}\nReference URL: {target_url}"
                    elif not effective_text:
                        effective_text = target_url
                extraction = await extractor.extract_claims(
                    text=effective_text,
                    image_path=image_path,
                    conversation_history=recent_history if not image_path else None,
                )
                if (
                    text
                    and not image_path
                    and not target_url
                    and not recent_history
                    and not is_time_sensitive
                    and extraction.get("claims")
                    and not extraction.get("is_fallback")
                ):
                    await asyncio.to_thread(cache.set_cached, text, extraction)

        if extraction.get("title"):
            new_title = str(extraction["title"]).strip()[:160]
            ext_intent = str(extraction.get("intent") or "fact_check").strip().lower()
            cur_session = await asyncio.to_thread(database.get_session, session_id)
            cur_title = str((cur_session or {}).get("title") or "").strip()
            cur_is_default = cur_title.lower() in _GENERIC_SESSION_TITLES or not cur_title
            # Only set/replace title if session still has a default/generic title (or upgrade generic chat title on first fact-check)
            should_update_title = bool(new_title) and (
                cur_title.lower() == "new chat"
                or (cur_is_default and ext_intent == "fact_check")
            )
            if should_update_title and new_title != cur_title:
                await asyncio.to_thread(database.update_session_title, session_id, new_title)
                await _broadcast_session(session_id, {
                    "type": "title_updated",
                    "session_id": session_id,
                    "title": new_title,
                }, fallback_ws=websocket, run_token=run_token)

        if _is_cancelled():
            cancel_handled = True
            await _handle_cancel(session_id, websocket, run_token=run_token)
            return

        claims = extraction.get("claims") or []
        extraction_intent = str(extraction.get("intent") or "fact_check").strip().lower()

        # ── Fast-Path: Conversational ("chat"), Non-Verifiable Opinion ("non_claim"), or 0-claim extraction ──
        # Skips Web Search, ML Classifier, and Fusion so non-factual inputs never run a 0-claim UNVERIFIED (0%) pipeline.
        if (
            (extraction_intent in ("chat", "non_claim") and not claims and not image_path)
            or not claims
        ):
            effective_intent = extraction_intent if extraction_intent in ("chat", "non_claim") else "non_claim"
            chat_reply = extraction.get("chat_reply")
            if not isinstance(chat_reply, str) or not chat_reply.strip():
                chat_reply = await extractor.generate_chat_reply(
                    text or target_url or "",
                    intent=effective_intent,
                    language=str(extraction.get("language") or "en"),
                    conversation_history=recent_history,
                )

            if _is_cancelled():
                cancel_handled = True
                await _handle_cancel(session_id, websocket, run_token=run_token)
                return

            final_verdict = "CHAT" if effective_intent == "chat" else "NOT_A_CLAIM"
            result_data = {
                "intent": effective_intent,
                "verdict": final_verdict,
                "confidence": None,
                "conclusion": chat_reply,
                "claims": [],
                "sources": [],
                "highlights": [],
                "search_stance": None,
                "search_confidence": None,
                "search_evidence_level": None,
                "ml_label": None,
                "ml_confidence": None,
                "forensic_analysis": None,
            }

            if not await asyncio.to_thread(database.get_session, session_id):
                logger.warning(f"Session {session_id} was deleted during pipeline execution; skipping message save.")
                return

            try:
                msg_id = await asyncio.to_thread(
                    database.add_message,
                    session_id=session_id,
                    role="assistant",
                    content_text=text,
                    image_path=None,
                    url=target_url if (url or input_type == "url") else None,
                    claims_json="[]",
                    verdict=final_verdict,
                    confidence=None,
                    conclusion=chat_reply,
                    sources_json="[]",
                    highlights_json="[]",
                    forensic_json=None,
                )
            except sqlite3.IntegrityError:
                logger.warning(f"Session {session_id} was deleted during result save; skipping broadcast.")
                return

            result_data["id"] = msg_id
            result_data["message_id"] = msg_id

            await _broadcast_session(session_id, {
                "type": "result",
                "data": result_data,
            }, fallback_ws=websocket, run_token=run_token)

            logger.info(
                f"💬 Conversational fast-path complete for session {session_id[:8]}... → {final_verdict}"
            )
            return

        num_claims = len(claims)
        total_steps = 1 + num_claims + 3

        # ── Steps 2..N+2: Run Web Search + ML Ensemble IN PARALLEL ──
        await _broadcast_session(session_id, {
            "type": "progress",
            "step": 2,
            "total": total_steps,
            "step_title": f"Grounding {num_claims} Claim(s) + ML Ensemble",
            "message": f"⚡ Checking {num_claims} claim(s) via live web search & ML ensemble in parallel...",
        }, fallback_ws=websocket)

        def _run_ml_all(claim_items: list[dict]) -> list[dict]:
            out = []
            for c in claim_items:
                if run_cancel_event.is_set() or _state.get_cancel(session_id):
                    run_cancel_event.set()
                    break
                r = ml_engine.analyze(c["claim"])
                r["claim"] = c["claim"]
                out.append(r)
            return out

        ml_task = asyncio.create_task(asyncio.to_thread(_run_ml_all, claims))

        search_sem = asyncio.Semaphore(3)
        completed_search = 0

        async def _verify_one(claim_obj: dict) -> dict:
            nonlocal completed_search
            async with search_sem:
                if _is_cancelled():
                    return {"claim": claim_obj["claim"], "stance": "INCONCLUSIVE", "evidence_level": "NONE", "sources": [], "source_count": 0, "supports_count": 0, "contradicts_count": 0, "conclusion": "Cancelled"}
                res = await retriever.verify_claim(
                    claim_text=claim_obj["claim"],
                    entities=claim_obj.get("entities", []),
                    category=claim_obj.get("category", "general"),
                    browser=await _get_browser(),
                )
                completed_search += 1
                await _broadcast_session(session_id, {
                    "type": "progress",
                    "step": 1 + completed_search,
                    "total": total_steps,
                    "step_title": f"Grounded Claim {completed_search} of {num_claims}",
                    "message": f"🌐 Verified claim {completed_search}/{num_claims}...",
                }, fallback_ws=websocket)
                return res

        raw_search_results = await asyncio.gather(*(_verify_one(c) for c in claims), return_exceptions=True)
        search_results = []
        for c_obj, s_res in zip(claims, raw_search_results):
            if isinstance(s_res, BaseException):
                if isinstance(s_res, asyncio.CancelledError):
                    raise s_res
                logger.warning(f"⚠️ Single-claim retrieval failed gracefully: {sanitizer.redact_secrets(str(s_res))}")
                search_results.append({
                    "claim": c_obj["claim"],
                    "stance": "INCONCLUSIVE",
                    "evidence_level": "NONE",
                    "evidence_origin": "none",
                    "sources": [],
                    "source_count": 0,
                    "supports_count": 0,
                    "contradicts_count": 0,
                    "conclusion": "Web retrieval failed for this claim.",
                    "checked_at": retriever._current_short_date_str(),
                })
            else:
                search_results.append(s_res)

        if _is_cancelled():
            ml_task.cancel()
            cancel_handled = True
            await _handle_cancel(session_id, websocket, run_token=run_token)
            return

        # ── Step N+2: Collect parallel ML results ──
        ml_step = 2 + num_claims
        await _broadcast_session(session_id, {
            "type": "progress",
            "step": ml_step,
            "total": total_steps,
            "step_title": "Calibrated Option A ML Ensemble",
            "message": "🤖 Finalizing calibrated ML ensemble scores...",
        }, fallback_ws=websocket, run_token=run_token)

        ml_results = await ml_task
        if _is_cancelled():
            cancel_handled = True
            await _handle_cancel(session_id, websocket, run_token=run_token)
            return

        # ── Step N+3: Fuse search + ML per claim ──
        fuse_step = ml_step + 1
        await _broadcast_session(session_id, {
            "type": "progress",
            "step": fuse_step,
            "total": total_steps,
            "step_title": "Cascading Fusion Decision Engine",
            "message": "⚖️ Combining search + ML results per claim...",
        }, fallback_ws=websocket, run_token=run_token)

        forensic_analysis = extraction.get("forensic_analysis")
        claim_verdicts = []
        for s_result, m_result in zip(search_results, ml_results):
            fused = fusion.fuse_claim(s_result, m_result, forensic_analysis=forensic_analysis)
            claim_verdicts.append(fused)

        # ── Step N+4: Aggregate verdicts ──
        agg_step = fuse_step + 1
        await _broadcast_session(session_id, {
            "type": "progress",
            "step": agg_step,
            "total": total_steps,
            "step_title": "Generating Multimodal Synthesis",
            "message": "📊 Generating aggregate verdict...",
        }, fallback_ws=websocket, run_token=run_token)

        final_verdict, final_confidence = fusion.aggregate_claims(claim_verdicts)

        # Collect ALL highlights across all claims + deduplicated top 5 sources
        all_sources = []
        seen_urls = set()
        all_highlights = []
        for cv in claim_verdicts:
            all_highlights.extend(cv.get("highlights", []))
            if len(all_sources) < 5:
                for src in cv.get("sources", []):
                    src_url = src.get("url")
                    if src_url and src_url not in seen_urls:
                        seen_urls.add(src_url)
                        all_sources.append(src)
                        if len(all_sources) >= 5:
                            break

        claim_categories = [
            c.get("category", "general")
            for c in claims
            if isinstance(c, dict) and c.get("category")
        ]
        input_mode = "image" if image_path else ("url" if target_url else "text")
        overall_conclusion = await extractor.generate_ai_overview(
            text or target_url or "Uploaded Screenshot Claim",
            claim_verdicts,
            overall_verdict=final_verdict,
            overall_confidence=final_confidence,
            categories=claim_categories,
            forensic_analysis=forensic_analysis,
            input_mode=input_mode,
        )

        if _is_cancelled():
            cancel_handled = True
            await _handle_cancel(session_id, websocket, run_token=run_token)
            return

        first_cv = claim_verdicts[0] if claim_verdicts else {}
        stored_confidence = round(float(final_confidence), 4)
        result_data = {
            "verdict": final_verdict,
            "confidence": stored_confidence,
            "conclusion": overall_conclusion,
            "claims": claim_verdicts,
            "sources": all_sources,
            "checked_at": retriever._current_short_date_str(),
            "highlights": list(set(all_highlights)),
            "search_stance": first_cv.get("search_stance"),
            "search_confidence": first_cv.get("search_confidence"),
            "search_evidence_level": first_cv.get("search_evidence_level"),
            "ml_label": first_cv.get("ml_label"),
            "ml_confidence": first_cv.get("ml_confidence"),
            "forensic_analysis": extraction.get("forensic_analysis"),
        }

        if not await asyncio.to_thread(database.get_session, session_id):
            logger.warning(f"Session {session_id} was deleted during pipeline execution; skipping message save.")
            return

        try:
            msg_id = await asyncio.to_thread(
                database.add_message,
                session_id=session_id,
                role="assistant",
                content_text=text,
                image_path=image_path,
                url=target_url if (url or input_type == "url") else None,
                claims_json=json.dumps(claim_verdicts),
                verdict=final_verdict,
                confidence=stored_confidence,
                conclusion=overall_conclusion,
                sources_json=json.dumps(all_sources),
                highlights_json=json.dumps(list(set(all_highlights))),
                forensic_json=json.dumps(forensic_analysis) if forensic_analysis else None,
                search_stance=result_data.get("search_stance"),
                search_confidence=result_data.get("search_confidence"),
                search_evidence_level=result_data.get("search_evidence_level"),
                ml_label=result_data.get("ml_label"),
                ml_confidence=result_data.get("ml_confidence"),
            )
        except sqlite3.IntegrityError:
            logger.warning(f"Session {session_id} was deleted during result save; skipping broadcast.")
            return

        result_data["id"] = msg_id
        result_data["message_id"] = msg_id

        await _broadcast_session(session_id, {
            "type": "result",
            "data": result_data,
        }, fallback_ws=websocket, run_token=run_token)

        logger.info(
            f"✅ Pipeline complete for session {session_id[:8]}... → "
            f"{final_verdict} ({final_confidence:.0%})"
        )

    except asyncio.CancelledError:
        run_cancel_event.set()
        _state.unregister_pipeline_task(session_id, current_task, run_token=run_token)
        if ml_task is not None and not ml_task.done():
            ml_task.cancel()
        if not cancel_handled:
            cancel_handled = True
            await _handle_cancel(session_id, websocket, run_token=run_token)
        return
    except Exception as e:
        logger.error(f"❌ Pipeline error for session {session_id[:8]}...: {e}", exc_info=True)
        await _broadcast_session(session_id, {
            "type": "error",
            "message": "An internal error occurred during analysis. Please try again.",
        }, fallback_ws=websocket, run_token=run_token)
    finally:
        run_cancel_event.set()
        if ml_task is not None:
            if not ml_task.done():
                ml_task.cancel()
            elif not ml_task.cancelled():
                _ = ml_task.exception()
        watchdog_task.cancel()
        # Only release session pipeline state if THIS run/task still owns the session (never clobber a newer run)
        _state.release_pipeline_if_owner(session_id, current_task, run_token=run_token)
        if not await asyncio.to_thread(database.get_session, session_id):
            _state.cleanup_session(session_id)


async def _handle_cancel(session_id: str, websocket: WebSocket, run_token: int | None = None):
    """Handle pipeline cancellation — persist DB row BEFORE releasing active slot & broadcasting cancelled."""
    if await asyncio.to_thread(database.get_session, session_id):
        try:
            await asyncio.to_thread(
                database.add_message,
                session_id=session_id,
                role="assistant",
                content_text="⏹️ User stopped the analysis",
                cancelled=1,
            )
        except sqlite3.IntegrityError:
            pass
    await _broadcast_session(session_id, {"type": "cancelled"}, fallback_ws=websocket, run_token=run_token)
    logger.info(f"⏹️ Pipeline cancelled for session {session_id[:8]}...")


@app.websocket("/ws/{session_id}")
async def websocket_endpoint(websocket: WebSocket, session_id: str):
    """
    WebSocket endpoint for real-time analysis pipeline communication.
    Enforces Origin allowlist (CSWSH), optional API key auth, connection caps,
    payload size cap, and per-IP rate limiting.
    """
    origin = (websocket.headers.get("origin") or "").strip().rstrip("/").lower()
    host_header = websocket.headers.get("host") or ""
    if origin and not _is_origin_allowed(origin, host_header, _get_effective_scheme(websocket)):
        logger.warning(f"🚫 Rejected WebSocket from disallowed Origin: {origin!r}")
        await websocket.close(code=1008)
        return

    expected_api_key = _get_fnds_api_key()
    if expected_api_key:
        ws_key = _extract_bearer_or_header(websocket.headers, "x-api-key") or (websocket.query_params.get("api_key") or "").strip()
        if not ws_key or not hmac.compare_digest(ws_key, expected_api_key):
            await websocket.close(code=1008)
            return

    conn_id = uuid.uuid4().hex
    client_ip = _get_client_ip(websocket)
    if not _state.try_add_connection(
        session_id,
        conn_id,
        MAX_WS_TOTAL_CONNECTIONS,
        MAX_WS_CONNECTIONS_PER_SESSION,
        client_ip=client_ip,
        max_per_ip=MAX_WS_CONNECTIONS_PER_IP,
    ):
        await websocket.close(code=1013)
        return

    try:
        await websocket.accept()
        logger.info(f"🔗 WebSocket connected: session {session_id[:8]}...")

        # Verify session exists BEFORE binding socket (prevents post-terminal reconnect race)
        session = await asyncio.to_thread(database.get_session, session_id)
        if not session:
            await _safe_ws_send(websocket, {
                "type": "error",
                "message": "Session not found. Create a session first.",
            })
            await websocket.close()
            _state.remove_connection(session_id, conn_id)
            return

        # Atomically bind socket and snapshot active pipeline + progress state
        active_now, latest_prog = _state.bind_socket_and_snapshot(session_id, conn_id, websocket)
        if active_now:
            await _safe_ws_send(websocket, latest_prog or {
                "type": "progress",
                "step": 1,
                "total": 6,
                "step_title": "Verification Running in Background",
                "message": "🔄 Reconnected to active verification pipeline...",
            })
    except BaseException:
        _state.remove_connection(session_id, conn_id)
        raise

    _state.set_ping(session_id, time.time())

    try:
        while True:
            try:
                raw = await websocket.receive_text()
            except KeyError:
                await _safe_ws_send(websocket, {
                    "type": "error",
                    "message": "Binary WebSocket frames are not supported; send JSON text.",
                })
                continue
            if len(raw.encode("utf-8")) > MAX_WS_PAYLOAD_BYTES:
                await _safe_ws_send(websocket, {
                    "type": "error",
                    "message": "Message payload too large.",
                })
                continue

            try:
                msg = json.loads(raw)
            except json.JSONDecodeError:
                await _safe_ws_send(websocket, {
                    "type": "error",
                    "message": "Invalid JSON message.",
                })
                continue

            if not isinstance(msg, dict):
                await _safe_ws_send(websocket, {
                    "type": "error",
                    "message": "Message payload must be a JSON object.",
                })
                continue

            msg_type = msg.get("type")

            # Never drop user Stop requests behind generic frame throttling
            if msg_type == "cancel":
                if is_pipeline_active(session_id):
                    if _state.cancel_session_pipeline(session_id):
                        logger.info(f"⏹️ Cancel requested for session {session_id[:8]}... — interrupting active pipeline")
                else:
                    # Reply cancelled even if pipeline already finished so stale clients unlock cleanly
                    await _safe_ws_send(websocket, {"type": "cancelled"})
                continue

            if not check_ip_rate_limit(client_ip, "ws_frames", WS_FRAMES_RPM):
                await _safe_ws_send(websocket, {
                    "type": "rate_limited",
                    "message": "Rate limit exceeded. Please slow down.",
                })
                continue

            if msg_type == "ping":
                _state.set_ping(session_id, time.time())
                await _safe_ws_send(websocket, {"type": "pong"})
                continue

            if msg_type == "analyze":
                input_data = {
                    "text": msg.get("text"),
                    "image_path": msg.get("image_path"),
                    "url": msg.get("url"),
                }

                if not any(v for v in input_data.values() if isinstance(v, str) and v.strip()):
                    await _safe_ws_send(websocket, {
                        "type": "error",
                        "message": "Please provide text, a URL, or an image to analyze.",
                    })
                    continue

                if not check_ip_rate_limit(client_ip, "ws_analyze", max(MAX_REQUESTS_PER_MINUTE * 2, 20)):
                    await _safe_ws_send(websocket, {
                        "type": "rate_limited",
                        "message": "Too many analysis requests from your client. Please wait a minute.",
                    })
                    continue

                run_token = _state.claim_pipeline_token(session_id)
                if run_token is None:
                    await _safe_ws_send(websocket, {
                        "type": "already_running",
                        "message": "An analysis is already running for this session. Wait or click Stop.",
                    })
                    continue

                _track_task(
                    asyncio.create_task(
                        run_pipeline(session_id, input_data, websocket, preclaimed=True, run_token=run_token)
                    ),
                    label=f"pipeline_{session_id[:8]}",
                )

            else:
                await _safe_ws_send(websocket, {
                    "type": "error",
                    "message": "Unknown message type.",
                })

    except WebSocketDisconnect:
        logger.info(f"🔌 WebSocket disconnected: session {session_id[:8]}...")
    except Exception as e:
        logger.error(f"❌ WebSocket error: {e}", exc_info=True)
    finally:
        remaining_conns = _state.remove_connection(session_id, conn_id)
        if remaining_conns == 0:
            # Allow running pipelines to finish cleanly in the background when user switches chats!
            # Explicit Stop (cancel) or DELETE /api/sessions/{id} handles cancellation.
            _state.pop_ping(session_id)


# ══════════════════════════════════════════════════════════════════════════════
# ENTRY POINT
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "main:app",
        host=HOST,
        port=PORT,
        reload=False,
        log_level="info",
        ws_max_size=MAX_WS_PAYLOAD_BYTES,
    )
