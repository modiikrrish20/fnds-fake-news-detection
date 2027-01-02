"""
database.py — SQLite database layer for the Hybrid Fake News Detection System.

Four tables:
  - sessions: Chat sessions with Gemini-generated smart titles
  - messages: Chat messages (user + assistant) with per-claim JSON support
  - feedback: User feedback with genuineness scoring for anti-poisoning
  - claim_cache: SHA-256 keyed claim extraction cache with TTL

All timestamps use ISO 8601 format. Session IDs are UUID4 strings; row IDs are autoincrement integers.
"""

from __future__ import annotations

import json
import math
import sqlite3
import os
import time
from datetime import datetime, timezone
from contextlib import contextmanager

DB_PATH = os.getenv("FNDS_DB_PATH") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "fnds.db")

# ── Schema ────────────────────────────────────────────────────────────────────

SCHEMA_SQL = """
-- Table 1: Chat sessions
CREATE TABLE IF NOT EXISTS sessions (
    id TEXT PRIMARY KEY,                -- UUID4
    title TEXT NOT NULL,                -- Gemini-generated smart title (5-7 words)
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Table 2: Chat messages (user + assistant)
CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,           -- FK → sessions.id
    role TEXT NOT NULL,                 -- 'user' or 'assistant'
    content_text TEXT,                  -- The message text
    image_path TEXT,                    -- Path to saved image in uploads/
    url TEXT,                           -- URL submitted by user (if any)
    -- Per-claim results stored as JSON array (multi-claim support)
    claims_json TEXT,                   -- JSON array of per-claim verdicts
    -- Aggregate verdict (overall)
    verdict TEXT,                       -- 'REAL', 'FAKE', 'MIXED', 'UNVERIFIED'
    confidence REAL,                    -- 0.0 - 1.0 (calibrated)
    conclusion TEXT,                    -- Overall conclusion paragraph
    sources_json TEXT,                  -- JSON array of {title, url} source objects
    highlights_json TEXT,               -- JSON array of sensationalist words found
    forensic_json TEXT,                 -- JSON object of Qwen VL forensic analysis (if image)
    -- Raw pipeline outputs (for debugging / retraining)
    search_stance TEXT,
    search_confidence REAL,
    search_evidence_level TEXT,
    ml_label TEXT,
    ml_confidence REAL,
    cancelled INTEGER DEFAULT 0,        -- 1 if user stopped the analysis
    timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (session_id) REFERENCES sessions(id)
);

-- Table 3: User feedback with genuineness tracking
CREATE TABLE IF NOT EXISTS feedback (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    message_id INTEGER NOT NULL,
    session_id TEXT NOT NULL,
    feedback_type TEXT NOT NULL,         -- 'positive' or 'negative'
    corrected_verdict TEXT,              -- User's corrected label (negative only)
    original_verdict TEXT,
    original_confidence REAL,
    content_text TEXT,                   -- Analyzed text (for retraining)
    feedback_note TEXT,                  -- Optional free-text
    -- Genuineness tracking (anti-poisoning)
    session_message_count INTEGER,       -- How many messages in this session
    session_duration_seconds INTEGER,    -- How long the session has been active
    genuineness_score REAL,              -- Computed score (0.0 - 1.0)
    used_in_retrain INTEGER DEFAULT 0,   -- 0 = unused, 1 = used
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (message_id) REFERENCES messages(id),
    FOREIGN KEY (session_id) REFERENCES sessions(id)
);

-- Table 4: Claim-level extraction cache
CREATE TABLE IF NOT EXISTS claim_cache (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    cache_key TEXT UNIQUE NOT NULL,      -- SHA-256(claim_text + model_version)
    result_json TEXT NOT NULL,           -- Cached extraction/search result as JSON
    model_version TEXT NOT NULL,         -- Model version used to generate this result
    created_at REAL NOT NULL             -- Unix timestamp for TTL checks
);

-- Indexes for common query patterns
CREATE INDEX IF NOT EXISTS idx_sessions_updated_at ON sessions(updated_at DESC);
CREATE INDEX IF NOT EXISTS idx_messages_session_order ON messages(session_id, timestamp, id);
CREATE INDEX IF NOT EXISTS idx_feedback_message_id ON feedback(message_id);
CREATE INDEX IF NOT EXISTS idx_feedback_unused ON feedback(used_in_retrain, genuineness_score);
CREATE UNIQUE INDEX IF NOT EXISTS idx_feedback_unique_session_msg ON feedback(session_id, message_id);
CREATE INDEX IF NOT EXISTS idx_claim_cache_created_at ON claim_cache(created_at);
"""


# ── Connection Management ─────────────────────────────────────────────────────

@contextmanager
def get_db():
    """Context manager for database connections with FK enforcement and busy timeout."""
    if DB_PATH and DB_PATH != ":memory:":
        parent_dir = os.path.dirname(os.path.abspath(DB_PATH))
        if parent_dir:
            os.makedirs(parent_dir, exist_ok=True)
    conn = sqlite3.connect(DB_PATH, timeout=30.0)
    try:
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys=ON")
        conn.execute("PRAGMA busy_timeout=30000")
        conn.execute("PRAGMA synchronous=NORMAL")
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db():
    """Initialize the database by creating all tables, indexes, and lightweight column migrations."""
    with get_db() as conn:
        conn.execute("PRAGMA journal_mode=WAL")
        # Deduplicate legacy feedback rows before enforcing UNIQUE(session_id, message_id)
        has_fb = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='feedback'"
        ).fetchone()
        if has_fb:
            conn.execute(
                """DELETE FROM feedback WHERE id NOT IN (
                       SELECT MIN(id) FROM feedback GROUP BY session_id, message_id
                   )"""
            )
            conn.commit()
        conn.executescript(SCHEMA_SQL)
        # Drop legacy redundant indexes if present
        conn.execute("DROP INDEX IF EXISTS idx_claim_cache_key")
        conn.execute("DROP INDEX IF EXISTS idx_messages_session_id")
        conn.execute("DROP INDEX IF EXISTS idx_feedback_session_id")
        # Idempotent migration for existing databases missing forensic_json
        cols = {row["name"] for row in conn.execute("PRAGMA table_info(messages)").fetchall()}
        if "forensic_json" not in cols:
            conn.execute("ALTER TABLE messages ADD COLUMN forensic_json TEXT")

    # Enforce owner-only permissions on SQLite database & WAL sidecar files (best-effort on POSIX)
    for db_file in (DB_PATH, f"{DB_PATH}-wal", f"{DB_PATH}-shm"):
        try:
            if os.path.isfile(db_file):
                os.chmod(db_file, 0o600)
        except OSError:
            pass


# ── Session CRUD ──────────────────────────────────────────────────────────────

def create_session(session_id: str, title: str) -> dict:
    """Create a new chat session. Returns the created session as a dict."""
    now = datetime.now(timezone.utc).isoformat()
    with get_db() as conn:
        conn.execute(
            "INSERT INTO sessions (id, title, created_at, updated_at) VALUES (?, ?, ?, ?)",
            (session_id, title, now, now),
        )
    return {"id": session_id, "title": title, "created_at": now, "updated_at": now}


def get_all_sessions(limit: int = 200) -> list[dict]:
    """Get sessions ordered by most recently updated first (bounded)."""
    safe_limit = max(1, min(int(limit), 1000))
    with get_db() as conn:
        rows = conn.execute(
            "SELECT id, title, created_at, updated_at FROM sessions ORDER BY updated_at DESC LIMIT ?",
            (safe_limit,),
        ).fetchall()
    return [dict(r) for r in rows]


def search_sessions(query: str, limit: int = 200) -> list[dict]:
    """Search sessions by title substring (case-insensitive, bounded)."""
    # [Fix #7] Escape LIKE wildcards so user input is matched literally
    escaped = query.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
    safe_limit = max(1, min(int(limit), 1000))
    with get_db() as conn:
        rows = conn.execute(
            "SELECT id, title, created_at, updated_at FROM sessions "
            "WHERE title LIKE ? ESCAPE '\\' ORDER BY updated_at DESC LIMIT ?",
            (f"%{escaped}%", safe_limit),
        ).fetchall()
    return [dict(r) for r in rows]


def update_session_title(session_id: str, title: str) -> None:
    """Update a session's title (e.g., after Gemini generates a smart title)."""
    now = datetime.now(timezone.utc).isoformat()
    with get_db() as conn:
        conn.execute(
            "UPDATE sessions SET title = ?, updated_at = ? WHERE id = ?",
            (title, now, session_id),
        )


def delete_session(session_id: str) -> None:
    """Delete a session and cascade-delete its messages, feedback, and uploaded assets safely."""
    base_dir = os.path.dirname(os.path.abspath(__file__))
    uploads_dir = os.path.realpath(os.path.join(base_dir, "uploads"))
    files_to_delete: list[str] = []

    with get_db() as conn:
        conn.execute("BEGIN IMMEDIATE")
        rows = conn.execute(
            "SELECT image_path FROM messages WHERE session_id = ? AND image_path IS NOT NULL",
            (session_id,),
        ).fetchall()
        for r in rows:
            img = r["image_path"]
            if img and isinstance(img, str) and not os.path.isabs(img):
                # Do not unlink an uploaded asset if another session still references it
                shared = conn.execute(
                    "SELECT 1 FROM messages WHERE image_path = ? AND session_id != ? LIMIT 1",
                    (img, session_id),
                ).fetchone()
                if shared:
                    continue
                clean_rel = img.replace("/", os.sep).replace("\\", os.sep)
                candidate = os.path.realpath(os.path.join(base_dir, clean_rel))
                try:
                    in_uploads = (
                        os.path.commonpath([uploads_dir, candidate]) == uploads_dir
                        and candidate != uploads_dir
                    )
                except ValueError:
                    in_uploads = False
                if in_uploads:
                    files_to_delete.append(candidate)

        # Delete DB records first so a rollback never leaves orphaned deleted files
        conn.execute("DELETE FROM feedback WHERE session_id = ?", (session_id,))
        conn.execute("DELETE FROM messages WHERE session_id = ?", (session_id,))
        conn.execute("DELETE FROM sessions WHERE id = ?", (session_id,))

    # Remove uploaded files only after DB commit succeeds
    for full_path in files_to_delete:
        if os.path.isfile(full_path):
            try:
                os.remove(full_path)
            except OSError:
                pass


def get_session(session_id: str) -> dict | None:
    """Get a single session by ID. Returns None if not found."""
    with get_db() as conn:
        row = conn.execute(
            "SELECT id, title, created_at, updated_at FROM sessions WHERE id = ?",
            (session_id,),
        ).fetchone()
    return dict(row) if row else None


# ── Message CRUD ──────────────────────────────────────────────────────────────

def add_message(
    session_id: str,
    role: str,
    content_text: str | None = None,
    image_path: str | None = None,
    url: str | None = None,
    claims_json: str | None = None,
    verdict: str | None = None,
    confidence: float | None = None,
    conclusion: str | None = None,
    sources_json: str | None = None,
    highlights_json: str | None = None,
    forensic_json: str | None = None,
    search_stance: str | None = None,
    search_confidence: float | None = None,
    search_evidence_level: str | None = None,
    ml_label: str | None = None,
    ml_confidence: float | None = None,
    cancelled: int = 0,
) -> int:
    """Insert a message into a session. Returns the new message ID."""
    now = datetime.now(timezone.utc).isoformat()
    with get_db() as conn:
        cursor = conn.execute(
            """INSERT INTO messages (
                session_id, role, content_text, image_path, url,
                claims_json, verdict, confidence, conclusion,
                sources_json, highlights_json, forensic_json,
                search_stance, search_confidence, search_evidence_level,
                ml_label, ml_confidence, cancelled, timestamp
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                session_id, role, content_text, image_path, url,
                claims_json, verdict, confidence, conclusion,
                sources_json, highlights_json, forensic_json,
                search_stance, search_confidence, search_evidence_level,
                ml_label, ml_confidence, cancelled, now,
            ),
        )
        message_id = cursor.lastrowid
        if message_id is None:
            raise RuntimeError("Failed to retrieve generated message ID")
        # Touch the session's updated_at
        conn.execute(
            "UPDATE sessions SET updated_at = ? WHERE id = ?",
            (now, session_id),
        )
    return message_id


def get_session_messages(session_id: str, limit: int = 500) -> list[dict]:
    """Get the most recent messages for a session, returned in chronological order."""
    safe_limit = max(1, min(int(limit), 2000))
    with get_db() as conn:
        rows = conn.execute(
            """SELECT * FROM (
                   SELECT id, session_id, role, content_text, image_path, url,
                          claims_json, verdict, confidence, conclusion,
                          sources_json, highlights_json, forensic_json,
                          search_stance, search_confidence, search_evidence_level,
                          ml_label, ml_confidence, cancelled, timestamp
                   FROM messages WHERE session_id = ?
                   ORDER BY timestamp DESC, id DESC
                   LIMIT ?
               ) sub
               ORDER BY timestamp ASC, id ASC""",
            (session_id, safe_limit),
        ).fetchall()
    return [dict(r) for r in rows]


def get_referenced_image_basenames() -> set[str]:
    """Return basenames of all image files currently referenced by messages.image_path."""
    with get_db() as conn:
        rows = conn.execute(
            "SELECT DISTINCT image_path FROM messages WHERE image_path IS NOT NULL AND image_path != ''"
        ).fetchall()
    return {os.path.basename(str(r["image_path"])) for r in rows if r["image_path"]}


def get_message(message_id: int) -> dict | None:
    """Get a single message by ID. Returns None if not found."""
    with get_db() as conn:
        row = conn.execute(
            """SELECT id, session_id, role, content_text, image_path, url,
                      claims_json, verdict, confidence, conclusion,
                      sources_json, highlights_json, forensic_json,
                      search_stance, search_confidence, search_evidence_level,
                      ml_label, ml_confidence, cancelled, timestamp
               FROM messages WHERE id = ?""",
            (message_id,),
        ).fetchone()
    return dict(row) if row else None


# ── Feedback CRUD ─────────────────────────────────────────────────────────────

def has_feedback_for_message(session_id: str, message_id: int) -> bool:
    """Return True if feedback has already been submitted for (session_id, message_id)."""
    with get_db() as conn:
        row = conn.execute(
            "SELECT 1 FROM feedback WHERE session_id = ? AND message_id = ? LIMIT 1",
            (session_id, message_id),
        ).fetchone()
    return row is not None


def add_feedback(
    message_id: int,
    session_id: str,
    feedback_type: str,
    original_verdict: str | None = None,
    original_confidence: float | None = None,
    content_text: str | None = None,
    corrected_verdict: str | None = None,
    feedback_note: str | None = None,
    session_message_count: int | None = None,
    session_duration_seconds: int | None = None,
    genuineness_score: float | None = None,
) -> int:
    """Insert user feedback. Returns the feedback ID."""
    now = datetime.now(timezone.utc).isoformat()
    with get_db() as conn:
        owner_row = conn.execute(
            "SELECT 1 FROM messages WHERE id = ? AND session_id = ?",
            (message_id, session_id),
        ).fetchone()
        if owner_row is None:
            raise ValueError(f"Message {message_id} does not belong to session {session_id}")
        cursor = conn.execute(
            """INSERT INTO feedback (
                message_id, session_id, feedback_type,
                corrected_verdict, original_verdict, original_confidence,
                content_text, feedback_note,
                session_message_count, session_duration_seconds,
                genuineness_score, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                message_id, session_id, feedback_type,
                corrected_verdict, original_verdict, original_confidence,
                content_text, feedback_note,
                session_message_count, session_duration_seconds,
                genuineness_score, now,
            ),
        )
        if cursor.lastrowid is None:
            raise RuntimeError("Failed to retrieve generated feedback ID")
        return cursor.lastrowid


def get_session_feedback_map(session_id: str) -> dict[int, str]:
    """Return {message_id: feedback_type} for all feedback submitted in a session."""
    with get_db() as conn:
        rows = conn.execute(
            "SELECT message_id, feedback_type FROM feedback WHERE session_id = ?",
            (session_id,),
        ).fetchall()
    return {int(r["message_id"]): str(r["feedback_type"]) for r in rows}


def get_genuine_unused_feedback(
    min_score: float = 0.5,
    min_count: int = 20,
    max_rows: int = 200,
    max_per_session: int = 5,
) -> list[dict]:
    """
    Get unused feedback with genuineness score above threshold.
    Applies anti-poisoning defenses with paginated scanning so excess/duplicate rows
    at the head of the queue never permanently starve newer genuine feedback:
      - Caps batch size (max_rows, raised to min_count when needed) to prevent memory/CPU exhaustion
      - Caps entries per session (max_per_session) so one session cannot dominate a batch
      - Deduplicates identical normalized content_text entries and skips empty text rows
    Only returns results if there are at least min_count qualifying entries.
    """
    effective_max_rows = max(int(max_rows), int(min_count))
    page_size = 500
    max_scanned = max(10_000, effective_max_rows * 50)
    scanned = 0
    last_id = 0

    filtered: list[dict] = []
    per_session: dict[str, int] = {}
    seen_texts: set[str] = set()

    with get_db() as conn:
        while len(filtered) < effective_max_rows and scanned < max_scanned:
            rows = conn.execute(
                """SELECT id, message_id, session_id, feedback_type,
                          corrected_verdict, original_verdict, original_confidence,
                          content_text, feedback_note,
                          session_message_count, session_duration_seconds,
                          genuineness_score, created_at
                   FROM feedback
                   WHERE used_in_retrain = 0 AND genuineness_score >= ? AND id > ?
                   ORDER BY id ASC
                   LIMIT ?""",
                (min_score, last_id, page_size),
            ).fetchall()
            if not rows:
                break
            scanned += len(rows)
            last_id = rows[-1]["id"]
            for r in rows:
                item = dict(r)
                sid = str(item.get("session_id") or "")
                if max_per_session > 0 and sid:
                    if per_session.get(sid, 0) >= max_per_session:
                        continue
                norm_text = " ".join(str(item.get("content_text") or "").lower().split())
                if not norm_text:
                    continue
                if norm_text in seen_texts:
                    continue
                seen_texts.add(norm_text)
                if sid:
                    per_session[sid] = per_session.get(sid, 0) + 1
                filtered.append(item)
                if len(filtered) >= effective_max_rows:
                    break
            if len(rows) < page_size:
                break

    if len(filtered) < min_count:
        return []
    return filtered


def get_qualifying_unused_feedback_count(
    min_score: float = 0.5,
    max_rows: int = 200,
    max_per_session: int = 5,
) -> int:
    """Count unused genuine feedback entries that pass anti-poisoning session-cap & text deduplication."""
    return len(
        get_genuine_unused_feedback(
            min_score=min_score,
            min_count=0,
            max_rows=max_rows,
            max_per_session=max_per_session,
        )
    )


def mark_feedback_used(feedback_ids: list[int]) -> None:
    """Mark feedback entries as used in retraining (chunked for SQLite parameter limits)."""
    if not feedback_ids:
        return
    chunk_size = 500
    with get_db() as conn:
        for i in range(0, len(feedback_ids), chunk_size):
            batch = feedback_ids[i : i + chunk_size]
            placeholders = ",".join("?" for _ in batch)
            conn.execute(
                f"UPDATE feedback SET used_in_retrain = 1 WHERE id IN ({placeholders})",
                batch,
            )


def get_unused_feedback_count(min_score: float = 0.5) -> int:
    """Count how many unused genuine feedback entries exist."""
    with get_db() as conn:
        row = conn.execute(
            "SELECT COUNT(*) as cnt FROM feedback WHERE used_in_retrain = 0 AND genuineness_score >= ?",
            (min_score,),
        ).fetchone()
    return row["cnt"] if row else 0


# ── Session Stats (for genuineness scoring) ───────────────────────────────────

def get_session_stats(session_id: str) -> dict:
    """
    Get session statistics for genuineness scoring.
    Returns message count and session duration in seconds.
    """
    with get_db() as conn:
        # Count completed, non-cancelled messages excluding 0ms conversational CHAT/NOT_A_CLAIM turns
        # (prevents instant "hi" spam from inflating engagement scores to bypass anti-poisoning checks)
        count_row = conn.execute(
            """SELECT COUNT(*) as cnt FROM messages
               WHERE session_id = ?
                 AND COALESCE(cancelled, 0) = 0
                 AND COALESCE(verdict, '') NOT IN ('CHAT', 'NOT_A_CLAIM')""",
            (session_id,),
        ).fetchone()
        message_count = count_row["cnt"] if count_row else 0

        # Session duration (created_at to now)
        session_row = conn.execute(
            "SELECT created_at FROM sessions WHERE id = ?",
            (session_id,),
        ).fetchone()

        duration_seconds = 0
        if session_row and session_row["created_at"]:
            try:
                created = datetime.fromisoformat(session_row["created_at"])
                now = datetime.now(timezone.utc)
                # Handle naive datetime from DB
                if created.tzinfo is None:
                    created = created.replace(tzinfo=timezone.utc)
                duration_seconds = int((now - created).total_seconds())
            except (ValueError, TypeError):
                duration_seconds = 0

    return {
        "message_count": message_count,
        "duration_seconds": max(0, duration_seconds),
    }


# ── Cache Helpers ─────────────────────────────────────────────────────────────

def get_cache(cache_key: str) -> dict | None:
    """Retrieve a cached result by its SHA-256 cache key. Evicts corrupt/non-dict JSON or non-finite timestamps."""
    with get_db() as conn:
        row = conn.execute(
            "SELECT result_json, created_at FROM claim_cache WHERE cache_key = ?",
            (cache_key,),
        ).fetchone()
        if row:
            created_at = row["created_at"]
            if (
                not isinstance(created_at, (int, float))
                or isinstance(created_at, bool)
                or not math.isfinite(float(created_at))
            ):
                conn.execute("DELETE FROM claim_cache WHERE cache_key = ?", (cache_key,))
                return None
            try:
                parsed = json.loads(row["result_json"])
            except (json.JSONDecodeError, TypeError):
                conn.execute("DELETE FROM claim_cache WHERE cache_key = ?", (cache_key,))
                return None
            if not isinstance(parsed, dict):
                conn.execute("DELETE FROM claim_cache WHERE cache_key = ?", (cache_key,))
                return None
            return {
                "result_json": parsed,
                "created_at": float(created_at),
            }
    return None


def delete_cache_key(cache_key: str) -> None:
    """Delete a single cache entry by key."""
    with get_db() as conn:
        conn.execute("DELETE FROM claim_cache WHERE cache_key = ?", (cache_key,))


def set_cache(cache_key: str, result: dict, model_version: str, max_entries: int = 10_000) -> None:
    """Insert or replace a cache entry and enforce bounded cache size."""
    serialized = json.dumps(result, allow_nan=False)
    with get_db() as conn:
        conn.execute(
            """INSERT OR REPLACE INTO claim_cache (cache_key, result_json, model_version, created_at)
               VALUES (?, ?, ?, ?)""",
            (cache_key, serialized, model_version, time.time()),
        )
        if max_entries > 0:
            cnt_row = conn.execute("SELECT COUNT(*) AS cnt FROM claim_cache").fetchone()
            if cnt_row and cnt_row["cnt"] > max_entries:
                excess = cnt_row["cnt"] - max_entries
                conn.execute(
                    """DELETE FROM claim_cache WHERE id IN (
                           SELECT id FROM claim_cache ORDER BY created_at ASC LIMIT ?
                       )""",
                    (excess,),
                )


def clear_expired_cache(ttl_hours: float = 24.0) -> int:
    """Delete cache entries older than ttl_hours. Returns number of entries deleted."""
    cutoff = time.time() - (ttl_hours * 3600)
    with get_db() as conn:
        cursor = conn.execute(
            "DELETE FROM claim_cache WHERE created_at < ?", (cutoff,)
        )
        return cursor.rowcount


def clear_all_cache() -> int:
    """Delete ALL cache entries regardless of age. Used after model retraining."""
    with get_db() as conn:
        cursor = conn.execute("DELETE FROM claim_cache")
        return cursor.rowcount


# [Fix #15] Removed init_db() call on import.
# Database initialization is now handled explicitly by the app lifespan
# and test setUp methods, avoiding side effects on every import.
