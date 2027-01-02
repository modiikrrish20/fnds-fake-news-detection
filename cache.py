"""
cache.py — Claim-level extraction caching for the Hybrid Fake News Detection System.

Uses SHA-256 hashing of (normalized claim_text, model_version) as cache keys.
Storage backed by SQLite via database.py (claim_cache table).
TTL configurable via CACHE_TTL_HOURS in .env (default 24h).
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
import sqlite3
import time

from dotenv import load_dotenv

load_dotenv()

import database

logger = logging.getLogger("fnds.cache")


def _parse_ttl_hours() -> float:
    raw = os.getenv("CACHE_TTL_HOURS", "24").strip()
    try:
        val = float(raw)
        return val if math.isfinite(val) else 24.0
    except ValueError:
        return 24.0


def _env_or(name: str, default: str) -> str:
    val = (os.getenv(name) or "").strip()
    return val if val else default


def _build_extraction_model_version() -> str:
    override = (os.getenv("EXTRACTION_MODEL_VERSION") or "").strip()
    if override:
        return override
    try:
        import extractor as _ext
        d_groq = _ext.DEFAULT_GROQ_MODEL
        d_gem = _ext.DEFAULT_GEMINI_MODEL
        d_muse = _ext.DEFAULT_MUSE_MODEL
        d_ds = _ext.DEFAULT_DEEPSEEK_MODEL
        d_nem = _ext.DEFAULT_NEMOTRON_MODEL
        prompt_hash = hashlib.sha256((_ext.EXTRACTION_PROMPT or "").encode("utf-8")).hexdigest()[:8]
    except Exception:
        d_groq = "qwen/qwen3.8-27b"
        d_gem = "gemini-3.5-flash-lite"
        d_muse = "muse-ember-1.1-free"
        d_ds = "deepseek-v4.1-flash-free"
        d_nem = "nemotron-3.5-lightning-free"
        prompt_hash = "static"
    return (
        f"v6:{prompt_hash}:{_env_or('LLM_PRIMARY_PROVIDER', 'groq').lower()}:"
        f"{_env_or('GROQ_MODEL', d_groq)}:"
        f"{_env_or('GEMINI_MODEL', d_gem)}:"
        f"{_env_or('MUSE_MODEL', d_muse)}:"
        f"{_env_or('DEEPSEEK_MODEL', d_ds)}:"
        f"{_env_or('NEMOTRON_MODEL', d_nem)}:"
        f"{_env_or('OLLAMA_MODEL', 'qwen2.5vl:7b')}"
    )


CACHE_TTL_HOURS = _parse_ttl_hours()
MAX_CACHE_ENTRIES = 10_000

# Dynamically tracks active extraction LLM settings + prompt hash so changing any
# provider/model in .env or updating extraction rules automatically invalidates stale entries.
EXTRACTION_MODEL_VERSION = _build_extraction_model_version()


def make_key(claim_text: str, model_version: str | None = None) -> str:
    """Generate SHA-256 cache key from normalized claim text + model version."""
    mv = EXTRACTION_MODEL_VERSION if model_version is None else model_version
    normalized = re.sub(r"\s+", " ", (claim_text or "").strip().lower())
    payload = json.dumps([normalized, mv], ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def get_cached(claim_text: str, model_version: str | None = None) -> dict | None:
    """
    Look up a cached result for the given claim text.

    Returns the cached result dict if found, valid, non-fallback, and not expired, else None.
    """
    if CACHE_TTL_HOURS <= 0:
        return None
    if not isinstance(claim_text, str) or not claim_text.strip():
        return None

    mv = EXTRACTION_MODEL_VERSION if model_version is None else model_version
    key = make_key(claim_text, mv)
    try:
        entry = database.get_cache(key)
    except sqlite3.Error as exc:
        logger.warning(f"Cache lookup failed (SQLite): {exc}")
        return None

    if entry is None or not isinstance(entry, dict):
        return None

    created_at = entry.get("created_at")
    if (
        not isinstance(created_at, (int, float))
        or isinstance(created_at, bool)
        or not math.isfinite(float(created_at))
    ):
        try:
            database.delete_cache_key(key)
        except sqlite3.Error:
            pass
        return None

    # Check TTL (also evict corrupt future-skewed timestamps)
    age_hours = (time.time() - float(created_at)) / 3600.0
    if age_hours >= CACHE_TTL_HOURS or age_hours < -0.5:
        try:
            database.delete_cache_key(key)
        except sqlite3.Error:
            pass
        return None

    val = entry.get("result_json")
    if not isinstance(val, dict) or val.get("is_fallback"):
        try:
            database.delete_cache_key(key)
        except sqlite3.Error:
            pass
        return None

    return val


def set_cached(claim_text: str, result: dict, model_version: str | None = None) -> None:
    """Store a valid non-fallback result dict in the cache (no-op when CACHE_TTL_HOURS <= 0)."""
    if CACHE_TTL_HOURS <= 0:
        return
    if not isinstance(claim_text, str) or not claim_text.strip():
        return
    if not isinstance(result, dict) or result.get("is_fallback"):
        return
    mv = EXTRACTION_MODEL_VERSION if model_version is None else model_version
    key = make_key(claim_text, mv)
    try:
        database.set_cache(key, result, mv, max_entries=MAX_CACHE_ENTRIES)
    except (sqlite3.Error, TypeError, ValueError) as exc:
        logger.warning(f"Cache write skipped: {exc}")


def clear_expired() -> int:
    """Remove all expired cache entries. Returns count of deleted entries."""
    return database.clear_expired_cache(CACHE_TTL_HOURS)


def clear_all() -> int:
    """
    Remove ALL cache entries (regardless of TTL).
    Called after model retraining to invalidate stale predictions.
    Returns count of deleted entries.
    """
    return database.clear_all_cache()

