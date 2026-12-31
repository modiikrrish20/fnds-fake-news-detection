"""
cache.py — Claim-level extraction caching for the Hybrid Fake News Detection System.

Uses SHA-256 hashing of (normalized claim_text, model_version) as cache keys.
Storage backed by SQLite via database.py (claim_cache table).
TTL configurable via CACHE_TTL_HOURS in .env (default 24h).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import time

from dotenv import load_dotenv

load_dotenv()

import database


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


CACHE_TTL_HOURS = _parse_ttl_hours()
MAX_CACHE_ENTRIES = 10_000

# Dynamically tracks all active extraction LLM settings so changing any provider/model
# in .env automatically invalidates stale claim extraction cache entries.
EXTRACTION_MODEL_VERSION = (os.getenv("EXTRACTION_MODEL_VERSION") or "").strip() or (
    f"v5:{_env_or('LLM_PRIMARY_PROVIDER', 'groq').lower()}:"
    f"{_env_or('GROQ_MODEL', 'qwen/qwen3.8-27b')}:"
    f"{_env_or('GEMINI_MODEL', 'gemini-3.5-flash-lite')}:"
    f"{_env_or('MUSE_MODEL', 'muse-ember-1.1-free')}:"
    f"{_env_or('DEEPSEEK_MODEL', 'deepseek-v4.1-flash-free')}:"
    f"{_env_or('NEMOTRON_MODEL', 'nemotron-3.5-lightning-free')}:"
    f"{_env_or('OLLAMA_MODEL', 'qwen2.5vl:7b')}"
)


def make_key(claim_text: str, model_version: str = EXTRACTION_MODEL_VERSION) -> str:
    """Generate SHA-256 cache key from normalized claim text + model version."""
    normalized = re.sub(r"\s+", " ", (claim_text or "").strip().lower())
    payload = json.dumps([normalized, model_version], ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def get_cached(claim_text: str, model_version: str = EXTRACTION_MODEL_VERSION) -> dict | None:
    """
    Look up a cached result for the given claim text.

    Returns the cached result dict if found and not expired, else None.
    """
    if CACHE_TTL_HOURS <= 0:
        return None

    key = make_key(claim_text, model_version)
    entry = database.get_cache(key)

    if entry is None:
        return None

    # Check TTL and lazily evict expired entry
    age_hours = (time.time() - entry["created_at"]) / 3600
    if age_hours >= CACHE_TTL_HOURS:
        database.delete_cache_key(key)
        return None

    return entry["result_json"]


def set_cached(claim_text: str, result: dict, model_version: str = EXTRACTION_MODEL_VERSION) -> None:
    """Store a result in the cache (no-op when CACHE_TTL_HOURS <= 0)."""
    if CACHE_TTL_HOURS <= 0:
        return
    key = make_key(claim_text, model_version)
    database.set_cache(key, result, model_version, max_entries=MAX_CACHE_ENTRIES)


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

