"""
test_cache.py — Tests for the claim-level caching module.
"""

import time
import pytest
import database
import cache


@pytest.fixture(autouse=True)
def clean_db(tmp_path, monkeypatch):
    """Use a temporary database for each test."""
    test_db = str(tmp_path / "test_fnds.db")
    monkeypatch.setattr(database, "DB_PATH", test_db)
    database.init_db()
    yield


class TestCacheOperations:
    """Tests for cache get/set/clear operations."""

    def test_cache_miss_returns_none(self):
        result = cache.get_cached("nonexistent claim")
        assert result is None

    def test_cache_set_and_get(self):
        claim = "The earth orbits the sun"
        data = {"claims": [{"claim": claim, "entities": [], "category": "science"}], "title": "Earth Orbit"}

        cache.set_cached(claim, data)
        result = cache.get_cached(claim)

        assert result is not None
        assert result["claims"][0]["claim"] == claim

    def test_cache_key_is_case_insensitive(self):
        claim = "COVID vaccines work"
        data = {"claims": [{"claim": claim}]}

        cache.set_cached(claim, data)

        # Same claim, different case — should still hit
        result = cache.get_cached("covid vaccines work")
        assert result is not None

    def test_different_model_version_misses(self):
        claim = "Test claim"
        data = {"claims": [{"claim": claim}]}

        cache.set_cached(claim, data, model_version="v1")
        result = cache.get_cached(claim, model_version="v2")
        assert result is None

    def test_expired_cache_returns_none(self, monkeypatch):
        claim = "Expired claim"
        data = {"claims": [{"claim": claim}]}

        cache.set_cached(claim, data)

        # Monkey-patch TTL to 0 hours (everything is expired)
        monkeypatch.setattr(cache, "CACHE_TTL_HOURS", 0.0)
        result = cache.get_cached(claim)
        assert result is None

    def test_clear_expired(self, monkeypatch):
        claim = "Old claim"
        data = {"claims": [{"claim": claim}]}

        # Insert with a very old timestamp
        key = cache.make_key(claim)
        database.set_cache(key, data, cache.EXTRACTION_MODEL_VERSION)

        # Force the created_at to be old
        with database.get_db() as conn:
            conn.execute(
                "UPDATE claim_cache SET created_at = ? WHERE cache_key = ?",
                (time.time() - 100000, key),
            )

        deleted = cache.clear_expired()
        assert deleted >= 1

    def test_cache_overwrite(self):
        claim = "Overwrite test"
        data1 = {"claims": [{"claim": claim, "version": 1}]}
        data2 = {"claims": [{"claim": claim, "version": 2}]}

        cache.set_cached(claim, data1)
        cache.set_cached(claim, data2)

        result = cache.get_cached(claim)
        assert result["claims"][0]["version"] == 2
