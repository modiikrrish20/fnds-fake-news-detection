"""
test_database.py — Unit tests for the database CRUD layer.

Covers all 3 tables: sessions, messages, feedback.
Uses a temporary database file that is cleaned up after tests.
"""

import os
import uuid
import time
import json
import tempfile
import unittest

# Patch the DB_PATH before importing database module
TEST_DB = os.path.join(tempfile.gettempdir(), f"fnds_test_{uuid.uuid4().hex[:8]}.db")

# We need to patch before import
import database
database.DB_PATH = TEST_DB
database.init_db()


class TestSessionCRUD(unittest.TestCase):
    """Test session create, read, update, delete operations."""

    def setUp(self):
        """Ensure a clean DB for each test."""
        database.DB_PATH = TEST_DB
        database.init_db()

    def test_create_session(self):
        sid = str(uuid.uuid4())
        result = database.create_session(sid, "Test Session Title")
        self.assertEqual(result["id"], sid)
        self.assertEqual(result["title"], "Test Session Title")
        self.assertIn("created_at", result)
        self.assertIn("updated_at", result)

    def test_get_all_sessions_ordered(self):
        sid1 = str(uuid.uuid4())
        sid2 = str(uuid.uuid4())
        database.create_session(sid1, "First Session")
        time.sleep(0.05)  # Small delay to ensure different timestamps
        database.create_session(sid2, "Second Session")

        sessions = database.get_all_sessions()
        self.assertGreaterEqual(len(sessions), 2)
        # Most recent should be first (ordered by updated_at DESC)
        ids = [s["id"] for s in sessions]
        self.assertIn(sid1, ids)
        self.assertIn(sid2, ids)
        idx1 = ids.index(sid1)
        idx2 = ids.index(sid2)
        self.assertLess(idx2, idx1, "More recent session should appear first")

    def test_search_sessions(self):
        sid = str(uuid.uuid4())
        database.create_session(sid, "COVID Vaccine Claims Analysis")

        results = database.search_sessions("vaccine")
        titles = [r["title"] for r in results]
        self.assertTrue(any("Vaccine" in t for t in titles))

        results = database.search_sessions("zzz_nonexistent_zzz")
        # Should be empty or not contain our session
        sids = [r["id"] for r in results]
        self.assertNotIn(sid, sids) if results else None

    def test_update_session_title(self):
        sid = str(uuid.uuid4())
        database.create_session(sid, "Old Title")
        database.update_session_title(sid, "New Smart Title")

        session = database.get_session(sid)
        self.assertIsNotNone(session)
        self.assertEqual(session["title"], "New Smart Title")

    def test_get_session(self):
        sid = str(uuid.uuid4())
        database.create_session(sid, "Specific Session")

        session = database.get_session(sid)
        self.assertIsNotNone(session)
        self.assertEqual(session["id"], sid)
        self.assertEqual(session["title"], "Specific Session")

    def test_get_session_not_found(self):
        result = database.get_session("nonexistent-id")
        self.assertIsNone(result)

    def test_delete_session_cascade(self):
        sid = str(uuid.uuid4())
        database.create_session(sid, "Session To Delete")
        msg_id = database.add_message(sid, "user", content_text="Test message")
        database.add_feedback(
            message_id=msg_id,
            session_id=sid,
            feedback_type="positive",
            genuineness_score=0.8,
        )

        # Verify data exists
        msgs = database.get_session_messages(sid)
        self.assertEqual(len(msgs), 1)

        # Delete
        database.delete_session(sid)

        # Verify cascade
        self.assertIsNone(database.get_session(sid))
        self.assertEqual(len(database.get_session_messages(sid)), 0)

    def test_delete_session_cleans_uploaded_images(self):
        """Deleting a session should safely delete files within uploads/."""
        sid = str(uuid.uuid4())
        database.create_session(sid, "Session With Upload")

        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        uploads_dir = os.path.join(base_dir, "uploads")
        os.makedirs(uploads_dir, exist_ok=True)
        test_file = os.path.join(uploads_dir, f"test_audit_del_{uuid.uuid4().hex[:8]}.png")
        with open(test_file, "wb") as f:
            f.write(b"\x89PNG\r\n\x1a\n")

        rel_path = f"uploads/{os.path.basename(test_file)}"
        try:
            database.add_message(sid, "user", content_text="Has image", image_path=rel_path)
            self.assertTrue(os.path.exists(test_file))

            database.delete_session(sid)
            self.assertFalse(os.path.exists(test_file), "Image file should be removed on session delete")
        finally:
            if os.path.exists(test_file):
                os.remove(test_file)


class TestMessageCRUD(unittest.TestCase):
    """Test message create and read operations."""

    def setUp(self):
        database.DB_PATH = TEST_DB
        database.init_db()
        self.session_id = str(uuid.uuid4())
        database.create_session(self.session_id, "Message Test Session")

    def test_add_user_message(self):
        msg_id = database.add_message(
            self.session_id, "user", content_text="Is this news real?"
        )
        self.assertIsInstance(msg_id, int)
        self.assertGreater(msg_id, 0)

    def test_add_assistant_message_with_verdict(self):
        claims = json.dumps([
            {"claim": "Earth is flat", "verdict": "FAKE", "confidence": 0.95}
        ])
        sources = json.dumps([
            {"title": "NASA", "url": "https://nasa.gov"}
        ])
        highlights = json.dumps(["SHOCKING", "BREAKING"])

        msg_id = database.add_message(
            session_id=self.session_id,
            role="assistant",
            content_text="Analysis of your claim...",
            claims_json=claims,
            verdict="FAKE",
            confidence=0.92,
            conclusion="The earth is not flat. Multiple scientific sources confirm...",
            sources_json=sources,
            highlights_json=highlights,
            search_stance="SUPPORTS_FAKE",
            search_confidence=0.94,
            search_evidence_level="STRONG",
            ml_label="FAKE",
            ml_confidence=0.89,
        )
        self.assertIsInstance(msg_id, int)

        # Retrieve and verify
        msg = database.get_message(msg_id)
        self.assertIsNotNone(msg)
        self.assertEqual(msg["verdict"], "FAKE")
        self.assertAlmostEqual(msg["confidence"], 0.92)
        self.assertEqual(msg["search_evidence_level"], "STRONG")
        self.assertEqual(msg["ml_label"], "FAKE")

        # Verify JSON fields are stored properly
        parsed_claims = json.loads(msg["claims_json"])
        self.assertEqual(len(parsed_claims), 1)
        self.assertEqual(parsed_claims[0]["claim"], "Earth is flat")

    def test_add_cancelled_message(self):
        msg_id = database.add_message(
            self.session_id, "assistant",
            content_text="⏹️ User stopped the analysis",
            cancelled=1,
        )
        msg = database.get_message(msg_id)
        assert msg is not None
        self.assertEqual(msg["cancelled"], 1)

    def test_add_message_with_image(self):
        msg_id = database.add_message(
            self.session_id, "user",
            content_text="Check this screenshot",
            image_path="uploads/abc123.png",
        )
        msg = database.get_message(msg_id)
        assert msg is not None
        self.assertEqual(msg["image_path"], "uploads/abc123.png")

    def test_add_message_with_url(self):
        msg_id = database.add_message(
            self.session_id, "user",
            content_text="Check this article",
            url="https://example.com/article",
        )
        msg = database.get_message(msg_id)
        assert msg is not None
        self.assertEqual(msg["url"], "https://example.com/article")

    def test_get_session_messages_ordered(self):
        database.add_message(self.session_id, "user", content_text="First")
        time.sleep(0.02)
        database.add_message(self.session_id, "assistant", content_text="Second")
        time.sleep(0.02)
        database.add_message(self.session_id, "user", content_text="Third")

        messages = database.get_session_messages(self.session_id)
        self.assertEqual(len(messages), 3)
        self.assertEqual(messages[0]["content_text"], "First")
        self.assertEqual(messages[1]["content_text"], "Second")
        self.assertEqual(messages[2]["content_text"], "Third")

    def test_message_updates_session_timestamp(self):
        session_before = database.get_session(self.session_id)
        time.sleep(0.05)
        database.add_message(self.session_id, "user", content_text="New msg")
        session_after = database.get_session(self.session_id)
        assert session_before is not None
        assert session_after is not None
        self.assertGreater(session_after["updated_at"], session_before["updated_at"])


class TestFeedbackCRUD(unittest.TestCase):
    """Test feedback create, read, and marking operations."""

    def setUp(self):
        database.DB_PATH = TEST_DB
        database.init_db()
        self.session_id = str(uuid.uuid4())
        database.create_session(self.session_id, "Feedback Test Session")
        self.msg_id = database.add_message(
            self.session_id, "assistant",
            content_text="Test analysis",
            verdict="FAKE",
            confidence=0.85,
        )

    def test_add_positive_feedback(self):
        fb_id = database.add_feedback(
            message_id=self.msg_id,
            session_id=self.session_id,
            feedback_type="positive",
            original_verdict="FAKE",
            original_confidence=0.85,
            content_text="The claim text...",
            session_message_count=5,
            session_duration_seconds=120,
            genuineness_score=0.75,
        )
        self.assertIsInstance(fb_id, int)
        self.assertGreater(fb_id, 0)

    def test_add_negative_feedback_with_correction(self):
        fb_id = database.add_feedback(
            message_id=self.msg_id,
            session_id=self.session_id,
            feedback_type="negative",
            corrected_verdict="REAL",
            original_verdict="FAKE",
            original_confidence=0.85,
            content_text="The claim text...",
            feedback_note="This is actually a real story, see CNN link",
            session_message_count=8,
            session_duration_seconds=300,
            genuineness_score=0.9,
        )
        self.assertIsInstance(fb_id, int)

    def test_get_genuine_unused_feedback(self):
        # Add multiple feedback entries with high genuineness
        for i in range(25):
            sid = str(uuid.uuid4())
            database.create_session(sid, f"Session {i}")
            mid = database.add_message(sid, "assistant", content_text=f"Analysis {i}",
                                       verdict="FAKE", confidence=0.8)
            database.add_feedback(
                message_id=mid,
                session_id=sid,
                feedback_type="negative" if i % 2 == 0 else "positive",
                corrected_verdict="REAL" if i % 2 == 0 else None,
                original_verdict="FAKE",
                original_confidence=0.8,
                content_text=f"This is test content number {i} with enough words to be meaningful",
                genuineness_score=0.7 + (i % 3) * 0.1,  # 0.7, 0.8, 0.9 cycling
                session_message_count=5,
                session_duration_seconds=120,
            )

        results = database.get_genuine_unused_feedback(min_score=0.5, min_count=20)
        self.assertGreaterEqual(len(results), 20)

        # Verify all have high genuineness
        for r in results:
            self.assertGreaterEqual(r["genuineness_score"], 0.5)

    def test_get_genuine_unused_feedback_below_threshold(self):
        # Only add 5 entries — below min_count of 20
        for i in range(5):
            sid = str(uuid.uuid4())
            database.create_session(sid, f"Small Session {i}")
            mid = database.add_message(sid, "assistant", content_text=f"Small {i}")
            database.add_feedback(
                message_id=mid,
                session_id=sid,
                feedback_type="positive",
                genuineness_score=0.9,
            )

        results = database.get_genuine_unused_feedback(min_score=0.5, min_count=100)
        self.assertEqual(len(results), 0, "Should return empty when below min_count")

    def test_mark_feedback_used(self):
        sid = str(uuid.uuid4())
        database.create_session(sid, "Mark Test Session")

        fb_ids = []
        for i in range(3):
            mid = database.add_message(sid, "assistant", content_text=f"Test {i}")
            fb_id = database.add_feedback(
                message_id=mid,
                session_id=sid,
                feedback_type="positive",
                genuineness_score=0.8,
                content_text=f"Feedback content {i}",
            )
            fb_ids.append(fb_id)

        # Mark first two as used
        database.mark_feedback_used(fb_ids[:2])

        # Get unused — should only be 1 left from this batch
        # (but other tests may have added entries, so just check count decreased)
        count = database.get_unused_feedback_count(min_score=0.5)
        self.assertGreaterEqual(count, 1)
        # The unmarked one should still be unused
        with database.get_db() as conn:
            row = conn.execute(
                "SELECT used_in_retrain FROM feedback WHERE id = ?",
                (fb_ids[0],),
            ).fetchone()
            self.assertEqual(row["used_in_retrain"], 1)

            row = conn.execute(
                "SELECT used_in_retrain FROM feedback WHERE id = ?",
                (fb_ids[2],),
            ).fetchone()
            self.assertEqual(row["used_in_retrain"], 0)

    def test_mark_feedback_empty_list(self):
        # Should not raise
        database.mark_feedback_used([])

    def test_unused_feedback_count(self):
        sid = str(uuid.uuid4())
        database.create_session(sid, "Count Test Session")
        mid1 = database.add_message(sid, "assistant", content_text="Test 1")
        mid2 = database.add_message(sid, "assistant", content_text="Test 2")

        initial_count = database.get_unused_feedback_count(min_score=0.5)

        database.add_feedback(
            message_id=mid1, session_id=sid,
            feedback_type="positive", genuineness_score=0.8,
        )
        database.add_feedback(
            message_id=mid2, session_id=sid,
            feedback_type="negative", genuineness_score=0.3,  # Below threshold
        )

        new_count = database.get_unused_feedback_count(min_score=0.5)
        self.assertEqual(new_count, initial_count + 1,
                         "Only the feedback with score >= 0.5 should count")

    def test_duplicate_feedback_same_message_blocked(self):
        import sqlite3
        sid = str(uuid.uuid4())
        database.create_session(sid, "Dup Test Session")
        mid = database.add_message(sid, "assistant", content_text="Test")
        database.add_feedback(message_id=mid, session_id=sid, feedback_type="positive", genuineness_score=0.8)
        self.assertTrue(database.has_feedback_for_message(sid, mid))
        with self.assertRaises(sqlite3.IntegrityError):
            database.add_feedback(message_id=mid, session_id=sid, feedback_type="negative", genuineness_score=0.8)


class TestSessionStats(unittest.TestCase):
    """Test session stats used for genuineness scoring."""

    def setUp(self):
        database.DB_PATH = TEST_DB
        database.init_db()
        self.session_id = str(uuid.uuid4())
        database.create_session(self.session_id, "Stats Test Session")

    def test_session_stats_message_count(self):
        database.add_message(self.session_id, "user", content_text="Msg 1")
        database.add_message(self.session_id, "assistant", content_text="Msg 2")
        database.add_message(self.session_id, "user", content_text="Msg 3")

        stats = database.get_session_stats(self.session_id)
        self.assertEqual(stats["message_count"], 3)

    def test_session_stats_duration(self):
        stats = database.get_session_stats(self.session_id)
        self.assertGreaterEqual(stats["duration_seconds"], 0)

    def test_session_stats_empty_session(self):
        sid = str(uuid.uuid4())
        database.create_session(sid, "Empty Stats")
        stats = database.get_session_stats(sid)
        self.assertEqual(stats["message_count"], 0)
        self.assertGreaterEqual(stats["duration_seconds"], 0)

    def test_session_stats_nonexistent(self):
        stats = database.get_session_stats("nonexistent-session-id")
        self.assertEqual(stats["message_count"], 0)
        self.assertEqual(stats["duration_seconds"], 0)

    def test_get_session_messages_returns_newest_when_exceeding_limit(self):
        for i in range(5):
            database.add_message(self.session_id, "user", content_text=f"Message {i}")
            time.sleep(0.01)

        latest_two = database.get_session_messages(self.session_id, limit=2)
        self.assertEqual([m["content_text"] for m in latest_two], ["Message 3", "Message 4"])

    def test_get_genuine_unused_feedback_no_starvation_past_session_cap(self):
        sid_a = str(uuid.uuid4())
        sid_b = str(uuid.uuid4())
        database.create_session(sid_a, "Session A")
        database.create_session(sid_b, "Session B")

        for i in range(12):
            mid = database.add_message(sid_a, "assistant", content_text=f"Claim A{i}", verdict="FAKE")
            database.add_feedback(
                message_id=mid,
                session_id=sid_a,
                feedback_type="negative",
                corrected_verdict="REAL",
                original_verdict="FAKE",
                original_confidence=0.8,
                content_text=f"Claim A{i}",
                genuineness_score=0.9,
            )
        for i in range(2):
            mid = database.add_message(sid_b, "assistant", content_text=f"Claim B{i}", verdict="FAKE")
            database.add_feedback(
                message_id=mid,
                session_id=sid_b,
                feedback_type="negative",
                corrected_verdict="REAL",
                original_verdict="FAKE",
                original_confidence=0.8,
                content_text=f"Claim B{i}",
                genuineness_score=0.9,
            )

        rows = database.get_genuine_unused_feedback(min_score=0.5, min_count=1, max_per_session=5)
        b_rows = [r for r in rows if r["session_id"] == sid_b]
        self.assertEqual(len(b_rows), 2)


def cleanup():
    """Remove the test database file."""
    try:
        if os.path.exists(TEST_DB):
            os.unlink(TEST_DB)
        wal = TEST_DB + "-wal"
        shm = TEST_DB + "-shm"
        if os.path.exists(wal):
            os.unlink(wal)
        if os.path.exists(shm):
            os.unlink(shm)
    except Exception:
        pass


if __name__ == "__main__":
    try:
        unittest.main(verbosity=2)
    finally:
        cleanup()
