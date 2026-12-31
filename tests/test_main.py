"""
test_main.py — Integration tests for the FastAPI backend (Phase 2).

Tests REST endpoints, rate limiter, genuineness scoring, and WebSocket handler.
Uses FastAPI TestClient for HTTP and websocket_connect for WebSocket tests.
"""

import atexit
import os
import shutil
import json
import uuid
import time
import tempfile
import unittest

# Patch DB and uploads paths before imports so tests never pollute real workspace dirs
TEST_DB = os.path.join(tempfile.gettempdir(), f"fnds_main_test_{uuid.uuid4().hex[:8]}.db")
TEST_UPLOAD_DIR = tempfile.mkdtemp(prefix="fnds_test_uploads_")

import database
database.DB_PATH = TEST_DB
database.init_db()

import main
main.UPLOAD_DIR = TEST_UPLOAD_DIR

from fastapi.testclient import TestClient
from main import app, check_rate_limit, compute_genuineness_score, rate_limits, MAX_REQUESTS_PER_MINUTE

client = TestClient(app)


class TestSessionEndpoints(unittest.TestCase):
    """Test session CRUD via REST API."""

    def test_create_session(self):
        resp = client.post("/api/sessions")
        self.assertEqual(resp.status_code, 201)
        data = resp.json()
        self.assertIn("id", data)
        self.assertEqual(data["title"], "New Chat")

    def test_list_sessions(self):
        # Create a couple of sessions
        client.post("/api/sessions")
        client.post("/api/sessions")
        resp = client.get("/api/sessions")
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertIn("sessions", data)
        self.assertGreaterEqual(len(data["sessions"]), 2)

    def test_search_sessions(self):
        # Create session and update title
        resp = client.post("/api/sessions")
        sid = resp.json()["id"]
        database.update_session_title(sid, "COVID Vaccine Safety Check")

        resp = client.get("/api/sessions/search?q=vaccine")
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        titles = [s["title"] for s in data["sessions"]]
        self.assertTrue(any("Vaccine" in t for t in titles))

    def test_search_sessions_no_query(self):
        resp = client.get("/api/sessions/search")
        self.assertEqual(resp.status_code, 422)  # Validation error

    def test_delete_session(self):
        resp = client.post("/api/sessions")
        sid = resp.json()["id"]

        resp = client.delete(f"/api/sessions/{sid}")
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.json()["status"], "deleted")

        # Verify it's gone
        session = database.get_session(sid)
        self.assertIsNone(session)

    def test_delete_session_not_found(self):
        resp = client.delete("/api/sessions/nonexistent-id")
        self.assertEqual(resp.status_code, 404)


class TestMessageEndpoints(unittest.TestCase):
    """Test message retrieval via REST API."""

    def setUp(self):
        resp = client.post("/api/sessions")
        self.session_id = resp.json()["id"]

    def test_get_messages_empty(self):
        resp = client.get(f"/api/sessions/{self.session_id}/messages")
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(len(data["messages"]), 0)

    def test_get_messages_with_data(self):
        database.add_message(self.session_id, "user", content_text="Is earth flat?")
        database.add_message(
            self.session_id, "assistant",
            content_text="No, the earth is not flat.",
            verdict="REAL",
            confidence=0.95,
            claims_json=json.dumps([{"claim": "Earth is flat", "verdict": "FAKE"}]),
            sources_json=json.dumps([{"title": "NASA", "url": "https://nasa.gov"}]),
            highlights_json=json.dumps(["SHOCKING"]),
        )

        resp = client.get(f"/api/sessions/{self.session_id}/messages")
        self.assertEqual(resp.status_code, 200)
        messages = resp.json()["messages"]
        self.assertEqual(len(messages), 2)

        # JSON fields should be parsed
        assistant_msg = messages[1]
        self.assertIsInstance(assistant_msg["claims_json"], list)
        self.assertIsInstance(assistant_msg["sources_json"], list)

    def test_get_messages_session_not_found(self):
        resp = client.get("/api/sessions/nonexistent-id/messages")
        self.assertEqual(resp.status_code, 404)


class TestImageUpload(unittest.TestCase):
    """Test image upload endpoint."""

    def test_upload_valid_image(self):
        # Create a real minimal valid 1x1 PNG file via Pillow
        import io
        from PIL import Image

        buf = io.BytesIO()
        Image.new("RGB", (1, 1), color=(255, 0, 0)).save(buf, format="PNG")
        valid_png = buf.getvalue()

        resp = client.post(
            "/api/upload-image",
            files={"file": ("test.png", valid_png, "image/png")},
        )
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertIn("image_path", data)
        self.assertTrue(data["image_path"].startswith("uploads/"))
        self.assertEqual(data["filename"], "test.png")

    def test_upload_invalid_type(self):
        resp = client.post(
            "/api/upload-image",
            files={"file": ("test.txt", b"hello", "text/plain")},
        )
        self.assertEqual(resp.status_code, 400)
        self.assertIn("Invalid file type", resp.json()["detail"])


class TestFeedbackEndpoint(unittest.TestCase):
    """Test feedback submission with genuineness scoring."""

    def setUp(self):
        resp = client.post("/api/sessions")
        self.session_id = resp.json()["id"]
        # Add some messages to boost genuineness
        for i in range(4):
            database.add_message(self.session_id, "user", content_text=f"Message {i}")
        self.msg_id = database.add_message(
            self.session_id, "assistant",
            content_text="Analysis result",
            verdict="FAKE",
            confidence=0.85,
        )

    def test_positive_feedback(self):
        resp = client.post("/api/feedback", data={
            "message_id": str(self.msg_id),
            "session_id": self.session_id,
            "feedback_type": "positive",
        })
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertIn("feedback_id", data)
        self.assertIn("genuineness_score", data)
        self.assertGreater(data["genuineness_score"], 0)

    def test_negative_feedback_with_correction(self):
        resp = client.post("/api/feedback", data={
            "message_id": str(self.msg_id),
            "session_id": self.session_id,
            "feedback_type": "negative",
            "corrected_verdict": "REAL",
            "feedback_note": "This is actually a real verified news story",
        })
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        # Should have high genuineness (many messages + note + correction)
        self.assertGreaterEqual(data["genuineness_score"], 0.5)

    def test_negative_feedback_without_correction(self):
        resp = client.post("/api/feedback", data={
            "message_id": str(self.msg_id),
            "session_id": self.session_id,
            "feedback_type": "negative",
        })
        self.assertEqual(resp.status_code, 400)

    def test_invalid_feedback_type(self):
        resp = client.post("/api/feedback", data={
            "message_id": str(self.msg_id),
            "session_id": self.session_id,
            "feedback_type": "invalid",
        })
        self.assertEqual(resp.status_code, 400)

    def test_message_not_found(self):
        resp = client.post("/api/feedback", data={
            "message_id": "999999",
            "session_id": self.session_id,
            "feedback_type": "positive",
        })
        self.assertEqual(resp.status_code, 404)

    def test_session_not_found_returns_404(self):
        resp = client.post("/api/feedback", data={
            "message_id": str(self.msg_id),
            "session_id": "nonexistent-session-id",
            "feedback_type": "positive",
        })
        self.assertEqual(resp.status_code, 404)

    def test_duplicate_feedback_rejected_409(self):
        resp1 = client.post("/api/feedback", data={
            "message_id": str(self.msg_id),
            "session_id": self.session_id,
            "feedback_type": "positive",
        })
        self.assertEqual(resp1.status_code, 200)
        resp2 = client.post("/api/feedback", data={
            "message_id": str(self.msg_id),
            "session_id": self.session_id,
            "feedback_type": "negative",
            "corrected_verdict": "REAL",
        })
        self.assertEqual(resp2.status_code, 409)


class TestModelStatus(unittest.TestCase):
    """Test model status endpoint."""

    def test_model_status_response(self):
        resp = client.get("/api/model-status")
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertIn("model_loaded", data)
        self.assertIn("unused_feedback_count", data)
        self.assertIn("retrain_threshold", data)
        self.assertIn("retrain_available", data)
        self.assertIn("retrain_in_progress", data)
        self.assertIsInstance(data["model_loaded"], bool)


class TestRateLimiter(unittest.TestCase):
    """Test sliding window rate limiter."""

    def setUp(self):
        rate_limits.clear()

    def test_allows_under_limit(self):
        sid = f"test-rate-{uuid.uuid4().hex[:8]}"
        for _ in range(MAX_REQUESTS_PER_MINUTE):
            self.assertTrue(check_rate_limit(sid))

    def test_blocks_over_limit(self):
        sid = f"test-rate-{uuid.uuid4().hex[:8]}"
        for _ in range(MAX_REQUESTS_PER_MINUTE):
            check_rate_limit(sid)
        # 11th request should be blocked
        self.assertFalse(check_rate_limit(sid))

    def test_window_slides(self):
        sid = f"test-rate-{uuid.uuid4().hex[:8]}"
        # Fill up the limit
        for _ in range(MAX_REQUESTS_PER_MINUTE):
            check_rate_limit(sid)
        # Should be blocked
        self.assertFalse(check_rate_limit(sid))

        # Manually expire old timestamps
        rate_limits[sid] = [time.time() - 61] * MAX_REQUESTS_PER_MINUTE
        # Should be allowed now
        self.assertTrue(check_rate_limit(sid))


class TestGenuinenessScoring(unittest.TestCase):
    """Test genuineness score computation."""

    def test_high_genuineness_negative_feedback(self):
        """Session with many messages, long duration, note, and correction should score high."""
        score = compute_genuineness_score(
            session_message_count=10,
            session_duration_seconds=300,
            feedback_type="negative",
            corrected_verdict="REAL",
            feedback_note="I verified this with CNN",
            session_id=f"gen-test-{uuid.uuid4().hex[:8]}",
        )
        self.assertGreaterEqual(score, 0.85)

    def test_low_genuineness_quick_positive(self):
        """Quick session with no note should score lower."""
        score = compute_genuineness_score(
            session_message_count=1,
            session_duration_seconds=5,
            feedback_type="positive",
            corrected_verdict=None,
            feedback_note=None,
            session_id=f"gen-test-{uuid.uuid4().hex[:8]}",
        )
        self.assertLess(score, 0.5)

    def test_score_caps_at_one(self):
        score = compute_genuineness_score(
            session_message_count=100,
            session_duration_seconds=3600,
            feedback_type="negative",
            corrected_verdict="FAKE",
            feedback_note="This is detailed feedback",
            session_id=f"gen-test-{uuid.uuid4().hex[:8]}",
        )
        self.assertLessEqual(score, 1.0)

    def test_zero_message_brand_new_session_cannot_bypass_threshold(self):
        """A 0-message, 0-second session with note + correction must stay below 0.50."""
        score = compute_genuineness_score(
            session_message_count=0,
            session_duration_seconds=0,
            feedback_type="negative",
            corrected_verdict="FAKE",
            feedback_note="Poisoning attempt with note",
            session_id=f"gen-poison-{uuid.uuid4().hex[:8]}",
        )
        self.assertLess(score, 0.5)


class TestServeIndex(unittest.TestCase):
    """Test serving the frontend index page."""

    def test_serve_index_no_file(self):
        """Should return fallback HTML when index.html doesn't exist."""
        resp = client.get("/")
        self.assertEqual(resp.status_code, 200)


class TestExportEndpoint(unittest.TestCase):
    """Test export endpoint."""

    def setUp(self):
        resp = client.post("/api/sessions")
        self.session_id = resp.json()["id"]

    def test_export_nonexistent_message(self):
        resp = client.post("/api/export/999999")
        self.assertEqual(resp.status_code, 404)

    def test_export_user_message_rejected(self):
        msg_id = database.add_message(self.session_id, "user", content_text="test")
        resp = client.post(f"/api/export/{msg_id}")
        self.assertEqual(resp.status_code, 400)

    def test_export_cancelled_message_rejected(self):
        msg_id = database.add_message(
            self.session_id, "assistant",
            content_text="Stopped",
            cancelled=1,
        )
        resp = client.post(f"/api/export/{msg_id}")
        self.assertEqual(resp.status_code, 400)

    def test_export_valid_message(self):
        msg_id = database.add_message(
            self.session_id, "assistant",
            content_text="Analysis result",
            verdict="FAKE",
            confidence=0.87,
            conclusion="This claim is false based on evidence...",
            claims_json=json.dumps([{"claim": "Test claim", "verdict": "FAKE", "confidence": 0.87}]),
            sources_json=json.dumps([{"title": "Source 1", "url": "https://example.com"}]),
            highlights_json=json.dumps(["SHOCKING"]),
        )
        resp = client.post(f"/api/export/{msg_id}")
        self.assertEqual(resp.status_code, 200)
        # Should return HTML file
        self.assertIn("text/html", resp.headers.get("content-type", ""))


class TestWebSocket(unittest.TestCase):
    """Test WebSocket endpoint."""

    def setUp(self):
        resp = client.post("/api/sessions")
        self.session_id = resp.json()["id"]

    def test_websocket_connect(self):
        with client.websocket_connect(f"/ws/{self.session_id}") as ws:
            # Send ping
            ws.send_json({"type": "ping"})
            resp = ws.receive_json()
            self.assertEqual(resp["type"], "pong")

    def test_websocket_invalid_session(self):
        with client.websocket_connect("/ws/nonexistent-session") as ws:
            resp = ws.receive_json()
            self.assertEqual(resp["type"], "error")
            self.assertIn("Session not found", resp["message"])

    def test_websocket_analyze(self):
        # Mock the extractor and retriever to avoid hitting real APIs
        from unittest.mock import patch, AsyncMock
        mock_extraction = {
            "claims": [{"claim": "The moon is made of cheese", "entities": ["moon"], "category": "science"}],
            "title": "Moon Cheese Claim Check",
            "language": "en",
            "original_text": "The moon is made of cheese",
        }
        mock_verification = {
            "claim": "The moon is made of cheese",
            "stance": "CONTRADICTS",
            "evidence_level": "STRONG",
            "conclusion": "The moon is not cheese.",
            "sources": [{"url": "https://nasa.gov", "title": "NASA", "snippet": "Moon is rocky"}],
            "source_count": 1,
            "supports_count": 0,
            "contradicts_count": 1,
        }
        with patch("extractor.extract_claims", new_callable=AsyncMock, return_value=mock_extraction), \
             patch("retriever.verify_claim", new_callable=AsyncMock, return_value=mock_verification):
            with client.websocket_connect(f"/ws/{self.session_id}") as ws:
                ws.send_json({
                    "type": "analyze",
                    "text": "The moon is made of cheese",
                })
                # Should receive progress updates then result
                messages = []
                while True:
                    msg = ws.receive_json()
                    messages.append(msg)
                    if msg["type"] in ("result", "error", "cancelled"):
                        break

                # Should have at least progress + result
                types = [m["type"] for m in messages]
                self.assertIn("progress", types)
                self.assertIn("result", types)

                # Result should have expected fields
                result = next(m for m in messages if m["type"] == "result")
                self.assertIn("data", result)
                self.assertIn("verdict", result["data"])
                self.assertIn("confidence", result["data"])

    def test_websocket_no_input(self):
        with client.websocket_connect(f"/ws/{self.session_id}") as ws:
            ws.send_json({"type": "analyze"})
            msg = ws.receive_json()
            self.assertEqual(msg["type"], "error")
            self.assertIn("provide", msg["message"].lower())

    def test_websocket_cancel(self):
        from unittest.mock import patch, AsyncMock
        import asyncio

        mock_extraction = {
            "claims": [{"claim": "Test claim for cancel", "entities": [], "category": "general"}],
            "title": "Cancel test",
            "language": "en",
            "original_text": "Test claim for cancel",
        }

        async def slow_verify(*args, **kwargs):
            await asyncio.sleep(0.2)
            return {
                "claim": "Test claim for cancel",
                "stance": "INCONCLUSIVE",
                "evidence_level": "NONE",
                "conclusion": "",
                "sources": [],
                "source_count": 0,
                "supports_count": 0,
                "contradicts_count": 0,
            }

        with patch("extractor.extract_claims", new_callable=AsyncMock, return_value=mock_extraction), \
             patch("retriever.verify_claim", new_callable=AsyncMock, side_effect=slow_verify):
            with client.websocket_connect(f"/ws/{self.session_id}") as ws:
                ws.send_json({
                    "type": "analyze",
                    "text": "Test claim for cancel",
                })
                # Immediately cancel
                ws.send_json({"type": "cancel"})
                # Collect messages until result or cancel
                messages = []
                while True:
                    msg = ws.receive_json()
                    messages.append(msg)
                    if msg["type"] in ("result", "cancelled"):
                        break
                # Should end with either result (if too fast) or cancelled
                final_type = messages[-1]["type"]
                self.assertIn(final_type, ("result", "cancelled"))

    def test_websocket_cancel_interrupts_hanging_extraction_immediately(self):
        from unittest.mock import patch, AsyncMock
        import asyncio
        import time as time_mod

        async def hanging_extract(*args, **kwargs):
            await asyncio.sleep(30.0)
            return {
                "claims": [{"claim": "Never reached", "entities": [], "category": "general"}],
                "title": "Hung",
                "language": "en",
                "original_text": "Never reached",
            }

        with patch("extractor.extract_claims", new_callable=AsyncMock, side_effect=hanging_extract):
            with client.websocket_connect(f"/ws/{self.session_id}") as ws:
                ws.send_json({
                    "type": "analyze",
                    "text": "Claim that would hang in LLM extraction",
                })
                # Wait for Step 1 progress so pipeline is actively inside extract_claims
                first = ws.receive_json()
                self.assertEqual(first["type"], "progress")

                t0 = time_mod.monotonic()
                ws.send_json({"type": "cancel"})

                final_type = None
                while True:
                    msg = ws.receive_json()
                    if msg["type"] in ("result", "cancelled", "error"):
                        final_type = msg["type"]
                        break
                elapsed = time_mod.monotonic() - t0
                self.assertEqual(final_type, "cancelled")
                self.assertLess(elapsed, 2.0, f"Cancel took too long ({elapsed:.2f}s) instead of interrupting immediately")

    def test_sessions_list_reports_active_flag_and_background_runs_concurrently(self):
        from unittest.mock import patch, AsyncMock
        import asyncio

        s2_resp = client.post("/api/sessions")
        self.assertEqual(s2_resp.status_code, 201)
        session2_id = s2_resp.json()["id"]

        mock_ext = {
            "claims": [{"claim": "Concurrent test claim", "entities": [], "category": "general"}],
            "title": "Concurrent Chat",
            "language": "en",
            "original_text": "Concurrent test claim",
        }
        mock_ver = {
            "claim": "Concurrent test claim",
            "stance": "CONTRADICTS",
            "evidence_level": "MODERATE",
            "conclusion": "Verified false in concurrent test.",
            "sources": [{"url": "https://www.reuters.com/fact-check/1", "title": "Reuters"}],
            "source_count": 1,
            "supports_count": 0,
            "contradicts_count": 1,
        }

        async def slightly_slow_extract(*args, **kwargs):
            await asyncio.sleep(0.15)
            return mock_ext

        try:
            with patch("extractor.extract_claims", new_callable=AsyncMock, side_effect=slightly_slow_extract), \
                 patch("retriever.verify_claim", new_callable=AsyncMock, return_value=mock_ver), \
                 patch("extractor.generate_ai_overview", new_callable=AsyncMock, return_value="This claim is **false**."), \
                 patch("ml_engine.analyze", return_value={"ml_label": "Fake", "ml_confidence": 0.85, "ml_confidence_raw": 0.85, "highlights": [], "features": {}}):
                # Open two independent sessions simultaneously via WebSocket
                with client.websocket_connect(f"/ws/{self.session_id}") as ws1, \
                     client.websocket_connect(f"/ws/{session2_id}") as ws2:
                    ws1.send_json({"type": "analyze", "text": "Concurrent claim 1"})
                    ws2.send_json({"type": "analyze", "text": "Concurrent claim 2"})

                    # Both sessions complete independently with results
                    r1 = None
                    while True:
                        m = ws1.receive_json()
                        if m["type"] == "result":
                            r1 = m["data"]
                            break
                    r2 = None
                    while True:
                        m = ws2.receive_json()
                        if m["type"] == "result":
                            r2 = m["data"]
                            break
                    self.assertEqual(r1["verdict"], "FAKE")
                    self.assertEqual(r2["verdict"], "FAKE")

            # /api/sessions includes is_active field
            sessions_list = client.get("/api/sessions").json()["sessions"]
            self.assertTrue(all("is_active" in s for s in sessions_list))
        finally:
            client.delete(f"/api/sessions/{session2_id}")

    def test_websocket_unknown_type(self):
        with client.websocket_connect(f"/ws/{self.session_id}") as ws:
            ws.send_json({"type": "unknown_command"})
            resp = ws.receive_json()
            self.assertEqual(resp["type"], "error")
            self.assertIn("Unknown", resp["message"])


class TestRetrain(unittest.TestCase):
    """Test retrain endpoint."""

    def test_retrain_insufficient_feedback(self):
        resp = client.post("/api/retrain")
        self.assertEqual(resp.status_code, 400)
        self.assertIn("Not enough feedback", resp.json()["detail"])


class TestAuditFixes(unittest.TestCase):
    """Regression tests for audit fixes in main.py."""

    def test_upload_image_extension_spoofing_prevented(self):
        """Uploading a valid image with a malicious extension (e.g. .html) must be saved strictly with .png."""
        import io
        from PIL import Image

        buf = io.BytesIO()
        Image.new("RGB", (2, 2), color=(0, 128, 255)).save(buf, format="PNG")
        files = {"file": ("malicious.html", buf.getvalue(), "image/png")}
        resp = client.post("/api/upload-image", files=files)
        self.assertEqual(resp.status_code, 200)
        saved_path = resp.json()["image_path"]
        self.assertTrue(saved_path.endswith(".png"), f"Expected path to end with .png, got {saved_path}")
        self.assertFalse(saved_path.endswith(".html"))

    def test_upload_image_invalid_mimetype(self):
        """Uploading non-image MIME types should be rejected with 400."""
        files = {"file": ("script.js", b"console.log('test');", "application/javascript")}
        resp = client.post("/api/upload-image", files=files)
        self.assertEqual(resp.status_code, 400)
        self.assertIn("Invalid file type", resp.json()["detail"])

    def test_export_result_null_confidence_safe(self):
        """Exporting a result where confidence is None should render cleanly without TypeError."""
        resp = client.post("/api/sessions")
        sid = resp.json()["id"]
        msg_id = database.add_message(
            session_id=sid,
            role="assistant",
            content_text="Test claim",
            claims_json=json.dumps([{"claim": "Test", "verdict": "REAL", "confidence": None, "search_confidence": None}]),
            verdict="REAL",
            confidence=None,
            conclusion="Test conclusion",
        )
        export_resp = client.post(f"/api/export/{msg_id}")
        self.assertEqual(export_resp.status_code, 200)
        self.assertIn("text/html", export_resp.headers["content-type"])
        self.assertIn("Test conclusion", export_resp.text)

    def test_export_renders_caps_flag_badge(self):
        """Exporting a claim with ml_engine's caps_flag=True should render the HIGH CAPS badge."""
        resp = client.post("/api/sessions")
        sid = resp.json()["id"]
        msg_id = database.add_message(
            session_id=sid,
            role="assistant",
            content_text="SHOCKING NEWS",
            claims_json=json.dumps([{
                "claim": "SHOCKING NEWS",
                "verdict": "FAKE",
                "confidence": 0.91,
                "features": {"caps_flag": True},
            }]),
            verdict="FAKE",
            confidence=0.91,
            conclusion="Sensationalist claim",
        )
        export_resp = client.post(f"/api/export/{msg_id}")
        self.assertEqual(export_resp.status_code, 200)
        self.assertIn("HIGH CAPS", export_resp.text)

    def test_forensic_analysis_persisted_and_returned_on_reload(self):
        """Persisted forensic_json should be returned as forensic_analysis on session reload."""
        resp = client.post("/api/sessions")
        sid = resp.json()["id"]
        forensic = {"verdict": "LIKELY_FAKE", "confidence": 0.88, "red_flags": ["Font mismatch"]}
        database.add_message(
            session_id=sid,
            role="assistant",
            content_text="Image claim",
            verdict="FAKE",
            confidence=0.88,
            forensic_json=json.dumps(forensic),
        )
        msgs_resp = client.get(f"/api/sessions/{sid}/messages")
        self.assertEqual(msgs_resp.status_code, 200)
        msgs = msgs_resp.json()["messages"]
        self.assertEqual(len(msgs), 1)
        self.assertEqual(msgs[0]["forensic_analysis"], forensic)

    def test_upload_image_rejects_magic_byte_spoofing(self):
        """Non-PNG bytes claiming image/png must be rejected with 400."""
        files = {"file": ("evil.png", b"<html><script>alert(1)</script></html>", "image/png")}
        resp = client.post("/api/upload-image", files=files)
        self.assertEqual(resp.status_code, 400)

    def test_export_sanitizes_javascript_url_and_escapes_html(self):
        """Exported HTML must strip javascript: hrefs and escape raw HTML tags."""
        resp = client.post("/api/sessions")
        sid = resp.json()["id"]
        msg_id = database.add_message(
            session_id=sid,
            role="assistant",
            content_text="<script>alert(1)</script>",
            claims_json=json.dumps([{
                "claim": "<b>XSS</b>",
                "verdict": "FAKE",
                "confidence": 0.0,
                "sources": [{"url": "javascript:alert(1)", "title": "Bad Link"}],
            }]),
            verdict="FAKE",
            confidence=0.0,
            conclusion="<img src=x onerror=alert(1)>",
        )
        export_resp = client.post(f"/api/export/{msg_id}")
        self.assertEqual(export_resp.status_code, 200)
        self.assertNotIn("javascript:alert", export_resp.text)
        self.assertNotIn("<script>alert(1)</script>", export_resp.text)
        self.assertNotIn("<img src=x onerror=alert(1)>", export_resp.text)

    def test_websocket_rejects_disallowed_origin_cswsh(self):
        """Cross-origin WebSocket connections must be rejected to prevent CSWSH."""
        resp = client.post("/api/sessions")
        sid = resp.json()["id"]
        with self.assertRaises(Exception):
            with client.websocket_connect(f"/ws/{sid}", headers={"origin": "https://evil.example"}):
                pass

    def test_ws_cancel_on_idle_session_returns_cancelled_frame(self):
        """Sending cancel on an idle session must emit cancelled so frontend never deadlocks."""
        sid = client.post("/api/sessions").json()["id"]
        with client.websocket_connect(f"/ws/{sid}") as ws:
            ws.send_json({"type": "cancel"})
            reply = ws.receive_json()
            self.assertEqual(reply["type"], "cancelled")

    def test_ws_duplicate_analyze_emits_already_running(self):
        """Submitting analyze while a session pipeline is active emits already_running."""
        sid = client.post("/api/sessions").json()["id"]
        claimed = main._state.try_claim_pipeline(sid)
        self.assertTrue(claimed)
        try:
            with client.websocket_connect(f"/ws/{sid}") as ws:
                # Active sessions replay current progress snapshot on reconnect
                snap = ws.receive_json()
                self.assertEqual(snap["type"], "progress")
                ws.send_json({"type": "analyze", "text": "Second concurrent claim"})
                reply = ws.receive_json()
                self.assertEqual(reply["type"], "already_running")
        finally:
            main._state.finish_pipeline_terminal(sid)


def cleanup():
    """Remove test database and uploads temp dir."""
    try:
        for f in [TEST_DB, TEST_DB + "-wal", TEST_DB + "-shm"]:
            if os.path.exists(f):
                os.unlink(f)
        if os.path.isdir(TEST_UPLOAD_DIR):
            shutil.rmtree(TEST_UPLOAD_DIR, ignore_errors=True)
    except Exception:
        pass


atexit.register(cleanup)


if __name__ == "__main__":
    try:
        unittest.main(verbosity=2)
    finally:
        cleanup()
