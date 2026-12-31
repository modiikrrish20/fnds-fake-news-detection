"""
test_audit_regressions.py — End-to-end regression tests for all bugs uncovered during
the comprehensive FNDS backend, ML/fusion, extraction/retrieval, security, and frontend audit.
"""

from __future__ import annotations

import asyncio
import io
import json
import os
import sys
import threading
import uuid
from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)
sys.path.insert(0, os.path.join(PROJECT_ROOT, "training_scripts_backup"))

import credibility
import database
import eval as eval_mod
import extractor
import fusion
import main
import ml_engine
import prepare_dataset_v4
import retrain
import retriever
import sanitizer


@pytest.fixture
def isolated_db(tmp_path, monkeypatch):
    db_file = str(tmp_path / "nested_dir" / "audit_test.db")
    monkeypatch.setattr(database, "DB_PATH", db_file)
    database.init_db()
    return db_file


class TestMLAndFusionAuditFixes:
    def test_ml_engine_infer_annotation_quoted_for_no_torch_import(self):
        ann = ml_engine._infer_single_probs.__annotations__.get("return")
        # Must not crash when torch is None at import time (quoted or forward-ref string)
        assert isinstance(ann, str) or "Tensor" in str(ann)

    def test_hinglish_router_no_english_false_positives_and_caps_hinglish(self):
        assert ml_engine._is_multilingual_or_hinglish(
            "A viral video went around today; the viral video shows a cat."
        ) is False
        assert ml_engine._is_multilingual_or_hinglish(
            "Cloud PaaS vendor releases viral video of new API."
        ) is False
        assert ml_engine._is_multilingual_or_hinglish(
            "YEH NEWS GALAT HAI DOSTO SHARE MAT KARO"
        ) is True

    def test_fusion_handles_malformed_counts_and_does_not_leak_credibility(self):
        res = fusion.fuse_claim(
            search_result={
                "claim": "Test claim",
                "stance": "INCONCLUSIVE",
                "evidence_level": "NONE",
                "supports_count": "not_a_number",
                "contradicts_count": -3,
                "sources": [],
                "source_credibility": "MALFORMED_STRING",
            },
            ml_result={"ml_label": "Real", "ml_confidence": 0.52},
        )
        assert res["verdict"] == "UNVERIFIED"
        assert res.get("source_credibility") is None

    def test_fusion_satire_only_never_elevates_to_case1_agree(self):
        res = fusion.fuse_claim(
            search_result={
                "claim": "Satire story",
                "stance": "CONTRADICTS",
                "evidence_level": "STRONG",
                "supports_count": 0,
                "contradicts_count": 2,
                "sources": [{"url": "https://www.theonion.com/story", "title": "Onion"}],
            },
            ml_result={"ml_label": "Fake", "ml_confidence": 0.80},
        )
        assert res["search_evidence_level"] == "WEAK"
        assert res["fusion_case"] == 3
        assert "agree" not in res["flag"].lower()

    def test_fusion_case3_does_not_discard_high_conf_forensic_fake(self):
        res = fusion.fuse_claim(
            search_result={
                "claim": "Manipulated screenshot with calm caption",
                "stance": "INCONCLUSIVE",
                "evidence_level": "NONE",
                "supports_count": 0,
                "contradicts_count": 0,
                "sources": [],
            },
            ml_result={"ml_label": "Real", "ml_confidence": 0.72},
            forensic_analysis={"verdict": "LIKELY_FAKE", "confidence": 0.95},
        )
        assert res["verdict"] == "FAKE"
        assert "forensic" in res["flag"].lower()

    def test_eval_single_class_roc_auc_is_none(self):
        metrics = eval_mod.score_predictions(
            y_true=np.array([0, 0, 0]),
            probs_fake=np.array([0.1, 0.2, 0.3]),
            preds=np.array([0, 0, 0]),
            elapsed_s=0.1,
        )
        assert metrics["roc_auc"] is None


class TestRetrainAndDatasetPrepAuditFixes:
    def test_auto_retrain_rejected_primary_does_not_consume_english_feedback(self):
        entries = [
            {"id": i, "content_text": f"English sample number {i} for retrain", "feedback_type": "positive", "original_verdict": "REAL" if i % 2 == 0 else "FAKE"}
            for i in range(1, 7)
        ] + [
            {"id": 100, "content_text": "यह वायरल खबर पूरी तरह फर्जी है", "feedback_type": "positive", "original_verdict": "FAKE"},
        ]

        def fake_single(batch, model_dir, temperature_path, role, include_multilingual_anchors):
            if role == "primary":
                return {"status": "rejected", "role": "primary", "reason": "holdout drop"}
            return {
                "status": "success",
                "role": "multilingual",
                "old_accuracy": 0.8,
                "new_accuracy": 0.85,
                "used_feedback_ids": [e["id"] for e in batch],
            }

        with (
            patch.object(ml_engine, "_has_model_weights", return_value=True),
            patch.object(retrain, "_retrain_single_model", side_effect=fake_single),
            patch.object(ml_engine, "reload_models", return_value=True),
            patch("cache.clear_all", return_value=0),
        ):
            res = retrain.run_retrain(entries, target="auto")

        assert res["status"] == "success"
        # Only multilingual ID (100) should be marked consumed; English IDs (1..6) must be preserved
        assert res["used_feedback_ids"] == [100]

    def test_prepare_dataset_v4_inline_reuters_and_case_sensitive_caps_mask(self):
        cleaned = prepare_dataset_v4.clean_text("According to Reuters, oil prices rose after OPEC talks.")
        assert not cleaned.startswith("According to,")
        assert "oil prices rose after OPEC talks" in cleaned

        import pandas as pd
        df = pd.DataFrame([
            {"text": "the central bank kept interest rates steady this week.", "label": 1, "lang": "en", "bucket": "short", "source": "s1", "doc_group": "g1"},
            {"text": "SHOCKING SECRET REVEALED about giant moon base!", "label": 1, "lang": "en", "bucket": "short", "source": "s1", "doc_group": "g2"},
            {"text": "Parliament passed the annual infrastructure spending bill today.", "label": 0, "lang": "en", "bucket": "short", "source": "s1", "doc_group": "g3"},
            {"text": "Scientists published a peer reviewed climate study today.", "label": 0, "lang": "en", "bucket": "short", "source": "s1", "doc_group": "g4"},
        ])
        # Verify the case-sensitive mask only matches genuine ALL-CAPS words, not lowercase 5-letter words
        mask = (
            df["text"].str.contains(r"\b[A-Z]{5,}\b", case=True, regex=True, na=False)
            | df["text"].str.contains(r"!|\b(?:shocking|breaking|urgent|unbelievable|exposed|bombshell)\b", case=False, regex=True, na=False)
        )
        assert bool(mask.iloc[0]) is False
        assert bool(mask.iloc[1]) is True


class TestDatabaseCredibilitySanitizerFixes:
    def test_database_auto_creates_parent_dir_and_feedback_map(self, isolated_db):
        assert os.path.isfile(isolated_db)
        sid = str(uuid.uuid4())
        database.create_session(sid, "Feedback Map Test")
        mid = database.add_message(sid, "assistant", content_text="Claim", verdict="REAL", confidence=0.9)
        database.add_feedback(
            message_id=mid,
            session_id=sid,
            feedback_type="positive",
            original_verdict="REAL",
            original_confidence=0.9,
            content_text="Claim text",
            genuineness_score=0.9,
        )
        assert database.get_session_feedback_map(sid) == {mid: "positive"}

    def test_database_feedback_min_count_above_default_max_rows_and_skips_empty_text(self, isolated_db):
        sid = str(uuid.uuid4())
        database.create_session(sid, "Empty Text Filter")
        mid_empty = database.add_message(sid, "assistant", content_text=" ", verdict="REAL", confidence=0.9)
        mid_valid = database.add_message(sid, "assistant", content_text="Valid claim", verdict="REAL", confidence=0.9)
        database.add_feedback(mid_empty, sid, "positive", "REAL", 0.9, "   ", genuineness_score=0.9)
        database.add_feedback(mid_valid, sid, "positive", "REAL", 0.9, "Valid claim", genuineness_score=0.9)

        rows = database.get_genuine_unused_feedback(min_score=0.5, min_count=1, max_rows=200)
        assert [r["message_id"] for r in rows] == [mid_valid]

        # min_count > max_rows must raise effective_max_rows instead of deadlocking
        sid2 = str(uuid.uuid4())
        database.create_session(sid2, "High Threshold")
        for i in range(5):
            m = database.add_message(sid2, "assistant", content_text=f"C{i}", verdict="FAKE", confidence=0.8)
            database.add_feedback(m, sid2, "positive", "FAKE", 0.8, f"Distinct claim {i}", genuineness_score=0.9)
        high_rows = database.get_genuine_unused_feedback(min_score=0.5, min_count=4, max_rows=2, max_per_session=10)
        assert len(high_rows) == 4

    def test_credibility_schema_and_domain_edge_cases(self):
        empty = credibility.summarize_sources([])
        assert empty["unknown_count"] == 0
        assert credibility.extract_domain("https://amp.co.uk/news") == "amp.co.uk"
        assert credibility.extract_domain("reuters.com/p://foo") == "reuters.com"
        assert credibility.score_domain("https://gov/")["credibility_tier"] != "authoritative"
        assert credibility.is_factcheck_url("https://www.reuters.com/fact-checkers") is False
        assert credibility.is_factcheck_url("https://www.reuters.com//fact-check/item-1") is True

    def test_sanitizer_self_closing_script_and_url_normalization_ssrf(self):
        cleaned = sanitizer.sanitize_input("hello <script/>alert(1)</script> world")
        assert "alert" not in cleaned
        assert cleaned == "hello world"

        for bad_url in (
            "http://127.0.0.1 /",
            "http://169.254.169.254\x0b/",
            "http://127.0.0.1\u3002/",
            "http://[fec0::1]/",
        ):
            with pytest.raises(ValueError):
                sanitizer.validate_public_url(bad_url, resolve_dns=False)


class TestExtractorAndRetrieverAuditFixes:
    def test_resolve_safe_image_path_rejects_null_bytes_cleanly(self):
        assert extractor._resolve_safe_image_path("uploads/evil\x00.png") is None

    def test_ollama_circuit_breaker_trips_on_resolve_failure(self):
        extractor._PROVIDER_COOLDOWN.clear()
        extractor._OLLAMA_MODEL_CACHE.clear()
        fake_client = MagicMock()
        fake_client.models.list.side_effect = ConnectionRefusedError("connection refused")
        res = asyncio.run(extractor._resolve_ollama_model(fake_client, "http://127.0.0.1:11434/v1", "qwen2.5vl:7b"))
        assert res is None
        assert extractor._is_provider_cooled_down("ollama:local") is True
        extractor._PROVIDER_COOLDOWN.clear()

    def test_transparent_palette_png_composites_onto_white(self, tmp_path):
        # Create palette PNG where pixel (0,0) is transparent index 0
        img = Image.new("P", (4, 4), color=0)
        img.putpalette([0, 0, 0, 255, 0, 0] + [0] * (256 * 3 - 6))
        img.info["transparency"] = 0
        p = tmp_path / "pal.png"
        img.save(p, format="PNG", transparency=0)

        data_uri = extractor._encode_image_for_vision(str(p))
        assert data_uri.startswith("data:image/jpeg;base64,")
        import base64
        decoded = Image.open(io.BytesIO(base64.b64decode(data_uri.split(",", 1)[1])))
        r, g, b = decoded.getpixel((0, 0))
        # Must be near-white (255,255,255), NOT black (0,0,0)
        assert r > 240 and g > 240 and b > 240

    def test_generate_ai_overview_handles_nan_confidence(self):
        with (
            patch.dict(os.environ, {"GROQ_API_KEY": "", "GEMINI_API_KEY": "", "OPENCODE_ZEN_API_KEY": ""}, clear=False),
            patch.object(extractor, "_resolve_ollama_model", AsyncMock(return_value=None)),
        ):
            out = asyncio.run(
                extractor.generate_ai_overview(
                    "Test claim",
                    [{"claim": "Test claim", "verdict": "UNVERIFIED", "confidence": float("nan"), "ml_label": "Real", "ml_confidence": float("inf")}],
                    overall_verdict="UNVERIFIED",
                    overall_confidence=float("nan"),
                )
            )
            assert isinstance(out, str) and len(out) > 0

    def test_strategy2_rejects_error_json_without_claims(self):
        res = extractor._parse_extraction_response('{"error": "bad request"}', "Original claim text")
        assert res.get("is_fallback") is True

    def test_strip_search_operators_blocks_exclusions_and_bangs(self):
        q = retriever._strip_search_operators("vaccine study -snopes -factcheck !g inbody:hoax COVID-19")
        assert "-snopes" not in q
        assert "-factcheck" not in q
        assert "!g" not in q
        assert "inbody:" not in q
        assert "COVID-19" in q

    def test_playwright_accepts_bracketed_public_ipv6_and_blocks_loopback(self):
        class FakePage:
            def __init__(self, ip_str):
                self._ip = ip_str
                self.url = "https://example.com/article"

            async def route(self, pattern, handler):
                return None

            async def goto(self, url, timeout=None, wait_until=None):
                resp = MagicMock()
                resp.server_addr = AsyncMock(return_value={"ipAddress": self._ip, "port": 443})
                return resp

            async def wait_for_selector(self, sel, timeout=None):
                return None

            async def evaluate(self, js):
                return "A" * 150

            async def close(self):
                return None

        class FakeBrowser:
            def __init__(self, ip_str):
                self._ip = ip_str

            async def new_page(self):
                return FakePage(self._ip)

        async def _run():
            with (
                patch.object(retriever, "_safe_resolve_redirects_async", AsyncMock(return_value="https://example.com/article")),
                patch.object(sanitizer, "validate_public_url", side_effect=lambda u, *a, **k: u),
            ):
                txt = await retriever._extract_with_playwright(
                    "https://example.com/article", FakeBrowser("[2606:2800:220:1:248:1893:25c8:1946]")
                )
                assert txt is not None and len(txt) == 150

                with pytest.raises(ValueError, match="blocked non-public IP"):
                    await retriever._extract_with_playwright(
                        "https://example.com/article", FakeBrowser("[::1]")
                    )

        asyncio.run(_run())


class TestBackendSecurityAndContractAuditFixes:
    def test_xff_uses_rightmost_untrusted_ip_not_spoofed_leftmost(self, monkeypatch):
        monkeypatch.setattr(main, "_TRUSTED_PROXY_IPS", frozenset({"10.0.0.1"}))
        conn = MagicMock()
        conn.client.host = "10.0.0.1"
        conn.headers = {"x-forwarded-for": "127.0.0.1, 203.0.113.42, 10.0.0.1"}
        assert main._get_client_ip(conn) == "203.0.113.42"

    def test_admin_auth_blocks_unauthenticated_retrain_behind_trusted_proxy(self, isolated_db, monkeypatch):
        monkeypatch.delenv("ADMIN_API_KEY", raising=False)
        monkeypatch.setattr(main, "_TRUSTED_PROXY_IPS", frozenset({"127.0.0.1"}))
        client = TestClient(main.app)
        resp = client.post("/api/retrain")
        assert resp.status_code == 403

    def test_pipeline_owner_release_does_not_clobber_newer_task(self):
        state = main._PipelineState()
        sid = "race-session"
        t1 = MagicMock(name="task1")
        t2 = MagicMock(name="task2")
        ev1 = threading.Event()
        ev2 = threading.Event()

        assert state.try_claim_pipeline(sid) is True
        state.register_pipeline_task(sid, t1, ev1)
        state.finish_pipeline_terminal(sid)

        # Pipeline #2 starts while Pipeline #1 is still in its finally block
        assert state.try_claim_pipeline(sid) is True
        state.register_pipeline_task(sid, t2, ev2)
        state.set_progress(sid, {"type": "progress", "step": 2})

        # Stale Pipeline #1 must NOT clobber Pipeline #2
        assert state.release_pipeline_if_owner(sid, t1) is False
        assert state.is_active(sid) is True
        assert state.get_progress(sid)["step"] == 2
        assert state.cancel_events.get(sid) is ev2

        # Pipeline #2 releasing itself succeeds cleanly
        assert state.release_pipeline_if_owner(sid, t2) is True
        assert state.is_active(sid) is False

    def test_gif_comment_payload_stripped_on_reencode(self):
        buf = io.BytesIO()
        Image.new("P", (4, 4), color=1).save(buf, format="GIF", comment=b"EVIL_GIF_COMMENT_PAYLOAD")
        raw_gif = buf.getvalue()
        assert b"EVIL_GIF_COMMENT_PAYLOAD" in raw_gif
        cleaned = main._validate_and_reencode_image(raw_gif, "image/gif")
        assert b"EVIL_GIF_COMMENT_PAYLOAD" not in cleaned

    def test_get_messages_includes_is_active_and_user_feedback(self, isolated_db):
        client = TestClient(main.app)
        sid = client.post("/api/sessions").json()["id"]
        mid = database.add_message(sid, "assistant", content_text="Claim", verdict="REAL", confidence=0.85)
        database.add_feedback(mid, sid, "positive", "REAL", 0.85, "Claim", genuineness_score=0.9)

        resp = client.get(f"/api/sessions/{sid}/messages")
        assert resp.status_code == 200
        body = resp.json()
        assert body["is_active"] is False
        assert body["messages"][0]["user_feedback"] == "positive"

    def test_export_renders_forensic_json_and_handles_non_list_json(self, isolated_db):
        client = TestClient(main.app)
        sid = client.post("/api/sessions").json()["id"]
        mid = database.add_message(
            sid,
            "assistant",
            content_text="Claim",
            verdict="FAKE",
            confidence=0.9,
            claims_json="12345",  # malformed non-list JSON must not 500
            sources_json='{"not": "a list"}',
            forensic_json=json.dumps({"verdict": "LIKELY_FAKE", "confidence": 0.92, "summary": "Edited timestamp", "red_flags": ["Font mismatch"]}),
        )
        resp = client.post(f"/api/export/{mid}")
        assert resp.status_code == 200
        assert "content-security-policy" in resp.headers
        assert "Visual Forensic Investigation" in resp.text
        assert "LIKELY_FAKE" in resp.text
        assert "Font mismatch" in resp.text

    def test_same_origin_custom_host_allowed_while_cross_site_blocked(self, isolated_db):
        client = TestClient(main.app)
        r_same = client.post(
            "/api/sessions",
            headers={"Host": "192.168.1.50:8000", "Origin": "http://192.168.1.50:8000"},
        )
        assert r_same.status_code == 201

        r_evil = client.post(
            "/api/sessions",
            headers={"Host": "192.168.1.50:8000", "Origin": "https://evil.example", "Sec-Fetch-Site": "cross-site"},
        )
        assert r_evil.status_code == 403

    def test_frontend_progress_container_is_inside_chat_footer_above_input(self):
        with open(os.path.join(PROJECT_ROOT, "frontend", "index.html"), "r", encoding="utf-8") as f:
            html = f.read()
        footer_pos = html.index('<footer class="chat-footer">')
        prog_pos = html.index('id="progress-container"')
        input_pos = html.index('<div class="input-container">')
        assert footer_pos < prog_pos < input_pos


# ── Phase 1–3 Hardening & UI Regressions ─────────────────────────────────────


class TestPhase1To3HardeningRegressions:
    def test_fusion_mixed_low_credibility_plus_unknown_cannot_override_ml(self):
        sources = [
            {"url": "https://www.theonion.com/story", "title": "Satire"},
            {"url": "https://random-blog-a.example/1", "title": "Blog A"},
            {"url": "https://random-blog-b.example/2", "title": "Blog B"},
            {"url": "https://random-blog-c.example/3", "title": "Blog C"},
            {"url": "https://random-blog-d.example/4", "title": "Blog D"},
        ]
        annotated, cred = credibility.annotate_sources(sources)
        assert cred["tier_summary"] == "mixed"
        search = {
            "claim": "Satirical claim echoed by unknown blogs",
            "stance": "SUPPORTS",
            "evidence_level": "STRONG",
            "conclusion": "Blogs repeat satire.",
            "sources": annotated,
            "source_count": len(annotated),
            "supports_count": 5,
            "contradicts_count": 0,
            "source_credibility": cred,
        }
        ml = {"ml_label": "Fake", "ml_confidence": 0.88, "ml_confidence_raw": 0.92, "highlights": [], "features": {}}
        res = fusion.fuse_claim(search, ml)
        assert res["search_evidence_level"] == "WEAK"
        assert res["fusion_case"] == 3
        assert res["verdict"] == "FAKE"

    def test_fusion_zero_source_moderate_cannot_override_ml_case2(self):
        search = {
            "claim": "Zero-source claim",
            "stance": "SUPPORTS",
            "evidence_level": "MODERATE",
            "evidence_origin": "ai_knowledge",
            "conclusion": "Parametric knowledge check.",
            "sources": [],
            "source_count": 0,
            "supports_count": 0,
            "contradicts_count": 0,
        }
        ml = {"ml_label": "Fake", "ml_confidence": 0.84, "ml_confidence_raw": 0.90, "highlights": [], "features": {}}
        res = fusion.fuse_claim(search, ml)
        assert res["fusion_case"] != 2
        assert res["verdict"] == "FAKE"
        assert res.get("evidence_origin") == "ai_knowledge"

    def test_fusion_single_source_gets_no_unanimous_boost(self):
        single = fusion._compute_search_confidence("SUPPORTS", "WEAK", 1, 0)
        pair = fusion._compute_search_confidence("SUPPORTS", "WEAK", 2, 0)
        assert single == pytest.approx(0.45, abs=1e-3)
        assert pair > single

    def test_fusion_aggregate_claims_majority_unverified_applies_coverage_factor(self):
        verdict, conf = fusion.aggregate_claims(
            [{"verdict": "REAL", "confidence": 0.95}]
            + [{"verdict": "UNVERIFIED", "confidence": 0.30} for _ in range(5)]
        )
        assert verdict == "REAL"
        assert conf < 0.80

    def test_fusion_mixed_stance_with_sources_not_erased_by_ml(self):
        search = {
            "claim": "Partially true policy announcement",
            "stance": "MIXED",
            "evidence_level": "MODERATE",
            "conclusion": "Sources show mixed aspects.",
            "sources": [{"url": "https://www.reuters.com/1", "title": "Reuters"}],
            "source_count": 1,
            "supports_count": 1,
            "contradicts_count": 0,
        }
        ml = {"ml_label": "Real", "ml_confidence": 0.91, "ml_confidence_raw": 0.95, "highlights": [], "features": {}}
        res = fusion.fuse_claim(search, ml)
        assert res["verdict"] == "MIXED"
        assert res["fusion_case"] == 5

    def test_fusion_style_discounted_flag_emitted_when_triggered(self):
        search = {
            "claim": "SHOCKING BREAKING NEWS!!!",
            "stance": "INCONCLUSIVE",
            "evidence_level": "NONE",
            "conclusion": "",
            "sources": [],
            "source_count": 0,
            "supports_count": 0,
            "contradicts_count": 0,
        }
        ml = {
            "ml_label": "Fake",
            "ml_confidence": 0.95,
            "ml_confidence_raw": 0.99,
            "highlights": ["SHOCKING"],
            "features": {"caps_flag": True, "exclamation_flag": True, "clickbait_flag": True},
        }
        res = fusion.fuse_claim(search, ml)
        assert res.get("style_discounted") is True
        assert res["confidence"] <= 0.75

    def test_retriever_inconclusive_zero_counts_returns_weak(self):
        assert retriever.classify_evidence_level(4, 0, 0, "INCONCLUSIVE", 0.85) == "WEAK"

    def test_retriever_dedup_jaccard_preserves_short_contradicting_snippet(self):
        long_article = (
            "NASA scientists released a comprehensive planetary defense briefing detailing asteroid orbits, "
            "deep space radar tracking, orbital mechanics, telescope calibration, and international protocols "
            "for near-Earth objects discovered during sky surveys."
        )
        short_contradict = "NASA asteroid briefing falsely claimed impact tomorrow; scientists debunked it."
        deduped = retriever._deduplicate_evidence([long_article, short_contradict])
        assert len(deduped) == 2

    def test_retriever_extract_relevant_sentences_acronyms_order_and_abbrevs(self):
        article = (
            "Dr. Smith published the initial AI 5G safety report in January. "
            "Unrelated weather commentary fills this middle paragraph about clouds and rainfall. "
            "Later, the U.S. agency reviewed the AI 5G safety report and confirmed no hazard."
        )
        out = retriever._extract_relevant_sentences("AI 5G safety report", article, max_chars=260)
        assert "Dr. Smith" in out
        assert out.index("Dr. Smith") < out.index("U.S. agency")

    def test_retriever_factcheck_headline_empty_tokens_and_negation_guard(self):
        sources = [
            {
                "url": "https://www.reuters.com/news/1",
                "title": "No evidence NASA officially confirmed alien spacecraft",
                "snippet": "Officials say there is no evidence NASA officially confirmed alien spacecraft.",
            },
            {
                "url": "https://www.bbc.com/news/2",
                "title": "Report denies NASA officially confirmed alien spacecraft",
                "snippet": "NASA has not officially confirmed alien spacecraft.",
            },
            {
                "url": "https://apnews.com/news/3",
                "title": "Unconfirmed claims that NASA officially confirmed alien spacecraft",
                "snippet": "Never officially confirmed by NASA.",
            },
        ]
        # Empty meaningful tokens (only stopwords) must return None
        assert retriever._detect_factcheck_headline_stance("is it on", sources, []) is None
        # Negated support phrases must NOT produce SUPPORTS
        res = retriever._detect_factcheck_headline_stance("NASA alien spacecraft", sources, [])
        assert res is None or res["stance"] != "SUPPORTS"

    def test_retriever_parse_llm_verdict_requires_stance(self):
        assert retriever._parse_llm_verdict_json('{"conclusion": "API error occurred"}') is None
        parsed = retriever._parse_llm_verdict_json('{"stance": "CONTRADICTS", "confidence": 0.9, "conclusion": "Debunked."}')
        assert parsed is not None and parsed["stance"] == "CONTRADICTS"

    def test_extractor_fallback_overview_mixed_precedence_zero_sources(self):
        # Force all LLM providers off so generate_ai_overview exercises _build_fallback_overview
        with patch.dict(
            os.environ,
            {"GROQ_API_KEY": "", "GEMINI_API_KEY": "", "OPENCODE_ZEN_API_KEY": ""},
            clear=False,
        ), patch.object(extractor, "_is_provider_cooled_down", return_value=True):
            ov = asyncio.run(
                extractor.generate_ai_overview(
                    "Mixed claim",
                    [
                        {"claim": "Part A", "verdict": "FAKE", "confidence": 0.8, "sources": []},
                        {"claim": "Part B", "verdict": "REAL", "confidence": 0.8, "sources": []},
                    ],
                )
            )
        assert "mixed" in ov.lower()

    def test_extractor_strip_think_tags_protects_valid_json_literal(self):
        payload = '{"claims": [{"claim": "Article mentions literal <think> token in HTML", "entities": [], "category": "technology"}]}'
        assert extractor._strip_think_tags(payload) == payload

    def test_extractor_5xx_trips_provider_cooldown_monotonic(self):
        key = "testprov:503check"
        extractor._PROVIDER_COOLDOWN.pop(key, None)

        class _Err503(Exception):
            status_code = 503

        extractor._record_provider_error(key, _Err503("503 Service Unavailable"))
        assert extractor._is_provider_cooled_down(key) is True
        extractor._PROVIDER_COOLDOWN.pop(key, None)

    def test_main_env_int_and_float_handle_empty_and_invalid_strings(self, monkeypatch):
        monkeypatch.setenv("FNDS_TEST_INT", "")
        assert main._env_int("FNDS_TEST_INT", 8000) == 8000
        monkeypatch.setenv("FNDS_TEST_INT", "not-a-number")
        assert main._env_int("FNDS_TEST_INT", 8000) == 8000
        monkeypatch.setenv("FNDS_TEST_INT", "0")
        assert main._env_int("FNDS_TEST_INT", 8000, min_val=1) == 8000

        monkeypatch.setenv("FNDS_TEST_FLOAT", "")
        assert main._env_float("FNDS_TEST_FLOAT", 0.5, min_val=0.0, max_val=1.0) == 0.5
        monkeypatch.setenv("FNDS_TEST_FLOAT", "nan")
        assert main._env_float("FNDS_TEST_FLOAT", 0.5, min_val=0.0, max_val=1.0) == 0.5

    def test_main_extract_embedded_url_preserves_balanced_parens(self):
        url1 = main._extract_embedded_url("Check https://en.wikipedia.org/wiki/Python_(programming_language). Thanks!")
        assert url1 == "https://en.wikipedia.org/wiki/Python_(programming_language)"
        url2 = main._extract_embedded_url("See (https://example.com/news/story) for details")
        assert url2 == "https://example.com/news/story"

    def test_main_feedback_rejects_conflicting_verdict_and_no_conclusion_retrain_fallback(self, isolated_db):
        client = TestClient(main.app)
        sid = client.post("/api/sessions").json()["id"]
        mid = database.add_message(
            sid,
            "assistant",
            content_text="",
            verdict="FAKE",
            confidence=0.88,
            conclusion="AI generated synthesis that must not enter retrain_text.",
        )

        # Positive feedback with conflicting corrected_verdict -> 400
        r_pos_conflict = client.post(
            "/api/feedback",
            data={"message_id": str(mid), "session_id": sid, "feedback_type": "positive", "corrected_verdict": "REAL"},
        )
        assert r_pos_conflict.status_code == 400

        # Negative feedback with same verdict as original -> 400
        r_neg_same = client.post(
            "/api/feedback",
            data={"message_id": str(mid), "session_id": sid, "feedback_type": "negative", "corrected_verdict": "FAKE"},
        )
        assert r_neg_same.status_code == 400

        # Valid negative feedback stores None for retrain_text instead of AI-generated conclusion
        r_ok = client.post(
            "/api/feedback",
            data={"message_id": str(mid), "session_id": sid, "feedback_type": "negative", "corrected_verdict": "REAL"},
        )
        assert r_ok.status_code == 200
        with database.get_db() as conn:
            row = conn.execute("SELECT content_text FROM feedback WHERE message_id = ?", (mid,)).fetchone()
        assert row["content_text"] is None

    def test_database_session_stats_excludes_cancelled_messages(self, isolated_db):
        sid = "stats-cancel-session"
        database.create_session(sid, "Cancel Stats")
        database.add_message(sid, "user", content_text="Claim 1")
        database.add_message(sid, "assistant", content_text="Stopped", cancelled=1)
        database.add_message(sid, "assistant", content_text="Stopped 2", cancelled=1)
        stats = database.get_session_stats(sid)
        assert stats["message_count"] == 1

    def test_main_upload_413_preflight_on_oversized_content_length(self, isolated_db):
        client = TestClient(main.app)
        resp = client.post(
            "/api/upload-image",
            headers={"Content-Length": str(15 * 1024 * 1024), "Content-Type": "multipart/form-data; boundary=x"},
            content=b"",
        )
        assert resp.status_code == 413

    def test_main_csp_connect_src_is_same_origin_no_wildcard(self, isolated_db):
        client = TestClient(main.app)
        resp = client.get("/", headers={"Host": "127.0.0.1:8000"})
        csp = resp.headers.get("content-security-policy", "")
        assert "connect-src 'self' ws://127.0.0.1:8000" in csp
        assert "ws: wss:" not in csp

    def test_main_ws_per_ip_cap_enforced_and_cleaned_up(self):
        state = main._PipelineState()
        assert state.try_add_connection("s1", "c1", 100, 5, client_ip="1.2.3.4", max_per_ip=2) is True
        assert state.try_add_connection("s2", "c2", 100, 5, client_ip="1.2.3.4", max_per_ip=2) is True
        assert state.try_add_connection("s3", "c3", 100, 5, client_ip="1.2.3.4", max_per_ip=2) is False
        state.remove_connection("s1", "c1")
        assert state.try_add_connection("s3", "c3", 100, 5, client_ip="1.2.3.4", max_per_ip=2) is True

    def test_frontend_phase2_markup_and_theme_init_present(self):
        with open(os.path.join(PROJECT_ROOT, "frontend", "index.html"), "r", encoding="utf-8") as f:
            html = f.read()
        assert "/static/theme-init.js?v=17" in html
        assert "/static/style.css?v=17" in html
        assert "/static/script.js?v=17" in html
        assert '<span class="suggestion-title">' in html
        assert 'role="progressbar"' in html
        assert "<fieldset" in html
        assert os.path.isfile(os.path.join(PROJECT_ROOT, "frontend", "theme-init.js"))
