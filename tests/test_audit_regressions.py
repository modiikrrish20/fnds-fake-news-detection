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

import cache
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
        assert "/static/theme-init.js?v=21" in html
        assert "/static/style.css?v=21" in html
        assert "/static/script.js?v=21" in html
        assert '<span class="suggestion-title">' in html
        assert 'role="progressbar"' in html
        assert "<fieldset" in html
        assert os.path.isfile(os.path.join(PROJECT_ROOT, "frontend", "theme-init.js"))

    def test_frontend_hides_internal_models_and_fusion_cases(self):
        with open(os.path.join(PROJECT_ROOT, "frontend", "index.html"), "r", encoding="utf-8") as f:
            html = f.read()
        with open(os.path.join(PROJECT_ROOT, "frontend", "script.js"), "r", encoding="utf-8") as f:
            js = f.read()

        # Sidebar model telemetry & internal copy removed from index.html
        for forbidden_html in (
            "model-status-panel",
            "status-roberta",
            "status-feedback-count",
            "Engine Telemetry",
            "Dual-Encoder",
            "915M",
            "Cascade Architecture",
            "dual-engine",
        ):
            assert forbidden_html not in html, f"Unexpected internal UI text in index.html: {forbidden_html}"

        # Per-claim ML tag, Case badge, fusion flag, and model telemetry polling removed from script.js
        for forbidden_js in (
            "engine-tag ml",
            "engine-tag fusion-case",
            "fusion-flag",
            "Dual-Encoder ML:",
            "Case ${",
            "updateModelStatus",
            "local ML ensemble",
            "dual-engine",
        ):
            assert forbidden_js not in js, f"Unexpected internal UI reference in script.js: {forbidden_js}"
        assert "sanitizeProgressDisplay" in js

    def test_instant_chat_intent_matches_greetings_and_never_matches_factual_questions(self):
        for prompt in ("who are you ?", "Who are you?", "hi", "Hello!", "what can you do?", "thanks", "tum kaun ho?", "what's up", "test"):
            res = extractor._detect_instant_chat_intent(prompt)
            assert res is not None and res["intent"] == "chat" and res["claims"] == [], f"Failed on {prompt!r}"
            assert res.get("chat_reply") and "FNDS" in res["chat_reply"] or "welcome" in (res.get("chat_reply") or "").lower()

        for factual in (
            "Did NASA confirm an asteroid will hit Earth tomorrow?",
            "COVID-19 vaccines have microchips inside them",
            "Is the earth flat?",
            "Kya 5000 ka naya note aa raha hai?",
            "https://www.reuters.com/science/",
        ):
            assert extractor._detect_instant_chat_intent(factual) is None, f"False chat match on {factual!r}"

    def test_extractor_parses_explicit_non_claim_and_chat_intents_without_fallback(self):
        payload = json.dumps({
            "intent": "non_claim",
            "claims": [],
            "chat_reply": "That sounds like a personal opinion rather than a checkable factual claim.",
            "title": "Personal Food Opinion",
            "language": "en",
        })
        parsed = extractor._parse_extraction_response(payload, "Pizza is the best food in the world")
        assert parsed["intent"] == "non_claim"
        assert parsed["claims"] == []
        assert "personal opinion" in (parsed.get("chat_reply") or "").lower()
        assert not parsed.get("is_fallback")

    def test_ws_chat_and_non_claim_fast_path_skips_search_ml_and_blocks_feedback(self, isolated_db):
        client = TestClient(main.app)
        sid = client.post("/api/sessions").json()["id"]

        # 1. Conversational prompt ("who are you ?") -> CHAT fast-path, zero search/ML calls
        with (
            patch.object(retriever, "verify_claim", new_callable=AsyncMock) as mock_search,
            patch.object(ml_engine, "analyze") as mock_ml,
            patch.object(extractor, "generate_chat_reply", new=AsyncMock(return_value="I'm **FNDS**, your real-time fact-checking assistant.")),
        ):
            with client.websocket_connect(f"/ws/{sid}") as ws:
                ws.send_json({"type": "analyze", "text": "who are you ?"})
                result_msg = None
                for _ in range(10):
                    msg = ws.receive_json()
                    if msg.get("type") == "result":
                        result_msg = msg["data"]
                        break
            assert result_msg is not None
            assert result_msg["verdict"] == "CHAT"
            assert result_msg["confidence"] is None
            assert result_msg["claims"] == []
            assert "FNDS" in result_msg["conclusion"]
            assert mock_search.await_count == 0
            assert mock_ml.call_count == 0

            # Feedback API must reject non-verdict CHAT messages (protects retraining DB)
            fb_resp = client.post(
                "/api/feedback",
                data={"message_id": str(result_msg["id"]), "session_id": sid, "feedback_type": "positive"},
            )
            assert fb_resp.status_code == 400

        # 2. Subjective opinion ("Pizza is the best food") -> NOT_A_CLAIM fast-path, zero search/ML calls
        non_claim_extraction = {
            "intent": "non_claim",
            "claims": [],
            "chat_reply": "That's a personal opinion rather than a verifiable factual claim.",
            "title": "Opinion About Pizza",
            "language": "en",
            "original_text": "Pizza is the best food",
            "forensic_analysis": None,
        }
        with (
            patch.object(extractor, "extract_claims", new=AsyncMock(return_value=non_claim_extraction)),
            patch.object(retriever, "verify_claim", new_callable=AsyncMock) as mock_search2,
            patch.object(ml_engine, "analyze") as mock_ml2,
        ):
            with client.websocket_connect(f"/ws/{sid}") as ws:
                ws.send_json({"type": "analyze", "text": "Pizza is the best food"})
                result_msg2 = None
                for _ in range(10):
                    msg = ws.receive_json()
                    if msg.get("type") == "result":
                        result_msg2 = msg["data"]
                        break
            assert result_msg2 is not None
            assert result_msg2["verdict"] == "NOT_A_CLAIM"
            assert result_msg2["confidence"] is None
            assert result_msg2["claims"] == []
            assert mock_search2.await_count == 0
            assert mock_ml2.call_count == 0

    def test_frontend_supports_chat_and_non_claim_chatgpt_style_bubbles(self):
        with open(os.path.join(PROJECT_ROOT, "frontend", "script.js"), "r", encoding="utf-8") as f:
            js = f.read()
        with open(os.path.join(PROJECT_ROOT, "frontend", "style.css"), "r", encoding="utf-8") as f:
            css = f.read()
        assert 'rawVerdict === "CHAT" || rawVerdict === "NOT_A_CLAIM"' in js
        assert "chat-reply-bubble" in js
        assert "non-claim-pill" in js
        assert ".chat-reply-bubble" in css
        assert ".non-claim-pill" in css

    def test_followup_chat_intent_and_context_aware_are_you_sure_reply(self, isolated_db):
        # Unambiguous follow-ups across doubt, why/explain, Hindi/Hinglish, sources, and pushback
        for followup in (
            "are you sure?",
            "pakka?",
            "really?",
            "why?",
            "explain in hindi",
            "hindi me batao",
            "proof?",
            "sources?",
            "you're wrong",
            "galat hai",
            "summarize",
            "how do you know?",
        ):
            res = extractor._detect_followup_chat_intent(followup)
            assert res is not None and res["intent"] == "chat" and res["claims"] == [], f"Missed follow-up {followup!r}"

        # Factual claims must NEVER match follow-up bypass
        for claim in (
            "Did NASA confirm an asteroid hitting Earth tomorrow?",
            "COVID-19 vaccines contain microchips",
            "Why did the RBI withdraw the 2000 rupee note in 2023?",
        ):
            assert extractor._detect_followup_chat_intent(claim) is None, f"False follow-up match on {claim!r}"

        # Offline fallback on "are you sure?" and "proof?" must reference prior fact-check claim/verdict/sources
        history = [
            {"role": "user", "text": "Avengers Secret Wars is delayed"},
            {
                "role": "assistant",
                "verdict": "FAKE",
                "confidence": 0.90,
                "conclusion": "Marvel has not announced a delay for Avengers Secret Wars.",
                "claims": ["Avengers Secret Wars is delayed"],
                "sources": ["Variety", "The Hollywood Reporter"],
            },
        ]
        sure_reply = extractor._default_chat_reply("are you sure?", "chat", history)
        assert "Avengers Secret Wars" in sure_reply
        assert "FAKE" in sure_reply
        assert "Variety" in sure_reply

        proof_reply = extractor._default_chat_reply("proof?", "chat", history)
        assert "Variety" in proof_reply and "The Hollywood Reporter" in proof_reply

        # End-to-end WebSocket: prior fact-check in DB -> user asks "are you sure?" -> context-aware CHAT reply
        client = TestClient(main.app)
        sid = client.post("/api/sessions").json()["id"]
        database.update_session_title(sid, "Avengers Secret Wars Delay")
        database.add_message(sid, "user", content_text="Avengers Secret Wars is delayed")
        database.add_message(
            sid,
            "assistant",
            content_text="Avengers Secret Wars is delayed",
            claims_json=json.dumps([{"claim": "Avengers Secret Wars is delayed", "verdict": "FAKE", "confidence": 0.9}]),
            verdict="FAKE",
            confidence=0.9,
            conclusion="No official announcement confirms a delay.",
            sources_json=json.dumps([{"title": "Variety", "url": "https://variety.com/example"}]),
        )

        captured_history = {}

        async def fake_chat_reply(user_text, intent="chat", language="en", conversation_history=None):
            captured_history["history"] = conversation_history
            return extractor._default_chat_reply(user_text, intent, conversation_history)

        with (
            patch.object(retriever, "verify_claim", new_callable=AsyncMock) as mock_search,
            patch.object(ml_engine, "analyze") as mock_ml,
            patch.object(extractor, "generate_chat_reply", side_effect=fake_chat_reply),
        ):
            with client.websocket_connect(f"/ws/{sid}") as ws:
                ws.send_json({"type": "analyze", "text": "are you sure?"})
                result_msg = None
                for _ in range(10):
                    msg = ws.receive_json()
                    if msg.get("type") == "result":
                        result_msg = msg["data"]
                        break

        assert result_msg is not None
        assert result_msg["verdict"] == "CHAT"
        assert result_msg["confidence"] is None
        assert "Avengers Secret Wars" in result_msg["conclusion"]
        assert "Variety" in result_msg["conclusion"]
        assert mock_search.await_count == 0
        assert mock_ml.call_count == 0
        assert captured_history.get("history") and len(captured_history["history"]) == 2
        # Established session title must be preserved after follow-up
        assert database.get_session(sid)["title"] == "Avengers Secret Wars Delay"

    def test_retriever_query_cleanup_broadened_retry_and_mixed_stance_fusion(self):
        # 1. FastQuery strips trailing punctuation so search engines don't get broken queries
        q = asyncio.run(retriever._generate_search_query("The iPhone 20 was released last week."))
        assert not q.endswith(".")
        assert "iPhone" in q and "20" in q

        # 2. Broadened query strips relative time noise ("last week") for fallback search retry
        broad = retriever._build_broadened_query("The iPhone 20 was released last week.", q)
        assert broad is not None
        assert "last" not in broad.lower() and "week" not in broad.lower()
        assert "iphone" in broad.lower() and "20" in broad.lower()

        # 3. verify_claim retries once with broadened query when initial search returns []
        search_calls: list[str] = []

        async def fake_ddg(query_str):
            search_calls.append(query_str)
            if len(search_calls) == 1:
                return []
            return [
                {"title": "Apple iPhone 18 Pro", "href": "https://www.apple.com/iphone/", "body": "iPhone 18 Pro is on sale; iPhone 20 not released."},
                {"title": "MacRumors iPhone 20", "href": "https://www.macrumors.com/iphone-20/", "body": "No iPhone 20 launch occurred last week."},
            ]

        fake_verdict = {
            "provider": "Groq",
            "stance": "MIXED",
            "confidence": 0.85,
            "supports_count": 1,
            "contradicts_count": 1,
            "conclusion": "iPhone 18 Pro and Pro Max are on sale, while standard iPhone 18 launches later.",
        }
        with (
            patch.object(retriever, "_duckduckgo_search", side_effect=fake_ddg),
            patch.object(retriever, "_extract_deep_articles", new=AsyncMock(return_value=[])),
            patch.object(retriever, "_llm_full_verdict", new=AsyncMock(return_value=fake_verdict)),
        ):
            res = asyncio.run(retriever.verify_claim("The iPhone 18 series is currently being released or is on sale."))

        assert len(search_calls) == 2
        assert res["stance"] == "MIXED"
        assert res["evidence_level"] in ("CONFLICTING", "MODERATE")

        # 4. _parse_llm_verdict_json accepts MIXED and fusion.fuse_claim resolves to MIXED (not FAKE 98%)
        parsed = retriever._parse_llm_verdict_json('{"stance": "MIXED", "confidence": 0.85, "supports_count": 1, "contradicts_count": 1, "conclusion": "Partial release."}')
        assert parsed is not None and parsed["stance"] == "MIXED"
        fused = fusion.fuse_claim(res, {"ml_label": "Fake", "ml_confidence": 0.90, "ml_confidence_raw": 0.92, "highlights": [], "features": {}})
        assert fused["verdict"] == "MIXED"

    def test_fresh_news_date_normalization_rss_parser_and_recency_ranking(self):
        # 1. Date normalization across ISO, RFC-2822 RSS, YYYY-MM, human date, relative age, and future rejection
        assert retriever._normalize_published_date("2026-12-30T14:22:00+00:00") == ("2026-12-30", "Dec 30, 2026")
        assert retriever._normalize_published_date("Wed, 30 Dec 2026 10:00:00 GMT") == ("2026-12-30", "Dec 30, 2026")
        assert retriever._normalize_published_date("2026-12") == ("2026-12", "Dec 2026")
        assert retriever._normalize_published_date("Dec 28, 2026") == ("2026-12-28", "Dec 28, 2026")
        rel_iso, rel_lbl = retriever._normalize_published_date("2 days ago")
        assert rel_iso is not None and rel_lbl is not None
        assert retriever._normalize_published_date("2099-05-01") == (None, None)
        assert retriever._normalize_published_date("1985-01-01") == (None, None)

        # 2. Safe Google News RSS XML parser (extracts pubDate, publisher, clean snippet; rejects DOCTYPE/XXE)
        sample_rss = """<?xml version="1.0" encoding="UTF-8"?>
        <rss version="2.0"><channel>
          <item>
            <title>Apple iPhone 18 Pro Review - MacRumors</title>
            <link>https://news.google.com/rss/articles/CBMiTest123</link>
            <pubDate>Wed, 30 Dec 2026 10:00:00 GMT</pubDate>
            <description>&lt;a href="https://example.com"&gt;Apple launched iPhone 18 Pro in Sept 2026.&lt;/a&gt;</description>
            <source url="https://www.macrumors.com">MacRumors</source>
          </item>
          <item>
            <title>Bad Scheme Link</title>
            <link>javascript:alert(1)</link>
            <pubDate>Wed, 30 Dec 2026 10:00:00 GMT</pubDate>
          </item>
        </channel></rss>"""
        rss_items = retriever._parse_google_news_rss(sample_rss)
        assert len(rss_items) == 1
        assert rss_items[0]["published_at"] == "2026-12-30"
        assert rss_items[0]["published_label"] == "Dec 30, 2026"
        assert rss_items[0]["publisher"] == "MacRumors"
        assert "<a " not in rss_items[0]["body"]

        xxe_rss = '<!DOCTYPE foo [<!ENTITY xxe SYSTEM "file:///etc/passwd">]><rss><channel><item><title>&xxe;</title><link>https://example.com</link></item></channel></rss>'
        assert retriever._parse_google_news_rss(xxe_rss) == []

        # 3. Merge & recency ranking merges missing dates onto duplicate URLs and ranks fresh authoritative sources above stale blogs
        news = [
            {
                "title": "iPhone 18 Pro Lineup Guide",
                "url": "https://www.reuters.com/tech/iphone-18/?utm_source=ddg",
                "body": "Reuters reports iPhone 18 Pro launched Sept 2026.",
                "date": "2026-12-30T09:00:00Z",
            }
        ]
        text = [
            {
                "title": "iPhone 18 Pro Lineup Guide",
                "href": "https://reuters.com/tech/iphone-18",
                "body": "Short text snippet.",
            },
            {
                "title": "Old Rumor Post From 2022",
                "href": "https://randomblog.example/old-iphone",
                "body": "Old rumor post.",
                "date": "2022-03-10",
            },
        ]
        merged = retriever._merge_and_rank_search_results(
            news, text, rss_items, max_results=5, query="Apple iPhone 18 Pro"
        )
        assert len(merged) == 3  # Reuters deduplicated cleanly across news+text
        assert merged[0]["href"].startswith("https://www.reuters.com/")
        assert merged[0]["published_at"] == "2026-12-30"
        assert merged[0]["published_label"] == "Dec 30, 2026"
        assert merged[-1]["href"] == "https://randomblog.example/old-iphone"

        # 4. Relevance-gated recency drops unrelated breaking RSS noise (e.g., Silver Price on an RBI 5000 note query)
        rbi_text = [
            {
                "title": "RBI has neither released Rs 5000 note nor announced new denomination",
                "href": "https://factly.in/rbi-5000-note-factcheck",
                "body": "Reserve Bank of India confirmed no 5000 rupee note has been issued.",
                "date": "2025-01-06",
            }
        ]
        offtopic_rss = [
            {
                "title": "Silver Price Today: Chandi Ka Bhav Rises",
                "href": "https://news.google.com/rss/articles/CBMiOffTopic1",
                "body": "Silver rates rose across Indian bullion markets today.",
                "date": "2026-12-30",
                "source_kind": "rss",
            }
        ]
        filtered = retriever._merge_and_rank_search_results(
            [], rbi_text, offtopic_rss, max_results=5, query="RBI launched 5000 rupee note"
        )
        assert len(filtered) == 1
        assert "factly.in" in filtered[0]["href"]

    def test_time_sensitive_cache_bypass_and_dated_source_ui_hooks(self):
        # Breaking / recent / dynamic queries across ALL domains must bypass extraction cache
        for fresh_q in (
            "RBI launched a new 5000 rupee note last week",
            "India won the FIFA World Cup 2026",
            "Donald Trump is currently the President of the United States",
            "Supreme Court banned cryptocurrency in India",
            "latest gold price in India",
            "ISRO Gaganyaan mission announced for this year",
            "aaj ka petrol rate kya hai",
            "Who won the IPL final yesterday?",
            "Samsung Galaxy S27 release last week",
        ):
            assert main._is_time_sensitive_query(fresh_q) is True, f"Expected time-sensitive bypass for {fresh_q!r}"

        for timeless_q in (
            "Water boils at 100 degrees Celsius",
            "The Great Wall of China is visible from space",
            "Sharks are mammals",
        ):
            assert main._is_time_sensitive_query(timeless_q) is False, f"Unexpected cache bypass for {timeless_q!r}"

        # Regional Google News RSS edition selector works globally (India/Hinglish -> IN, global -> US)
        assert retriever._select_google_news_edition("RBI repo rate cut India") == ("en-IN", "IN", "IN:en")
        assert retriever._select_google_news_edition("ISRO Gaganyaan launch") == ("en-IN", "IN", "IN:en")
        assert retriever._select_google_news_edition("FIFA World Cup 2026 winner") == ("en-US", "US", "US:en")
        assert retriever._select_google_news_edition("NASA Artemis moon mission") == ("en-US", "US", "US:en")

        # Frontend includes dated source badge + checked-at timestamp without leaking internal ML/case strings
        with open(os.path.join(PROJECT_ROOT, "frontend", "script.js"), "r", encoding="utf-8") as f:
            js = f.read()
        with open(os.path.join(PROJECT_ROOT, "frontend", "style.css"), "r", encoding="utf-8") as f:
            css = f.read()
        assert "source-date-badge" in js and "sources-checked-at" in js
        assert ".source-date-badge" in css and ".sources-checked-at" in css
        assert "onclick=" not in js


class TestEndToEndDeepAuditRegressions:
    def test_sanitizer_block_html_dns_subclass_url_norm_and_secret_redaction(self, monkeypatch):
        # Block tags insert space rather than gluing words
        assert sanitizer.sanitize_input("<h1>M4</h1><p>Stock</p>") == "M4 Stock"
        # Math comparisons are not truncated by dangling tag stripper, while unclosed <script>/<img> are stripped
        assert sanitizer.sanitize_input("x<y is false") == "x<y is false"
        assert sanitizer.sanitize_input("<b>Note:</b> x<y is false") == "Note: x<y is false"
        assert sanitizer.sanitize_input("Hello <script>alert(1)") == "Hello"
        assert sanitizer.sanitize_input("Hello <img src=x onerror=alert(1)") == "Hello"
        # DNSResolutionError is a ValueError subclass for backwards compatibility
        assert issubclass(sanitizer.DNSResolutionError, ValueError)
        # host:port and query-string :// normalization
        assert sanitizer.normalize_http_url("example.com:8080/news?ref=https://a.test") == "https://example.com:8080/news?ref=https://a.test"
        # Extended secret redaction (env-configured keys + known prefixes + Basic auth)
        monkeypatch.setenv("SERPER_API_KEY", "secret9999abcdef")
        leaked = "TAVILY_API_KEY=tvly-dev-abcdef1234567890 SERPER_API_KEY=secret9999abcdef Authorization: Basic dXNlcjpwYXNz"
        redacted = sanitizer.redact_secrets(leaked)
        assert "tvly-dev-abcdef1234567890" not in redacted
        assert "secret9999abcdef" not in redacted
        assert "dXNlcjpwYXNz" not in redacted

    def test_credibility_idna_satire_bypass_and_google_news_publisher_scoring(self):
        # Fullwidth / ideographic dot satire spoofing must still map to theonion.com satire tier
        assert credibility.extract_domain("https://theonion\u3002com/story") == "theonion.com"
        assert credibility.score_domain("https://\uff54\uff48\uff45\uff4f\uff4e\uff49\uff4f\uff4e.com/story")["credibility_tier"] == "satire_or_low_credibility"
        # news.google.com stays unknown unless a verified publisher is supplied
        assert credibility.score_domain("https://news.google.com/rss/articles/CBMiTest")["credibility_tier"] == "unknown"
        annotated, summary = credibility.annotate_sources([
            {"url": "https://news.google.com/rss/articles/CBMiTest", "publisher": "Reuters"},
            {"url": "https://news.google.com/rss/articles/CBMiUnknown", "publisher": "Random Local Blog"},
        ])
        assert annotated[0]["credibility_tier"] == "authoritative"
        assert annotated[1]["credibility_tier"] == "unknown"
        assert summary["authoritative_count"] == 1

    def test_retriever_unicode_words_negative_numbers_strict_filter_and_parallel_timeout(self, monkeypatch):
        # Indic combining marks remain intact (never split mid-grapheme)
        hi_words = retriever._extract_unicode_words("भारत सरकार ने नई योजना शुरू की")
        assert "भारत" in hi_words and "सरकार" in hi_words and "योजना" in hi_words
        # Negative numbers survive operator stripping while -exclude does not
        cleaned = retriever._strip_search_operators("temperature dropped -40 degrees -spam (site:evil.com)")
        assert "-40" in cleaned and "evil.com" not in cleaned and "-spam" not in cleaned
        # Single-char alphanumeric tokens like GTA 6 / Vitamin D survive query trimming while lowercase 'a' does not
        assert retriever._keep_query_word("6") is True
        assert retriever._keep_query_word("D") is True
        assert retriever._keep_query_word("a") is False
        # Off-topic 0-hit web results are dropped and headline publisher suffixes deduplicate
        merged = retriever._merge_and_rank_search_results(
            news_results=[],
            text_results=[
                {"title": "Unrelated Weather Forecast", "href": "https://weather.example/rain", "body": "Rain expected tomorrow"},
                {"title": "Apple unveils iPhone 18 Pro", "href": "https://reuters.com/tech/iphone-18", "body": "Apple launched iPhone 18 Pro."},
            ],
            rss_results=[
                {"title": "Apple unveils iPhone 18 Pro - Reuters", "href": "https://news.google.com/rss/articles/CBMiDup", "body": "Apple launched iPhone 18 Pro.", "publisher": "Reuters", "source_kind": "rss"},
            ],
            max_results=5,
            query="Apple iPhone 18 Pro launch",
        )
        assert len(merged) == 1
        assert "reuters.com" in merged[0]["href"]
        # _empty_result includes provenance, confidence, and checked_at
        empty = retriever._empty_result("test claim")
        assert empty["evidence_origin"] == "none"
        assert empty["confidence"] == 0.0
        assert isinstance(empty.get("checked_at"), str) and empty["checked_at"]
        # Negation guard on fact-check headline stance
        assert retriever._detect_factcheck_headline_stance(
            "NASA confirmed mission",
            [{"title": "Not a hoax: NASA confirms Artemis mission timeline", "url": "https://snopes.com/fact-check/nasa-artemis"}],
            ["NASA officially confirmed the schedule."],
        ) is None

    def test_extractor_error_isolation_think_tags_followups_and_cache_safety(self, isolated_db):
        extractor._PROVIDER_COOLDOWN.clear()
        # 400 / ProxyError must NOT poison provider cooldowns
        extractor._record_provider_error("groq:qwen", RuntimeError("400 Bad Request invalid JSON"))
        extractor._record_provider_error("groq:qwen", RuntimeError("407 Proxy Authentication Required"))
        assert extractor._is_provider_cooled_down("groq:qwen") is False
        # Read timeout cools ONLY the failing model, leaving sibling models on the same provider active
        extractor._record_provider_error("groq:model-a", TimeoutError("read timeout exceeded"))
        assert extractor._is_provider_cooled_down("groq:model-a") is True
        assert extractor._is_provider_cooled_down("groq:model-b") is False
        # Bare 403 cools only the model; 401 cools provider-wide :auth
        extractor._record_provider_error("gemini:model-a", RuntimeError("Error code: 403 forbidden for this model"))
        assert extractor._is_provider_cooled_down("gemini:model-a") is True
        assert extractor._is_provider_cooled_down("gemini:model-b") is False
        extractor._record_provider_error("gemini:model-a", RuntimeError("Error code: 401 invalid api key"))
        assert extractor._is_provider_cooled_down("gemini:model-b") is True
        extractor._PROVIDER_COOLDOWN.clear()

        # Orphan </think> stripped and math angle brackets preserved in reply formatting
        assert extractor._strip_think_tags("internal reasoning</think>{\"intent\": \"fact_check\"}") == '{"intent": "fact_check"}'
        formatted = extractor._clean_chat_reply("Normal blood pressure is <120 and >80 mmHg.")
        assert "<120" in formatted and ">80" in formatted

        # Expanded follow-up detection & mid-conversation "what is this?" guard
        history = [{"role": "user", "text": "iPhone 20 released"}, {"role": "assistant", "verdict": "FAKE", "conclusion": "No iPhone 20."}]
        for q in ("why fake?", "give me proof", "show me sources", "explain that in hindi", "what's the source?"):
            res = extractor._detect_followup_chat_intent(q, conversation_history=history)
            assert res is not None and res.get("intent") == "chat" and res.get("chat_reply") is None, f"Expected follow-up match for {q!r}"
        assert extractor._detect_instant_chat_intent("what is this?", conversation_history=history) is None

        # allow_conversational=False rejects chat-only JSON responses from URL/image extraction
        with patch.object(extractor, "_call_groq_text", new=AsyncMock(return_value='{"intent": "chat", "chat_reply": "Hi!", "claims": []}')), \
             patch.object(extractor, "_call_gemini_text", new=AsyncMock(return_value=None)), \
             patch.object(extractor, "_call_muse_text", new=AsyncMock(return_value=None)), \
             patch.object(extractor, "_call_deepseek_text", new=AsyncMock(return_value=None)), \
             patch.object(extractor, "_call_nemotron_text", new=AsyncMock(return_value=None)), \
             patch.object(extractor, "_call_local_ollama_text", new=AsyncMock(return_value=None)):
            res_url = asyncio.run(
                extractor._run_text_extraction_chain("https://example.com/news", "https://example.com/news", allow_conversational=False)
            )
        assert res_url is None
        fb = extractor._fallback_result("https://example.com/news")
        assert fb["intent"] == "fact_check"
        assert fb["is_fallback"] is True

        # Cache rejects fallback results and evicts corrupt rows
        cache.set_cached("sample fallback claim", {"claims": ["sample"], "is_fallback": True})
        assert cache.get_cached("sample fallback claim") is None
        bad_key = cache.make_key("corrupt row claim")
        with database.get_db() as conn:
            conn.execute(
                "INSERT INTO claim_cache (cache_key, model_version, result_json, created_at) VALUES (?, ?, ?, ?)",
                (bad_key, cache.EXTRACTION_MODEL_VERSION, '["not-a-dict"]', 1.0),
            )
            conn.commit()
        assert cache.get_cached("corrupt row claim") is None

    def test_fusion_ml_engine_db_and_main_hardening(self, isolated_db, monkeypatch):
        # Fusion: evidence_origin="none" + 0 sources + INCONCLUSIVE must NOT trigger uncapped Case 3 ML FAKE
        res_no_web = fusion.fuse_claim(
            search_result={
                "claim": "iPhone 20 released last week",
                "stance": "INCONCLUSIVE",
                "evidence_level": "NONE",
                "evidence_origin": "none",
                "confidence": 0.2,
                "supports_count": 0,
                "contradicts_count": 0,
                "sources": [],
                "checked_at": "Jan 2, 2027",
            },
            ml_result={"ml_label": "Fake", "ml_confidence": 0.96},
        )
        assert res_no_web["verdict"] == "UNVERIFIED"
        assert res_no_web["confidence"] <= 0.45
        assert res_no_web["checked_at"] == "Jan 2, 2027"

        # Fusion: Case 5 MIXED requires non-low-credibility sources and uses search confidence (<= 0.85)
        res_mixed = fusion.fuse_claim(
            search_result={
                "claim": "iPhone 18 series is out now",
                "stance": "MIXED",
                "evidence_level": "MIXED",
                "evidence_origin": "web",
                "confidence": 0.72,
                "supports_count": 2,
                "contradicts_count": 2,
                "sources": [{"url": "https://www.apple.com/iphone/", "credibility_tier": "authoritative"}],
                "source_credibility": {"tier": "authoritative", "high_cred_count": 1, "low_cred_count": 0, "max_score": 1.0},
            },
            ml_result={"ml_label": "Fake", "ml_confidence": 0.99},
        )
        assert res_mixed["verdict"] == "MIXED"
        assert res_mixed["confidence"] <= 0.85

        # ML Engine empty guards, Latin diacritics English routing, temperature clamp
        assert ml_engine.classify("") is None
        assert ml_engine.classify("   ") is None
        assert ml_engine.classify_batch([]) == []
        assert ml_engine._is_multilingual_or_hinglish("Café naïve résumé Pokémon") is False
        assert 0.05 <= ml_engine._sanitize_temperature(0.0001) <= 100.0
        assert 0.05 <= ml_engine._sanitize_temperature(9999.0) <= 100.0

        # PipelineState run_token prevents stale task from releasing a newer run's lock
        state = main._PipelineState()
        t1 = state.claim_pipeline_token("sess-race")
        assert t1 is not None and t1 > 0
        assert state.claim_pipeline_token("sess-race") is None
        state.finish_pipeline_terminal("sess-race", run_token=t1 + 999)
        assert state.is_active("sess-race") is True  # mismatched token ignored
        state.finish_pipeline_terminal("sess-race", run_token=t1)
        assert state.is_active("sess-race") is False

        # _get_effective_scheme respects X-Forwarded-Proto ONLY from trusted proxy IPs
        fake_trusted = MagicMock()
        fake_trusted.url.scheme = "http"
        fake_trusted.client.host = "10.0.0.5"
        fake_trusted.headers = {"x-forwarded-proto": "https"}
        monkeypatch.setattr(main, "_TRUSTED_PROXY_IPS", frozenset({"10.0.0.5"}))
        assert main._get_effective_scheme(fake_trusted) == "https"
        fake_untrusted = MagicMock()
        fake_untrusted.url.scheme = "http"
        fake_untrusted.client.host = "203.0.113.9"
        fake_untrusted.headers = {"x-forwarded-proto": "https"}
        assert main._get_effective_scheme(fake_untrusted) == "http"

        # DB session stats ignore CHAT/NOT_A_CLAIM; export rejects CHAT with 400 and hides ML/Case labels
        sid = str(uuid.uuid4())
        database.create_session(sid, "Audit Test")
        chat_id = database.add_message(sid, "assistant", verdict="CHAT", confidence=1.0, conclusion="Hello! I am FNDS.")
        fact_id = database.add_message(
            sid, "assistant", verdict="FAKE", confidence=0.92,
            claims_json=json.dumps([{"claim": "iPhone 20 released", "verdict": "FAKE", "confidence": 0.92, "fusion_case": "case_1", "ml_label": "Fake"}]),
            conclusion="Apple has not released an iPhone 20.",
            sources_json=json.dumps([{"url": "https://www.apple.com/iphone/", "title": "iPhone - Apple"}]),
        )
        assert database.get_session_stats(sid)["message_count"] == 1
        client = TestClient(main.app)
        assert client.post(f"/api/export/{chat_id}").status_code == 400
        exp = client.post(f"/api/export/{fact_id}")
        assert exp.status_code == 200
        assert "Dual-Encoder" not in exp.text and "fusion_case" not in exp.text and "Case 1" not in exp.text
        # GET / returns Cache-Control: no-cache and /favicon.ico never 404s
        home_resp = client.get("/")
        assert home_resp.status_code == 200
        assert "no-cache" in (home_resp.headers.get("cache-control") or "")
        fav_resp = client.get("/favicon.ico")
        assert fav_resp.status_code in (200, 204)
        # GET /messages attaches checked_at cleanly
        msgs_resp = client.get(f"/api/sessions/{sid}/messages")
        assert msgs_resp.status_code == 200
        fact_msg = [m for m in msgs_resp.json()["messages"] if m["id"] == fact_id][0]
        assert isinstance(fact_msg.get("checked_at"), str) and fact_msg["checked_at"]

    def test_frontend_deep_audit_fixes_present(self):
        with open(os.path.join(PROJECT_ROOT, "frontend", "theme-init.js"), "r", encoding="utf-8") as f:
            theme_js = f.read()
        with open(os.path.join(PROJECT_ROOT, "frontend", "script.js"), "r", encoding="utf-8") as f:
            js = f.read()
        with open(os.path.join(PROJECT_ROOT, "frontend", "style.css"), "r", encoding="utf-8") as f:
            css = f.read()

        assert "colorScheme" in theme_js and "colorScheme" in js
        assert 'case "title_updated":' in js
        assert "reconcileSessionAfterReconnect" in js
        assert "disconnectedActiveSessions" in js
        assert 'c.evidence_origin === "none"' in js
        assert "parseConfidencePct" in js
        assert "normalizeVerdict" in js
        assert "has-progress" in js and ".messages-window.has-progress" in css
        assert ".session-item:focus-within .session-actions" in css
        assert "-webkit-backdrop-filter" in css
        assert "pointer-events: none" in css
        assert "onclick=" not in js
