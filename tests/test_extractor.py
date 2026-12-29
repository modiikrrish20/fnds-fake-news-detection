"""
test_extractor.py — Tests for the claim extraction module.

Uses mocked DashScope API responses to test parsing, validation, and error handling.
"""

import json
import pytest
from unittest.mock import patch, MagicMock

import extractor


# ── Tests ─────────────────────────────────────────────────────────────────────

class TestParseExtractionResponse:
    """Tests for JSON parsing and validation of DashScope responses."""

    def test_valid_json_response(self):
        response = json.dumps({
            "claims": [
                {"claim": "The earth is round", "entities": ["Earth"], "category": "science"}
            ],
            "title": "Earth Shape Claim Check",
            "language": "en",
        })
        result = extractor._parse_extraction_response(response, "The earth is round")
        assert len(result["claims"]) == 1
        assert result["claims"][0]["claim"] == "The earth is round"
        assert result["title"] == "Earth Shape Claim Check"

    def test_json_with_code_fences(self):
        response = '```json\n{"claims": [{"claim": "Test", "entities": [], "category": "general"}], "title": "Test Title", "language": "en"}\n```'
        result = extractor._parse_extraction_response(response, "Test")
        assert len(result["claims"]) == 1
        assert result["claims"][0]["claim"] == "Test"

    def test_multiple_claims(self):
        response = json.dumps({
            "claims": [
                {"claim": "Claim 1", "entities": ["A"], "category": "politics"},
                {"claim": "Claim 2", "entities": ["B"], "category": "health"},
                {"claim": "Claim 3", "entities": ["C"], "category": "science"},
            ],
            "title": "Multiple Claims Test",
            "language": "en",
        })
        result = extractor._parse_extraction_response(response, "original text")
        assert len(result["claims"]) == 3

    def test_empty_claims_array_with_text(self):
        response = json.dumps({"claims": [], "title": "No Claims", "language": "en"})
        result = extractor._parse_extraction_response(response, "Some opinion text")
        # Should fallback to single claim
        assert len(result["claims"]) == 1
        assert result["claims"][0]["claim"] == "Some opinion text"

    def test_malformed_json_fallback(self):
        response = "This is not JSON at all, just text"
        result = extractor._parse_extraction_response(response, "original input")
        assert len(result["claims"]) == 1
        assert result["claims"][0]["claim"] == "original input"

    def test_partial_json_extraction(self):
        response = 'Here are the claims: {"claims": [{"claim": "Extracted claim"}], "title": "Title"}'
        result = extractor._parse_extraction_response(response, "original")
        assert len(result["claims"]) == 1
        assert result["claims"][0]["claim"] == "Extracted claim"

    def test_missing_entities_defaults_to_empty(self):
        response = json.dumps({
            "claims": [{"claim": "No entities here"}],
            "title": "Test",
            "language": "en",
        })
        result = extractor._parse_extraction_response(response, "test")
        assert result["claims"][0]["entities"] == []

    def test_missing_category_defaults_to_general(self):
        response = json.dumps({
            "claims": [{"claim": "No category", "entities": []}],
            "title": "Test",
            "language": "en",
        })
        result = extractor._parse_extraction_response(response, "test")
        assert result["claims"][0]["category"] == "general"


class TestExtractClaims:
    """Tests for the main extract_claims function with mocked API."""

    @pytest.mark.asyncio
    async def test_text_only_extraction(self):
        mock_content = json.dumps({
            "claims": [{"claim": "Vaccines prevent disease", "entities": ["vaccines"], "category": "health"}],
            "title": "Vaccine Effectiveness Claim",
            "language": "en",
        })

        with patch.dict("os.environ", {"LLM_PRIMARY_PROVIDER": "zen"}, clear=False), \
             patch.object(extractor, "_call_muse_text", return_value=mock_content):
            result = await extractor.extract_claims(text="Vaccines prevent disease")

        assert len(result["claims"]) == 1
        assert result["title"] == "Vaccine Effectiveness Claim"

    @pytest.mark.asyncio
    async def test_empty_input_returns_empty(self):
        result = await extractor.extract_claims(text=None, image_path=None)
        assert result["claims"] == []

    @pytest.mark.asyncio
    async def test_no_api_key_returns_fallback(self):
        with patch.object(extractor, "_call_muse_text", return_value=None), \
             patch.object(extractor, "_call_deepseek_text", return_value=None), \
             patch.object(extractor, "_call_nemotron_text", return_value=None), \
             patch.object(extractor, "_call_gemini_text", return_value=None), \
             patch.object(extractor, "_call_groq_text", return_value=None), \
             patch.object(extractor, "_call_local_ollama_text", return_value=None):
            result = await extractor.extract_claims(text="Test claim text")

        assert len(result["claims"]) == 1
        assert result["claims"][0]["claim"] == "Test claim text"

    @pytest.mark.asyncio
    async def test_api_failure_returns_fallback(self):
        with patch.object(extractor, "_call_muse_text", side_effect=Exception("API Error")), \
             patch.object(extractor, "_call_deepseek_text", side_effect=Exception("API Error")), \
             patch.object(extractor, "_call_nemotron_text", side_effect=Exception("API Error")), \
             patch.object(extractor, "_call_gemini_text", side_effect=Exception("API Error")), \
             patch.object(extractor, "_call_groq_text", side_effect=Exception("API Error")), \
             patch.object(extractor, "_call_local_ollama_text", side_effect=Exception("API Error")):
            result = await extractor.extract_claims(text="Test claim text")

        assert len(result["claims"]) == 1
        assert result["claims"][0]["claim"] == "Test claim text"

    @pytest.mark.asyncio
    async def test_fallback_overview_zero_sources_does_not_fabricate(self):
        with patch.dict(
            "os.environ",
            {"OPENCODE_ZEN_API_KEY": "", "GROQ_API_KEY": "", "GEMINI_API_KEY": ""},
            clear=False,
        ), patch("openai.OpenAI", side_effect=RuntimeError("Ollama offline")):
            overview = await extractor.generate_ai_overview(
                "Breaking rumor about Mars base",
                [{"verdict": "REAL", "conclusion": "", "sources": []}],
            )
        assert "No external web sources were retrieved" in overview
        assert "corroborated by verified sources" not in overview


class TestValidateAndNormalize:
    """Tests for _validate_and_normalize."""

    def test_filters_invalid_claims(self):
        data = {
            "claims": [
                {"claim": "Valid claim", "entities": []},
                {"not_a_claim": "invalid"},
                {"claim": "", "entities": []},  # empty claim
            ],
            "title": "Test",
        }
        result = extractor._validate_and_normalize(data, "original")
        # Only the first claim is valid
        assert len(result["claims"]) == 1
        assert result["claims"][0]["claim"] == "Valid claim"

    def test_preserves_original_text(self):
        data = {"claims": [{"claim": "Test"}], "title": "T"}
        result = extractor._validate_and_normalize(data, "my original input")
        assert result["original_text"] == "my original input"


class TestFallbackResult:
    """Tests for _fallback_result and _empty_result."""

    def test_fallback_result_structure(self):
        result = extractor._fallback_result("test input")
        assert len(result["claims"]) == 1
        assert result["claims"][0]["claim"] == "test input"
        assert result["title"] == "test input"
        assert result["is_fallback"] is True
        assert result["forensic_analysis"] is None

    def test_extract_first_json_dict_skips_unclosed_brace(self):
        parsed = extractor.extract_first_json_dict('Note: { broken prefix then {"claims": [], "title": "OK"}')
        assert parsed == {"claims": [], "title": "OK"}

    def test_empty_result_structure(self):
        result = extractor._empty_result("original")
        assert result["claims"] == []
        assert result["original_text"] == "original"

    def test_fallback_with_empty_text(self):
        result = extractor._fallback_result("")
        assert result["claims"][0]["claim"] == "Factual claim analysis based on submitted content"


class TestProviderCircuitBreakerAndDefaults:
    """Tests for active model defaults and provider-wide 401 auth cooldowns."""

    def test_default_models_are_active(self):
        import retriever
        assert extractor.DEFAULT_GROQ_MODEL == "qwen/qwen3.8-27b"
        assert retriever.DEFAULT_GROQ_MODEL == "qwen/qwen3.8-27b"
        assert extractor.DEFAULT_GEMINI_MODEL == "gemini-3.5-flash-lite"
        assert retriever.DEFAULT_GEMINI_MODEL == "gemini-3.5-flash-lite"
        assert extractor.DEFAULT_DEEPSEEK_MODEL == "deepseek-v4.1-flash-free"
        assert extractor.DEFAULT_NEMOTRON_MODEL == "nemotron-3.5-lightning-free"

    def test_401_cools_down_entire_provider_not_other_providers(self):
        extractor._PROVIDER_COOLDOWN.clear()
        try:
            extractor._record_provider_error(
                "zen:muse-ember-1.1-free",
                RuntimeError("Error code: 401 - Invalid credential"),
            )
            assert extractor._is_provider_cooled_down("zen:muse-ember-1.1-free") is True
            assert extractor._is_provider_cooled_down("zen:deepseek-v4.1-flash-free") is True
            assert extractor._is_provider_cooled_down("zen:nemotron-3.5-lightning-free") is True
            assert extractor._is_provider_cooled_down("groq:qwen/qwen3.8-27b") is False
        finally:
            extractor._PROVIDER_COOLDOWN.clear()

    def test_404_cools_down_only_specific_model(self):
        extractor._PROVIDER_COOLDOWN.clear()
        try:
            extractor._record_provider_error(
                "groq:llama-3.3-70b-versatile",
                RuntimeError("Error code: 404 - model_not_found"),
            )
            assert extractor._is_provider_cooled_down("groq:llama-3.3-70b-versatile") is True
            assert extractor._is_provider_cooled_down("groq:qwen/qwen3.8-27b") is False
        finally:
            extractor._PROVIDER_COOLDOWN.clear()

    def test_429_free_limit_and_402_balance_cool_down_entire_provider(self):
        extractor._PROVIDER_COOLDOWN.clear()
        try:
            extractor._record_provider_error(
                "zen:muse-ember-1.1-free",
                RuntimeError("Error code: 429 - Free usage limit reached"),
            )
            assert extractor._is_provider_cooled_down("zen:deepseek-v4.1-flash-free") is True
            assert extractor._is_provider_cooled_down("groq:qwen/qwen3.8-27b") is False
        finally:
            extractor._PROVIDER_COOLDOWN.clear()

    def test_connection_error_cools_down_entire_provider_host(self):
        extractor._PROVIDER_COOLDOWN.clear()
        try:
            extractor._record_provider_error(
                "zen:muse-ember-1.1-free",
                RuntimeError("Connection error."),
            )
            assert extractor._is_provider_cooled_down("zen:muse-ember-1.1-free") is True
            assert extractor._is_provider_cooled_down("zen:deepseek-v4.1-flash-free") is True
            assert extractor._is_provider_cooled_down("zen:nemotron-3.5-lightning-free") is True
            assert extractor._is_provider_cooled_down("groq:qwen/qwen3.8-27b") is False
        finally:
            extractor._PROVIDER_COOLDOWN.clear()

    def test_openai_client_disables_retries_and_caps_connect_timeout(self):
        from openai import Timeout
        extractor._CLIENT_CACHE.clear()
        try:
            client = extractor._get_openai_client("https://api.example.com/v1", "test-key", 10.0)
            assert client.max_retries == 0
            assert isinstance(client.timeout, Timeout)
            assert client.timeout.connect is not None and client.timeout.connect <= 4.0
            client.close()
        finally:
            extractor._CLIENT_CACHE.clear()

    def test_call_chat_completion_enforces_async_wall_timeout(self):
        import asyncio
        import time as time_mod
        mock_client = MagicMock()
        mock_client.chat.completions.create.side_effect = lambda **kw: time_mod.sleep(1.0)

        async def _measure():
            t0 = time_mod.monotonic()
            with pytest.raises((TimeoutError, asyncio.TimeoutError)):
                await extractor._call_chat_completion(mock_client, 0.15, model="test", messages=[])
            return time_mod.monotonic() - t0

        elapsed = asyncio.run(_measure())
        assert elapsed < 0.5


class TestExtractorAuditRegressions:
    """Regression tests for security & parsing fixes in extractor.py."""

    def test_resolve_safe_image_path_blocks_traversal_and_outside_files(self):
        assert extractor._resolve_safe_image_path("/etc/passwd") is None
        assert extractor._resolve_safe_image_path("../.env") is None

    def test_parse_bool_handles_false_string(self):
        assert extractor._parse_bool("false", True) is False
        assert extractor._parse_bool("False", True) is False
        assert extractor._parse_bool("0", True) is False
        assert extractor._parse_bool("true", False) is True
        assert extractor._parse_bool(True, False) is True

    def test_parse_extraction_iterative_brace_no_recursion_error(self):
        noisy = "{" * 3000 + ' {"claims": [{"claim": "Water boils at 100C"}]} '
        parsed = extractor._parse_extraction_response(noisy, "Water boils at 100C")
        assert len(parsed["claims"]) == 1
        assert "Water boils at 100C" in parsed["claims"][0]["claim"]

    def test_image_extraction_preserves_forensics_when_claims_empty(self):
        raw = (
            '{"claims": [], "has_text": false, "ocr_text": "", '
            '"forensic_analysis": {"engagement_bait": "false", "platform_authentic": "false", '
            '"verdict": "LIKELY_FAKE", "confidence": 0.9, "red_flags": ["Artifact mismatch"]}}'
        )
        res = extractor._parse_extraction_response(raw, "Is this photo real?", is_image=True)
        assert res["claims"] == []
        assert res["forensic_analysis"] is not None
        assert res["forensic_analysis"]["engagement_bait"] is False
        assert res["forensic_analysis"]["platform_authentic"] is False
        assert res["forensic_analysis"]["verdict"] == "LIKELY_FAKE"


class TestAdaptiveSynthesisTone:
    """Tests for natural, context-adaptive AI Verification Synthesis."""

    def test_tone_profiles_adapt_to_distinct_claim_types(self):
        health = extractor._select_synthesis_tone_profile(
            "COVID-19 vaccines contain tracking microchips",
            [{"claim": "COVID-19 vaccines contain tracking microchips", "verdict": "FAKE"}],
            overall_verdict="FAKE",
            categories=["health"],
        )
        alarm = extractor._select_synthesis_tone_profile(
            "NASA confirmed a new asteroid hitting Earth tomorrow!!",
            [{"claim": "NASA confirmed a new asteroid hitting Earth tomorrow", "verdict": "FAKE", "features": {"exclamation_flag": True}}],
            overall_verdict="FAKE",
            categories=["science"],
        )
        everyday = extractor._select_synthesis_tone_profile(
            "Bill Gates is the number one billionaire.",
            [{"claim": "Bill Gates is the number one billionaire.", "verdict": "FAKE"}],
            overall_verdict="FAKE",
            categories=["economics"],
        )
        verified = extractor._select_synthesis_tone_profile(
            "Is water composed of hydrogen and oxygen?",
            [{"claim": "Water is composed of hydrogen and oxygen", "verdict": "REAL"}],
            overall_verdict="REAL",
            categories=["science"],
        )
        mixed = extractor._select_synthesis_tone_profile(
            "Coffee reduces heart attack risk by 80%",
            [{"claim": "Coffee reduces heart attack risk by 80%", "verdict": "MIXED"}],
            overall_verdict="MIXED",
        )
        unverified = extractor._select_synthesis_tone_profile(
            "Local shop on Main Street closed yesterday",
            [{"claim": "Local shop on Main Street closed yesterday", "verdict": "UNVERIFIED"}],
            overall_verdict="UNVERIFIED",
        )
        visual = extractor._select_synthesis_tone_profile(
            "Screenshot of viral tweet",
            [{"claim": "Viral tweet claim", "verdict": "FAKE"}],
            overall_verdict="FAKE",
            forensic_analysis={"verdict": "LIKELY_FAKE", "summary": "Font mismatch detected"},
            input_mode="image",
        )
        multi = extractor._select_synthesis_tone_profile(
            "https://example.com/article",
            [
                {"claim": "First claim", "verdict": "REAL"},
                {"claim": "Second claim", "verdict": "REAL"},
            ],
            overall_verdict="REAL",
            input_mode="url",
        )

        assert health["id"] == "health_reassuring"
        assert alarm["id"] == "rumor_reassuring_debunk"
        assert everyday["id"] == "everyday_understanding"
        assert verified["id"] == "verified_warm"
        assert mixed["id"] == "mixed_nuanced"
        assert unverified["id"] == "unverified_honest"
        assert visual["id"] == "visual_forensics"
        assert multi["id"] == "multi_claim_briefing"

        # All 8 scenarios produce distinct tone guidance so replies never sound identical
        ids = {health["id"], alarm["id"], everyday["id"], verified["id"], mixed["id"], unverified["id"], visual["id"], multi["id"]}
        assert len(ids) == 8

    @pytest.mark.asyncio
    async def test_generate_ai_overview_uses_conversational_temp_and_adaptive_prompt(self):
        captured = {}

        async def _fake_call(client, timeout_s, **kwargs):
            captured.update(kwargs)
            resp = MagicMock()
            resp.choices = [MagicMock(message=MagicMock(content="It's easy to see why people still think of **Bill Gates** as the richest person, since he held that title for years, but today **Elon Musk** and others sit ahead of him on global billionaire lists."))]
            return resp

        with patch.dict("os.environ", {"LLM_PRIMARY_PROVIDER": "groq", "GROQ_API_KEY": "test-key"}, clear=False), \
             patch.object(extractor, "_get_openai_client", return_value=MagicMock()), \
             patch.object(extractor, "_call_chat_completion", side_effect=_fake_call):
            out = await extractor.generate_ai_overview(
                "Bill Gates is the number one billionaire.",
                [{"claim": "Bill Gates is the number one billionaire.", "verdict": "FAKE", "confidence": 0.85, "conclusion": "Bill Gates is no longer #1; Elon Musk tops recent rankings."}],
                overall_verdict="FAKE",
                overall_confidence=0.85,
                categories=["economics"],
                forensic_analysis={"verdict": "LIKELY_REAL", "summary": "Plain text"},
                input_mode="text",
            )

        assert "Bill Gates" in out
        assert captured["temperature"] >= 0.5
        user_prompt = captured["messages"][1]["content"]
        assert "Response voice for THIS specific reply:" in user_prompt
        assert "Opening style:" in user_prompt
        assert "NEVER reuse stock openers or clichés" in user_prompt
        assert "Research shows that..." in user_prompt  # appears inside the forbidden list, not as forced prefix
        assert "Plain text" in user_prompt

    @pytest.mark.asyncio
    async def test_fallback_overview_surfaces_substantive_claim_conclusion(self):
        with patch.dict(
            "os.environ",
            {"OPENCODE_ZEN_API_KEY": "", "GROQ_API_KEY": "", "GEMINI_API_KEY": ""},
            clear=False,
        ), patch("openai.OpenAI", side_effect=RuntimeError("Ollama offline")):
            overview = await extractor.generate_ai_overview(
                "Bill Gates is the #1 billionaire",
                [{
                    "claim": "Bill Gates is the #1 billionaire",
                    "verdict": "FAKE",
                    "conclusion": "While Bill Gates held the top spot for years, recent global wealth lists place Elon Musk and other tech founders ahead of him.",
                    "sources": [],
                }],
                overall_verdict="FAKE",
            )
        assert "Elon Musk" in overview
        assert "No external web sources were retrieved" in overview
