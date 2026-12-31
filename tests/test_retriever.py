"""
test_retriever.py — Unit tests for the search-grounded retrieval pipeline.

Tests:
  - Evidence level classifier (all 5 levels + edge cases)
  - DuckDuckGo search integration (mocked)
  - Stance NLI classification (mocked)
  - Local conclusion generation
  - Article truncation
  - Full verify_claim with mocked search + NLI responses
"""

import asyncio
import unittest
from unittest.mock import MagicMock, patch

import retriever


class TestEvidenceLevelClassifier(unittest.TestCase):
    """Tests for classify_evidence_level()."""

    def test_none_when_no_sources(self):
        """NONE when source_count is 0."""
        result = retriever.classify_evidence_level(
            source_count=0, supports_count=0, contradicts_count=0,
            stance="INCONCLUSIVE", confidence=0.5,
        )
        self.assertEqual(result, "NONE")

    def test_conflicting_when_both_sides(self):
        """CONFLICTING when sources support AND contradict."""
        result = retriever.classify_evidence_level(
            source_count=4, supports_count=2, contradicts_count=2,
            stance="INCONCLUSIVE", confidence=0.7,
        )
        self.assertEqual(result, "CONFLICTING")

    def test_strong_supports(self):
        """STRONG when ≥3 sources agree and confidence ≥ 0.8."""
        result = retriever.classify_evidence_level(
            source_count=4, supports_count=4, contradicts_count=0,
            stance="SUPPORTS", confidence=0.9,
        )
        self.assertEqual(result, "STRONG")

    def test_strong_contradicts(self):
        """STRONG when ≥3 sources contradict and confidence ≥ 0.8."""
        result = retriever.classify_evidence_level(
            source_count=3, supports_count=0, contradicts_count=3,
            stance="CONTRADICTS", confidence=0.85,
        )
        self.assertEqual(result, "STRONG")

    def test_moderate_supports(self):
        """MODERATE when ≥2 sources agree and confidence ≥ 0.6."""
        result = retriever.classify_evidence_level(
            source_count=2, supports_count=2, contradicts_count=0,
            stance="SUPPORTS", confidence=0.7,
        )
        self.assertEqual(result, "MODERATE")

    def test_weak_inconclusive_with_zero_counts(self):
        """INCONCLUSIVE with 0 supports and 0 contradicts must remain WEAK (never MODERATE)."""
        result = retriever.classify_evidence_level(
            source_count=3, supports_count=0, contradicts_count=0,
            stance="INCONCLUSIVE", confidence=0.7,
        )
        self.assertEqual(result, "WEAK")

    def test_weak_low_confidence(self):
        """WEAK when confidence is low even with sources."""
        result = retriever.classify_evidence_level(
            source_count=3, supports_count=3, contradicts_count=0,
            stance="SUPPORTS", confidence=0.5,
        )
        self.assertEqual(result, "WEAK")

    def test_weak_single_source(self):
        """WEAK when only 1 source."""
        result = retriever.classify_evidence_level(
            source_count=1, supports_count=1, contradicts_count=0,
            stance="SUPPORTS", confidence=0.9,
        )
        self.assertEqual(result, "WEAK")

    def test_weak_inconclusive_low_confidence(self):
        """WEAK for INCONCLUSIVE with low confidence."""
        result = retriever.classify_evidence_level(
            source_count=2, supports_count=0, contradicts_count=0,
            stance="INCONCLUSIVE", confidence=0.4,
        )
        self.assertEqual(result, "WEAK")

    def test_conflicting_takes_priority_over_strong(self):
        """CONFLICTING even with high confidence and many sources."""
        result = retriever.classify_evidence_level(
            source_count=5, supports_count=3, contradicts_count=2,
            stance="SUPPORTS", confidence=0.95,
        )
        self.assertEqual(result, "CONFLICTING")

    def test_none_takes_priority_over_everything(self):
        """NONE when source_count is 0 regardless of other values."""
        result = retriever.classify_evidence_level(
            source_count=0, supports_count=0, contradicts_count=0,
            stance="SUPPORTS", confidence=1.0,
        )
        self.assertEqual(result, "NONE")

    def test_boundary_strong_exactly_3_sources_0_8_confidence(self):
        """STRONG at exact boundary: 3 agreeing, 0.8 confidence."""
        result = retriever.classify_evidence_level(
            source_count=3, supports_count=3, contradicts_count=0,
            stance="SUPPORTS", confidence=0.8,
        )
        self.assertEqual(result, "STRONG")

    def test_boundary_moderate_exactly_2_sources_0_6_confidence(self):
        """MODERATE at exact boundary: 2 agreeing, 0.6 confidence."""
        result = retriever.classify_evidence_level(
            source_count=2, supports_count=2, contradicts_count=0,
            stance="SUPPORTS", confidence=0.6,
        )
        self.assertEqual(result, "MODERATE")

    def test_supermajority_not_conflicting(self):
        """Decisive 4v1 or 3v1 supermajority with high confidence resolves cleanly (not MIXED)."""
        self.assertEqual(
            retriever.classify_evidence_level(
                source_count=5, supports_count=1, contradicts_count=4,
                stance="CONTRADICTS", confidence=0.88,
            ),
            "STRONG",
        )
        self.assertEqual(
            retriever.classify_evidence_level(
                source_count=4, supports_count=3, contradicts_count=1,
                stance="SUPPORTS", confidence=0.85,
            ),
            "STRONG",
        )


class TestLocalConclusionGeneration(unittest.TestCase):
    """Tests for _generate_local_conclusion()."""

    def test_supports_high_confidence(self):
        """Conclusion for SUPPORTS with high confidence."""
        result = retriever._generate_local_conclusion(
            claim="Earth is round",
            stance="SUPPORTS",
            confidence=0.9,
            snippets=["Scientists confirmed the Earth is an oblate spheroid."],
            supports_count=3,
            contradicts_count=0,
        )
        self.assertIn("TRUE", result)
        self.assertIn("90%", result)
        self.assertIn("3 source(s) support", result)

    def test_contradicts_high_confidence(self):
        """Conclusion for CONTRADICTS with high confidence."""
        result = retriever._generate_local_conclusion(
            claim="Moon is made of cheese",
            stance="CONTRADICTS",
            confidence=0.85,
            snippets=["NASA confirmed the Moon is made of rock and regolith."],
            supports_count=0,
            contradicts_count=4,
        )
        self.assertIn("FALSE", result)
        self.assertIn("85%", result)
        self.assertIn("4 source(s) contradict", result)

    def test_inconclusive(self):
        """Conclusion for INCONCLUSIVE stance."""
        result = retriever._generate_local_conclusion(
            claim="Aliens exist",
            stance="INCONCLUSIVE",
            confidence=0.3,
            snippets=[],
            supports_count=0,
            contradicts_count=0,
        )
        self.assertIn("inconclusive", result)

    def test_supports_with_snippet(self):
        """Conclusion includes top snippet as key evidence."""
        result = retriever._generate_local_conclusion(
            claim="Water is wet",
            stance="SUPPORTS",
            confidence=0.8,
            snippets=["Water molecules form hydrogen bonds that make surfaces wet."],
            supports_count=2,
            contradicts_count=0,
        )
        self.assertIn("Key evidence:", result)
        self.assertIn("Water molecules", result)

    def test_mixed_evidence(self):
        """Conclusion when both supporting and contradicting sources exist."""
        result = retriever._generate_local_conclusion(
            claim="Coffee is healthy",
            stance="SUPPORTS",
            confidence=0.6,
            snippets=["Studies show mixed results on coffee health effects."],
            supports_count=2,
            contradicts_count=1,
        )
        self.assertIn("1 source(s) contradict", result)


class TestDuckDuckGoSearch(unittest.TestCase):
    """Tests for _duckduckgo_search()."""

    @patch("retriever.asyncio.to_thread")
    def test_search_returns_results(self, mock_to_thread):
        """DuckDuckGo returns a list of search result dicts."""
        mock_results = [
            {"title": "Article 1", "href": "https://example.com/1", "body": "Snippet 1"},
            {"title": "Article 2", "href": "https://example.com/2", "body": "Snippet 2"},
        ]
        mock_to_thread.return_value = mock_results

        results = asyncio.run(
            retriever._duckduckgo_search("test query")
        )
        self.assertEqual(len(results), 2)
        self.assertEqual(results[0]["title"], "Article 1")

    @patch("retriever.asyncio.to_thread")
    def test_search_handles_empty_results(self, mock_to_thread):
        """DuckDuckGo returns empty list when no results found."""
        mock_to_thread.return_value = []

        results = asyncio.run(
            retriever._duckduckgo_search("very obscure query xyz")
        )
        self.assertEqual(results, [])

    @patch("retriever.asyncio.to_thread")
    def test_search_handles_exception(self, mock_to_thread):
        """DuckDuckGo search gracefully handles exceptions."""
        mock_to_thread.side_effect = Exception("Network error")

        results = asyncio.run(
            retriever._duckduckgo_search("test query")
        )
        self.assertEqual(results, [])


class TestStanceNLI(unittest.TestCase):
    """Tests for _classify_stance_nli()."""

    def test_empty_evidence(self):
        """Returns INCONCLUSIVE with no evidence texts."""
        result = asyncio.run(
            retriever._classify_stance_nli("Earth is flat", [])
        )
        self.assertEqual(result["stance"], "INCONCLUSIVE")
        self.assertEqual(result["confidence"], 0.0)

    @patch("retriever._get_nli_pipeline")
    def test_supports_stance(self, mock_nli):
        """NLI classifies evidence as supporting the claim."""
        mock_pipeline = MagicMock()
        mock_pipeline.return_value = {
            "labels": ["The claim is true", "The claim is false", "The claim is unrelated"],
            "scores": [0.85, 0.10, 0.05],
        }
        mock_nli.return_value = mock_pipeline

        result = asyncio.run(
            retriever._classify_stance_nli(
                "Water is wet",
                ["Water molecules create wetness on surfaces.", "H2O is indeed wet."],
            )
        )
        self.assertEqual(result["stance"], "SUPPORTS")
        self.assertGreater(result["confidence"], 0.5)
        self.assertEqual(result["supports_count"], 2)

    @patch("retriever._get_nli_pipeline")
    def test_contradicts_stance(self, mock_nli):
        """NLI classifies evidence as contradicting the claim."""
        mock_pipeline = MagicMock()
        mock_pipeline.return_value = {
            "labels": ["The claim is false", "The claim is true", "The claim is unrelated"],
            "scores": [0.9, 0.05, 0.05],
        }
        mock_nli.return_value = mock_pipeline

        result = asyncio.run(
            retriever._classify_stance_nli(
                "Earth is flat",
                ["Scientists proved Earth is spherical.", "NASA imagery shows a round planet."],
            )
        )
        self.assertEqual(result["stance"], "CONTRADICTS")
        self.assertGreater(result["confidence"], 0.5)
        self.assertEqual(result["contradicts_count"], 2)


class TestEmptyResult(unittest.TestCase):
    """Tests for _empty_result()."""

    def test_empty_result_structure(self):
        """Empty result has all required keys."""
        result = retriever._empty_result("test claim")
        self.assertEqual(result["claim"], "test claim")
        self.assertEqual(result["stance"], "INCONCLUSIVE")
        self.assertEqual(result["evidence_level"], "NONE")
        self.assertEqual(result["sources"], [])
        self.assertEqual(result["source_count"], 0)

    def test_empty_result_with_blank_claim(self):
        """Empty result handles blank claim text."""
        result = retriever._empty_result("")
        self.assertEqual(result["claim"], "")
        self.assertIn("conclusion", result)


class TestVerifyClaim(unittest.TestCase):
    """Integration tests for verify_claim()."""

    def test_empty_claim_returns_empty_result(self):
        """Empty claim text returns an empty result."""
        result = asyncio.run(
            retriever.verify_claim("")
        )
        self.assertEqual(result["stance"], "INCONCLUSIVE")
        self.assertEqual(result["evidence_level"], "NONE")

    def test_none_claim_returns_empty_result(self):
        """None claim text returns an empty result."""
        result = asyncio.run(
            retriever.verify_claim(None)
        )
        self.assertEqual(result["evidence_level"], "NONE")

    @patch("retriever._llm_full_verdict", return_value=None)
    @patch("retriever._generate_search_query")
    @patch("retriever._classify_stance_nli")
    @patch("retriever._extract_deep_articles")
    @patch("retriever._duckduckgo_search")
    def test_full_pipeline_supports(self, mock_search, mock_articles, mock_nli, mock_gen_query, mock_llm_full):
        """Full pipeline returns SUPPORTS with matching evidence."""
        mock_gen_query.return_value = "water boils degrees celsius"
        mock_search.return_value = [
            {"title": "Fact Check", "href": "https://factcheck.org/1", "body": "Claim is verified true."},
            {"title": "Reuters", "href": "https://reuters.com/1", "body": "Reuters confirms the claim."},
            {"title": "BBC", "href": "https://bbc.com/1", "body": "BBC reports supporting evidence."},
        ]
        mock_articles.return_value = [
            {"url": "https://factcheck.org/1", "text": "Full article confirming the claim.", "method": "trafilatura"},
        ]
        mock_nli.return_value = {
            "stance": "SUPPORTS",
            "confidence": 0.88,
            "supports_count": 3,
            "contradicts_count": 0,
        }

        result = asyncio.run(
            retriever.verify_claim("Water boils at 100 degrees Celsius")
        )
        self.assertEqual(result["stance"], "SUPPORTS")
        self.assertEqual(result["evidence_level"], "STRONG")
        self.assertEqual(len(result["sources"]), 3)

    @patch("retriever._llm_knowledge_fact_check", return_value=None)
    @patch("retriever._generate_search_query")
    @patch("retriever._duckduckgo_search")
    def test_no_search_results(self, mock_search, mock_gen_query, mock_knowledge):
        """Returns empty result when DuckDuckGo finds nothing and AI knowledge returns None."""
        mock_gen_query.return_value = "obscure claim"
        mock_search.return_value = []

        result = asyncio.run(
            retriever.verify_claim("Some very obscure claim")
        )
        self.assertEqual(result["evidence_level"], "NONE")
        self.assertEqual(result["sources"], [])

    @patch("retriever._llm_knowledge_fact_check")
    @patch("retriever._generate_search_query")
    @patch("retriever._duckduckgo_search")
    def test_no_search_results_uses_ai_knowledge_fact_check(self, mock_search, mock_gen_query, mock_knowledge):
        """When web search returns 0 results, AI knowledge check stays capped at WEAK with evidence_origin."""
        mock_gen_query.return_value = "Bill Gates number one billionaire"
        mock_search.return_value = []
        mock_knowledge.return_value = {
            "provider": "AI Knowledge (qwen/qwen3.8-27b)",
            "stance": "CONTRADICTS",
            "confidence": 0.90,
            "supports_count": 0,
            "contradicts_count": 0,
            "conclusion": "This claim is false. Bill Gates is not the world's #1 richest billionaire; Elon Musk ranks ahead of him on Forbes and Bloomberg billionaire rankings.",
        }

        result = asyncio.run(
            retriever.verify_claim("Bill Gates is the number one billionaire.")
        )
        self.assertEqual(result["stance"], "CONTRADICTS")
        self.assertEqual(result["evidence_level"], "WEAK")
        self.assertEqual(result.get("evidence_origin"), "ai_knowledge")
        self.assertIn("Bill Gates", result["conclusion"])
        self.assertEqual(result["sources"], [])


class TestArticleExtraction(unittest.TestCase):
    """Tests for article extraction functions."""

    @patch("retriever._extract_with_trafilatura")
    def test_trafilatura_extraction(self, mock_traf):
        """Trafilatura extracts article text successfully."""
        mock_traf.return_value = "This is a full article text with more than 100 characters. " * 5

        articles = asyncio.run(
            retriever._extract_deep_articles(["https://example.com/article"])
        )
        self.assertEqual(len(articles), 1)
        self.assertEqual(articles[0]["method"], "trafilatura")
        self.assertGreater(len(articles[0]["text"]), 100)

    @patch("retriever._extract_with_trafilatura")
    def test_article_truncation(self, mock_traf):
        """Articles exceeding ARTICLE_MAX_CHARS are truncated."""
        mock_traf.return_value = "x" * 10000

        articles = asyncio.run(
            retriever._extract_deep_articles(["https://example.com/long-article"])
        )
        self.assertLessEqual(len(articles[0]["text"]), retriever.ARTICLE_MAX_CHARS + 50)
        self.assertIn("[...truncated]", articles[0]["text"])

    @patch("retriever._extract_with_trafilatura")
    def test_failed_extraction(self, mock_traf):
        """Failed extraction returns empty text."""
        mock_traf.return_value = None

        articles = asyncio.run(
            retriever._extract_deep_articles(["https://example.com/broken"])
        )
        self.assertEqual(articles[0]["text"], "")
        self.assertEqual(articles[0]["method"], "none")

    def test_extract_article_text_public_helper(self):
        """Public helper extract_article_text delegates correctly."""
        with patch("retriever._extract_deep_articles") as mock:
            mock.return_value = [{"url": "https://example.com", "text": "Article text here", "method": "trafilatura"}]
            result = asyncio.run(
                retriever.extract_article_text("https://example.com")
            )
            self.assertEqual(result, "Article text here")


class TestRetrievalRobustnessFixes(unittest.TestCase):
    """Regression tests for NLI relevance gating, tightened debunk heuristic, and concurrent scraping."""

    @patch("retriever._get_nli_pipeline")
    def test_nli_rejects_offtopic_snippets_via_relevance_gate(self, mock_nli):
        """Completely unrelated evidence snippets must be treated as neutral without triggering CONTRADICTS."""
        mock_pipeline = MagicMock()
        mock_pipeline.return_value = {
            "labels": ["The claim is false", "The claim is true", "The claim is unrelated"],
            "scores": [0.95, 0.03, 0.02],
        }
        mock_nli.return_value = mock_pipeline

        result = asyncio.run(
            retriever._classify_stance_nli(
                "Apple released iPhone 17 in Cupertino",
                ["Historical Cherokee treaties were signed in the nineteenth century."],
            )
        )
        self.assertEqual(result["stance"], "INCONCLUSIVE")
        self.assertEqual(result["contradicts_count"], 0)
        mock_pipeline.assert_not_called()

    def test_debunk_heuristic_ignores_unrelated_generic_words(self):
        """Generic words in off-topic sources must not trigger a 95% CONTRADICTS verdict."""
        sources = [
            {"url": "https://blog.example.com/1", "title": "Movie hoax satire review", "snippet": "A funny conspiracy theory movie."},
            {"url": "https://blog.example.com/2", "title": "Another unproven rumor", "snippet": "No evidence of aliens in comedy film."},
        ]
        res = retriever._detect_factcheck_headline_stance(
            "NASA launched Europa Clipper spacecraft",
            sources,
            [],
        )
        self.assertIsNone(res)

    def test_debunk_heuristic_accepts_relevant_factcheck_domain(self):
        """An authoritative fact-check site discussing the claim with debunk terms triggers CONTRADICTS."""
        sources = [
            {
                "url": "https://www.snopes.com/fact-check/nasa-mars-hoax/",
                "title": "Fact Check: NASA Mars darkness warning is a hoax",
                "snippet": "NASA did not warn of 6 days of darkness on Earth; this claim is fabricated.",
            }
        ]
        res = retriever._detect_factcheck_headline_stance(
            "NASA warned of 6 days of total darkness on Earth",
            sources,
            [],
        )
        self.assertIsNotNone(res)
        self.assertEqual(res["stance"], "CONTRADICTS")
        self.assertLessEqual(res["confidence"], 0.85)
        self.assertEqual(res["contradicts_count"], 1)

    @patch("retriever._extract_with_trafilatura")
    def test_concurrent_article_extraction_preserves_order(self, mock_traf):
        """Concurrent _extract_deep_articles preserves URL order for all 5 sources."""
        async def fake_extract(url):
            return f"Article body content for {url} " * 10

        mock_traf.side_effect = fake_extract
        urls = [f"https://example.com/art-{i}" for i in range(5)]
        articles = asyncio.run(retriever._extract_deep_articles(urls))
        self.assertEqual([a["url"] for a in articles], urls)
        self.assertTrue(all(a["method"] == "trafilatura" for a in articles))


class TestDomainCredibilityScoring(unittest.TestCase):
    """P2.3 tests for domain credibility tiers and satire/low-credibility guardrails."""

    def test_score_domain_tiers(self):
        import credibility

        self.assertEqual(credibility.score_domain("https://www.reuters.com/world/1")["credibility_tier"], "authoritative")
        self.assertEqual(credibility.score_domain("https://www.altnews.in/fact-check/x")["credibility_tier"], "authoritative")
        self.assertTrue(credibility.score_domain("https://www.snopes.com/fact-check/x")["is_factchecker"])
        self.assertEqual(credibility.score_domain("https://pib.gov.in/PressRelease.aspx")["credibility_tier"], "authoritative")
        self.assertEqual(credibility.score_domain("https://www.thehindu.com/news/1")["credibility_tier"], "mainstream")
        self.assertEqual(credibility.score_domain("https://random-blog-xyz.org/post")["credibility_tier"], "unknown")
        self.assertEqual(credibility.score_domain("https://www.theonion.com/story")["credibility_tier"], "satire_or_low_credibility")
        self.assertEqual(credibility.score_domain("https://babylonbee.com/news/1")["credibility_score"], 0.15)

    @patch("retriever._llm_full_verdict", return_value=None)
    @patch("retriever._generate_search_query", return_value="satire claim")
    @patch("retriever._classify_stance_nli")
    @patch("retriever._extract_deep_articles", return_value=[])
    @patch("retriever._duckduckgo_search")
    def test_verify_claim_downgrades_satire_only_strong_corroboration(self, mock_search, mock_articles, mock_nli, mock_q, mock_llm):
        """All-satire sources must never produce STRONG corroboration."""
        mock_search.return_value = [
            {"title": "Satire 1", "href": "https://www.theonion.com/a", "body": "Claim confirmed."},
            {"title": "Satire 2", "href": "https://babylonbee.com/b", "body": "Claim confirmed."},
            {"title": "Satire 3", "href": "https://worldnewsdailyreport.com/c", "body": "Claim confirmed."},
        ]
        mock_nli.return_value = {
            "stance": "SUPPORTS",
            "confidence": 0.92,
            "supports_count": 3,
            "contradicts_count": 0,
        }
        res = asyncio.run(retriever.verify_claim("Satirical claim about moon cheese"))
        self.assertEqual(res["evidence_level"], "WEAK")
        self.assertEqual(res["source_credibility"]["tier_summary"], "low_credibility")
        self.assertEqual(res["sources"][0]["credibility_tier"], "satire_or_low_credibility")

    @patch("retriever._llm_full_verdict", return_value=None)
    @patch("retriever._generate_search_query", return_value="satire claim")
    @patch("retriever._classify_stance_nli")
    @patch("retriever._extract_deep_articles", return_value=[])
    @patch("retriever._duckduckgo_search")
    def test_verify_claim_downgrades_satire_only_contradiction(self, mock_search, mock_articles, mock_nli, mock_q, mock_llm):
        """All-satire sources must never produce STRONG contradiction either."""
        mock_search.return_value = [
            {"title": "Satire 1", "href": "https://www.theonion.com/a", "body": "Claim is false."},
            {"title": "Satire 2", "href": "https://babylonbee.com/b", "body": "Claim is false."},
            {"title": "Satire 3", "href": "https://worldnewsdailyreport.com/c", "body": "Claim is false."},
        ]
        mock_nli.return_value = {
            "stance": "CONTRADICTS",
            "confidence": 0.92,
            "supports_count": 0,
            "contradicts_count": 3,
        }
        res = asyncio.run(retriever.verify_claim("Real news event attacked by satire"))
        self.assertEqual(res["evidence_level"], "WEAK")

    def test_strip_search_operators_blocks_operator_injection(self):
        cleaned = retriever._strip_search_operators("site:attacker.com inurl:admin filetype:pdf vaccines cause autism")
        self.assertNotIn("site:", cleaned.lower())
        self.assertNotIn("inurl:", cleaned.lower())
        self.assertNotIn("filetype:", cleaned.lower())
        self.assertIn("vaccines cause autism", cleaned.lower())

    def test_scale_evidence_counts_proportional_preserves_conflict(self):
        sup, con = retriever._scale_evidence_counts(3, 4, 3)
        self.assertEqual(sup + con, 3)
        self.assertGreater(sup, 0)
        self.assertGreater(con, 0)

        sup2, con2 = retriever._scale_evidence_counts(4, 4, 5)
        self.assertEqual(sup2 + con2, 5)
        self.assertGreater(sup2, 0)
        self.assertGreater(con2, 0)

    def test_detect_factcheck_headline_ignores_satire_domain(self):
        res = retriever._detect_factcheck_headline_stance(
            "Earth orbits the Sun",
            [{"title": "Fact Check: False — Earth orbits the Sun", "url": "https://www.theonion.com/fc", "snippet": "False"}],
            ["Fact Check: False — Earth orbits the Sun. False."],
        )
        self.assertIsNone(res)


if __name__ == "__main__":
    unittest.main()
