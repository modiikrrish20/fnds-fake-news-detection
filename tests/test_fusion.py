"""
test_fusion.py — Unit tests for the Fusion module (Phase 7).

Tests all 6 cascading decision tree cases and aggregate claim logic.
"""

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import fusion


# ── Helper: build mock search/ml results ──────────────────────────────────────


def make_search(
    claim="Test claim",
    stance="SUPPORTS",
    evidence_level="STRONG",
    conclusion="Sources support the claim.",
    sources=None,
    supports_count=4,
    contradicts_count=0,
):
    return {
        "claim": claim,
        "stance": stance,
        "evidence_level": evidence_level,
        "conclusion": conclusion,
        "sources": sources or [{"url": "https://example.com", "title": "Source"}],
        "source_count": len(sources) if sources else 1,
        "supports_count": supports_count,
        "contradicts_count": contradicts_count,
    }


def make_ml(
    ml_label="Real",
    ml_confidence=0.85,
    ml_confidence_raw=0.92,
    highlights=None,
    features=None,
):
    return {
        "ml_label": ml_label,
        "ml_confidence": ml_confidence,
        "ml_confidence_raw": ml_confidence_raw,
        "highlights": highlights or [],
        "features": features or {},
    }


# ══════════════════════════════════════════════════════════════════════════════
# CASCADING DECISION TREE TESTS
# ══════════════════════════════════════════════════════════════════════════════


class TestFuseClaimCase1(unittest.TestCase):
    """Case 1: Search & ML agree."""

    def test_both_agree_real(self):
        """SUPPORTS + Real → REAL with high confidence."""
        result = fusion.fuse_claim(
            make_search(stance="SUPPORTS", evidence_level="STRONG"),
            make_ml(ml_label="Real", ml_confidence=0.85),
        )
        self.assertEqual(result["verdict"], "REAL")
        self.assertEqual(result["fusion_case"], 1)
        self.assertIn("agree", result["flag"].lower())
        self.assertGreater(result["confidence"], 0.5)

    def test_both_agree_fake(self):
        """CONTRADICTS + Fake → FAKE with high confidence."""
        result = fusion.fuse_claim(
            make_search(stance="CONTRADICTS", evidence_level="STRONG"),
            make_ml(ml_label="Fake", ml_confidence=0.90),
        )
        self.assertEqual(result["verdict"], "FAKE")
        self.assertEqual(result["fusion_case"], 1)

    def test_confidence_is_average(self):
        """Confidence should be average or reinforced of search + ML."""
        result = fusion.fuse_claim(
            make_search(stance="SUPPORTS", evidence_level="STRONG", supports_count=5),
            make_ml(ml_label="Real", ml_confidence=0.80),
        )
        self.assertEqual(result["fusion_case"], 1)
        # Confidence should be high when both agree
        self.assertGreater(result["confidence"], 0.90)
        self.assertLessEqual(result["confidence"], 1.0)

    def test_bayesian_reinforcement_above_90_percent(self):
        """Agreement between Search and ML should yield >= 90% confidence."""
        result = fusion.fuse_claim(
            make_search(stance="SUPPORTS", evidence_level="MODERATE", supports_count=3, contradicts_count=0),
            make_ml(ml_label="Real", ml_confidence=0.80),
        )
        self.assertEqual(result["verdict"], "REAL")
        self.assertGreaterEqual(result["confidence"], 0.90)


class TestFuseClaimCase2(unittest.TestCase):
    """Case 2: Search STRONG + ML disagrees → search overrides."""

    def test_strong_search_overrides_ml(self):
        """STRONG evidence SUPPORTS but ML says Fake → REAL (search wins)."""
        result = fusion.fuse_claim(
            make_search(stance="SUPPORTS", evidence_level="STRONG"),
            make_ml(ml_label="Fake", ml_confidence=0.80),
        )
        self.assertEqual(result["verdict"], "REAL")
        self.assertEqual(result["fusion_case"], 2)
        self.assertIn("override", result["flag"].lower())

    def test_moderate_search_overrides_ml(self):
        """MODERATE evidence CONTRADICTS but ML says Real → FAKE."""
        result = fusion.fuse_claim(
            make_search(stance="CONTRADICTS", evidence_level="MODERATE"),
            make_ml(ml_label="Real", ml_confidence=0.75),
        )
        self.assertEqual(result["verdict"], "FAKE")
        self.assertEqual(result["fusion_case"], 2)


class TestFuseClaimCase3(unittest.TestCase):
    """Case 3: Search WEAK/NONE + ML confident (≥0.65) → ML wins."""

    def test_weak_search_ml_confident(self):
        """WEAK search + ML confident Real → REAL."""
        result = fusion.fuse_claim(
            make_search(stance="INCONCLUSIVE", evidence_level="WEAK"),
            make_ml(ml_label="Real", ml_confidence=0.85),
        )
        self.assertEqual(result["verdict"], "REAL")
        self.assertEqual(result["fusion_case"], 3)
        self.assertIn("ML confident", result["flag"])

    def test_none_search_ml_confident_fake(self):
        """NONE search + ML confident Fake → FAKE."""
        result = fusion.fuse_claim(
            make_search(stance="INCONCLUSIVE", evidence_level="NONE"),
            make_ml(ml_label="Fake", ml_confidence=0.90),
        )
        self.assertEqual(result["verdict"], "FAKE")
        self.assertEqual(result["fusion_case"], 3)

    def test_exactly_threshold(self):
        """ML confidence exactly at 0.65 → should be Case 3."""
        result = fusion.fuse_claim(
            make_search(stance="INCONCLUSIVE", evidence_level="WEAK"),
            make_ml(ml_label="Fake", ml_confidence=0.65),
        )
        self.assertEqual(result["fusion_case"], 3)


class TestFuseClaimCase4(unittest.TestCase):
    """Case 4: Search WEAK/NONE + ML uncertain (<0.65) → UNVERIFIED."""

    def test_weak_search_ml_uncertain(self):
        """WEAK search + ML uncertain → UNVERIFIED."""
        result = fusion.fuse_claim(
            make_search(stance="INCONCLUSIVE", evidence_level="WEAK"),
            make_ml(ml_label="Real", ml_confidence=0.55),
        )
        self.assertEqual(result["verdict"], "UNVERIFIED")
        self.assertEqual(result["fusion_case"], 4)
        self.assertIn("Insufficient", result["flag"])

    def test_none_search_ml_barely_uncertain(self):
        """NONE search + ML at 0.64 → UNVERIFIED (just below threshold)."""
        result = fusion.fuse_claim(
            make_search(stance="INCONCLUSIVE", evidence_level="NONE"),
            make_ml(ml_label="Fake", ml_confidence=0.64),
        )
        self.assertEqual(result["verdict"], "UNVERIFIED")
        self.assertEqual(result["fusion_case"], 4)

    def test_confidence_reduced(self):
        """UNVERIFIED confidence should be penalized (max * 0.5)."""
        result = fusion.fuse_claim(
            make_search(stance="INCONCLUSIVE", evidence_level="NONE"),
            make_ml(ml_label="Real", ml_confidence=0.60),
        )
        self.assertLessEqual(result["confidence"], 0.5)


class TestFuseClaimCase5(unittest.TestCase):
    """Case 5: Search evidence CONFLICTING → MIXED."""

    def test_conflicting_evidence(self):
        """CONFLICTING evidence → MIXED."""
        result = fusion.fuse_claim(
            make_search(
                stance="MIXED", evidence_level="CONFLICTING",
                supports_count=2, contradicts_count=2,
            ),
            make_ml(ml_label="Fake", ml_confidence=0.80),
        )
        self.assertEqual(result["verdict"], "MIXED")
        self.assertEqual(result["fusion_case"], 5)
        self.assertIn("Conflicting", result["flag"])

    def test_conflicting_with_any_ml(self):
        """Conflicting search overrides regardless of ML confidence."""
        result = fusion.fuse_claim(
            make_search(stance="SUPPORTS", evidence_level="CONFLICTING"),
            make_ml(ml_label="Real", ml_confidence=0.99),
        )
        self.assertEqual(result["verdict"], "MIXED")
        self.assertEqual(result["fusion_case"], 5)


class TestFuseClaimCase6(unittest.TestCase):
    """Case 6: ML not available → search-only with penalty."""

    def test_ml_unavailable_strong_search(self):
        """No ML + strong search → search verdict with penalty."""
        result = fusion.fuse_claim(
            make_search(stance="SUPPORTS", evidence_level="STRONG"),
            make_ml(ml_label=None, ml_confidence=None),
        )
        self.assertEqual(result["verdict"], "REAL")
        self.assertEqual(result["fusion_case"], 6)
        self.assertIn("Search-only", result["flag"])
        # Confidence should be penalized (× 0.8)
        self.assertLess(result["confidence"], 0.95)

    def test_ml_unavailable_weak_search(self):
        """No ML + weak search → UNVERIFIED."""
        result = fusion.fuse_claim(
            make_search(stance="INCONCLUSIVE", evidence_level="WEAK"),
            make_ml(ml_label=None, ml_confidence=None),
        )
        self.assertEqual(result["verdict"], "UNVERIFIED")
        self.assertEqual(result["fusion_case"], 6)

    def test_ml_unavailable_conflicting(self):
        """No ML + conflicting → MIXED."""
        result = fusion.fuse_claim(
            make_search(stance="MIXED", evidence_level="CONFLICTING"),
            make_ml(ml_label=None, ml_confidence=None),
        )
        self.assertEqual(result["verdict"], "MIXED")
        self.assertEqual(result["fusion_case"], 6)


class TestFuseClaimOutput(unittest.TestCase):
    """Test output structure of fuse_claim."""

    def test_output_has_all_keys(self):
        result = fusion.fuse_claim(
            make_search(), make_ml(),
        )
        expected_keys = {
            "claim", "verdict", "confidence", "flag", "fusion_case",
            "search_stance", "search_evidence_level", "search_confidence",
            "ml_label", "ml_confidence",
            "conclusion", "sources", "highlights", "features",
        }
        self.assertEqual(set(result.keys()), expected_keys)

    def test_confidence_bounded(self):
        """Confidence should always be between 0 and 1."""
        cases = [
            (make_search(stance="SUPPORTS", evidence_level="STRONG"), make_ml(ml_label="Real", ml_confidence=0.99)),
            (make_search(stance="INCONCLUSIVE", evidence_level="NONE"), make_ml(ml_label="Fake", ml_confidence=0.10)),
            (make_search(stance="MIXED", evidence_level="CONFLICTING"), make_ml(ml_label=None, ml_confidence=None)),
        ]
        for s, m in cases:
            result = fusion.fuse_claim(s, m)
            self.assertGreaterEqual(result["confidence"], 0.0)
            self.assertLessEqual(result["confidence"], 1.0)


# ══════════════════════════════════════════════════════════════════════════════
# AGGREGATE CLAIMS TESTS
# ══════════════════════════════════════════════════════════════════════════════


class TestAggregateClaims(unittest.TestCase):
    """Test multi-claim aggregation."""

    def test_empty_list(self):
        verdict, conf = fusion.aggregate_claims([])
        self.assertEqual(verdict, "UNVERIFIED")
        self.assertEqual(conf, 0.0)

    def test_single_claim_passthrough(self):
        verdict, conf = fusion.aggregate_claims([
            {"verdict": "REAL", "confidence": 0.85},
        ])
        self.assertEqual(verdict, "REAL")
        self.assertEqual(conf, 0.85)

    def test_all_real_unanimous(self):
        verdict, conf = fusion.aggregate_claims([
            {"verdict": "REAL", "confidence": 0.90},
            {"verdict": "REAL", "confidence": 0.80},
            {"verdict": "REAL", "confidence": 0.85},
        ])
        self.assertEqual(verdict, "REAL")
        self.assertAlmostEqual(conf, 0.85, places=2)

    def test_all_fake_unanimous(self):
        verdict, _ = fusion.aggregate_claims([
            {"verdict": "FAKE", "confidence": 0.90},
            {"verdict": "FAKE", "confidence": 0.80},
        ])
        self.assertEqual(verdict, "FAKE")

    def test_mixed_real_and_fake(self):
        verdict, _ = fusion.aggregate_claims([
            {"verdict": "REAL", "confidence": 0.90},
            {"verdict": "FAKE", "confidence": 0.80},
        ])
        self.assertEqual(verdict, "MIXED")

    def test_real_plus_unverified(self):
        """Majority REAL + some UNVERIFIED → REAL without penalty."""
        verdict, conf = fusion.aggregate_claims([
            {"verdict": "REAL", "confidence": 0.94},
            {"verdict": "REAL", "confidence": 0.92},
            {"verdict": "UNVERIFIED", "confidence": 0.30},
        ])
        self.assertEqual(verdict, "REAL")
        self.assertGreaterEqual(conf, 0.90)

    def test_all_unverified(self):
        verdict, _ = fusion.aggregate_claims([
            {"verdict": "UNVERIFIED", "confidence": 0.30},
            {"verdict": "UNVERIFIED", "confidence": 0.25},
        ])
        self.assertEqual(verdict, "UNVERIFIED")

    def test_mixed_in_set(self):
        """MIXED + UNVERIFIED → MIXED."""
        verdict, _ = fusion.aggregate_claims([
            {"verdict": "MIXED", "confidence": 0.50},
            {"verdict": "UNVERIFIED", "confidence": 0.30},
        ])
        self.assertEqual(verdict, "MIXED")


# ══════════════════════════════════════════════════════════════════════════════
# HELPER FUNCTION TESTS
# ══════════════════════════════════════════════════════════════════════════════


class TestSearchToLabel(unittest.TestCase):
    """Test stance-to-label mapping."""

    def test_supports_maps_to_real(self):
        self.assertEqual(fusion._search_to_label("SUPPORTS"), "Real")

    def test_contradicts_maps_to_fake(self):
        self.assertEqual(fusion._search_to_label("CONTRADICTS"), "Fake")

    def test_inconclusive_maps_to_none(self):
        self.assertIsNone(fusion._search_to_label("INCONCLUSIVE"))

    def test_mixed_maps_to_none(self):
        self.assertIsNone(fusion._search_to_label("MIXED"))

    def test_unknown_maps_to_none(self):
        self.assertIsNone(fusion._search_to_label("INVALID"))


class TestDoTheyAgree(unittest.TestCase):
    """Test agreement detection."""

    def test_supports_real_agree(self):
        self.assertTrue(fusion._do_they_agree("SUPPORTS", "Real"))

    def test_contradicts_fake_agree(self):
        self.assertTrue(fusion._do_they_agree("CONTRADICTS", "Fake"))

    def test_supports_fake_disagree(self):
        self.assertFalse(fusion._do_they_agree("SUPPORTS", "Fake"))

    def test_contradicts_real_disagree(self):
        self.assertFalse(fusion._do_they_agree("CONTRADICTS", "Real"))

    def test_inconclusive_never_agrees(self):
        self.assertFalse(fusion._do_they_agree("INCONCLUSIVE", "Real"))
        self.assertFalse(fusion._do_they_agree("INCONCLUSIVE", "Fake"))

    def test_ml_none_never_agrees(self):
        self.assertFalse(fusion._do_they_agree("SUPPORTS", None))


class TestComputeSearchConfidence(unittest.TestCase):
    """Test search confidence computation."""

    def test_strong_evidence_high_confidence(self):
        conf = fusion._compute_search_confidence("SUPPORTS", "STRONG", 5, 0)
        self.assertGreater(conf, 0.80)

    def test_none_evidence_low_confidence(self):
        conf = fusion._compute_search_confidence("INCONCLUSIVE", "NONE", 0, 0)
        self.assertLess(conf, 0.30)

    def test_moderate_evidence(self):
        conf = fusion._compute_search_confidence("SUPPORTS", "MODERATE", 3, 1)
        self.assertGreater(conf, 0.60)
        self.assertLess(conf, 0.95)

    def test_conflicting_mid_confidence(self):
        conf = fusion._compute_search_confidence("MIXED", "CONFLICTING", 2, 2)
        self.assertAlmostEqual(conf, 0.50, delta=0.1)


class TestAuditNoneSafety(unittest.TestCase):
    """Test None-safety additions for supports_count, contradicts_count, and confidence."""

    def test_fuse_claim_none_counts_safety(self):
        """fuse_claim should handle None supports_count / contradicts_count gracefully."""
        search = make_search(stance="SUPPORTS", evidence_level="STRONG")
        search["supports_count"] = None
        search["contradicts_count"] = None
        result = fusion.fuse_claim(search, make_ml(ml_label="Real", ml_confidence=0.85))
        self.assertEqual(result["verdict"], "REAL")
        self.assertIsInstance(result["confidence"], float)

    def test_aggregate_claims_none_confidence_safety(self):
        """aggregate_claims should handle None confidence values without raising TypeError."""
        claims = [
            {"claim": "Claim 1", "verdict": "REAL", "confidence": None},
            {"claim": "Claim 2", "verdict": "REAL", "confidence": 0.88},
        ]
        verdict, confidence = fusion.aggregate_claims(claims)
        self.assertEqual(verdict, "REAL")
        self.assertGreater(confidence, 0.0)


class TestFusionCalibrationAndForensics(unittest.TestCase):
    """Regression tests for calibrated fusion, Bayesian pooling, Case 4a, Case 6, and INCONCLUSIVE routing."""

    def test_case3_preserves_calibrated_confidence(self):
        """Case 3 must use calibrated ml_confidence, never raw uncalibrated confidence."""
        result = fusion.fuse_claim(
            make_search(stance="INCONCLUSIVE", evidence_level="NONE"),
            make_ml(ml_label="Fake", ml_confidence=0.72, ml_confidence_raw=0.99),
        )
        self.assertEqual(result["fusion_case"], 3)
        self.assertEqual(result["confidence"], 0.72)

    def test_case3_handles_inconclusive_moderate_evidence(self):
        """INCONCLUSIVE + MODERATE should route to Case 3 when ML is confident."""
        result = fusion.fuse_claim(
            make_search(stance="INCONCLUSIVE", evidence_level="MODERATE", supports_count=0, contradicts_count=0),
            make_ml(ml_label="Real", ml_confidence=0.81, ml_confidence_raw=0.95),
        )
        self.assertEqual(result["fusion_case"], 3)
        self.assertEqual(result["verdict"], "REAL")
        self.assertEqual(result["confidence"], 0.81)

    def test_bayesian_pooling_zero_inflation_at_half(self):
        """A 0.50 uninformative second signal must not inflate confidence."""
        self.assertAlmostEqual(fusion._combine_bayesian_confidence(0.65, 0.50), 0.65, places=4)

    def test_case4a_forensic_fake_disagreeing_ml_does_not_inflate(self):
        """Case 4a with disagreeing ML must temper (not inflate) forensic confidence."""
        forensic = {"verdict": "LIKELY_FAKE", "confidence": 0.75, "red_flags": ["Edited numbers"]}
        result = fusion.fuse_claim(
            make_search(stance="INCONCLUSIVE", evidence_level="NONE"),
            make_ml(ml_label="Real", ml_confidence=0.60, ml_confidence_raw=0.70),
            forensic_analysis=forensic,
        )
        self.assertEqual(result["fusion_case"], 4)
        self.assertEqual(result["verdict"], "FAKE")
        self.assertLess(result["confidence"], 0.75)
        self.assertEqual(result["forensic_analysis"], forensic)

    def test_case6_uses_forensic_analysis_when_ml_unavailable(self):
        """Case 6 should use strong forensic signal when ML and search are both unavailable."""
        forensic = {"verdict": "LIKELY_FAKE", "confidence": 0.85, "red_flags": ["Watermark mismatch"]}
        result = fusion.fuse_claim(
            make_search(stance="INCONCLUSIVE", evidence_level="NONE"),
            make_ml(ml_label=None, ml_confidence=None, ml_confidence_raw=None),
            forensic_analysis=forensic,
        )
        self.assertEqual(result["fusion_case"], 6)
        self.assertEqual(result["verdict"], "FAKE")
        self.assertAlmostEqual(result["confidence"], 0.85 * fusion.SEARCH_ONLY_PENALTY, places=4)
        self.assertEqual(result["forensic_analysis"], forensic)


class TestDomainCredibilityFusion(unittest.TestCase):
    """P2.3 tests for domain credibility weighting and low-credibility override guardrails in fusion."""

    def test_satire_sources_cannot_override_confident_ml_fake(self):
        """Low-credibility/satire STRONG SUPPORTS must downgrade to WEAK so confident ML Fake wins (Case 3)."""
        satire_sources = [
            {"url": "https://www.theonion.com/1", "title": "Satire 1"},
            {"url": "https://babylonbee.com/2", "title": "Satire 2"},
            {"url": "https://clickhole.com/3", "title": "Satire 3"},
        ]
        result = fusion.fuse_claim(
            make_search(stance="SUPPORTS", evidence_level="STRONG", sources=satire_sources, supports_count=3),
            make_ml(ml_label="Fake", ml_confidence=0.88),
        )
        self.assertEqual(result["verdict"], "FAKE")
        self.assertEqual(result["fusion_case"], 3)
        self.assertEqual(result["search_evidence_level"], "WEAK")

    def test_authoritative_sources_boost_search_confidence_and_pass_metadata(self):
        import credibility

        auth_sources, summary = credibility.annotate_sources([
            {"url": "https://www.reuters.com/1", "title": "Reuters"},
            {"url": "https://www.bbc.com/2", "title": "BBC"},
        ])
        search = make_search(stance="SUPPORTS", evidence_level="MODERATE", sources=auth_sources, supports_count=2)
        search["source_credibility"] = summary
        unknown_search = make_search(stance="SUPPORTS", evidence_level="MODERATE", supports_count=2)

        auth_res = fusion.fuse_claim(search, make_ml(ml_label="Real", ml_confidence=0.82))
        unk_res = fusion.fuse_claim(unknown_search, make_ml(ml_label="Real", ml_confidence=0.82))

        self.assertGreater(auth_res["search_confidence"], unk_res["search_confidence"])
        self.assertEqual(auth_res["source_credibility"]["tier_summary"], "authoritative")


class TestFusionAndCredibilityAuditRegressions(unittest.TestCase):
    """Regression tests for critical fusion & credibility audit fixes."""

    def test_bayesian_confidence_handles_nan_without_inflating(self):
        val = fusion._combine_bayesian_confidence(float("nan"), 0.80)
        self.assertTrue(0.0 <= val <= 1.0)
        self.assertNotAlmostEqual(val, 0.98, places=2)

    def test_weak_agreeing_search_and_low_ml_never_inverts_confidence(self):
        """Weak/satire agreeing search with low ML confidence must not emit Case 1 <50% confidence."""
        satire = [{"url": "https://www.theonion.com/story", "title": "Satire"}]
        res = fusion.fuse_claim(
            make_search(stance="SUPPORTS", evidence_level="WEAK", sources=satire, supports_count=1),
            make_ml(ml_label="Real", ml_confidence=0.55),
        )
        self.assertEqual(res["fusion_case"], 4)
        self.assertEqual(res["verdict"], "UNVERIFIED")

    def test_minority_real_does_not_erase_majority_mixed(self):
        verdict, _conf = fusion.aggregate_claims([
            {"verdict": "MIXED", "confidence": 0.55},
            {"verdict": "MIXED", "confidence": 0.52},
            {"verdict": "REAL", "confidence": 0.85},
        ])
        self.assertEqual(verdict, "MIXED")

    def test_credibility_official_suffix_mailto_spoof_and_satire_plus_unknown(self):
        import credibility

        gov = credibility.score_domain("https://www.gov.uk/guidance/nhs")
        self.assertEqual(gov["credibility_tier"], "authoritative")
        self.assertGreaterEqual(gov["credibility_score"], 0.90)

        spoof = credibility.score_domain("mailto:attacker@reuters.com")
        self.assertNotEqual(spoof["credibility_tier"], "authoritative")

        _, summary = credibility.annotate_sources([
            {"url": "https://www.theonion.com/1", "title": "Onion"},
            {"url": "https://random-unknown-blog-xyz.example/2", "title": "Blog"},
        ])
        self.assertEqual(summary["tier_summary"], "low_credibility")

    def test_low_credibility_contradicts_downgraded_to_weak(self):
        satire = [
            {"url": "https://www.theonion.com/1", "title": "Onion 1"},
            {"url": "https://babylonbee.com/2", "title": "Bee 2"},
        ]
        res = fusion.fuse_claim(
            make_search(stance="CONTRADICTS", evidence_level="STRONG", sources=satire, contradicts_count=2),
            make_ml(ml_label="Real", ml_confidence=0.80),
        )
        self.assertEqual(res["search_evidence_level"], "WEAK")

    def test_inconclusive_zero_zero_confidence_capped(self):
        conf = fusion._compute_search_confidence(
            stance="INCONCLUSIVE",
            evidence_level="MODERATE",
            supports_count=0,
            contradicts_count=0,
        )
        self.assertLessEqual(conf, 0.45)

    def test_aggregate_claims_explicit_none_verdict_safe(self):
        verdict, conf = fusion.aggregate_claims([{"verdict": None, "confidence": 0.5}])
        self.assertEqual(verdict, "UNVERIFIED")
        self.assertAlmostEqual(conf, 0.5, places=2)

    def test_credibility_four_unknown_plus_one_satire_and_port_parsing(self):
        import credibility

        self.assertEqual(credibility.extract_domain("https://reuters.com:8080/news?ref=http://evil.com"), "reuters.com")
        self.assertTrue(credibility.is_factcheck_url("https://www.reuters.com/fact-check/claim-123"))

        _, summary = credibility.annotate_sources([
            {"url": "https://www.theonion.com/1", "title": "Onion"},
            {"url": "https://blog1.example/a", "title": "B1"},
            {"url": "https://blog2.example/b", "title": "B2"},
            {"url": "https://blog3.example/c", "title": "B3"},
            {"url": "https://blog4.example/d", "title": "B4"},
        ])
        self.assertEqual(summary["tier_summary"], "mixed")


class TestStyleShortcutOverfittingGuardrail(unittest.TestCase):
    """Tests for uncorroborated ML style-shortcut confidence discounting in fusion.py."""

    def test_high_conf_sensational_fake_uncorroborated_is_discounted(self):
        """Uncorroborated ML Fake (0.985) with >=2 style flags must be discounted <= 0.75."""
        res = fusion.fuse_claim(
            make_search(stance="INCONCLUSIVE", evidence_level="NONE"),
            make_ml(
                ml_label="Fake",
                ml_confidence=0.985,
                features={"caps_flag": True, "exclamation_flag": True, "clickbait_flag": True},
            ),
        )
        self.assertEqual(res["fusion_case"], 3)
        self.assertEqual(res["verdict"], "FAKE")
        self.assertLessEqual(res["confidence"], fusion.STYLE_SHORTCUT_CONF_CAP)
        self.assertAlmostEqual(res["confidence"], round(0.985 * fusion.STYLE_SHORTCUT_DISCOUNT, 4), places=4)
        self.assertEqual(res["ml_confidence"], 0.985)
        self.assertIn("style-shortcut discounted", res["flag"].lower())

    def test_borderline_sensational_fake_uncorroborated_routes_to_unverified(self):
        """Moderate ML Fake (0.80) with >=2 style flags drops below 0.65 and routes to Case 4 UNVERIFIED."""
        res = fusion.fuse_claim(
            make_search(stance="INCONCLUSIVE", evidence_level="NONE"),
            make_ml(
                ml_label="Fake",
                ml_confidence=0.80,
                features={"caps_flag": True, "clickbait_flag": True},
            ),
        )
        self.assertEqual(res["fusion_case"], 4)
        self.assertEqual(res["verdict"], "UNVERIFIED")
        self.assertIn("sensational", res["flag"].lower())

    def test_single_style_flag_or_real_label_not_discounted(self):
        """Only >=2 style flags on Fake trigger discounting; 1 flag or Real label stays intact."""
        res_one = fusion.fuse_claim(
            make_search(stance="INCONCLUSIVE", evidence_level="NONE"),
            make_ml(ml_label="Fake", ml_confidence=0.88, features={"clickbait_flag": True}),
        )
        self.assertEqual(res_one["fusion_case"], 3)
        self.assertEqual(res_one["confidence"], 0.88)

        res_real = fusion.fuse_claim(
            make_search(stance="INCONCLUSIVE", evidence_level="NONE"),
            make_ml(
                ml_label="Real",
                ml_confidence=0.88,
                features={"caps_flag": True, "exclamation_flag": True, "clickbait_flag": True},
            ),
        )
        self.assertEqual(res_real["fusion_case"], 3)
        self.assertEqual(res_real["verdict"], "REAL")
        self.assertEqual(res_real["confidence"], 0.88)

    def test_strong_web_evidence_unaffected_by_style_discount(self):
        """STRONG search agreement stays high-confidence Case 1; STRONG SUPPORTS overrides as Case 2."""
        style_flags = {"caps_flag": True, "exclamation_flag": True, "clickbait_flag": True}

        res_c1 = fusion.fuse_claim(
            make_search(stance="CONTRADICTS", evidence_level="STRONG", supports_count=0, contradicts_count=4),
            make_ml(ml_label="Fake", ml_confidence=0.95, features=style_flags),
        )
        self.assertEqual(res_c1["fusion_case"], 1)
        self.assertEqual(res_c1["verdict"], "FAKE")
        self.assertGreaterEqual(res_c1["confidence"], 0.95)

        res_c2 = fusion.fuse_claim(
            make_search(stance="SUPPORTS", evidence_level="STRONG", supports_count=4, contradicts_count=0),
            make_ml(ml_label="Fake", ml_confidence=0.985, features=style_flags),
        )
        self.assertEqual(res_c2["fusion_case"], 2)
        self.assertEqual(res_c2["verdict"], "REAL")


if __name__ == "__main__":
    unittest.main()
