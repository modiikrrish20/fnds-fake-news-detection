"""
fusion.py — Cascading Decision Tree for the Hybrid Fake News Detection System.

Responsibilities:
  - Fuse search grounding results (Phase 5) with ML classification (Phase 6)
    into a single per-claim verdict using a 6-case cascading decision tree
  - Aggregate multiple claim verdicts into a final overall verdict

Input contracts:
  search_result (from retriever.verify_claim):
    {"claim", "stance", "evidence_level", "conclusion", "sources",
     "source_count", "supports_count", "contradicts_count"}

  ml_result (from ml_engine.analyze):
    {"ml_label", "ml_confidence", "ml_confidence_raw", "highlights", "features"}
"""

from __future__ import annotations

from collections import Counter
import logging
import math

import credibility

logger = logging.getLogger("fnds")

# ── Constants ─────────────────────────────────────────────────────────────────

# ML confidence threshold: above this, we trust the ML prediction
# even when search evidence is weak/none
ML_CONFIDENCE_THRESHOLD = 0.65

# Search-only mode penalty: when ML is unavailable, reduce confidence
# since we're missing one signal
SEARCH_ONLY_PENALTY = 0.8

# Strong evidence levels that override ML disagreement
STRONG_EVIDENCE_LEVELS = {"STRONG", "MODERATE"}

# Weak evidence levels where ML takes precedence if confident
WEAK_EVIDENCE_LEVELS = {"WEAK", "NONE"}

# Forensic vision confidence threshold: above this, Qwen VL forensic
# verdict acts as a strong 3rd signal that can override UNVERIFIED
FORENSIC_CONFIDENCE_THRESHOLD = 0.65

# Style-shortcut overfitting guardrail: when web search is WEAK/NONE/INCONCLUSIVE
# and ML flags Fake alongside >= 2 extreme surface style flags (CAPS, !!!, clickbait),
# discount ML-only confidence so sensationalist real news cannot trigger 98%+ Fake verdicts.
STYLE_SHORTCUT_MIN_FLAGS = 2
STYLE_SHORTCUT_DISCOUNT = 0.75
STYLE_SHORTCUT_CONF_CAP = 0.75


# ══════════════════════════════════════════════════════════════════════════════
# STANCE ↔ LABEL MAPPING
# ══════════════════════════════════════════════════════════════════════════════


def _safe_nonneg_int(val) -> int:
    """Safely parse a non-negative integer count without crashing on malformed inputs."""
    if val is None or isinstance(val, bool):
        return 0
    try:
        parsed = int(float(val))
        return max(0, parsed)
    except (TypeError, ValueError, OverflowError):
        return 0


def _search_to_label(stance: str) -> str | None:
    """
    Convert search stance to a Real/Fake label for comparison with ML.

    SUPPORTS → Real (sources confirm the claim is true)
    CONTRADICTS → Fake (sources contradict the claim)
    INCONCLUSIVE / MIXED → None (cannot determine)
    """
    mapping = {
        "SUPPORTS": "Real",
        "CONTRADICTS": "Fake",
    }
    return mapping.get(stance)


def _do_they_agree(search_stance: str, ml_label: str | None) -> bool:
    """Check if search stance and ML label point to the same conclusion."""
    if ml_label is None:
        return False
    search_label = _search_to_label(search_stance)
    if search_label is None:
        return False
    return search_label == ml_label


# ══════════════════════════════════════════════════════════════════════════════
# PER-CLAIM FUSION (Cascading Decision Tree)
# ══════════════════════════════════════════════════════════════════════════════


def fuse_claim(search_result: dict, ml_result: dict, forensic_analysis: dict | None = None) -> dict:
    """
    Fuse search grounding + ML classification + optional Qwen VL forensic analysis
    for a single claim.

    Cascading Decision Tree (6 cases):
      Case 1: Search & ML agree → high confidence verdict
      Case 2: Search STRONG + ML disagrees → search overrides
      Case 3: Search WEAK/NONE + ML confident (≥0.65) → ML wins
      Case 4: Search WEAK/NONE + ML uncertain (<0.65) → check forensic vision first
              Case 4a: Forensic LIKELY_FAKE/LIKELY_REAL with high confidence → forensic overrides
              Case 4b: No strong forensic signal → UNVERIFIED
      Case 5: Search CONFLICTING → MIXED
      Case 6: ML not available → search-only with penalty

    Returns a verdict dict ready for the pipeline.
    """
    # ── Extract inputs ──
    claim = search_result.get("claim", "")
    stance = search_result.get("stance", "INCONCLUSIVE")
    evidence_level = search_result.get("evidence_level", "NONE")
    search_conclusion = search_result.get("conclusion", "")
    sources = search_result.get("sources", [])
    supports_count = _safe_nonneg_int(search_result.get("supports_count"))
    contradicts_count = _safe_nonneg_int(search_result.get("contradicts_count"))
    provided_credibility = search_result.get("source_credibility")
    cred_summary = (
        provided_credibility
        if isinstance(provided_credibility, dict)
        else (credibility.summarize_sources(sources) if sources else None)
    )

    output_credibility = cred_summary if provided_credibility is not None else None
    evidence_origin = search_result.get("evidence_origin")
    if not isinstance(evidence_origin, str) or not evidence_origin.strip():
        evidence_origin = None
    checked_at = search_result.get("checked_at")
    if not isinstance(checked_at, str) or not checked_at.strip():
        checked_at = None
    is_low_cred_search = bool(
        cred_summary and (
            cred_summary.get("tier_summary") == "low_credibility"
            or (
                cred_summary.get("tier_summary") == "mixed"
                and _safe_nonneg_int(cred_summary.get("authoritative_count")) == 0
                and _safe_nonneg_int(cred_summary.get("mainstream_count")) == 0
                and _safe_nonneg_int(cred_summary.get("low_credibility_count")) > 0
            )
        )
    )
    if (
        stance in ("SUPPORTS", "CONTRADICTS", "MIXED")
        and evidence_level in (*STRONG_EVIDENCE_LEVELS, "CONFLICTING")
        and (is_low_cred_search or not sources)
    ):
        reason = "low-credibility" if is_low_cred_search else "zero-source"
        logger.info("  ⚠️ Credibility guardrail: downgrading %s %s %s to WEAK", reason, evidence_level, stance)
        evidence_level = "WEAK"

    ml_label = ml_result.get("ml_label")  # "Real", "Fake", or None
    raw_ml_conf = ml_result.get("ml_confidence")  # calibrated, or None
    ml_confidence = _safe_prob(raw_ml_conf, 0.5) if raw_ml_conf is not None else None
    highlights = ml_result.get("highlights", [])
    features = ml_result.get("features", {})

    # Guardrail against ML stylistic/clickbait shortcut overfitting when web search cannot corroborate
    uncorroborated_ml_conf, style_discounted = _apply_ml_style_shortcut_discount(
        ml_label, ml_confidence, features
    )

    # Compute a search confidence from stance strength + source domain credibility
    search_confidence = _compute_search_confidence(
        stance, evidence_level, supports_count, contradicts_count,
        source_credibility=cred_summary,
    )

    # ── Case 6: ML not available ──
    if ml_label is None or ml_confidence is None:
        search_label = _search_to_label(stance)
        forensic_conf_c6 = (
            _safe_prob(forensic_analysis.get("confidence"), 0.0)
            if isinstance(forensic_analysis, dict)
            else 0.0
        )
        forensic_verdict_c6 = (
            str(forensic_analysis.get("verdict") or "UNVERIFIABLE").upper()
            if isinstance(forensic_analysis, dict)
            else "UNVERIFIABLE"
        )
        if search_label and evidence_level in STRONG_EVIDENCE_LEVELS and bool(sources):
            verdict = search_label.upper()
            confidence = search_confidence * SEARCH_ONLY_PENALTY
            flag = "🔍 Search-only mode (ML model unavailable)"
        elif (
            not is_low_cred_search
            and bool(sources)
            and (evidence_level == "CONFLICTING" or (stance == "MIXED" and evidence_level != "NONE"))
        ):
            verdict = "MIXED"
            confidence = search_confidence * SEARCH_ONLY_PENALTY
            flag = "⚖️ Conflicting evidence, ML unavailable"
        elif (
            forensic_conf_c6 >= FORENSIC_CONFIDENCE_THRESHOLD
            and forensic_verdict_c6 == "LIKELY_FAKE"
        ):
            verdict = "FAKE"
            confidence = round(forensic_conf_c6 * SEARCH_ONLY_PENALTY, 4)
            flag = f"🔬 Forensic-only mode: {forensic_verdict_c6} (ML model unavailable)"
        elif (
            forensic_conf_c6 >= FORENSIC_CONFIDENCE_THRESHOLD
            and forensic_verdict_c6 == "LIKELY_REAL"
        ):
            # Anti-whitewashing guard: visual-only LIKELY_REAL cannot override UNVERIFIED without web/ML corroboration
            verdict = "UNVERIFIED"
            confidence = round(min(0.50, forensic_conf_c6 * 0.5), 4)
            flag = "🔬 Forensic advisory: LIKELY_REAL (uncorroborated — requires web or ML evidence)"
        else:
            verdict = "UNVERIFIED"
            confidence = search_confidence * 0.5
            flag = "❓ Insufficient evidence, ML unavailable"

        case = 6
        logger.info(
            f"  ⚖️ Case 6 (ML unavailable): {claim[:50]}... → {verdict} ({confidence:.0%})"
        )
        return _build_verdict(
            claim, verdict, confidence, flag, case,
            stance, evidence_level, search_confidence,
            ml_label, ml_confidence,
            search_conclusion, sources, highlights, features,
            forensic_analysis=forensic_analysis,
            source_credibility=output_credibility,
            style_discounted=style_discounted,
            evidence_origin=evidence_origin,
            checked_at=checked_at,
        )

    # ── Case 5: Search evidence CONFLICTING (or non-directional MIXED with credible web sources) ──
    if (
        not is_low_cred_search
        and bool(sources)
        and (evidence_level == "CONFLICTING" or (stance == "MIXED" and evidence_level != "NONE"))
    ):
        verdict = "MIXED"
        # Base MIXED confidence on search evidence rather than averaging with polarized binary ML scores
        confidence = (
            min(0.85, search_confidence)
            if stance == "MIXED" and evidence_level == "MODERATE"
            else min(0.75, search_confidence)
        )
        flag = "⚖️ Conflicting evidence from sources"
        case = 5
        logger.info(
            f"  ⚖️ Case 5 (conflicting): {claim[:50]}... → {verdict} ({confidence:.0%})"
        )
        return _build_verdict(
            claim, verdict, confidence, flag, case,
            stance, evidence_level, search_confidence,
            ml_label, ml_confidence,
            search_conclusion, sources, highlights, features,
            forensic_analysis=forensic_analysis,
            source_credibility=output_credibility,
            style_discounted=style_discounted,
            evidence_origin=evidence_origin,
            checked_at=checked_at,
        )

    # ── Case 1: Search & ML agree ──
    # Require either strong/moderate search evidence OR confident ML (≥0.65) so weak
    # satire/unreliable sources + uncertain/style-discounted ML never produce a false high-confidence verdict.
    effective_c1_ml_conf = (
        ml_confidence
        if evidence_level in STRONG_EVIDENCE_LEVELS
        else uncorroborated_ml_conf
    )
    if _do_they_agree(stance, ml_label) and not is_low_cred_search and (
        evidence_level in STRONG_EVIDENCE_LEVELS
        or (effective_c1_ml_conf is not None and effective_c1_ml_conf >= ML_CONFIDENCE_THRESHOLD)
    ):
        search_label = _search_to_label(stance)
        verdict = search_label.upper() if search_label else ml_label.upper()
        # Weak agreeing evidence must not act as opposing (<0.50) Bayesian odds against ML
        effective_search_conf = (
            search_confidence
            if evidence_level in STRONG_EVIDENCE_LEVELS
            else max(0.50, search_confidence)
        )
        is_parametric_only = evidence_origin == "ai_knowledge" or not sources
        confidence = _combine_bayesian_confidence(
            effective_search_conf,
            effective_c1_ml_conf,
            max_cap=0.78 if is_parametric_only else 0.98,
        )
        flag = (
            "🧠 AI knowledge & ML agree (no live web sources)"
            if is_parametric_only
            else "✅ Both search and ML agree"
        )
        case = 1
        logger.info(
            f"  ⚖️ Case 1 (agree): {claim[:50]}... → {verdict} ({confidence:.0%})"
        )
        return _build_verdict(
            claim, verdict, confidence, flag, case,
            stance, evidence_level, search_confidence,
            ml_label, ml_confidence,
            search_conclusion, sources, highlights, features,
            forensic_analysis=forensic_analysis,
            source_credibility=output_credibility,
            style_discounted=style_discounted,
            evidence_origin=evidence_origin,
            checked_at=checked_at,
        )

    # ── Case 2: Search STRONG/MODERATE (with real web sources) + ML disagrees ──
    if evidence_level in STRONG_EVIDENCE_LEVELS and bool(sources):
        search_label = _search_to_label(stance)
        if search_label:
            verdict = search_label.upper()
            confidence = search_confidence
            flag = "⚠️ Strong search evidence overrides ML"
            case = 2
            logger.info(
                f"  ⚖️ Case 2 (search overrides): {claim[:50]}... → {verdict} ({confidence:.0%})"
            )
            return _build_verdict(
                claim, verdict, confidence, flag, case,
                stance, evidence_level, search_confidence,
                ml_label, ml_confidence,
                search_conclusion, sources, highlights, features,
                forensic_analysis=forensic_analysis,
                source_credibility=output_credibility,
                style_discounted=style_discounted,
                evidence_origin=evidence_origin,
                checked_at=checked_at,
            )

    # ── Case 3: Search WEAK/NONE or non-directional (INCONCLUSIVE/MIXED) + ML confident ──
    # Do NOT let ML emit an uncapped FAKE/REAL verdict during total web outages (evidence_origin=="none")
    # or deliberate temporal abstentions (evidence_origin=="ai_knowledge", stance=="INCONCLUSIVE", 0 sources).
    is_total_outage_or_abstention = (
        evidence_origin in ("none", "ai_knowledge")
        and not sources
        and stance == "INCONCLUSIVE"
    )
    if (
        not is_total_outage_or_abstention
        and (evidence_level in WEAK_EVIDENCE_LEVELS or _search_to_label(stance) is None)
        and uncorroborated_ml_conf is not None
        and uncorroborated_ml_conf >= ML_CONFIDENCE_THRESHOLD
    ):
        # Guard against uncorroborated text-only ML Real silently discarding high-confidence visual manipulation
        if ml_label == "Real" and isinstance(forensic_analysis, dict):
            f_verdict_c3 = str(forensic_analysis.get("verdict") or "UNVERIFIABLE").upper()
            f_conf_c3 = _safe_prob(forensic_analysis.get("confidence"), 0.0)
            if f_verdict_c3 == "LIKELY_FAKE" and f_conf_c3 >= FORENSIC_CONFIDENCE_THRESHOLD:
                if f_conf_c3 > uncorroborated_ml_conf:
                    verdict = "FAKE"
                    confidence = _combine_bayesian_confidence(f_conf_c3, 1.0 - uncorroborated_ml_conf)
                    flag = "🔬 Visual forensics (LIKELY_FAKE) overrides uncorroborated text-only ML Real"
                else:
                    verdict = "MIXED"
                    confidence = round((f_conf_c3 + uncorroborated_ml_conf) / 2.0, 4)
                    flag = "⚖️ Visual forensics (LIKELY_FAKE) conflicts with text-only ML Real"
                case = 3
                logger.info(
                    f"  ⚖️ Case 3 (forensic vs ML Real): {claim[:50]}... → {verdict} ({confidence:.0%})"
                )
                return _build_verdict(
                    claim, verdict, confidence, flag, case,
                    stance, evidence_level, search_confidence,
                    ml_label, ml_confidence,
                    search_conclusion, sources, highlights, features,
                    forensic_analysis=forensic_analysis,
                    source_credibility=output_credibility,
                    style_discounted=style_discounted,
                    evidence_origin=evidence_origin,
                    checked_at=checked_at,
                )

        verdict = ml_label.upper()
        confidence = round(uncorroborated_ml_conf, 4)
        flag = (
            "🤖 ML confident (style-shortcut discounted; uncorroborated by web search)"
            if style_discounted
            else "🤖 ML confident, search evidence weak"
        )
        case = 3
        logger.info(
            f"  ⚖️ Case 3 (ML wins{' [style-discounted]' if style_discounted else ''}): {claim[:50]}... → {verdict} ({confidence:.0%})"
        )
        return _build_verdict(
            claim, verdict, confidence, flag, case,
            stance, evidence_level, search_confidence,
            ml_label, ml_confidence,
            search_conclusion, sources, highlights, features,
            forensic_analysis=forensic_analysis,
            source_credibility=output_credibility,
            style_discounted=style_discounted,
            evidence_origin=evidence_origin,
            checked_at=checked_at,
        )

    # ── Case 4: Search WEAK/NONE + ML uncertain ──
    # Before falling to UNVERIFIED, check if Qwen VL forensic analysis provides a strong signal
    if forensic_analysis and isinstance(forensic_analysis, dict):
        forensic_verdict = str(forensic_analysis.get("verdict") or "UNVERIFIABLE").upper()
        forensic_conf = _safe_prob(forensic_analysis.get("confidence"), 0.0)

        if forensic_conf >= FORENSIC_CONFIDENCE_THRESHOLD:
            if forensic_verdict == "LIKELY_FAKE":
                verdict = "FAKE"
                if ml_label == "Fake" and ml_confidence is not None:
                    confidence = _combine_bayesian_confidence(forensic_conf, ml_confidence)
                elif ml_label == "Real" and ml_confidence is not None:
                    confidence = _combine_bayesian_confidence(forensic_conf, 1.0 - ml_confidence)
                else:
                    confidence = round(min(0.98, forensic_conf), 4)
                flag = "🔬 Qwen VL forensic analysis: LIKELY_FAKE (visual evidence overrides)"
                case = 4
                logger.info(
                    f"  ⚖️ Case 4a (forensic overrides → FAKE): {claim[:50]}... → {verdict} ({confidence:.0%})"
                )
                return _build_verdict(
                    claim, verdict, confidence, flag, case,
                    stance, evidence_level, search_confidence,
                    ml_label, ml_confidence,
                    search_conclusion, sources, highlights, features,
                    forensic_analysis=forensic_analysis,
                    source_credibility=output_credibility,
                    style_discounted=style_discounted,
                    evidence_origin=evidence_origin,
                    checked_at=checked_at,
                )
            elif forensic_verdict == "LIKELY_REAL":
                # Anti-whitewashing guard: only emit REAL when ML also leans Real (capped <= 0.75)
                if ml_label == "Real" and ml_confidence is not None:
                    verdict = "REAL"
                    confidence = round(min(0.75, _combine_bayesian_confidence(forensic_conf * 0.85, ml_confidence)), 4)
                    flag = "🔬 Visual forensic + ML Real agreement (capped without web corroboration)"
                    case = 4
                    logger.info(
                        f"  ⚖️ Case 4a (forensic+ML agree → REAL): {claim[:50]}... → {verdict} ({confidence:.0%})"
                    )
                    return _build_verdict(
                        claim, verdict, confidence, flag, case,
                        stance, evidence_level, search_confidence,
                        ml_label, ml_confidence,
                        search_conclusion, sources, highlights, features,
                        forensic_analysis=forensic_analysis,
                        source_credibility=output_credibility,
                        style_discounted=style_discounted,
                        evidence_origin=evidence_origin,
                        checked_at=checked_at,
                    )
            elif forensic_verdict == "SUSPICIOUS":
                # SUSPICIOUS + ML fake → push toward FAKE
                if ml_label == "Fake" and ml_confidence is not None:
                    verdict = "FAKE"
                    confidence = _combine_bayesian_confidence(forensic_conf * 0.9, ml_confidence)
                    flag = "🔬 Qwen VL: SUSPICIOUS + ML Fake signal → FAKE"
                    case = 4
                    logger.info(
                        f"  ⚖️ Case 4a (suspicious+ML): {claim[:50]}... → {verdict} ({confidence:.0%})"
                    )
                    return _build_verdict(
                        claim, verdict, confidence, flag, case,
                        stance, evidence_level, search_confidence,
                        ml_label, ml_confidence,
                        search_conclusion, sources, highlights, features,
                        forensic_analysis=forensic_analysis,
                        source_credibility=output_credibility,
                        style_discounted=style_discounted,
                        evidence_origin=evidence_origin,
                        checked_at=checked_at,
                    )

    verdict = "UNVERIFIED"
    fallback_ml_conf = uncorroborated_ml_conf if uncorroborated_ml_conf is not None else ml_confidence
    confidence = max(search_confidence, fallback_ml_conf) * 0.5
    if is_total_outage_or_abstention:
        confidence = min(0.45, confidence)
        flag = "❓ Live web sources unavailable — claim remains unverified"
    elif style_discounted:
        flag = "❓ Uncorroborated sensational wording — insufficient factual evidence"
    else:
        flag = "❓ Insufficient evidence from both engines"
    case = 4
    logger.info(
        f"  ⚖️ Case 4 (uncertain): {claim[:50]}... → {verdict} ({confidence:.0%})"
    )
    return _build_verdict(
        claim, verdict, confidence, flag, case,
        stance, evidence_level, search_confidence,
        ml_label, ml_confidence,
        search_conclusion, sources, highlights, features,
        forensic_analysis=forensic_analysis,
        source_credibility=output_credibility,
        style_discounted=style_discounted,
        evidence_origin=evidence_origin,
        checked_at=checked_at,
    )


# ══════════════════════════════════════════════════════════════════════════════
# AGGREGATE CLAIMS
# ══════════════════════════════════════════════════════════════════════════════


def aggregate_claims(claim_verdicts: list[dict]) -> tuple[str, float]:
    """
    Aggregate multiple per-claim verdicts into a final overall verdict.

    Rules:
      - Single claim → passthrough
      - All same verdict → unanimous
      - Mix of REAL + FAKE → MIXED
      - MIXED alongside substantive claims (if MIXED >= substantive majority) → MIXED
      - Substantive claims + UNVERIFIED → substantive verdict wins (unpenalized)

    Returns (final_verdict, final_confidence).
    """
    if not claim_verdicts:
        return "UNVERIFIED", 0.0

    # Single claim passthrough (None/NaN-safe)
    if len(claim_verdicts) == 1:
        safe_c = _safe_prob(claim_verdicts[0].get("confidence"), 0.0)
        return (claim_verdicts[0].get("verdict") or "UNVERIFIED"), round(safe_c, 4)

    # Collect verdicts
    verdicts = [(cv.get("verdict") or "UNVERIFIED") for cv in claim_verdicts]
    confidences = [_safe_prob(cv.get("confidence"), 0.0) for cv in claim_verdicts]
    avg_confidence = round(sum(confidences) / len(confidences), 4) if confidences else 0.0

    verdict_set = set(verdicts)

    # All unanimous
    if len(verdict_set) == 1:
        return verdicts[0], avg_confidence

    # Count occurrences for majority vote
    counts = Counter(verdicts)

    # Mix of REAL + FAKE (with or without others) — average across substantive + MIXED claims with coverage discounting
    if "REAL" in verdict_set and "FAKE" in verdict_set:
        substantive_confs = [
            _safe_prob(cv.get("confidence"), 0.0)
            for cv in claim_verdicts
            if cv.get("verdict") in ("REAL", "FAKE", "MIXED")
        ]
        mixed_conf = (
            sum(substantive_confs) / len(substantive_confs)
            if substantive_confs
            else avg_confidence
        )
        unverified_count = counts.get("UNVERIFIED", 0)
        if unverified_count > len(substantive_confs):
            coverage = len(substantive_confs) / len(claim_verdicts)
            mixed_conf *= (0.70 + 0.30 * coverage)
        return "MIXED", round(mixed_conf, 4)

    substantive = {k: v for k, v in counts.items() if k in ("REAL", "FAKE")}

    # Do not let a minority substantive claim erase equal/majority MIXED claims
    if "MIXED" in counts and (not substantive or counts["MIXED"] >= max(substantive.values())):
        mixed_confs = [
            _safe_prob(cv.get("confidence"), 0.0)
            for cv in claim_verdicts
            if cv.get("verdict") in ("MIXED", "REAL", "FAKE")
        ]
        return "MIXED", (round(sum(mixed_confs) / len(mixed_confs), 4) if mixed_confs else avg_confidence)

    if substantive:
        winner = max(substantive, key=lambda k: substantive[k])
        winner_confs = [
            _safe_prob(cv.get("confidence"), 0.0)
            for cv in claim_verdicts
            if cv.get("verdict") == winner
        ]
        substantive_conf = sum(winner_confs) / len(winner_confs) if winner_confs else avg_confidence
        mixed_count = counts.get("MIXED", 0)
        unverified_count = counts.get("UNVERIFIED", 0)
        if mixed_count > 0:
            # Penalize confidence proportionally when minority claims are MIXED
            agreement_share = len(winner_confs) / len(claim_verdicts)
            substantive_conf *= (0.75 + 0.25 * agreement_share)
        elif unverified_count > len(winner_confs):
            # Mild coverage factor when majority of claims remain UNVERIFIED (prevents 1 REAL + 5 UNVERIFIED showing 95%)
            coverage = len(winner_confs) / len(claim_verdicts)
            substantive_conf *= (0.70 + 0.30 * coverage)
        return winner, round(substantive_conf, 4)

    return "UNVERIFIED", avg_confidence


# ══════════════════════════════════════════════════════════════════════════════
# HELPERS
# ══════════════════════════════════════════════════════════════════════════════


def _apply_ml_style_shortcut_discount(
    ml_label: str | None,
    ml_confidence: float | None,
    features: dict | None,
) -> tuple[float | None, bool]:
    """
    Discount uncorroborated ML Fake confidence when >= 2 extreme surface style flags
    (caps_flag, exclamation_flag, clickbait_flag) fire simultaneously.

    Mitigates empirical style-shortcut overfitting where sensationalist true news
    receives ~98% Fake confidence in the absence of web evidence.
    """
    if ml_label != "Fake" or ml_confidence is None or not isinstance(features, dict):
        return ml_confidence, False

    active_flags = (
        int(bool(features.get("caps_flag")))
        + int(bool(features.get("exclamation_flag")))
        + int(bool(features.get("clickbait_flag")))
    )
    if active_flags < STYLE_SHORTCUT_MIN_FLAGS:
        return ml_confidence, False

    discounted = round(
        min(STYLE_SHORTCUT_CONF_CAP, ml_confidence * STYLE_SHORTCUT_DISCOUNT),
        4,
    )
    return discounted, True


def _safe_prob(val, default: float = 0.0) -> float:
    """Safely coerce an untrusted numeric value into a finite probability in [0.0, 1.0]."""
    if val is None:
        return default
    try:
        num = float(val)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(num):
        return default
    return max(0.0, min(1.0, num))


def _combine_bayesian_confidence(p1: float, p2: float, max_cap: float = 0.98) -> float:
    """
    Combine two independent probability signals under a uniform prior using
    Bayes' rule (odds pooling): P(H|E1,E2) = p1*p2 / (p1*p2 + (1-p1)*(1-p2)).

    Unlike Noisy-OR, an uninformative 0.50 second signal produces zero inflation,
    and a disagreeing signal (<0.50) reduces rather than inflates confidence.
    """
    try:
        fp1 = float(p1)
        fp2 = float(p2)
    except (TypeError, ValueError):
        return 0.5
    if not (math.isfinite(fp1) and math.isfinite(fp2)):
        return 0.5
    a = max(0.01, min(0.99, fp1))
    b = max(0.01, min(0.99, fp2))
    denom = (a * b) + ((1.0 - a) * (1.0 - b))
    posterior = (a * b) / denom if denom > 0 else 0.5
    return round(min(max_cap, max(0.0, posterior)), 4)


def _compute_search_confidence(
    stance: str,
    evidence_level: str,
    supports_count: int,
    contradicts_count: int,
    source_credibility: dict | None = None,
) -> float:
    """
    Compute a confidence score for the search results based on stance
    strength, evidence level, and optional source-domain credibility.
    """
    # Base confidence from evidence level
    level_scores = {
        "STRONG": 0.94,
        "MODERATE": 0.82,
        "WEAK": 0.45,
        "NONE": 0.20,
        "CONFLICTING": 0.50,
    }
    base = level_scores.get(evidence_level, 0.30)
    if stance == "INCONCLUSIVE" and supports_count == 0 and contradicts_count == 0:
        base = min(base, 0.45)

    # Boost for clear stance aligned with >= 2 agreeing sources (avoid single-source max bonus)
    if stance in ("SUPPORTS", "CONTRADICTS"):
        total = supports_count + contradicts_count
        if total >= 2:
            dominant = supports_count if stance == "SUPPORTS" else contradicts_count
            agreement_ratio = dominant / total
            # Scale: 0.6 agreement = no boost, 1.0 = full boost
            boost = max(0, (agreement_ratio - 0.6)) * 0.25
            base = min(0.98, base + boost)

    # Modest domain-credibility adjustment (neutral for unknown/mainstream domains)
    if isinstance(source_credibility, dict):
        tier_summary = source_credibility.get("tier_summary")
        if tier_summary == "authoritative" and stance in ("SUPPORTS", "CONTRADICTS"):
            base = min(0.98, base + 0.03)
        elif tier_summary == "low_credibility":
            base = max(0.15, base - 0.20)

    return round(base, 3)


def _build_verdict(
    claim: str,
    verdict: str,
    confidence: float,
    flag: str,
    case: int,
    search_stance: str,
    search_evidence_level: str,
    search_confidence: float,
    ml_label: str | None,
    ml_confidence: float | None,
    conclusion: str,
    sources: list,
    highlights: list,
    features: dict,
    forensic_analysis: dict | None = None,
    source_credibility: dict | None = None,
    style_discounted: bool = False,
    evidence_origin: str | None = None,
    checked_at: str | None = None,
) -> dict:
    """Build the standardized verdict dict for the pipeline."""
    result = {
        "claim": claim,
        "verdict": verdict,
        "confidence": round(confidence, 4),
        "flag": flag,
        "fusion_case": case,
        "search_stance": search_stance,
        "search_evidence_level": search_evidence_level,
        "search_confidence": round(search_confidence, 4),
        "ml_label": ml_label,
        "ml_confidence": round(ml_confidence, 4) if ml_confidence is not None else None,
        "conclusion": conclusion,
        "sources": sources,
        "highlights": highlights,
        "features": features,
    }
    if forensic_analysis is not None:
        result["forensic_analysis"] = forensic_analysis
    if source_credibility is not None:
        result["source_credibility"] = source_credibility
    if style_discounted:
        result["style_discounted"] = True
    if evidence_origin:
        result["evidence_origin"] = evidence_origin
    if checked_at:
        result["checked_at"] = checked_at
    return result
