"""
credibility.py — Deterministic Source-Domain Credibility Scoring for FNDS.

Provides transparent, zero-network-latency domain tier classification used by:
  - retriever.py: annotates retrieved web sources, injects tier tags into LLM
    verification prompts, and prevents satire/unreliable sites from producing
    STRONG corroboration.
  - fusion.py: adjusts search confidence based on source authority and blocks
    low-credibility/satire domains from overriding calibrated ML verdicts.

Tiers:
  - authoritative (1.00): Independent fact-checkers, wire services, public
    health/science institutions, and official government/academic domains.
  - mainstream (0.78): Established national and international newsrooms.
  - unknown (0.50): Unclassified general web domains (neutral modifier).
  - satire_or_low_credibility (0.15): Known satire, parody, or unreliable hoax
    sites.
"""

from __future__ import annotations

import math
import re
from urllib.parse import urlparse

_SCHEME_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.-]*:")
_HOST_PORT_RE = re.compile(r"^[a-zA-Z0-9-]+(?:\.[a-zA-Z0-9-]+)+\.?:\d+(?:[/?#]|$)")

FACTCHECK_DOMAINS: tuple[str, ...] = (
    "snopes.com",
    "politifact.com",
    "factcheck.org",
    "fullfact.org",
    "altnews.in",
    "boomlive.in",
    "factcheck.afp.com",
    "vishvasnews.com",
    "leadstories.com",
    "checkyourfact.com",
    "newschecker.in",
    "factly.in",
)
FACTCHECK_PATH_PREFIXES: tuple[tuple[str, str], ...] = (
    ("reuters.com", "/fact-check"),
    ("reuters.com", "/article/fact-check"),
    ("apnews.com", "/ap-fact-check"),
    ("apnews.com", "/hub/ap-fact-check"),
)

AUTHORITATIVE_DOMAINS: frozenset[str] = frozenset(
    FACTCHECK_DOMAINS
    + (
        "reuters.com",
        "apnews.com",
        "afp.com",
        "bbc.com",
        "bbc.co.uk",
        "who.int",
        "cdc.gov",
        "nasa.gov",
        "nih.gov",
        "fda.gov",
        "pib.gov.in",
        "rbi.org.in",
        "isro.gov.in",
        "nature.com",
        "science.org",
        "thelancet.com",
        "nejm.org",
        "bmj.com",
        "jamanetwork.com",
        "mayoclinic.org",
        "nhs.uk",
        "europa.eu",
        "un.org",
        "worldbank.org",
        "imf.org",
        "wikipedia.org",
        "apple.com",
        "microsoft.com",
        "blog.google",
        "about.google",
        "research.google",
        "openai.com",
        "nvidia.com",
        "rockstargames.com",
        "guinnessworldrecords.com",
    )
)

MAINSTREAM_DOMAINS: frozenset[str] = frozenset(
    (
        "theguardian.com",
        "nytimes.com",
        "washingtonpost.com",
        "thehindu.com",
        "indianexpress.com",
        "ndtv.com",
        "npr.org",
        "aljazeera.com",
        "economist.com",
        "wsj.com",
        "ft.com",
        "bloomberg.com",
        "forbes.com",
        "timesofindia.indiatimes.com",
        "economictimes.indiatimes.com",
        "hindustantimes.com",
        "livemint.com",
        "moneycontrol.com",
        "indiatoday.in",
        "news18.com",
        "ptinews.com",
        "livelaw.in",
        "scroll.in",
        "theprint.in",
        "thewire.in",
        "business-standard.com",
        "deccanherald.com",
        "cnbc.com",
        "cnn.com",
        "abcnews.go.com",
        "cbsnews.com",
        "nbcnews.com",
        "pbs.org",
        "dw.com",
        "france24.com",
        "abc.net.au",
        "cbc.ca",
        "usatoday.com",
        "politico.com",
        "axios.com",
        "time.com",
        "latimes.com",
        "businessinsider.com",
        "theverge.com",
        "techcrunch.com",
        "arstechnica.com",
        "wired.com",
        "macrumors.com",
        "macworld.com",
        "9to5mac.com",
        "cnet.com",
        "zdnet.com",
        "gsmarena.com",
        "engadget.com",
        "tomsguide.com",
        "espn.com",
        "espncricinfo.com",
        "skysports.com",
        "ign.com",
        "gamespot.com",
        "variety.com",
        "hollywoodreporter.com",
    )
)

LOW_CREDIBILITY_OR_SATIRE_DOMAINS: frozenset[str] = frozenset(
    (
        "theonion.com",
        "babylonbee.com",
        "fakingnews.firstpost.com",
        "worldnewsdailyreport.com",
        "weeklyworldnews.com",
        "clickhole.com",
        "dailycurrant.com",
        "empirenews.net",
        "nationalreport.net",
        "beforeitsnews.com",
        "naturalnews.com",
        "infowars.com",
        "thebeaverton.com",
        "newsthump.com",
        "waterfordwhispersnews.com",
    )
)

OFFICIAL_SUFFIXES: tuple[str, ...] = (
    ".gov",
    ".gov.in",
    ".gov.uk",
    ".gov.au",
    ".edu",
    ".edu.au",
    ".ac.in",
    ".ac.uk",
    ".nhs.uk",
    ".nic.in",
    ".europa.eu",
    ".mil",
)

# Normalized publisher display names used when Google News RSS wraps publisher URLs under news.google.com
_PUBLISHER_NAME_TO_DOMAIN: dict[str, str] = {
    "reuters": "reuters.com",
    "associated press": "apnews.com",
    "ap news": "apnews.com",
    "afp": "afp.com",
    "bbc": "bbc.com",
    "bbc news": "bbc.com",
    "snopes": "snopes.com",
    "politifact": "politifact.com",
    "factcheck.org": "factcheck.org",
    "full fact": "fullfact.org",
    "alt news": "altnews.in",
    "boom": "boomlive.in",
    "boom live": "boomlive.in",
    "vishvas news": "vishvasnews.com",
    "lead stories": "leadstories.com",
    "factly": "factly.in",
    "world health organization": "who.int",
    "cdc": "cdc.gov",
    "nasa": "nasa.gov",
    "press information bureau": "pib.gov.in",
    "pib": "pib.gov.in",
    "reserve bank of india": "rbi.org.in",
    "isro": "isro.gov.in",
    "apple": "apple.com",
    "apple newsroom": "apple.com",
    "the guardian": "theguardian.com",
    "the new york times": "nytimes.com",
    "new york times": "nytimes.com",
    "the washington post": "washingtonpost.com",
    "washington post": "washingtonpost.com",
    "the hindu": "thehindu.com",
    "the indian express": "indianexpress.com",
    "indian express": "indianexpress.com",
    "ndtv": "ndtv.com",
    "npr": "npr.org",
    "al jazeera": "aljazeera.com",
    "the economist": "economist.com",
    "the wall street journal": "wsj.com",
    "wall street journal": "wsj.com",
    "financial times": "ft.com",
    "bloomberg": "bloomberg.com",
    "forbes": "forbes.com",
    "the times of india": "timesofindia.indiatimes.com",
    "times of india": "timesofindia.indiatimes.com",
    "the economic times": "economictimes.indiatimes.com",
    "economic times": "economictimes.indiatimes.com",
    "hindustan times": "hindustantimes.com",
    "mint": "livemint.com",
    "livemint": "livemint.com",
    "moneycontrol": "moneycontrol.com",
    "india today": "indiatoday.in",
    "news18": "news18.com",
    "pti": "ptinews.com",
    "press trust of india": "ptinews.com",
    "livelaw": "livelaw.in",
    "cnbc": "cnbc.com",
    "cnn": "cnn.com",
    "abc news": "abcnews.go.com",
    "cbs news": "cbsnews.com",
    "nbc news": "nbcnews.com",
    "pbs": "pbs.org",
    "dw": "dw.com",
    "deutsche welle": "dw.com",
    "france 24": "france24.com",
    "usa today": "usatoday.com",
    "politico": "politico.com",
    "axios": "axios.com",
    "time": "time.com",
    "business insider": "businessinsider.com",
    "the verge": "theverge.com",
    "techcrunch": "techcrunch.com",
    "ars technica": "arstechnica.com",
    "wired": "wired.com",
    "macrumors": "macrumors.com",
    "macworld": "macworld.com",
    "9to5mac": "9to5mac.com",
    "cnet": "cnet.com",
    "zdnet": "zdnet.com",
    "gsmarena": "gsmarena.com",
    "engadget": "engadget.com",
    "espn": "espn.com",
    "espncricinfo": "espncricinfo.com",
    "sky sports": "skysports.com",
    "ign": "ign.com",
    "gamespot": "gamespot.com",
    "variety": "variety.com",
    "the hollywood reporter": "hollywoodreporter.com",
    "the onion": "theonion.com",
    "the babylon bee": "babylonbee.com",
    "babylon bee": "babylonbee.com",
    "clickhole": "clickhole.com",
    "infowars": "infowars.com",
    "naturalnews": "naturalnews.com",
    "the beaverton": "thebeaverton.com",
}

TIER_SCORES: dict[str, float] = {
    "authoritative": 1.0,
    "mainstream": 0.78,
    "unknown": 0.50,
    "satire_or_low_credibility": 0.15,
}


_MULTI_PART_PUBLIC_SUFFIXES: frozenset[str] = frozenset(
    (
        "co.uk", "gov.uk", "ac.uk", "org.uk", "me.uk", "nhs.uk",
        "co.in", "gov.in", "ac.in", "nic.in", "org.in", "net.in", "res.in",
        "com.au", "gov.au", "edu.au", "org.au", "net.au",
        "co.nz", "co.jp", "co.za", "com.br", "com.sg", "com.cn",
    )
)


def extract_domain(url: str) -> str:
    """Normalize an http(s) URL into its lowercase hostname without leading www./m./amp. prefixes."""
    if not url or not isinstance(url, str):
        return ""
    raw = url.strip()
    if not raw:
        return ""
    if raw.startswith("//"):
        raw = "https:" + raw
    else:
        # Inspect only prefix before path/query/fragment to distinguish explicit schemes from host:port or query params
        prefix = re.split(r"[/?#]", raw, maxsplit=1)[0]
        if "://" in raw:
            scheme_candidate = raw.split("://", 1)[0]
            if _SCHEME_RE.match(scheme_candidate + ":"):
                if scheme_candidate.lower() not in ("http", "https"):
                    return ""
            else:
                raw = "https://" + raw
        elif _HOST_PORT_RE.match(raw):
            raw = "https://" + raw
        elif _SCHEME_RE.match(prefix):
            # Reject explicit non-http(s) schemes like mailto:, javascript:, data:, file:
            return ""
        else:
            raw = "https://" + raw
    try:
        parsed = urlparse(raw)
        if parsed.scheme.lower() not in ("http", "https"):
            return ""
        host = (parsed.hostname or "").lower().strip(".")
    except Exception:
        return ""
    if host and not host.isascii():
        try:
            host = host.encode("idna").decode("ascii").lower().strip(".")
        except UnicodeError:
            return ""
    if not host:
        return ""
    changed = True
    while changed:
        changed = False
        for prefix in ("www.", "m.", "amp."):
            if host.startswith(prefix):
                remainder = host[len(prefix):]
                if "." in remainder and remainder not in _MULTI_PART_PUBLIC_SUFFIXES:
                    host = remainder
                    changed = True
    return host


def _matches_domain_set(domain: str, domain_set: frozenset[str] | tuple[str, ...]) -> bool:
    if not domain:
        return False
    if domain in domain_set:
        return True
    for candidate in domain_set:
        if domain.endswith("." + candidate):
            return True
    return False


def is_factcheck_url(url: str) -> bool:
    """Return True if URL belongs to a known independent fact-checking outlet or fact-check section."""
    domain = extract_domain(url)
    if not domain:
        return False
    if _matches_domain_set(domain, FACTCHECK_DOMAINS):
        return True
    try:
        raw = url.strip()
        if raw.startswith("//"):
            raw = "https:" + raw
        elif not re.match(r"^https?://", raw, re.IGNORECASE):
            raw = "https://" + raw
        path = re.sub(r"^/+", "/", (urlparse(raw).path or "").lower())
    except Exception:
        path = ""
    for fc_dom, path_pref in FACTCHECK_PATH_PREFIXES:
        if domain == fc_dom or domain.endswith("." + fc_dom):
            pref = path_pref.rstrip("/")
            if path == pref or path.startswith(pref + "/"):
                return True
    return False


def score_domain(url: str) -> dict:
    """Return structured credibility metadata for a single URL."""
    domain = extract_domain(url)
    is_fc = is_factcheck_url(url)

    if _matches_domain_set(domain, LOW_CREDIBILITY_OR_SATIRE_DOMAINS):
        tier = "satire_or_low_credibility"
        score = TIER_SCORES[tier]
    elif _matches_domain_set(domain, AUTHORITATIVE_DOMAINS):
        tier = "authoritative"
        score = TIER_SCORES[tier]
    elif domain and any(
        domain.endswith(suf) or ("." in suf.lstrip(".") and domain == suf.lstrip("."))
        for suf in OFFICIAL_SUFFIXES
    ):
        tier = "authoritative"
        score = 0.90
    elif _matches_domain_set(domain, MAINSTREAM_DOMAINS):
        tier = "mainstream"
        score = TIER_SCORES[tier]
    else:
        tier = "unknown"
        score = TIER_SCORES[tier]

    return {
        "domain": domain,
        "credibility_tier": tier,
        "credibility_score": score,
        "is_factchecker": is_fc,
    }


def summarize_sources(sources: list[dict]) -> dict:
    """Compute aggregate credibility statistics over a list of source dicts."""
    if not sources:
        return {
            "avg_score": 0.0,
            "max_score": 0.0,
            "authoritative_count": 0,
            "mainstream_count": 0,
            "low_credibility_count": 0,
            "unknown_count": 0,
            "tier_summary": "none",
        }

    scores: list[float] = []
    auth_count = 0
    mainstream_count = 0
    low_count = 0
    unknown_count = 0

    for src in sources:
        if not isinstance(src, dict):
            continue
        if "credibility_tier" in src and "credibility_score" in src:
            try:
                parsed_score = float(src["credibility_score"])
                if not math.isfinite(parsed_score):
                    raise ValueError("non-finite score")
                tier = str(src["credibility_tier"])
                if tier not in TIER_SCORES:
                    raise ValueError("unknown credibility tier")
                score = max(0.0, min(1.0, parsed_score))
            except (TypeError, ValueError):
                meta = score_domain(src.get("url") or "")
                tier = meta["credibility_tier"]
                score = meta["credibility_score"]
        else:
            meta = score_domain(src.get("url") or "")
            tier = meta["credibility_tier"]
            score = meta["credibility_score"]

        scores.append(score)
        if tier == "authoritative":
            auth_count += 1
        elif tier == "mainstream":
            mainstream_count += 1
        elif tier == "satire_or_low_credibility":
            low_count += 1
        else:
            unknown_count += 1

    if not scores:
        return {
            "avg_score": 0.0,
            "max_score": 0.0,
            "authoritative_count": 0,
            "mainstream_count": 0,
            "low_credibility_count": 0,
            "unknown_count": 0,
            "tier_summary": "none",
        }

    avg_score = round(sum(scores) / len(scores), 3)
    max_score = round(max(scores), 3)

    if auth_count > 0 and low_count == 0:
        tier_summary = "authoritative"
    elif (auth_count + mainstream_count) > 0 and low_count == 0:
        tier_summary = "mainstream"
    elif low_count > 0 and (auth_count + mainstream_count) == 0 and (low_count == len(scores) or low_count >= unknown_count):
        tier_summary = "low_credibility"
    elif low_count > 0:
        tier_summary = "mixed"
    else:
        tier_summary = "unknown"

    return {
        "avg_score": avg_score,
        "max_score": max_score,
        "authoritative_count": auth_count,
        "mainstream_count": mainstream_count,
        "low_credibility_count": low_count,
        "unknown_count": unknown_count,
        "tier_summary": tier_summary,
    }


def annotate_sources(sources: list[dict]) -> tuple[list[dict], dict]:
    """Return a copy of sources enriched with domain credibility fields + aggregate summary."""
    annotated: list[dict] = []
    for src in sources:
        if not isinstance(src, dict):
            continue
        meta = score_domain(src.get("url") or "")
        if meta["domain"] == "news.google.com" and meta["credibility_tier"] == "unknown":
            pub_raw = str(src.get("publisher") or "").strip().lower()
            pub_key = re.sub(r"\s+", " ", pub_raw)
            mapped_domain = _PUBLISHER_NAME_TO_DOMAIN.get(pub_key)
            if mapped_domain:
                pub_meta = score_domain(f"https://{mapped_domain}/")
                meta = {
                    "domain": meta["domain"],
                    "credibility_tier": pub_meta["credibility_tier"],
                    "credibility_score": pub_meta["credibility_score"],
                    "is_factchecker": pub_meta["is_factchecker"],
                }
        enriched = dict(src)
        enriched["domain"] = meta["domain"]
        enriched["credibility_tier"] = meta["credibility_tier"]
        enriched["credibility_score"] = meta["credibility_score"]
        enriched["is_factchecker"] = meta["is_factchecker"]
        annotated.append(enriched)
    return annotated, summarize_sources(annotated)
