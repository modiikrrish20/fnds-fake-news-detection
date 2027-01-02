"""
sanitizer.py — Input sanitization and URL validation for FNDS.

Provides:
  - sanitize_input(): linear-time HTML/script/control-char stripping, whitespace normalization, length cap
  - detect_input_type(): determines if user input is a URL or plain text
  - normalize_http_url() / validate_public_url(): SSRF-safe http(s) URL validation
"""

from __future__ import annotations

from html.parser import HTMLParser
import ipaddress
import os
import re
import secrets
import socket
import unicodedata
from typing import Literal
from urllib.parse import urlparse

# ── Constants ─────────────────────────────────────────────────────────────────

MAX_INPUT_LENGTH = 10_000
MAX_RAW_INPUT_LENGTH = MAX_INPUT_LENGTH * 4  # Hard cap before parsing to prevent DoS

# Inline DOM event handlers (explicit allowlist avoids corrupting normal URL params like ?only=1 or ?online=true)
_EVENT_HANDLER_RE = re.compile(
    r"\bon(?:abort|afterprint|animation(?:end|iteration|start)|auxclick|before(?:match|print|unload|input|toggle)|"
    r"blur|cancel|canplay(?:through)?|change|click|close|contentvisibilityautostatechange|contextmenu|copy|cuechange|cut|dblclick|"
    r"drag(?:end|enter|leave|over|start)?|drop|durationchange|emptied|ended|error|focus(?:in|out)?|"
    r"formdata|fullscreen(?:change|error)|gotpointercapture|hashchange|input|invalid|"
    r"key(?:down|press|up)|load(?:eddata|edmetadata|end|start)?|lostpointercapture|message(?:error)?|"
    r"mouse(?:down|enter|leave|move|out|over|up|wheel)|offline|online|page(?:hide|show)|paste|pause|"
    r"play(?:ing)?|pointer(?:cancel|down|enter|leave|move|out|over|rawupdate|up)|popstate|progress|ratechange|"
    r"reset|resize|scroll(?:end)?|search|securitypolicyviolation|seek(?:ed|ing)|select(?:ionchange|start)?|"
    r"slotchange|stalled|storage|submit|suspend|timeupdate|toggle|touch(?:cancel|end|move|start)|"
    r"transition(?:cancel|end|run|start)|unload|volumechange|waiting|wheel)"
    r"\s*=\s*(?:\"[^\"]*\"|'[^']*'|`[^`]*`|[^\s>]+)",
    re.IGNORECASE,
)
_HTTP_URL_TOKEN_RE = re.compile(r"https?://[^\s<>\"'`]+", re.IGNORECASE)
# Dangling unclosed HTML tag at end of string (avoids truncating math comparisons like "x<y is false")
_DANGLING_TAG_RE = re.compile(
    r"<(?:"
    r"/[a-zA-Z][^>]*$"
    r"|!--[^>]*$"
    r"|!doctype\b[^>]*$"
    r"|(?:script|style|iframe|object|embed|svg|math|img|image|video|audio|source|link|meta|base|"
    r"form|input|button|textarea|select|a|div|span|p|br|hr|table|tr|td|th|ul|ol|li|h[1-6]|"
    r"body|html|head|title|marquee|details|dialog|template|slot|frame|frameset|applet)\b[^>]*$"
    r"|[a-zA-Z][a-zA-Z0-9-]*\s+[a-zA-Z_:][a-zA-Z0-9_.:-]*\s*=[^>]*$"
    r")",
    re.IGNORECASE,
)
_HOST_PORT_SCHEME_LESS_RE = re.compile(r"^[a-zA-Z0-9-]+(?:\.[a-zA-Z0-9-]+)+\.?:\d+$")
_EXPLICIT_SCHEME_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.-]*:")
_SAFE_ATTR_IDENT_RE = re.compile(r"[^a-zA-Z0-9_-]")


class DNSResolutionError(ValueError):
    """Raised when strict DNS resolution fails due to a transient lookup/network error (distinct from SSRF blocks)."""

# Common TLDs accepted for scheme-less bare domains without a path
_COMMON_TLDS = (
    "com|org|net|edu|gov|io|co|in|uk|news|info|biz|ai|tv|me|us|ca|au|de|fr|jp|int|mil"
)

# URL detection — matches http(s), ftp, www., multi-label domains with path, or common-TLD bare domains
_URL_RE = re.compile(
    r"^(?:https?://|ftp://)[^\s/$.?#][^\s]*$"
    r"|^(?:www\.)[^\s/$.?#][^\s]*$"
    r"|^(?:[a-zA-Z0-9-]+\.)+[a-zA-Z]{2,63}/[^\s]*$"
    rf"|^(?:[a-zA-Z0-9-]+\.)+(?:{_COMMON_TLDS})$",
    re.IGNORECASE,
)

_BLOCKED_HOST_SUFFIXES = (
    ".localhost",
    ".local",
    ".localdomain",
    ".internal",
    ".home.arpa",
    ".lan",
    ".corp",
    ".home",
)

_BLOCKED_EXACT_HOSTS = frozenset({
    "localhost",
    "localhost.localdomain",
    "ip6-localhost",
    "ip6-loopback",
    "metadata",
    "metadata.google.internal",
    "metadata.goog",
})

# Matches labels that look like decimal, octal, or hex integers (e.g. 2130706433, 0x7f, 0177)
_NUMERIC_LABEL_RE = re.compile(r"^(?:0x[0-9a-f]+|0[0-7]+|[0-9]+)$", re.IGNORECASE)

# Secret redaction patterns for safe logging
_SECRET_ENV_KEYS = (
    "GROQ_API_KEY",
    "GEMINI_API_KEY",
    "OPENCODE_ZEN_API_KEY",
    "OPENAI_API_KEY",
    "OPENROUTER_API_KEY",
    "TAVILY_API_KEY",
    "SERPER_API_KEY",
    "ADMIN_API_KEY",
    "FNDS_API_KEY",
    "HF_TOKEN",
)
_SECRET_PREFIX_RE = re.compile(
    r"\b(?:gsk_[A-Za-z0-9_-]{8,}|AIza[A-Za-z0-9_-]{12,}|sk-(?:or-v1-|proj-)?[A-Za-z0-9_-]{12,}|oc_sk_[A-Za-z0-9_-]{8,}|tvly-[A-Za-z0-9_-]{8,}|AQ\.[A-Za-z0-9._-]{12,})\b"
)
_URL_USERINFO_RE = re.compile(r"(https?://)([^/@\s:]+):([^/@\s]+)@", re.IGNORECASE)
_URL_SINGLE_TOKEN_USERINFO_RE = re.compile(r"(https?://)([^/@\s:]+)@", re.IGNORECASE)
_URL_QUERY_SECRET_RE = re.compile(
    r"([?&](?:key|api_key|apikey|token|access_token|secret|auth)=)([^&\s'\"<>]+)",
    re.IGNORECASE,
)
_AUTH_HEADER_SECRET_RE = re.compile(
    r"((?:authorization\s*:\s*(?:bearer|basic)|x-(?:api|admin|goog-api)-key\s*:)\s*)([^\s'\"<>]+)",
    re.IGNORECASE,
)

_BLOCK_HTML_TAGS = frozenset({
    "p", "div", "br", "hr", "li", "ul", "ol", "tr", "td", "th",
    "h1", "h2", "h3", "h4", "h5", "h6", "section", "article",
    "blockquote", "header", "footer", "nav", "main", "aside", "pre", "dt", "dd",
})


class _HTMLStripper(HTMLParser):
    """Linear-time O(N) HTML/script/style stripper immune to regex backtracking."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=False)
        self._parts: list[str] = []
        self._skip_depth = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag_l = tag.lower()
        if tag_l in ("script", "style"):
            self._skip_depth += 1
        elif self._skip_depth == 0 and tag_l in _BLOCK_HTML_TAGS:
            self._parts.append(" ")

    def handle_endtag(self, tag: str) -> None:
        tag_l = tag.lower()
        if tag_l in ("script", "style") and self._skip_depth > 0:
            self._skip_depth -= 1
        elif self._skip_depth == 0 and tag_l in _BLOCK_HTML_TAGS:
            self._parts.append(" ")

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        # In HTML5, <script/> and <style/> are not void elements and open a raw-text block
        tag_l = tag.lower()
        if tag_l in ("script", "style"):
            self._skip_depth += 1
        elif self._skip_depth == 0 and tag_l in _BLOCK_HTML_TAGS:
            self._parts.append(" ")

    def handle_data(self, data: str) -> None:
        if self._skip_depth == 0:
            self._parts.append(data)

    def handle_entityref(self, name: str) -> None:
        if self._skip_depth == 0:
            self._parts.append(f"&{name};")

    def handle_charref(self, name: str) -> None:
        if self._skip_depth == 0:
            self._parts.append(f"&#{name};")

    def get_text(self) -> str:
        return "".join(self._parts)


def _strip_control_and_bidi(text: str) -> str:
    """Remove ASCII control chars (except tab/newline/CR) and zero-width/BiDi format chars."""
    out: list[str] = []
    for ch in text:
        cat = unicodedata.category(ch)
        if cat == "Cc" and ch not in ("\t", "\n", "\r"):
            continue
        if cat == "Cf":
            continue
        out.append(ch)
    return "".join(out)


def _is_blocked_ip(ip_obj: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    """Return True if an IP is loopback, private, link-local, site-local, metadata, multicast, reserved, or unspecified."""
    if isinstance(ip_obj, ipaddress.IPv6Address) and ip_obj.ipv4_mapped is not None:
        ip_obj = ip_obj.ipv4_mapped
    return bool(
        ip_obj.is_private
        or ip_obj.is_loopback
        or ip_obj.is_link_local
        or getattr(ip_obj, "is_site_local", False)
        or ip_obj.is_multicast
        or ip_obj.is_reserved
        or ip_obj.is_unspecified
        or not ip_obj.is_global
    )


is_blocked_ip = _is_blocked_ip


def _strip_event_handlers_preserving_urls(text: str) -> str:
    """Strip inline DOM event handlers while preserving query params inside http(s) URL tokens."""
    if not text:
        return text
    out: list[str] = []
    last = 0
    for m in _HTTP_URL_TOKEN_RE.finditer(text):
        if m.start() > last:
            out.append(_EVENT_HANDLER_RE.sub("", text[last:m.start()]))
        out.append(m.group(0))
        last = m.end()
    if last < len(text):
        out.append(_EVENT_HANDLER_RE.sub("", text[last:]))
    return "".join(out)


def _is_noncanonical_ip_host(host: str) -> bool:
    """
    Detect non-canonical IPv4 literals accepted by OS resolvers / Chromium
    (e.g., 127.1, 2130706433, 0x7f000001, 0177.0.0.1, 0) that bypass strict
    ipaddress.ip_address() parsing. Valid public domain TLDs are never purely numeric.
    """
    parts = host.split(".")
    if not parts or len(parts) > 4:
        return False
    return all(bool(_NUMERIC_LABEL_RE.match(p)) for p in parts)


def redact_secrets(text: str, extra_secrets: tuple[str, ...] = ()) -> str:
    """
    Redact configured API keys, common provider token prefixes, URL credentials,
    and sensitive query parameters before logging or displaying error messages.
    """
    if not text:
        return ""
    out = str(text)
    candidates: list[str] = [s for s in extra_secrets if s and len(s) >= 8]
    for env_name in _SECRET_ENV_KEYS:
        val = (os.getenv(env_name) or "").strip()
        if len(val) >= 8:
            candidates.append(val)
    for secret in candidates:
        if secret in out:
            out = out.replace(secret, "***REDACTED***")
    out = _URL_USERINFO_RE.sub(r"\1***:***@", out)
    out = _URL_SINGLE_TOKEN_USERINFO_RE.sub(r"\1***@", out)
    out = _URL_QUERY_SECRET_RE.sub(r"\1***REDACTED***", out)
    out = _AUTH_HEADER_SECRET_RE.sub(r"\1***REDACTED***", out)
    out = _SECRET_PREFIX_RE.sub("***REDACTED***", out)
    return out


def escape_prompt_attr(value: str, max_chars: int = 120) -> str:
    """Sanitize a string for safe interpolation inside XML-like prompt attributes."""
    cleaned = _strip_control_and_bidi(str(value or ""))
    cleaned = (
        cleaned.replace("\r", " ")
        .replace("\n", " ")
        .replace("\u2028", " ")
        .replace("\u2029", " ")
        .strip()[:max_chars]
    )
    return (
        cleaned.replace("&", "&amp;")
        .replace('"', "&quot;")
        .replace("'", "&#39;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )


def wrap_untrusted_prompt_data(
    text: str,
    tag_name: str = "untrusted_input",
    max_chars: int = 8000,
    attrs: dict[str, str] | None = None,
) -> str:
    """
    Wrap untrusted user/web/OCR text inside randomized-nonce XML delimiters,
    neutralizing closing tags and capping length to mitigate OWASP LLM01 prompt injection.
    """
    nonce = secrets.token_hex(4)
    safe_tag = _SAFE_ATTR_IDENT_RE.sub("", str(tag_name or "untrusted_input")) or "untrusted_input"
    tag = f"{safe_tag}_{nonce}"
    cleaned = _strip_control_and_bidi(str(text or ""))
    if len(cleaned) > max_chars:
        cleaned = cleaned[:max_chars] + "\n[...truncated]"
    # Neutralize any forged closing delimiters or tag breakouts
    cleaned = cleaned.replace("</", "<\\/")
    attr_str = ""
    if attrs:
        attr_parts = []
        for k, v in attrs.items():
            safe_key = _SAFE_ATTR_IDENT_RE.sub("", str(k or ""))
            if safe_key:
                attr_parts.append(f'{safe_key}="{escape_prompt_attr(v)}"')
        if attr_parts:
            attr_str = " " + " ".join(attr_parts)
    return f"<{tag}{attr_str}>\n{cleaned}\n</{tag}>"


# ── Public API ────────────────────────────────────────────────────────────────

def sanitize_input(text: str) -> str:
    """
    Sanitize user input text safely in linear time O(N).

    Steps:
      1. Reject None / non-string / empty → raise ValueError
      2. Enforce pre-parse raw length cap (prevents ReDoS / memory abuse)
      3. Remove control / zero-width / BiDi override Unicode characters
      4. Strip <script>/<style> blocks and all HTML tags via HTMLParser (multi-pass safe)
      5. Strip dangling unclosed tags and inline event handlers (quoted, backtick, unquoted)
      6. Normalize whitespace and enforce MAX_INPUT_LENGTH (10,000 chars)

    Raises:
        ValueError: If input is empty or only whitespace after sanitization.
    """
    if not text or not isinstance(text, str) or not text.strip():
        raise ValueError("Input text cannot be empty.")

    # Hard pre-parse cap prevents huge payload DoS
    result = text[:MAX_RAW_INPUT_LENGTH]
    result = _strip_control_and_bidi(result)

    # Multi-pass HTML stripping defeats nested constructs like <scr<script></script>ipt>
    for _ in range(10):
        next_result = result
        if "<" in next_result:
            # Protect plain http(s) URL tokens from HTMLParser's legacy &param= entity rewriting
            saved_urls: list[str] = []

            def _stash_url(m: re.Match[str]) -> str:
                idx = len(saved_urls)
                saved_urls.append(m.group(0))
                return f"\x00URLTOKEN{idx}\x00"

            protected = _HTTP_URL_TOKEN_RE.sub(_stash_url, next_result)
            last_gt = protected.rfind(">")
            if last_gt >= 0:
                head = protected[: last_gt + 1]
                tail = protected[last_gt + 1 :]
                stripper = _HTMLStripper()
                stripper.feed(head)
                stripper.close()
                # If an unclosed <script>/<style> remained open at end of head, drop tail too
                clean_tail = "" if stripper._skip_depth > 0 else _DANGLING_TAG_RE.sub("", tail)
                next_result = stripper.get_text() + clean_tail
            else:
                next_result = _DANGLING_TAG_RE.sub("", protected)
            for idx, orig_url in enumerate(saved_urls):
                next_result = next_result.replace(f"\x00URLTOKEN{idx}\x00", orig_url)
            next_result = _DANGLING_TAG_RE.sub("", next_result)
        next_result = _strip_event_handlers_preserving_urls(next_result)
        if next_result == result:
            break
        result = next_result

    # Normalize whitespace
    result = re.sub(r"\s+", " ", result).strip()

    # Enforce character limit
    if len(result) > MAX_INPUT_LENGTH:
        result = result[:MAX_INPUT_LENGTH] + "… [truncated]"

    # Final empty check
    if not result:
        raise ValueError("Input text is empty after sanitization.")

    return result


def detect_input_type(text: str) -> Literal["url", "text"]:
    """
    Determine whether the input is a URL or plain text.

    Returns:
        "url" if the input looks like a single URL, "text" otherwise.
    """
    if not text or not isinstance(text, str):
        return "text"
    stripped = text.strip()
    if not stripped:
        return "text"

    if _URL_RE.match(stripped):
        return "url"

    return "text"


def normalize_http_url(url: str) -> str:
    """Prepend https:// to scheme-less URLs (e.g. www.bbc.com/news) while leaving explicit schemes intact."""
    if not url or not isinstance(url, str):
        return ""
    raw = url.strip()
    if not raw:
        return ""
    if raw.startswith("//"):
        return "https:" + raw
    # Inspect only the authority/scheme prefix before path, query, or fragment
    prefix = re.split(r"[/?#]", raw, maxsplit=1)[0]
    if "://" in raw:
        scheme_candidate = raw.split("://", 1)[0]
        # Only treat as explicit scheme if "://" precedes any path/query/fragment
        if scheme_candidate and not any(ch in scheme_candidate for ch in "/?#") and _EXPLICIT_SCHEME_RE.match(scheme_candidate + ":"):
            return raw
        return "https://" + raw
    if _HOST_PORT_SCHEME_LESS_RE.match(prefix):
        return "https://" + raw
    if _EXPLICIT_SCHEME_RE.match(prefix):
        return raw
    return "https://" + raw


def validate_public_url(url: str, resolve_dns: bool = True, strict_dns: bool = False) -> str:
    """
    Validate that a URL is an http(s) URL pointing to a public, globally routable host.
    Protects against SSRF (loopback, RFC1918, cloud metadata 169.254.169.254, IPv6-mapped)
    and local file reads (file://, ftp://, javascript:, data:).

    Returns:
        Validated URL string.

    Raises:
        ValueError: If URL scheme, host, or resolved IP is disallowed.
    """
    if not url or not isinstance(url, str):
        raise ValueError("URL must be a non-empty string.")

    cleaned = url.strip()
    if not cleaned or any(ord(c) <= 0x20 or ord(c) == 0x7F for c in cleaned):
        raise ValueError("URL contains invalid control or whitespace characters.")

    parsed = urlparse(cleaned)
    scheme = (parsed.scheme or "").lower()
    if scheme not in ("http", "https"):
        raise ValueError(f"Disallowed URL scheme '{scheme or 'none'}'; only http and https are permitted.")

    if "\\" in (parsed.netloc or "") or "%" in (parsed.netloc or ""):
        raise ValueError("URL authority contains disallowed characters.")

    if parsed.username is not None or parsed.password is not None:
        raise ValueError("URLs containing embedded credentials are not permitted.")

    try:
        raw_port = parsed.port
    except ValueError as exc:
        raise ValueError("URL contains an invalid port number.") from exc
    if raw_port is not None and raw_port <= 0:
        raise ValueError("URL contains an invalid port number.")
    port = raw_port if raw_port is not None else (443 if scheme == "https" else 80)

    raw_host = (parsed.hostname or "").lower().strip(".")
    if not raw_host:
        raise ValueError("URL is missing a valid hostname.")

    # Normalize Unicode IDNA hostnames (e.g. ideographic full stop '\u3002' -> '.') before SSRF checks
    if not raw_host.isascii():
        try:
            host = raw_host.encode("idna").decode("ascii").lower().strip(".")
        except UnicodeError as exc:
            raise ValueError("URL contains an invalid internationalized hostname.") from exc
    else:
        host = raw_host
    if not host:
        raise ValueError("URL is missing a valid hostname.")

    if host in _BLOCKED_EXACT_HOSTS or any(host.endswith(suf) for suf in _BLOCKED_HOST_SUFFIXES):
        raise ValueError(f"Blocked internal/local hostname: {host}")

    # Direct IP literal check (blocks 127.0.0.1, ::1, 169.254.169.254, 10.x, etc. even without DNS)
    try:
        ip_literal = ipaddress.ip_address(host)
    except ValueError:
        ip_literal = None

    if ip_literal is not None:
        if _is_blocked_ip(ip_literal):
            raise ValueError(f"Blocked non-public IP address: {host}")
        return cleaned

    # Reject non-canonical numeric IPv4 encodings (127.1, 2130706433, 0x7f000001, 0177.0.0.1, 0)
    if _is_noncanonical_ip_host(host):
        raise ValueError(f"Blocked non-canonical numeric IP hostname: {host}")

    # Reject single-label internal hostnames (e.g. http://ollama:11434, http://redis:6379)
    if "." not in host:
        raise ValueError(f"Blocked single-label internal hostname: {host}")

    if resolve_dns:
        try:
            infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
        except socket.gaierror as exc:
            if strict_dns:
                raise DNSResolutionError(f"Could not resolve hostname '{host}': {exc}") from exc
            return cleaned
        if strict_dns and not infos:
            raise DNSResolutionError(f"Could not resolve hostname '{host}': no DNS records")
        for info in infos:
            addr = info[4][0]
            try:
                resolved_ip = ipaddress.ip_address(addr.split("%", 1)[0])
            except ValueError:
                continue
            if _is_blocked_ip(resolved_ip):
                raise ValueError(f"Blocked URL resolving to non-public IP: {host}")

    return cleaned
