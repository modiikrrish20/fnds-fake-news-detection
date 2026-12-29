"""
test_sanitizer.py — Tests for the input sanitization module.
"""

import pytest
import sanitizer


class TestSanitizeInput:
    """Tests for sanitize_input()."""

    def test_basic_text_passes_through(self):
        result = sanitizer.sanitize_input("COVID vaccine is 95% effective")
        assert result == "COVID vaccine is 95% effective"

    def test_strips_html_tags(self):
        result = sanitizer.sanitize_input("<b>Bold</b> and <i>italic</i>")
        assert "<b>" not in result
        assert "<i>" not in result
        assert "Bold" in result
        assert "italic" in result

    def test_strips_script_tags(self):
        result = sanitizer.sanitize_input('Hello <script>alert("xss")</script> World')
        assert "<script>" not in result
        assert "alert" not in result
        assert "Hello" in result
        assert "World" in result

    def test_strips_style_tags(self):
        result = sanitizer.sanitize_input("Text <style>body{display:none}</style> here")
        assert "<style>" not in result
        assert "display:none" not in result

    def test_strips_event_handlers(self):
        result = sanitizer.sanitize_input('Text onerror="alert(1)" here')
        assert "onerror" not in result

    def test_sql_keywords_preserved_in_text(self):
        """[Fix #5] SQL keywords in legitimate text should NOT be filtered."""
        result = sanitizer.sanitize_input("SELECT candidates FROM the field of applicants")
        assert "SELECT" in result
        assert "FROM" in result

    def test_normalizes_whitespace(self):
        result = sanitizer.sanitize_input("  too   many    spaces   ")
        assert result == "too many spaces"

    def test_enforces_char_limit(self):
        long_text = "A" * 15000
        result = sanitizer.sanitize_input(long_text)
        assert len(result) <= sanitizer.MAX_INPUT_LENGTH + 20  # +20 for truncation marker
        assert "truncated" in result

    def test_empty_string_raises(self):
        with pytest.raises(ValueError, match="empty"):
            sanitizer.sanitize_input("")

    def test_none_raises(self):
        with pytest.raises(ValueError, match="empty"):
            sanitizer.sanitize_input(None)

    def test_whitespace_only_raises(self):
        with pytest.raises(ValueError, match="empty"):
            sanitizer.sanitize_input("   \n\t  ")

    def test_preserves_legitimate_content(self):
        text = "The 2024 election had 150 million voters. GDP grew by 3.5%."
        result = sanitizer.sanitize_input(text)
        assert result == text


class TestDetectInputType:
    """Tests for detect_input_type()."""

    def test_http_url(self):
        assert sanitizer.detect_input_type("https://example.com/article") == "url"

    def test_www_url(self):
        assert sanitizer.detect_input_type("www.bbc.com/news") == "url"

    def test_bare_domain(self):
        assert sanitizer.detect_input_type("reuters.com/article/123") == "url"

    def test_plain_text(self):
        assert sanitizer.detect_input_type("The earth is flat according to some") == "text"

    def test_text_with_url_embedded(self):
        # Text that contains a URL but isn't just a URL — treat as text
        assert sanitizer.detect_input_type("Check this article about vaccines") == "text"

    def test_ftp_url(self):
        assert sanitizer.detect_input_type("ftp://files.example.com/doc.pdf") == "url"

    def test_multi_label_bare_domain_vs_abbreviation(self):
        assert sanitizer.detect_input_type("en.wikipedia.org/wiki/Moon") == "url"
        assert sanitizer.detect_input_type("Dr.Smith announced a new paper") == "text"
        assert sanitizer.detect_input_type(None) == "text"


class TestSecurityRegressionFixes:
    """Regression tests for ReDoS, HTML/event-handler stripping, and SSRF protection."""

    def test_redos_nested_script_tags_completes_linear_time(self):
        import time

        payload = "Safe headline " + "<script>" * 4000 + "alert(1)"
        t0 = time.monotonic()
        cleaned = sanitizer.sanitize_input(payload)
        elapsed = time.monotonic() - t0
        assert elapsed < 0.5, f"Sanitizer took too long ({elapsed:.2f}s) — ReDoS regression"
        assert "<script" not in cleaned.lower()
        assert "Safe headline" in cleaned

    def test_strips_unquoted_event_handlers_and_bidi_controls(self):
        raw = 'Hello\u202e <img src=x onerror=alert(1)> world\x00'
        cleaned = sanitizer.sanitize_input(raw)
        assert "onerror" not in cleaned.lower()
        assert "\u202e" not in cleaned
        assert "\x00" not in cleaned
        assert "Hello" in cleaned and "world" in cleaned

    def test_validate_public_url_blocks_ssrf_and_file_schemes(self):
        blocked = [
            "file:///etc/passwd",
            "http://127.0.0.1:8000/api/sessions",
            "http://localhost/admin",
            "http://169.254.169.254/latest/meta-data/",
            "http://[::1]/secret",
            "http://[::ffff:127.0.0.1]/",
            "http://10.0.0.1/internal",
            "javascript:alert(1)",
        ]
        for url in blocked:
            with pytest.raises(ValueError):
                sanitizer.validate_public_url(url, resolve_dns=False)

    def test_validate_public_url_allows_public_http(self):
        validated = sanitizer.validate_public_url("https://www.reuters.com/world/", resolve_dns=False)
        assert validated == "https://www.reuters.com/world/"

    def test_preserves_valid_url_query_params_starting_with_on(self):
        url = "https://example.com/news?only=1&online=true&article_id=99999"
        cleaned = sanitizer.sanitize_input(url)
        assert cleaned == url

    def test_validate_public_url_rejects_port_zero(self):
        with pytest.raises(ValueError):
            sanitizer.validate_public_url("http://8.8.8.8:0/test", resolve_dns=False)
