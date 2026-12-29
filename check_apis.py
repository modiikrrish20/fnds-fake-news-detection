"""
check_apis.py — Secret-safe live health check for FNDS LLM providers
(Groq, Google AI Studio / Gemini, OpenCode Zen, and Local Ollama).

Never prints API keys or secrets. Run after editing `.env`:
    ./venv/bin/python check_apis.py
"""

from __future__ import annotations

import os
from pathlib import Path
import sys
import time

import httpx
from dotenv import load_dotenv
from openai import OpenAI

import sanitizer


def _mask_status(key: str) -> str:
    if not key:
        return "MISSING"
    if len(key) < 12:
        return f"SET (len={len(key)})"
    return f"SET (len={len(key)}, prefix={key[:4]}...)"


def _redact_secret(text: str, secret: str) -> str:
    return sanitizer.redact_secrets(text, extra_secrets=(secret,) if secret else ())


def _safe_timeout(env_name: str, default: float) -> float:
    raw = (os.getenv(env_name) or "").strip()
    if not raw:
        return default
    try:
        val = float(raw)
        return val if val > 0 else default
    except ValueError:
        return default


def _check_provider(
    name: str,
    base_url: str,
    api_key: str,
    model: str,
    timeout: float = 15.0,
) -> str:
    """Return tri-state status: 'valid', 'quota', 'skipped', or 'invalid'."""
    print(f"\n=== {name} ===")
    print(f"  Base URL : {sanitizer.redact_secrets(base_url)}")
    print(f"  API Key  : {_mask_status(api_key)}")
    print(f"  Model    : {model}")
    if not api_key:
        print("  Result   : ❌ SKIPPED (API key not set in .env)")
        return "skipped"

    t0 = time.time()
    try:
        extra_kwargs: dict = {}
        if "groq.com" in base_url.lower() and "qwen3" in model.lower():
            extra_kwargs["extra_body"] = {"reasoning_effort": "none"}
        with OpenAI(base_url=base_url, api_key=api_key, timeout=timeout, max_retries=0) as client:
            resp = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": "Reply with valid JSON only."},
                    {"role": "user", "content": 'Return {"ok": true}'},
                ],
                temperature=0.0,
                max_tokens=120,
                **extra_kwargs,
            )
        dt_ms = (time.time() - t0) * 1000
        served = getattr(resp, "model", model) or model
        text = (resp.choices[0].message.content or "").strip() if resp.choices else ""
        if not text:
            print(f"  Result   : ❌ INVALID ({dt_ms:.0f} ms) -> Empty completion returned")
            return "invalid"
        served_note = f" via {served}" if served != model else ""
        print(f"  Result   : ✅ VALID (200 OK in {dt_ms:.0f} ms{served_note}) -> {text[:80]}")
        return "valid"
    except Exception as e:
        dt_ms = (time.time() - t0) * 1000
        err_str = _redact_secret(str(e), api_key)
        low = err_str.lower()
        if "429" in low and (
            "free usage limit" in low
            or "rate limit" in low
            or "quota" in low
            or "resource_exhausted" in low
            or "too many requests" in low
        ):
            print(f"  Result   : ⚠️ KEY VALID, QUOTA/RATE LIMIT (429 in {dt_ms:.0f} ms) -> {err_str[:140]}")
            return "quota"
        elif "402" in low or "balance is empty" in low:
            print(f"  Result   : ⚠️ KEY VALID, BALANCE EMPTY (402 in {dt_ms:.0f} ms) -> {err_str[:140]}")
            return "quota"
        else:
            print(f"  Result   : ❌ INVALID ({dt_ms:.0f} ms) -> {type(e).__name__}: {err_str[:180]}")
            return "invalid"


def _check_ollama() -> bool:
    base_url = (os.getenv("OLLAMA_BASE_URL") or "").strip() or "http://127.0.0.1:11434/v1"
    model = (os.getenv("OLLAMA_MODEL") or "").strip() or "qwen2.5vl:7b"
    print("\n=== Local Ollama ===")
    print(f"  Base URL : {sanitizer.redact_secrets(base_url)}")
    print(f"  Model    : {model}")
    try:
        r = httpx.get(f"{base_url.rstrip('/')}/models", timeout=5.0)
        if r.status_code == 200:
            ids = [m.get("id") for m in r.json().get("data", []) if isinstance(m, dict) and m.get("id")]
            if not ids:
                print("  Result   : ⚠️ RUNNING BUT NO MODELS PULLED (run: ollama pull qwen2.5vl:7b)")
                return False
            has_model = model in ids or any(m.startswith(model.split(":")[0]) for m in ids)
            if not has_model:
                print(f"  Result   : ⚠️ RUNNING BUT CONFIGURED MODEL '{model}' NOT INSTALLED (found: {', '.join(ids)})")
                return False
            print(f"  Result   : ✅ RUNNING (models: {', '.join(ids)})")
            return True
        print(f"  Result   : ❌ HTTP {r.status_code}")
        return False
    except Exception as e:
        print(f"  Result   : ❌ OFFLINE ({type(e).__name__}: {sanitizer.redact_secrets(str(e))})")
        return False


def _fmt_status(status: str, ok_label: str = "✅ VALID") -> str:
    if status == "valid":
        return ok_label
    if status == "quota":
        return "⚠️ KEY VALID (QUOTA/BALANCE LIMIT)"
    if status == "skipped":
        return "⏭️ SKIPPED (NOT SET)"
    return "❌ INVALID"


def main() -> None:
    load_dotenv(Path(__file__).resolve().with_name(".env"), override=True)
    req_timeout = _safe_timeout("LLM_TIMEOUT_SECONDS", 15.0)

    groq_st = _check_provider(
        name="Groq (Primary Text)",
        base_url=(os.getenv("GROQ_BASE_URL") or "").strip() or "https://api.groq.com/openai/v1",
        api_key=(os.getenv("GROQ_API_KEY") or "").strip(),
        model=(os.getenv("GROQ_MODEL") or "").strip() or "qwen/qwen3.8-27b",
        timeout=req_timeout,
    )

    gemini_st = _check_provider(
        name="Google AI Studio / Gemini (Fast Vision + Text Backup)",
        base_url=(os.getenv("GEMINI_BASE_URL") or "").strip() or "https://generativelanguage.googleapis.com/v1beta/openai/",
        api_key=(os.getenv("GEMINI_API_KEY") or "").strip(),
        model=(os.getenv("GEMINI_MODEL") or "").strip() or "gemini-3.5-flash-lite",
        timeout=req_timeout,
    )

    zen_st = _check_provider(
        name="OpenCode Zen (Free Cloud Backup)",
        base_url=(os.getenv("OPENCODE_ZEN_BASE_URL") or "").strip() or "https://opencode.ai/zen/v1",
        api_key=(os.getenv("OPENCODE_ZEN_API_KEY") or "").strip(),
        model=(os.getenv("MUSE_MODEL") or "").strip() or (os.getenv("DEEPSEEK_MODEL") or "").strip() or "muse-ember-1.1-free",
        timeout=req_timeout,
    )

    ollama_ok = _check_ollama()

    print("\n=== Summary ===")
    print(f"  Primary LLM  : {os.getenv('LLM_PRIMARY_PROVIDER', 'groq').strip().lower()}")
    print(f"  Groq         : {_fmt_status(groq_st)}")
    print(f"  Gemini       : {_fmt_status(gemini_st, '✅ VALID (Text + Vision)')}")
    print(f"  OpenCode Zen : {_fmt_status(zen_st, '✅ VALID (Free Tier)')}")
    print(f"  Local Ollama : {'✅ RUNNING' if ollama_ok else '❌ OFFLINE'}")

    any_working = ollama_ok or any(s == "valid" for s in (groq_st, gemini_st, zen_st))
    if not any_working:
        sys.exit(1)


if __name__ == "__main__":
    main()
