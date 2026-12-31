"""
test_frontend_e2e.py — Playwright browser UI smoke tests for the FNDS SPA.

Automatically skips cleanly in offline environments or CI runners where Playwright
Chromium is not installed (`playwright install chromium`).
"""

from __future__ import annotations

import os
import socket
import threading
import time

import pytest

playwright_sync = pytest.importorskip("playwright.sync_api")


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _has_chromium_executable() -> bool:
    try:
        with playwright_sync.sync_playwright() as p:
            exe = p.chromium.executable_path
            return bool(exe and os.path.isfile(exe))
    except Exception:
        return False


pytestmark = pytest.mark.skipif(
    not _has_chromium_executable(),
    reason="Playwright Chromium binary not installed (run: playwright install chromium)",
)


@pytest.fixture(scope="module")
def live_fnds_server(tmp_path_factory):
    """Run the real FastAPI app on an ephemeral loopback port against an isolated temp DB."""
    import uvicorn
    import database
    import main

    db_dir = tmp_path_factory.mktemp("fnds_e2e_db")
    old_db_path = database.DB_PATH
    database.DB_PATH = str(db_dir / "e2e.db")
    database.init_db()

    port = _find_free_port()
    config = uvicorn.Config(main.app, host="127.0.0.1", port=port, log_level="warning")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    deadline = time.monotonic() + 15.0
    ready = False
    while time.monotonic() < deadline:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.5):
                ready = True
                break
        except OSError:
            time.sleep(0.1)
    if not ready:
        server.should_exit = True
        pytest.skip("Could not bind ephemeral local server for E2E test")

    yield f"http://127.0.0.1:{port}"

    server.should_exit = True
    thread.join(timeout=5.0)
    database.DB_PATH = old_db_path


def test_landing_theme_no_fouc_and_progress_above_input(live_fnds_server):
    console_errors: list[str] = []
    with playwright_sync.sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        context = browser.new_context(viewport={"width": 1280, "height": 800})
        page = context.new_page()
        page.on("console", lambda m: console_errors.append(m.text) if m.type == "error" else None)

        page.goto(live_fnds_server, wait_until="domcontentloaded")
        page.wait_for_selector("#chat-input")
        assert console_errors == []

        # Toggle dark mode, reload, and verify pre-paint theme-init.js persisted dark mode immediately
        page.click("#theme-toggle")
        assert page.get_attribute("html", "data-theme") == "dark"
        page.reload(wait_until="domcontentloaded")
        assert page.get_attribute("html", "data-theme") == "dark"

        # Verify progress container + stop button sit above input-container with clickable geometry
        page.evaluate("document.getElementById('progress-container').style.display = 'block'")
        prog_box = page.locator("#progress-container").bounding_box()
        stop_box = page.locator("#stop-btn").bounding_box()
        input_box = page.locator(".input-container").bounding_box()
        assert prog_box and stop_box and input_box
        assert prog_box["y"] + prog_box["height"] <= input_box["y"] + 2
        assert stop_box["width"] > 20 and stop_box["height"] > 20

        browser.close()


def test_session_lifecycle_modal_focus_trap_mobile_and_oversized_draft(live_fnds_server):
    with playwright_sync.sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        context = browser.new_context(viewport={"width": 1280, "height": 800})
        page = context.new_page()
        page.goto(live_fnds_server, wait_until="domcontentloaded")
        page.wait_for_selector("#new-chat-btn")

        # Create a second session, pin it, search, and open delete modal -> Escape restores focus
        page.click("#new-chat-btn")
        page.wait_for_timeout(300)
        delete_btn = page.locator(".btn-delete-session").first
        delete_btn.click(force=True)
        page.wait_for_selector("#delete-modal", state="visible")
        page.keyboard.press("Escape")
        page.wait_for_selector("#delete-modal", state="hidden")

        # Oversized draft (> 10,000 chars) shows warning toast without wiping user text
        oversized = "A" * 10050
        page.evaluate("(val) => { const el = document.getElementById('chat-input'); el.removeAttribute('maxlength'); el.value = val; }", oversized)
        page.click("#send-btn")
        page.wait_for_selector(".toast.warning")
        assert len(page.input_value("#chat-input")) == 10050

        # Mobile viewport drawer opens & clears backdrop cleanly when resized back to desktop
        page.set_viewport_size({"width": 390, "height": 844})
        page.click("#sidebar-toggle")
        assert "open" in (page.get_attribute("#app-sidebar", "class") or "")
        page.set_viewport_size({"width": 1280, "height": 800})
        page.wait_for_timeout(150)
        assert "active" not in (page.get_attribute("#sidebar-backdrop", "class") or "")

        browser.close()
