// script.js — Interactive SPA client logic for FNDS Fact-Checking Canvas
// Strictly Frontend: Zero modifications to backend Python files or API contracts

// ── State Variables ──────────────────────────────────────────────────────────
let currentSessionId = null;
const sessionSockets = new Map(); // sessionId -> WebSocket (keeps background running chats connected)
const activeRuns = new Map(); // sessionId -> { step, total, step_title, message, stopping }
const sessionMessagesCache = new Map(); // sessionId -> messages[] (instant zero-lag chat switching)
const sessionTitleMap = new Map(); // sessionId -> title (preserves title even when filtered by search)
const MAX_CACHED_SESSIONS = 25;
let isProcessing = false; // Mirrors activeRuns.has(currentSessionId)
let isUploadingImage = false;
let uploadAbortController = null;
let heartbeatInterval = null;
let uploadedImagePath = null;
let latestSwitchSeq = 0;
let latestSessionsSeq = 0;
let uploadSeq = 0;
let searchDebounceTimer = null;
let searchAbortController = null;
const sessionMutationEpoch = new Map(); // sessionId -> int (prevents stale GET /messages races)
const pendingSubmissions = new Map(); // sessionId -> { text, imagePath, url, clearDraft, userRow }
const pendingFeedbackVotes = new Set(); // messageId currently in-flight
const pendingExports = new Set(); // messageId currently exporting
const wsReconnectTimers = new Map(); // sessionId -> timeout id
const wsReconnectAttempts = new Map(); // sessionId -> retry count
const wsLastPong = new Map(); // sessionId -> timestamp ms
let isCreatingSession = false;
let activeModalEl = null;
let lastFocusedBeforeModal = null;
const MAX_VISIBLE_TOASTS = 4;
const MAX_WS_TEXT_CHARS = 10000;
const MAX_WS_PAYLOAD_SAFE_BYTES = 56000;
const MAX_WS_RECONNECT_ATTEMPTS = 5;

function safeStorageGet(key, fallback = null) {
    try {
        const val = localStorage.getItem(key);
        return val === null ? fallback : val;
    } catch {
        return fallback;
    }
}

function safeStorageSet(key, value) {
    try {
        localStorage.setItem(key, value);
    } catch { /* storage blocked or quota exceeded */ }
}

function bumpSessionEpoch(sessionId) {
    if (!sessionId) return 0;
    const next = (sessionMutationEpoch.get(sessionId) || 0) + 1;
    sessionMutationEpoch.set(sessionId, next);
    return next;
}

function formatApiErrorDetail(detail, fallback) {
    if (!detail) return fallback;
    if (typeof detail === "string") return detail;
    if (Array.isArray(detail)) {
        const msgs = detail
            .map(item => (item && typeof item === "object" ? (item.msg || item.message) : String(item)))
            .filter(Boolean);
        return msgs.length > 0 ? msgs.join("; ") : fallback;
    }
    if (typeof detail === "object" && detail.message) return String(detail.message);
    return fallback;
}

function isSessionRunning(sessionId) {
    return Boolean(sessionId && activeRuns.has(sessionId));
}

function cacheSessionMessages(sessionId, messages) {
    if (!sessionId || !Array.isArray(messages)) return;
    if (sessionMessagesCache.has(sessionId)) {
        sessionMessagesCache.delete(sessionId);
    }
    sessionMessagesCache.set(sessionId, messages);
    if (sessionMessagesCache.size > MAX_CACHED_SESSIONS) {
        const oldestKey = sessionMessagesCache.keys().next().value;
        sessionMessagesCache.delete(oldestKey);
    }
}

function updateSidebarRunningIndicators() {
    const allItems = [...sessionsList.children, ...pinnedSessionsList.children];
    allItems.forEach(li => {
        const sid = li.dataset.id;
        if (!sid) return;
        const running = isSessionRunning(sid);
        li.classList.toggle("running", running);
        let badge = li.querySelector(".session-running-badge");
        if (running && !badge) {
            badge = document.createElement("span");
            badge.className = "session-running-badge";
            badge.title = "Verification running in background";
            badge.innerHTML = `<i class="fa-solid fa-spinner fa-spin"></i>`;
            const actions = li.querySelector(".session-actions");
            if (actions) li.insertBefore(badge, actions);
            else li.appendChild(badge);
        } else if (!running && badge) {
            badge.remove();
        }
    });
}

// ── DOM References ───────────────────────────────────────────────────────────
const appContainer = document.querySelector(".app-container");
const sessionsList = document.getElementById("sessions-list");
const pinnedSection = document.getElementById("pinned-section");
const pinnedSessionsList = document.getElementById("pinned-sessions-list");
const messagesWindow = document.getElementById("messages-window");
const chatInput = document.getElementById("chat-input");
const sendButton = document.getElementById("send-btn");
const newChatButton = document.getElementById("new-chat-btn");
const searchInput = document.getElementById("search-input");
const currentChatTitle = document.getElementById("current-chat-title");
const sidebarToggle = document.getElementById("sidebar-toggle");
const sidebar = document.querySelector(".sidebar");
const themeToggle = document.getElementById("theme-toggle");

// Image attachment references
const imageUpload = document.getElementById("image-upload");
const imagePreviewContainer = document.getElementById("image-preview-container");
const imagePreview = document.getElementById("image-preview");
const removeImageBtn = document.getElementById("remove-image-btn");

// Progress component references
const progressContainer = document.getElementById("progress-container");
const progressStepText = document.getElementById("progress-step-text");
const progressPercent = document.getElementById("progress-percent");
const progressBarFill = document.getElementById("progress-bar-fill");
const progressMessage = document.getElementById("progress-message");
const stopButton = document.getElementById("stop-btn");

// Model Status panel references
const modelStatusIndicator = document.getElementById("model-status-indicator");
const statusRoberta = document.getElementById("status-roberta");
const statusFeedbackCount = document.getElementById("status-feedback-count");

// Feedback Modal references
const feedbackModal = document.getElementById("feedback-modal");
const feedbackForm = document.getElementById("feedback-form");
const feedbackMessageId = document.getElementById("feedback-message-id");
const feedbackSessionId = document.getElementById("feedback-session-id");
const feedbackNote = document.getElementById("feedback-note");

// Delete modal references
const deleteModal = document.getElementById("delete-modal");
const confirmDeleteBtn = document.getElementById("confirm-delete-btn");
let sessionToDelete = null;

// Drag & drop overlay reference
const dropzoneOverlay = document.getElementById("dropzone-overlay");


// ── Initialization ───────────────────────────────────────────────────────────
document.addEventListener("DOMContentLoaded", () => {
    // 1. Initial theme setup
    initTheme();

    // 2. Load model status
    updateModelStatus();

    // 3. Load sessions & switch to active or create new (only when list truly empty, not on outage)
    loadSessions().then((sessions) => {
        if (sessions === null) return;
        if (sessions.length > 0) {
            const pinnedIds = getPinnedSessions();
            const firstPinned = sessions.find(s => pinnedIds.includes(s.id));
            const target = firstPinned || sessions[0];
            switchSession(target.id);
        } else {
            startNewSession();
        }
    });

    // 4. Register event listeners
    const sidebarCloseBtn = document.getElementById("sidebar-close-btn");
    const sidebarBackdrop = document.getElementById("sidebar-backdrop");
    const syncSidebarInert = () => {
        if (!sidebar) return;
        if (window.innerWidth <= 900) {
            const openNow = sidebar.classList.contains("open");
            sidebar.inert = !openNow;
            sidebarToggle.setAttribute("aria-expanded", String(openNow));
        } else {
            const collapsedNow = sidebar.classList.contains("collapsed");
            sidebar.inert = collapsedNow;
            sidebarToggle.setAttribute("aria-expanded", String(!collapsedNow));
        }
    };
    const closeMobileSidebar = () => {
        sidebar.classList.remove("open");
        if (sidebarBackdrop) sidebarBackdrop.classList.remove("active");
        syncSidebarInert();
    };
    syncSidebarInert();

    newChatButton.addEventListener("click", startNewSession);
    searchInput.addEventListener("input", handleSearch);
    sendButton.addEventListener("click", handleSend);
    chatInput.addEventListener("keydown", handleEnterKey);
    sidebarToggle.addEventListener("click", () => {
        if (window.innerWidth > 900) {
            closeMobileSidebar();
            sidebar.classList.toggle("collapsed");
            syncSidebarInert();
        } else {
            sidebar.classList.remove("collapsed");
            const isNowOpen = sidebar.classList.toggle("open");
            if (sidebarBackdrop) sidebarBackdrop.classList.toggle("active", isNowOpen);
            syncSidebarInert();
        }
    });
    window.addEventListener("resize", () => {
        if (window.innerWidth > 900) {
            closeMobileSidebar();
        } else {
            syncSidebarInert();
        }
    });
    if (sidebarCloseBtn) sidebarCloseBtn.addEventListener("click", closeMobileSidebar);
    if (sidebarBackdrop) sidebarBackdrop.addEventListener("click", closeMobileSidebar);
    themeToggle.addEventListener("click", toggleTheme);

    // Keyboard activation for file-upload label button
    const fileUploadLabel = document.querySelector(".btn-file-upload");
    if (fileUploadLabel) {
        fileUploadLabel.addEventListener("keydown", (e) => {
            if (e.key === "Enter" || e.key === " ") {
                e.preventDefault();
                if (!isProcessing && imageUpload && !imageUpload.disabled) {
                    imageUpload.click();
                }
            }
        });
    }

    // Close modals on backdrop click
    if (feedbackModal) {
        feedbackModal.addEventListener("click", (e) => {
            if (e.target === feedbackModal) closeFeedbackModal();
        });
    }
    if (deleteModal) {
        deleteModal.addEventListener("click", (e) => {
            if (e.target === deleteModal) closeDeleteModal();
        });
    }
    
    // File upload events
    imageUpload.addEventListener("change", handleImageUpload);
    removeImageBtn.addEventListener("click", clearImageAttachment);
    
    // Auto-grow textarea
    chatInput.addEventListener("input", autoGrowTextarea);

    // Stop button event
    stopButton.addEventListener("click", stopPipeline);

    // Feedback form submission
    feedbackForm.addEventListener("submit", handleFeedbackSubmit);

    // Global keyboard shortcuts (Cmd/Ctrl+K, Escape, Modal Tab Focus Trap)
    document.addEventListener("keydown", (e) => {
        if (e.key === "Tab" && activeModalEl && activeModalEl.style.display === "flex") {
            const focusables = getFocusableElements(activeModalEl);
            if (focusables.length > 0) {
                const first = focusables[0];
                const last = focusables[focusables.length - 1];
                if (e.shiftKey) {
                    if (document.activeElement === first || !activeModalEl.contains(document.activeElement)) {
                        e.preventDefault();
                        last.focus();
                    }
                } else if (document.activeElement === last || !activeModalEl.contains(document.activeElement)) {
                    e.preventDefault();
                    first.focus();
                }
            }
            return;
        }
        if (e.key === "Escape") {
            if (activeModalEl === feedbackModal) {
                closeFeedbackModal();
                return;
            }
            if (activeModalEl === deleteModal) {
                closeDeleteModal();
                return;
            }
            closeFeedbackModal();
            closeDeleteModal();
            closeMobileSidebar();
            if (dropzoneOverlay) dropzoneOverlay.classList.remove("active");
        }
        if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "k") {
            if (e.repeat) return;
            const modalOpen = Boolean(activeModalEl && activeModalEl.style.display === "flex");
            if (modalOpen) return;
            e.preventDefault();
            startNewSession();
        }
    });

    // Setup Drag and Drop across the viewport
    setupDragAndDrop();

    // CSP-safe delegated click handler (replaces all inline click attributes)
    document.addEventListener("click", (e) => {
        const el = e.target.closest("[data-action]");
        if (!el) return;
        const action = el.dataset.action;
        if (action === "use-suggestion") {
            const text = el.dataset.suggestion || "";
            if (text) useSuggestion(text);
        } else if (action === "trigger-upload") {
            if (isProcessing) {
                showToast("Wait for current analysis to finish before uploading an image", "warning");
                return;
            }
            const uploadEl = document.getElementById("image-upload");
            if (uploadEl) uploadEl.click();
        } else if (action === "close-feedback-modal") {
            closeFeedbackModal();
        } else if (action === "close-delete-modal") {
            closeDeleteModal();
        } else if (action === "export-result") {
            const id = Number(el.dataset.msgId);
            if (Number.isInteger(id) && id > 0) exportResult(id);
        } else if (action === "copy-summary") {
            copyAssistantSummary(el);
        } else if (action === "vote-feedback") {
            const id = Number(el.dataset.msgId);
            const vote = el.dataset.vote === "negative" ? "negative" : "positive";
            if (Number.isInteger(id) && id > 0) voteFeedback(id, vote);
        } else if (action === "open-feedback-modal") {
            const id = Number(el.dataset.msgId);
            if (Number.isInteger(id) && id > 0) openFeedbackModal(id);
        }
    });
});


// ── Modal Focus Trap & Restoration Helpers ───────────────────────────────────
function getFocusableElements(container) {
    if (!container) return [];
    const selector = 'button:not([disabled]), [href], input:not([disabled]):not([type="hidden"]), select:not([disabled]), textarea:not([disabled]), [tabindex]:not([tabindex="-1"])';
    return Array.from(container.querySelectorAll(selector)).filter((el) => {
        const style = window.getComputedStyle(el);
        return style.display !== "none" && style.visibility !== "hidden";
    });
}

function openModal(modalEl, initialFocusEl = null) {
    if (!modalEl) return;
    if (!activeModalEl) {
        lastFocusedBeforeModal = document.activeElement instanceof HTMLElement ? document.activeElement : null;
    }
    activeModalEl = modalEl;
    modalEl.style.display = "flex";
    if (appContainer) appContainer.inert = true;
    const focusables = getFocusableElements(modalEl);
    const target = initialFocusEl || focusables[0];
    if (target && typeof target.focus === "function") {
        requestAnimationFrame(() => target.focus());
    }
}

function closeModal(modalEl) {
    if (!modalEl) return;
    const wasVisible = modalEl.style.display !== "none";
    modalEl.style.display = "none";
    if (activeModalEl === modalEl) {
        activeModalEl = null;
        if (appContainer) appContainer.inert = false;
        if (wasVisible && lastFocusedBeforeModal && lastFocusedBeforeModal.isConnected) {
            try { lastFocusedBeforeModal.focus(); } catch { /* ignore */ }
        }
        lastFocusedBeforeModal = null;
    }
}


// ── Theme Management ─────────────────────────────────────────────────────────
function initTheme() {
    const saved = safeStorageGet("theme", null);
    let resolved;
    if (saved === "dark" || saved === "light") {
        resolved = saved;
    } else {
        const currentAttr = document.documentElement.getAttribute("data-theme");
        resolved = currentAttr === "dark" || currentAttr === "light"
            ? currentAttr
            : (window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light");
    }
    document.documentElement.setAttribute("data-theme", resolved);
    updateThemeUI(resolved);
}

function toggleTheme() {
    const currentTheme = document.documentElement.getAttribute("data-theme");
    const newTheme = currentTheme === "dark" ? "light" : "dark";
    document.documentElement.setAttribute("data-theme", newTheme);
    safeStorageSet("theme", newTheme);
    updateThemeUI(newTheme);
}

function updateThemeUI(theme) {
    const themeText = themeToggle.querySelector(".theme-text");
    if (themeText) {
        themeText.textContent = theme === "dark" ? "Dark Mode" : "Light Mode";
    }
    if (themeToggle) {
        themeToggle.setAttribute("aria-pressed", String(theme === "dark"));
    }
}


// ── Textarea Auto-Grow ──────────────────────────────────────────────────────
function autoGrowTextarea() {
    chatInput.style.height = "auto";
    chatInput.style.height = Math.min(chatInput.scrollHeight, 180) + "px";
}


// ── Session Management ───────────────────────────────────────────────────────
async function loadSessions() {
    const mySeq = ++latestSessionsSeq;
    try {
        const resp = await fetch("/api/sessions");
        if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
        const data = await resp.json();
        const list = data.sessions || [];
        list.forEach(s => {
            if (s && s.id && s.title) sessionTitleMap.set(s.id, s.title);
        });
        // Discard stale response if a newer loadSessions() or active search started after us
        if (mySeq !== latestSessionsSeq) return list;
        if (searchInput && searchInput.value.trim()) return list;
        renderSessionsList(list);
        return list;
    } catch (e) {
        if (mySeq === latestSessionsSeq) {
            showToast("Error loading investigations history", "error");
        }
        return null;
    }
}

function renderSessionsList(sessions) {
    sessionsList.innerHTML = "";
    pinnedSessionsList.innerHTML = "";

    const pinnedIds = getPinnedSessions();
    let hasPinned = false;

    if (!sessions || sessions.length === 0) {
        sessionsList.innerHTML = `<li class="session-item" style="color:var(--text-tertiary); font-size:0.8rem; justify-content:center;">No previous sessions</li>`;
        pinnedSection.style.display = "none";
        return;
    }

    sessions.forEach(session => {
        if (session && session.id && session.title) {
            sessionTitleMap.set(session.id, session.title);
        }
        const isPinned = pinnedIds.includes(session.id);
        const li = createSessionDOM(session, isPinned);

        if (isPinned) {
            pinnedSessionsList.appendChild(li);
            hasPinned = true;
        } else {
            sessionsList.appendChild(li);
        }
    });

    // Toggle pinned section visibility
    pinnedSection.style.display = hasPinned ? "block" : "none";
}

function createSessionDOM(session, isPinned) {
    // Reconcile local activeRuns strictly against backend session.is_active (prevents stale UI deadlock)
    if (session.is_active) {
        if (!activeRuns.has(session.id)) {
            activeRuns.set(session.id, {
                step: 1,
                total: 6,
                step_title: "Running in background...",
                message: "🔄 Verification in progress...",
                stopping: false,
            });
        }
    } else if (activeRuns.has(session.id) && !pendingSubmissions.has(session.id)) {
        activeRuns.delete(session.id);
        if (session.id === currentSessionId && isProcessing) {
            setProcessing(false);
        }
    }
    const running = isSessionRunning(session.id);
    const li = document.createElement("li");
    li.className = `session-item ${session.id === currentSessionId ? 'active' : ''} ${isPinned ? 'pinned' : ''} ${running ? 'running' : ''}`;
    li.dataset.id = session.id;
    li.dataset.title = session.title;
    li.innerHTML = `
        <div class="session-info" role="button" tabindex="0" style="display:flex; align-items:center; gap:8px; flex:1; overflow:hidden;">
            <i class="${isPinned ? 'fa-solid fa-thumbtack session-icon pinned-icon' : 'fa-regular fa-message session-icon'}" aria-hidden="true" style="font-size:0.82rem; color:${isPinned ? 'var(--v-mixed)' : 'var(--text-tertiary)'};"></i>
            <span class="session-title-text">${escapeHTML(session.title)}</span>
        </div>
        ${running ? `<span class="session-running-badge" title="Verification running in background"><i class="fa-solid fa-spinner fa-spin" aria-hidden="true"></i></span>` : ""}
        <div class="session-actions">
            <button type="button" class="btn-session-action btn-pin-session" title="${isPinned ? 'Unpin chat' : 'Pin chat'}" aria-label="${isPinned ? 'Unpin chat' : 'Pin chat'}">
                <i class="fa-solid fa-thumbtack${isPinned ? '' : ' fa-rotate-90'}" aria-hidden="true"></i>
            </button>
            <button type="button" class="btn-session-action btn-delete-session delete" title="Delete chat" aria-label="Delete chat">
                <i class="fa-regular fa-trash-can" aria-hidden="true"></i>
            </button>
        </div>
    `;

    // Click or keyboard activate to switch session immediately (also closes mobile drawer if already active)
    const activateSession = () => {
        if (session.id !== currentSessionId) {
            switchSession(session.id);
        } else {
            sidebar.classList.remove("open");
            const bd = document.getElementById("sidebar-backdrop");
            if (bd) bd.classList.remove("active");
        }
    };
    const infoEl = li.querySelector(".session-info");
    infoEl.addEventListener("click", activateSession);
    infoEl.addEventListener("keydown", (e) => {
        if (e.key === "Enter" || e.key === " ") {
            e.preventDefault();
            activateSession();
        }
    });

    // Pin/Unpin session
    li.querySelector(".btn-pin-session").addEventListener("click", (e) => {
        e.stopPropagation();
        togglePinSession(session.id);
    });

    // Click delete session
    li.querySelector(".btn-delete-session").addEventListener("click", (e) => {
        e.stopPropagation();
        openDeleteModal(session.id);
    });

    return li;
}

// ── Pin Management ───────────────────────────────────────────────────────────
function getPinnedSessions() {
    try {
        const parsed = JSON.parse(safeStorageGet("pinnedSessions", "[]") || "[]");
        return Array.isArray(parsed) ? parsed : [];
    } catch {
        return [];
    }
}

function togglePinSession(sessionId) {
    let pinned = getPinnedSessions();
    if (pinned.includes(sessionId)) {
        pinned = pinned.filter(id => id !== sessionId);
        showToast("Session unpinned", "info");
    } else {
        pinned.push(sessionId);
        showToast("Session pinned", "success");
    }
    safeStorageSet("pinnedSessions", JSON.stringify(pinned));
    const activeQuery = searchInput ? searchInput.value.trim() : "";
    if (activeQuery) {
        runSessionSearch(activeQuery);
    } else {
        loadSessions();
    }
}


async function startNewSession() {
    if (isCreatingSession) return;
    isCreatingSession = true;
    try {
        if (searchDebounceTimer) {
            clearTimeout(searchDebounceTimer);
            searchDebounceTimer = null;
        }
        if (searchAbortController) {
            searchAbortController.abort();
            searchAbortController = null;
        }
        if (searchInput && searchInput.value) searchInput.value = "";
        const resp = await fetch("/api/sessions", { method: "POST" });
        if (!resp.ok) {
            let errDetail = `Failed to create session (HTTP ${resp.status})`;
            try {
                const errJson = await resp.json();
                errDetail = formatApiErrorDetail(errJson.detail, errDetail);
            } catch { /* non-JSON */ }
            throw new Error(errDetail);
        }
        const session = await resp.json();
        if (session && session.id) {
            sessionTitleMap.set(session.id, session.title || "New Chat");
        }
        cacheSessionMessages(session.id, []);
        await loadSessions();
        await switchSession(session.id);
        chatInput.focus();
    } catch (e) {
        showToast(e.message || "Failed to create new investigation", "error");
        // Fallback: close idle previous socket, clear active highlight, render clean landing state
        if (currentSessionId && !isSessionRunning(currentSessionId)) {
            closeSessionSocket(currentSessionId);
        }
        currentSessionId = null;
        [...sessionsList.children, ...pinnedSessionsList.children].forEach(li => li.classList.remove("active"));
        currentChatTitle.textContent = "New Chat";
        messagesWindow.innerHTML = "";
        renderLandingState();
        clearImageAttachment();
        setProcessing(false);
        chatInput.focus();
    } finally {
        isCreatingSession = false;
    }
}

async function switchSession(sessionId) {
    if (!sessionId) return;
    const prevSessionId = currentSessionId;
    const mySeq = ++latestSwitchSeq;
    currentSessionId = sessionId;

    // Close previous session's socket ONLY if it is idle (keep running background chats alive!)
    if (prevSessionId && prevSessionId !== sessionId && !isSessionRunning(prevSessionId)) {
        closeSessionSocket(prevSessionId);
    }

    // Highlight active session in sidebar and update chat header title (with title-map fallback)
    const allItems = [...sessionsList.children, ...pinnedSessionsList.children];
    let matchedTitle = null;
    allItems.forEach(li => {
        if (li.dataset.id === sessionId) {
            li.classList.add("active");
            matchedTitle = li.dataset.title;
        } else {
            li.classList.remove("active");
        }
    });
    currentChatTitle.textContent = matchedTitle || sessionTitleMap.get(sessionId) || "New Chat";

    // Close sidebar on mobile
    sidebar.classList.remove("open");
    if (window.innerWidth <= 900) {
        sidebar.inert = true;
        sidebarToggle.setAttribute("aria-expanded", "false");
    }
    const bd = document.getElementById("sidebar-backdrop");
    if (bd) bd.classList.remove("active");
    clearImageAttachment();

    // Sync processing / progress bar UI strictly to the target session's state
    const runState = activeRuns.get(sessionId);
    if (runState) {
        setProcessing(true);
        updateProgressUI(runState);
        if (runState.stopping && stopButton) {
            stopButton.disabled = true;
            stopButton.innerHTML = `<i class="fa-solid fa-spinner fa-spin"></i> Stopping...`;
        }
    } else {
        setProcessing(false);
    }

    // Instant zero-lag render from client cache if available (avoids blank flash & layout jank)
    const cachedMsgs = sessionMessagesCache.get(sessionId);
    if (cachedMsgs !== undefined) {
        if (cachedMsgs.length > 0) {
            renderChatHistory(cachedMsgs, true);
        } else {
            renderLandingState();
        }
    } else {
        messagesWindow.innerHTML = "";
    }

    // Ensure live WebSocket is connected for the active session
    connectWebSocket(sessionId);

    // Fetch authoritative messages from backend (guarded by per-session mutation epoch)
    const startEpoch = sessionMutationEpoch.get(sessionId) || 0;
    try {
        const resp = await fetch(`/api/sessions/${encodeURIComponent(sessionId)}/messages`);
        if (!resp.ok) throw new Error(`Failed to load session (HTTP ${resp.status})`);
        const data = await resp.json();
        const msgs = data.messages || [];

        // Reconcile stale background run state against authoritative backend is_active flag (prevents deadlock)
        if (data.is_active === false && activeRuns.has(sessionId) && !pendingSubmissions.has(sessionId)) {
            activeRuns.delete(sessionId);
            updateSidebarRunningIndicators();
            if (currentSessionId === sessionId) {
                setProcessing(false);
            }
        }

        // If user submitted a new message while GET /messages was in flight, prepend historical
        // messages above the newly rendered local bubble instead of discarding history!
        if ((sessionMutationEpoch.get(sessionId) || 0) !== startEpoch) {
            const pending = pendingSubmissions.get(sessionId);
            if (
                pending &&
                mySeq === latestSwitchSeq &&
                currentSessionId === sessionId &&
                msgs.length > 0 &&
                pending.userRow &&
                pending.userRow.isConnected &&
                messagesWindow.querySelectorAll(".message-row").length <= 1
            ) {
                const frag = document.createDocumentFragment();
                msgs.forEach(msg => {
                    if (msg.role === "user") {
                        const uText = msg.content_text || msg.text || (msg.claims && msg.claims[0] ? msg.claims[0].claim : "") || (msg.claims_json && msg.claims_json[0] ? msg.claims_json[0].claim : "") || "";
                        appendUserBubble(uText, msg.image_path, msg.url, frag);
                    } else if (msg.role === "assistant") {
                        appendAssistantBubble(msg, frag);
                    }
                });
                messagesWindow.insertBefore(frag, pending.userRow);
                scrollToBottom();
            }
            return;
        }
        cacheSessionMessages(sessionId, msgs);

        // Drop stale response if user already switched to another session
        if (mySeq !== latestSwitchSeq || currentSessionId !== sessionId) return;

        // Skip redundant DOM rebuild if cached render already matches message count & latest id
        const sameAsCache =
            cachedMsgs !== undefined &&
            cachedMsgs.length === msgs.length &&
            (msgs.length === 0 || (cachedMsgs[cachedMsgs.length - 1]?.id === msgs[msgs.length - 1]?.id));

        if (!sameAsCache) {
            if (msgs.length > 0) {
                renderChatHistory(msgs, true);
            } else {
                renderLandingState();
            }
        }
    } catch (e) {
        if (mySeq !== latestSwitchSeq) return;
        if (cachedMsgs === undefined) {
            showToast("Error loading investigation messages", "error");
            renderLandingState();
        }
    }
}


// ── Search Sessions (Debounced + AbortController) ────────────────────────────
function runSessionSearch(query) {
    if (searchAbortController) {
        searchAbortController.abort();
        searchAbortController = null;
    }
    if (!query) {
        loadSessions();
        return;
    }
    // Invalidate any in-flight loadSessions() so it cannot overwrite search results
    latestSessionsSeq++;
    const controller = new AbortController();
    searchAbortController = controller;
    fetch(`/api/sessions/search?q=${encodeURIComponent(query)}`, { signal: controller.signal })
        .then(resp => {
            if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
            return resp.json();
        })
        .then(data => {
            if (searchAbortController === controller) {
                renderSessionsList(data.sessions || []);
            }
        })
        .catch(err => {
            if (err && err.name === "AbortError") return;
            showToast("Search failed", "error");
        });
}

function handleSearch(e) {
    const query = e.target.value.trim();
    if (searchDebounceTimer) clearTimeout(searchDebounceTimer);
    searchDebounceTimer = setTimeout(() => runSessionSearch(query), 200);
}


// ── Chat Rendering ───────────────────────────────────────────────────────────
const LANDING_STATE_HTML = `
    <div class="chat-landing" id="chat-landing">
        <div class="landing-icon">
            <i class="fa-solid fa-shield-halved" aria-hidden="true"></i>
        </div>
        <h1>Hybrid Fact-Checking & Deep News Analysis</h1>
        <p>Cross-examine viral news, scientific claims, and suspicious images instantly with dual-engine consensus grounding.</p>
        <div class="suggestions-grid">
            <button type="button" class="suggestion-card" data-action="use-suggestion" data-suggestion="NASA confirmed a new asteroid heading towards Earth tomorrow">
                <span class="suggestion-title"><i class="fa-solid fa-meteor" style="color: #f43f5e;" aria-hidden="true"></i> Sensational Claim</span>
                <span class="suggestion-desc">"NASA confirmed a new asteroid heading towards Earth tomorrow"</span>
            </button>
            <button type="button" class="suggestion-card" data-action="use-suggestion" data-suggestion="https://www.reuters.com/science/">
                <span class="suggestion-title"><i class="fa-solid fa-link" style="color: #6366f1;" aria-hidden="true"></i> News Portal Link</span>
                <span class="suggestion-desc">Verify claims and factual consistency from a web article</span>
            </button>
            <button type="button" class="suggestion-card" data-action="use-suggestion" data-suggestion="COVID-19 vaccines have microchips inside them">
                <span class="suggestion-title"><i class="fa-solid fa-dna" style="color: #10b981;" aria-hidden="true"></i> Medical / Science Claim</span>
                <span class="suggestion-desc">"COVID-19 vaccines have microchips inside them"</span>
            </button>
            <button type="button" class="suggestion-card" data-action="trigger-upload">
                <span class="suggestion-title"><i class="fa-solid fa-image" style="color: #38bdf8;" aria-hidden="true"></i> Screenshot / Visual OCR</span>
                <span class="suggestion-desc">Upload a viral screenshot or photo for Vision Forensics</span>
            </button>
        </div>
    </div>
`;

function renderLandingState() {
    messagesWindow.innerHTML = LANDING_STATE_HTML;
}

function useSuggestion(text) {
    chatInput.value = text;
    autoGrowTextarea();
    chatInput.focus();
}

function renderChatHistory(messages, instant = false) {
    messagesWindow.classList.toggle("instant-render", instant);
    const frag = document.createDocumentFragment();
    messages.forEach(msg => {
        if (msg.role === "user") {
            const userText = msg.content_text || msg.text || (msg.claims && msg.claims[0] ? msg.claims[0].claim : "") || (msg.claims_json && msg.claims_json[0] ? msg.claims_json[0].claim : "") || "";
            appendUserBubble(userText, msg.image_path, msg.url, frag);
        } else if (msg.role === "assistant") {
            appendAssistantBubble(msg, frag);
        }
    });
    messagesWindow.replaceChildren(frag);
    scrollToBottom();
    if (instant) {
        requestAnimationFrame(() => messagesWindow.classList.remove("instant-render"));
    }
}

function appendUserBubble(text, imagePath, url, targetContainer = messagesWindow) {
    // Remove landing screen if exists
    if (targetContainer === messagesWindow) {
        const landing = document.getElementById("chat-landing");
        if (landing) landing.remove();
    }

    const row = document.createElement("div");
    row.className = "message-row user";

    let imgTag = "";
    const safeImagePath = sanitizeUploadPath(imagePath);
    if (safeImagePath) {
        imgTag = `<img src="${escapeHTML(safeImagePath)}" class="user-attachment-thumb" alt="Uploaded Attachment">`;
    }

    let urlTag = "";
    const safeUrl = sanitizeHttpUrl(url);
    if (safeUrl) {
        urlTag = `<div class="user-url-badge"><i class="fa-solid fa-link"></i> <a href="${escapeHTML(safeUrl)}" target="_blank" rel="noopener noreferrer" style="color:inherit; text-decoration: underline;">${escapeHTML(safeUrl)}</a></div>`;
    }

    let cleanText = "";
    if (typeof text === "string") {
        cleanText = text.trim();
    } else if (text !== null && text !== undefined) {
        cleanText = String(text).trim();
    }

    let textBubbleTag = "";
    if (cleanText) {
        textBubbleTag = `
            <div class="message-bubble">
                <div class="message-text">${escapeHTML(cleanText)}</div>
            </div>
        `;
    } else if (!safeImagePath && !safeUrl) {
        textBubbleTag = `
            <div class="message-bubble">
                <div class="message-text">Verification query</div>
            </div>
        `;
    }

    // Render ChatGPT-style action bar (Copy, Retry, Edit — only render Edit when cleanText exists)
    let actionsTag = "";
    if (cleanText || safeImagePath || safeUrl) {
        const editBtnTag = cleanText
            ? `<button type="button" class="user-action-btn btn-edit-prompt" title="Edit prompt" aria-label="Edit prompt"><i class="fa-solid fa-pen"></i></button>`
            : "";
        actionsTag = `
            <div class="user-bubble-actions">
                <button type="button" class="user-action-btn btn-copy-prompt" title="Copy prompt" aria-label="Copy prompt">
                    <i class="fa-regular fa-copy"></i>
                </button>
                <button type="button" class="user-action-btn btn-retry-prompt" title="Retry verification" aria-label="Retry verification">
                    <i class="fa-solid fa-rotate-right"></i>
                </button>
                ${editBtnTag}
            </div>
        `;
    }

    row.innerHTML = `
        <div class="user-bubble-wrapper">
            ${imgTag}
            ${textBubbleTag}
            ${urlTag}
            ${actionsTag}
        </div>
    `;

    setupUserBubbleEvents(row, cleanText, imagePath, safeUrl);

    targetContainer.appendChild(row);
    if (targetContainer === messagesWindow) {
        scrollToBottom();
    }
}

// ── User Bubble Action Handlers (Copy, Retry, Edit) ──────────────────────────
function setupUserBubbleEvents(row, promptText, imagePath, url) {
    const copyBtn = row.querySelector(".btn-copy-prompt");
    const retryBtn = row.querySelector(".btn-retry-prompt");
    const editBtn = row.querySelector(".btn-edit-prompt");
    const messageBubble = row.querySelector(".message-bubble");
    const actionsBar = row.querySelector(".user-bubble-actions");

    // 1. Copy Prompt (falls back to URL on URL-only bubbles)
    if (copyBtn) {
        copyBtn.addEventListener("click", () => {
            copyTextToClipboard(promptText || url || "", copyBtn, "Prompt copied to clipboard!");
        });
    }

    // 2. Retry Prompt (routes through guarded socket submission without wiping current draft)
    if (retryBtn) {
        retryBtn.addEventListener("click", () => {
            if (isProcessing) {
                showToast("Please wait for current analysis to complete", "warning");
                return;
            }
            const icon = retryBtn.querySelector("i");
            if (icon) icon.classList.add("fa-spin");
            showToast("Retrying verification pipeline...", "info");
            ensureSocketAndSubmit(promptText, imagePath, url, false);
        });
    }

    // 3. Edit Prompt (ChatGPT style inline edit)
    if (editBtn && messageBubble) {
        editBtn.addEventListener("click", () => {
            if (isProcessing) {
                showToast("Please wait for current analysis to complete", "warning");
                return;
            }

            if (row.querySelector(".user-inline-edit-box")) return;

            messageBubble.style.display = "none";
            if (actionsBar) actionsBar.style.display = "none";

            const editBox = document.createElement("div");
            editBox.className = "user-inline-edit-box";
            editBox.innerHTML = `
                <textarea class="user-inline-textarea" rows="2" placeholder="Edit your claim or question...">${escapeHTML(promptText)}</textarea>
                <div class="user-inline-buttons">
                    <button type="button" class="btn-inline-cancel">Cancel</button>
                    <button type="button" class="btn-inline-submit"><i class="fa-solid fa-paper-plane"></i> Send</button>
                </div>
            `;

            messageBubble.after(editBox);

            const textarea = editBox.querySelector(".user-inline-textarea");
            const cancelBtn = editBox.querySelector(".btn-inline-cancel");
            const submitBtn = editBox.querySelector(".btn-inline-submit");

            textarea.focus();
            textarea.setSelectionRange(textarea.value.length, textarea.value.length);
            textarea.style.height = "auto";
            textarea.style.height = Math.min(textarea.scrollHeight, 180) + "px";

            textarea.addEventListener("input", () => {
                textarea.style.height = "auto";
                textarea.style.height = Math.min(textarea.scrollHeight, 180) + "px";
            });

            const closeEditMode = () => {
                editBox.remove();
                messageBubble.style.display = "";
                if (actionsBar) actionsBar.style.display = "";
            };

            cancelBtn.addEventListener("click", closeEditMode);

            const submitEdit = () => {
                if (isProcessing) {
                    showToast("Wait for the active verification to finish before sending your edited claim", "warning");
                    return;
                }
                const newText = textarea.value.trim();
                if (!newText && !imagePath) {
                    showToast("Please enter text or attach an image", "warning");
                    return;
                }
                closeEditMode();
                // Re-detect URL from edited text rather than sending stale previous URL
                const editedUrl = detectURL(newText);
                ensureSocketAndSubmit(newText, imagePath, editedUrl, false);
            };

            submitBtn.addEventListener("click", submitEdit);

            textarea.addEventListener("keydown", (e) => {
                if (e.isComposing || e.keyCode === 229) return;
                if (e.key === "Enter" && !e.shiftKey) {
                    e.preventDefault();
                    submitEdit();
                } else if (e.key === "Escape") {
                    e.preventDefault();
                    closeEditMode();
                }
            });
        });
    }
}

// ── Clipboard Utilities ──────────────────────────────────────────────────────
function copyTextToClipboard(text, btn, toastMsg = "Copied to clipboard!") {
    if (!text) {
        showToast("Nothing to copy", "info");
        return;
    }
    const onSuccess = () => {
        if (btn) {
            if (!btn.dataset.origHtml) {
                btn.dataset.origHtml = btn.innerHTML;
            }
            if (btn._copyResetTimer) {
                clearTimeout(btn._copyResetTimer);
            }
            btn.innerHTML = `<i class="fa-solid fa-check" style="color:var(--v-real);"></i>`;
            btn.classList.add("copied");
            btn._copyResetTimer = setTimeout(() => {
                btn.innerHTML = btn.dataset.origHtml;
                btn.classList.remove("copied");
                btn._copyResetTimer = null;
            }, 1800);
        }
        showToast(toastMsg, "success");
    };

    if (navigator.clipboard && navigator.clipboard.writeText) {
        navigator.clipboard.writeText(text).then(onSuccess).catch(() => {
            fallbackCopy(text, onSuccess);
        });
    } else {
        fallbackCopy(text, onSuccess);
    }
}

function fallbackCopy(text, callback) {
    const ta = document.createElement("textarea");
    ta.value = text;
    ta.style.position = "fixed";
    ta.style.top = "0";
    ta.style.left = "0";
    ta.style.opacity = "0";
    document.body.appendChild(ta);
    ta.focus();
    ta.select();
    try {
        document.execCommand("copy");
        if (callback) callback();
    } catch (e) {
        showToast("Unable to copy to clipboard", "error");
    }
    ta.remove();
}

function copyAssistantSummary(btn) {
    const row = btn.closest(".message-row.assistant");
    if (!row) return;
    const body = row.querySelector(".ai-overview-body");
    const textToCopy = body ? body.innerText.trim() : "";
    copyTextToClipboard(textToCopy, btn, "Summary copied to clipboard!");
}

function appendAssistantBubble(msg, targetContainer = messagesWindow) {
    const row = document.createElement("div");
    row.className = "message-row assistant";

    // Handle cancelled message style
    if (msg.cancelled) {
        row.innerHTML = `
            <div class="assistant-avatar" title="FNDS AI Verifier">
                <i class="fa-solid fa-shield-halved"></i>
            </div>
            <div class="assistant-bubble-wrapper">
                <div class="message-bubble bg-cancelled">
                    <div class="message-text" style="color:var(--v-fake);"><i class="fa-solid fa-stop-circle"></i> <em>Investigation stopped by user</em></div>
                </div>
            </div>
        `;
        targetContainer.appendChild(row);
        if (targetContainer === messagesWindow) scrollToBottom();
        return;
    }

    // Verdict color & symbol configuration (strict enum allowlist prevents class/HTML injection)
    const allowedVerdicts = new Set(["REAL", "FAKE", "MIXED", "UNVERIFIED"]);
    const rawVerdict = String(msg.verdict || "UNVERIFIED").toUpperCase();
    const verdict = allowedVerdicts.has(rawVerdict) ? rawVerdict : "UNVERIFIED";
    const confidencePct = (msg.confidence !== null && msg.confidence !== undefined && Number.isFinite(Number(msg.confidence)))
        ? Math.round(Number(msg.confidence) * 100)
        : null;
    const confidenceText = confidencePct !== null ? `${confidencePct}%` : "N/A";
    
    // Circular SVG dial values (radius 24, circumference 2 * PI * 24 ≈ 150.8)
    const radius = 24;
    const circumference = 2 * Math.PI * radius;
    const strokeOffset = confidencePct !== null ? circumference - (circumference * (confidencePct / 100)) : circumference;

    // Verdict Icons
    const icons = { REAL: "circle-check", FAKE: "circle-xmark", MIXED: "circle-exclamation", UNVERIFIED: "circle-question" };
    const icon = icons[verdict] || "circle-question";

    // Format text and highlights safely (only wrap text segments outside HTML tags)
    let rawConclusion = msg.conclusion || "";
    let bodyText = escapeHTML(rawConclusion);

    // Convert **bold**, \*\*bold\*\*, ***bold-italic*** safely on single lines without eating interior '*'
    bodyText = bodyText.replace(/(?:\\?\*){2,3}([^\n]+?)(?:\\?\*){2,3}/g, (match, p1) => {
        const cleaned = p1.replace(/^(?:\\|\*)+|(?:\\|\*)+$/g, '').trim();
        return cleaned ? `<strong class="highlight-sweep">${cleaned}</strong>` : match;
    });

    let highlights = msg.highlights || msg.highlights_json || [];
    if (typeof highlights === "string") {
        try { highlights = JSON.parse(highlights); } catch { highlights = []; }
    }
    if (Array.isArray(highlights) && highlights.length > 0) {
        // Single-pass longest-first regex avoids nested spans & matches entity-escaped phrases intact
        const uniqueEscaped = [...new Set(
            highlights
                .filter(w => typeof w === "string" && w.trim())
                .map(w => escapeHTML(w.trim()))
        )].sort((a, b) => b.length - a.length);

        if (uniqueEscaped.length > 0) {
            const pattern = uniqueEscaped.map(escapeRegExp).join("|");
            const combinedRegex = new RegExp(`(?<![\\p{L}\\p{N}_])(${pattern})(?![\\p{L}\\p{N}_])`, 'giu');
            bodyText = bodyText.split(/(<[^>]+>)/g).map(seg => {
                if (!seg || (seg.startsWith("<") && seg.endsWith(">"))) return seg;
                return seg.replace(combinedRegex, `<span class="sensational-word" title="Sensationalist phrasing detected">$1</span>`);
            }).join("");
        }
    }

    // Build per-claim verdict table
    let tableHtml = "";
    let claims = msg.claims || msg.claims_json || [];
    if (typeof claims === "string") {
        try { claims = JSON.parse(claims); } catch { claims = []; }
    }
    if (!Array.isArray(claims)) claims = [];
    claims = claims.filter(c => c && typeof c === "object");
    if (claims.length > 0) {
        let rows = "";
        claims.forEach((c, idx) => {
            const rawCv = String(c.verdict || "UNVERIFIED").toUpperCase();
            const safeCv = allowedVerdicts.has(rawCv) ? rawCv : "UNVERIFIED";
            const chipClass = safeCv.toLowerCase();
            const iconClass = icons[safeCv] || "circle-question";
            const rowConf = (c.confidence !== null && c.confidence !== undefined && Number.isFinite(Number(c.confidence)))
                ? `${Math.round(Number(c.confidence) * 100)}%`
                : "N/A";
            const flag = c.flag || "";

            // Search vs ML breakdown (escaped + 0%-safe)
            const searchStance = escapeHTML(c.search_stance || "—");
            const searchEvidence = escapeHTML(c.search_evidence_level || "—");
            const searchConf = (c.search_confidence !== null && c.search_confidence !== undefined && Number.isFinite(Number(c.search_confidence)))
                ? `${Math.round(Number(c.search_confidence) * 100)}%`
                : "—";
            const mlLabel = escapeHTML(c.ml_label || "—");
            const mlConf = (c.ml_confidence !== null && c.ml_confidence !== undefined && Number.isFinite(Number(c.ml_confidence)))
                ? `${Math.round(Number(c.ml_confidence) * 100)}%`
                : "—";
            const fusionCase = c.fusion_case ? escapeHTML(`Case ${c.fusion_case}`) : "";

            // Style features & guardrail badges
            const features = c.features || {};
            let styleBadges = "";
            if (features.caps_flag || features.caps_ratio_flag) styleBadges += `<span class="style-badge caps">🔠 High Caps</span>`;
            if (features.exclamation_flag) styleBadges += `<span class="style-badge excl">❗ ${escapeHTML(features.exclamation_count ?? "3+")} Exclamations</span>`;
            if (features.clickbait_matches && features.clickbait_matches.length > 0) {
                styleBadges += `<span class="style-badge clickbait">🎣 Clickbait Detected</span>`;
            }
            if (c.style_discounted) {
                styleBadges += `<span class="style-badge discounted" title="Uncorroborated sensational wording discounted by guardrail">🛡️ Style-Discounted</span>`;
            }
            const aiKnowledgeBadge = c.evidence_origin === "ai_knowledge"
                ? `<span class="cred-badge ai-knowledge" title="No live web sources retrieved; assessed via AI parametric knowledge"><i class="fa-solid fa-brain" aria-hidden="true"></i> AI Knowledge Only</span>`
                : "";

            rows += `
                <tr>
                    <td style="font-weight:700; color:var(--text-tertiary);">${idx + 1}</td>
                    <td style="font-weight:500;">${escapeHTML(c.claim)}</td>
                    <td>
                        <span class="verdict-chip ${chipClass}">
                            <i class="fa-solid fa-${iconClass}" aria-hidden="true"></i> ${escapeHTML(safeCv)}
                        </span>
                    </td>
                    <td style="font-family:'Outfit',sans-serif; font-weight:700;">${rowConf}</td>
                </tr>
                <tr class="claim-detail-row">
                    <td colspan="4">
                        <div class="claim-detail">
                            ${flag ? `<span class="fusion-flag"><i class="fa-solid fa-code-fork" aria-hidden="true"></i> ${escapeHTML(flag)}</span>` : ""}
                            <div class="engine-breakdown">
                                <span class="engine-tag search" title="DuckDuckGo Grounding Consensus">
                                    <i class="fa-solid fa-magnifying-glass" aria-hidden="true"></i> Search: ${searchStance} · ${searchEvidence} · ${searchConf}
                                </span>
                                <span class="engine-tag ml" title="Calibrated Dual-Encoder ML (915M)">
                                    <i class="fa-solid fa-robot" aria-hidden="true"></i> Dual-Encoder ML: ${mlLabel} · ${mlConf}
                                </span>
                                ${fusionCase ? `<span class="engine-tag fusion-case">${fusionCase}</span>` : ""}
                                ${aiKnowledgeBadge}
                            </div>
                            ${styleBadges ? `<div class="style-badges">${styleBadges}</div>` : ""}
                        </div>
                    </td>
                </tr>
            `;
        });
        tableHtml = `
            <div class="verdict-table-container">
                <table class="verdict-table">
                    <thead>
                        <tr>
                            <th style="width: 36px">#</th>
                            <th>Extracted Claim</th>
                            <th style="width: 140px">Verdict</th>
                            <th style="width: 90px">Confidence</th>
                        </tr>
                    </thead>
                    <tbody>${rows}</tbody>
                </table>
            </div>
        `;
    }

    // Build clickable source links (strict http/https + escaped href + rel=noopener noreferrer)
    let sourcesHtml = "";
    let rawSources = msg.sources || msg.sources_json || [];
    if (typeof rawSources === "string") {
        try { rawSources = JSON.parse(rawSources); } catch { rawSources = []; }
    }
    if (!Array.isArray(rawSources) || rawSources.length === 0) {
        rawSources = [];
        claims.forEach(c => {
            if (c.sources && Array.isArray(c.sources)) {
                rawSources.push(...c.sources);
            }
        });
    }
    if (rawSources.length > 0) {
        let items = "";
        const seenUrls = new Set();
        let count = 0;
        const formatCredBadge = (tier) => {
            if (tier === "authoritative") {
                return `<span class="cred-badge authoritative" title="Authoritative news / fact-check / official domain">Authoritative</span>`;
            }
            if (tier === "mainstream") {
                return `<span class="cred-badge mainstream" title="Mainstream news outlet">Mainstream</span>`;
            }
            if (tier === "satire_or_low_credibility") {
                return `<span class="cred-badge low-credibility" title="Satire or low-credibility domain">Satire/Low Cred</span>`;
            }
            return "";
        };
        for (const src of rawSources) {
            if (!src || !src.url) continue;
            const safeSrcUrl = sanitizeHttpUrl(src.url);
            if (!safeSrcUrl || seenUrls.has(safeSrcUrl)) continue;
            seenUrls.add(safeSrcUrl);
            count++;
            const title = src.title || safeSrcUrl;
            let domain = "";
            try { domain = new URL(safeSrcUrl).hostname.replace(/^www\./, ''); } catch { domain = "Evidence"; }
            const credPill = formatCredBadge(src.credibility_tier);

            items += `
                <li>
                    <a href="${escapeHTML(safeSrcUrl)}" target="_blank" rel="noopener noreferrer" class="source-item-card" title="${escapeHTML(safeSrcUrl)}">
                        <i class="fa-solid fa-earth-americas source-icon" aria-hidden="true"></i>
                        <span class="source-link-text">${escapeHTML(title)}</span>
                        ${credPill}
                        <span class="badge" style="font-size:0.7rem;">${escapeHTML(domain)}</span>
                    </a>
                </li>
            `;
            if (count >= 6) break;
        }
        if (items) {
            sourcesHtml = `
                <div class="sources-panel">
                    <h4><i class="fa-solid fa-compass" aria-hidden="true"></i> Verified Evidence Grounding Sources</h4>
                    <ul class="sources-list">${items}</ul>
                </div>
            `;
        }
    } else if (claims.some(c => c.evidence_origin === "ai_knowledge")) {
        sourcesHtml = `
            <div class="ai-knowledge-notice" role="note">
                <i class="fa-solid fa-circle-info" aria-hidden="true"></i>
                <span><strong>No live web sources retrieved:</strong> External search returned zero readable pages for this claim. The search stance reflects AI world-knowledge fallback (capped at WEAK evidence) combined with the local ML ensemble.</span>
            </div>
        `;
    }

    // Visual Forensic Investigation (Qwen VL / Gemini Vision)
    let forensicHtml = "";
    let rawFa = msg.forensic_analysis || msg.forensic_json || (claims[0] && claims[0].forensic_analysis);
    if (typeof rawFa === "string") {
        try { rawFa = JSON.parse(rawFa); } catch { rawFa = null; }
    }
    const fa = rawFa;
    if (fa && typeof fa === "object" && !Array.isArray(fa) && (fa.verdict || fa.summary || (Array.isArray(fa.red_flags) && fa.red_flags.length > 0))) {
        const allowedForensic = new Set(["LIKELY_FAKE", "LIKELY_REAL", "SUSPICIOUS", "UNVERIFIABLE"]);
        const rawFv = String(fa.verdict || "UNVERIFIABLE").toUpperCase();
        const fVerdict = allowedForensic.has(rawFv) ? rawFv : "UNVERIFIABLE";
        const fConf = (fa.confidence !== null && fa.confidence !== undefined && Number.isFinite(Number(fa.confidence)))
            ? `${Math.round(Number(fa.confidence) * 100)}%`
            : "—";
        const fBadgeClass = fVerdict.toLowerCase().replace(/_/g, "-");

        let flagsHtml = "";
        if (Array.isArray(fa.red_flags) && fa.red_flags.length > 0) {
            flagsHtml = `<ul class="forensic-flags">${fa.red_flags.map(f => `<li><i class="fa-solid fa-triangle-exclamation"></i> ${escapeHTML(f)}</li>`).join("")}</ul>`;
        }

        let checksHtml = "";
        if (fa.watermark_check) checksHtml += `<div class="forensic-check"><strong>Watermark:</strong> ${escapeHTML(fa.watermark_check)}</div>`;
        if (fa.numerical_check) checksHtml += `<div class="forensic-check"><strong>Math Check:</strong> ${escapeHTML(fa.numerical_check)}</div>`;
        if (fa.summary) checksHtml += `<div class="forensic-summary">${escapeHTML(fa.summary)}</div>`;

        forensicHtml = `
            <div class="forensic-card">
                <div class="forensic-header">
                    <span class="forensic-title"><i class="fa-solid fa-microscope"></i> Visual Forensic Investigation</span>
                    <span class="forensic-badge ${fBadgeClass}">${escapeHTML(fVerdict)} (${fConf})</span>
                </div>
                ${flagsHtml}
                ${checksHtml}
            </div>
        `;
    }

    const rawMsgId = msg.id ?? msg.message_id;
    const safeMsgId = (rawMsgId !== null && rawMsgId !== undefined && Number.isInteger(Number(rawMsgId)) && Number(rawMsgId) > 0)
        ? Number(rawMsgId)
        : null;
    const existingVote = msg.user_feedback === "positive" || msg.user_feedback === "negative" ? msg.user_feedback : null;
    const voteDisabledAttr = existingVote ? " disabled" : "";
    const agreeActiveClass = existingVote === "positive" ? " active-positive" : "";
    const disagreeActiveClass = existingVote === "negative" ? " active-negative" : "";

    row.innerHTML = `
        <div class="assistant-avatar" title="FNDS AI Verifier">
            <i class="fa-solid fa-shield-halved"></i>
        </div>
        <div class="assistant-bubble-wrapper">
            <div class="message-bubble">
                <!-- Verdict Banner with Circular Confidence Dial -->
                <div class="verdict-banner verdict-${verdict}">
                    <div class="verdict-title">
                        <i class="fa-solid fa-${icon}"></i>
                        <span>VERDICT: ${verdict}</span>
                    </div>
                    <div class="confidence-gauge-wrapper">
                        <div class="confidence-label-box">
                            <span class="conf-label">Confidence</span>
                            <span class="conf-val">${confidenceText}</span>
                        </div>
                        <div class="confidence-dial" aria-hidden="true">
                            <svg width="58" height="58" viewBox="0 0 58 58">
                                <circle class="dial-circle-bg" cx="29" cy="29" r="${radius}"></circle>
                                <circle class="dial-circle-fill" cx="29" cy="29" r="${radius}"
                                    stroke-dasharray="${circumference}"
                                    stroke-dashoffset="${strokeOffset}">
                                </circle>
                            </svg>
                            <div class="confidence-dial-text">${confidenceText}</div>
                        </div>
                    </div>
                </div>

                <!-- per-claim table -->
                ${tableHtml}

                <!-- Visual Forensic Investigation -->
                ${forensicHtml}

                <!-- AI Overview narrative -->
                <div class="ai-overview-card">
                    <div class="ai-overview-header">
                        <i class="fa-solid fa-wand-magic-sparkles"></i> AI Verification Synthesis
                    </div>
                    <div class="ai-overview-body">${bodyText}</div>
                </div>

                <!-- Clickable source links -->
                ${sourcesHtml}

                <!-- Verdict Actions -->
                <div class="message-actions">
                    <button type="button" class="btn-msg-action" data-action="copy-summary">
                        <i class="fa-regular fa-copy"></i> Copy Summary
                    </button>
                    ${safeMsgId ? `
                        <button type="button" class="btn-msg-action" data-action="export-result" data-msg-id="${safeMsgId}">
                            <i class="fa-solid fa-file-arrow-down"></i> Export HTML Report
                        </button>
                        <button type="button" class="btn-msg-action${agreeActiveClass}" id="btn-agree-${safeMsgId}" data-action="vote-feedback" data-msg-id="${safeMsgId}" data-vote="positive"${voteDisabledAttr}>
                            <i class="fa-regular fa-thumbs-up"></i> Agree
                        </button>
                        <button type="button" class="btn-msg-action${disagreeActiveClass}" id="btn-disagree-${safeMsgId}" data-action="open-feedback-modal" data-msg-id="${safeMsgId}"${voteDisabledAttr}>
                            <i class="fa-regular fa-thumbs-down"></i> Disagree / Correct
                        </button>
                    ` : ""}
                </div>
            </div>
        </div>
    `;
    targetContainer.appendChild(row);
    if (targetContainer === messagesWindow) {
        scrollToBottom();
    }
}

function scrollToBottom() {
    messagesWindow.scrollTop = messagesWindow.scrollHeight;
}


// ── Image Attachment & Drag & Drop Handling ──────────────────────────────────
async function uploadImageFile(file) {
    if (isProcessing) {
        showToast("Please wait for current analysis to finish before uploading an image", "warning");
        return;
    }
    const allowedMimes = new Set(["image/jpeg", "image/png", "image/gif", "image/webp"]);
    if (!file || !allowedMimes.has(file.type)) {
        showToast("Please upload a valid image (PNG, JPG, GIF, WebP)", "warning");
        return;
    }
    if (file.size > 10 * 1024 * 1024) {
        showToast("Image exceeds maximum 10 MB limit", "warning");
        return;
    }

    if (uploadAbortController) {
        uploadAbortController.abort();
        uploadAbortController = null;
    }
    const controller = new AbortController();
    uploadAbortController = controller;

    const myUploadToken = ++uploadSeq;
    isUploadingImage = true;
    uploadedImagePath = null;
    if (!isProcessing) sendButton.disabled = true;

    // Fast preview on client
    const reader = new FileReader();
    reader.onload = (event) => {
        if (myUploadToken !== uploadSeq) return;
        imagePreview.src = event.target.result;
        imagePreviewContainer.style.display = "inline-flex";
    };
    reader.readAsDataURL(file);

    // Upload to server to get permanent relative path
    const formData = new FormData();
    formData.append("file", file);

    try {
        const resp = await fetch("/api/upload-image", {
            method: "POST",
            body: formData,
            signal: controller.signal,
        });
        if (!resp.ok) {
            let errDetail = `Upload failed (HTTP ${resp.status})`;
            try {
                const err = await resp.json();
                if (err && err.detail) errDetail = formatApiErrorDetail(err.detail, errDetail);
            } catch { /* non-JSON error body */ }
            throw new Error(errDetail);
        }
        const data = await resp.json();
        if (myUploadToken !== uploadSeq) return; // User cancelled/removed attachment while uploading
        uploadedImagePath = data.image_path;
        showToast("Image attached for visual forensics", "success");
    } catch (err) {
        if (err && err.name === "AbortError") return;
        if (myUploadToken !== uploadSeq) return;
        showToast(err.message || "Image upload failed", "error");
        clearImageAttachment();
    } finally {
        if (uploadAbortController === controller) uploadAbortController = null;
        if (myUploadToken === uploadSeq) {
            isUploadingImage = false;
            if (!isProcessing) sendButton.disabled = false;
        }
    }
}

async function handleImageUpload(e) {
    const file = e.target.files[0];
    if (file) await uploadImageFile(file);
}

function clearImageAttachment() {
    uploadSeq++;
    if (uploadAbortController) {
        uploadAbortController.abort();
        uploadAbortController = null;
    }
    isUploadingImage = false;
    imageUpload.value = "";
    imagePreview.removeAttribute("src");
    imagePreviewContainer.style.display = "none";
    uploadedImagePath = null;
    if (!isProcessing) sendButton.disabled = false;
}

function setupDragAndDrop() {
    if (!dropzoneOverlay) return;

    let dragCounter = 0;
    const hasFiles = (e) => Boolean(e.dataTransfer && Array.from(e.dataTransfer.types || []).includes("Files"));

    window.addEventListener("dragenter", (e) => {
        if (!hasFiles(e)) return;
        e.preventDefault();
        dragCounter++;
        if (!isProcessing) {
            dropzoneOverlay.classList.add("active");
        }
    });

    window.addEventListener("dragleave", (e) => {
        if (dragCounter <= 0) return;
        dragCounter--;
        if (dragCounter <= 0) {
            dragCounter = 0;
            dropzoneOverlay.classList.remove("active");
        }
    });

    window.addEventListener("dragover", (e) => {
        if (!hasFiles(e)) return;
        e.preventDefault();
    });

    window.addEventListener("drop", async (e) => {
        if (!hasFiles(e)) return;
        e.preventDefault();
        dragCounter = 0;
        dropzoneOverlay.classList.remove("active");
        if (isProcessing) {
            showToast("Wait for current analysis to finish before uploading an image", "warning");
            return;
        }
        if (e.dataTransfer && e.dataTransfer.files.length > 0) {
            const file = e.dataTransfer.files[0];
            await uploadImageFile(file);
        }
    });
}


// ── Multi-Session WebSocket Manager ──────────────────────────────────────────
function connectWebSocket(sessionId) {
    if (!sessionId) return;

    const existing = sessionSockets.get(sessionId);
    if (existing && (existing.readyState === WebSocket.OPEN || existing.readyState === WebSocket.CONNECTING)) {
        if (sessionId === currentSessionId) {
            if (existing.readyState === WebSocket.OPEN) {
                modelStatusIndicator.className = "status-indicator online";
                modelStatusIndicator.innerHTML = `<i class="fa-solid fa-circle" aria-hidden="true"></i> Online`;
            } else {
                modelStatusIndicator.className = "status-indicator checking";
                modelStatusIndicator.innerHTML = `<i class="fa-solid fa-circle" aria-hidden="true"></i> Checking`;
            }
        }
        return;
    }

    closeSessionSocket(sessionId);

    const protocol = window.location.protocol === "https:" ? "wss:" : "ws:";
    const host = window.location.host;
    const socket = new WebSocket(`${protocol}//${host}/ws/${encodeURIComponent(sessionId)}`);
    sessionSockets.set(sessionId, socket);
    if (sessionId === currentSessionId) {
        modelStatusIndicator.className = "status-indicator checking";
        modelStatusIndicator.innerHTML = `<i class="fa-solid fa-circle" aria-hidden="true"></i> Checking`;
    }

    socket.onopen = () => {
        if (sessionSockets.get(sessionId) !== socket) return;
        wsReconnectAttempts.delete(sessionId);
        wsLastPong.set(sessionId, Date.now());
        logger(`WebSocket connected for session ${sessionId.slice(0, 8)}`);
        if (sessionId === currentSessionId) {
            modelStatusIndicator.className = "status-indicator online";
            modelStatusIndicator.innerHTML = `<i class="fa-solid fa-circle" aria-hidden="true"></i> Online`;
        }
        startHeartbeat();
    };

    socket.onmessage = (event) => {
        if (sessionSockets.get(sessionId) !== socket) return;
        let msg;
        try {
            msg = JSON.parse(event.data);
        } catch (err) {
            logger("Malformed WebSocket message", err);
            return;
        }
        const isCurrent = (sessionId === currentSessionId);

        switch (msg.type) {
            case "progress": {
                // Server accepted submission — discard rollback draft
                pendingSubmissions.delete(sessionId);
                const prev = activeRuns.get(sessionId) || {};
                const nextState = {
                    step: msg.step || prev.step || 1,
                    total: msg.total || prev.total || 6,
                    step_title: msg.step_title || prev.step_title || "",
                    message: prev.stopping ? "Stopping verification..." : (msg.message || prev.message || "Running verification steps..."),
                    stopping: Boolean(prev.stopping),
                };
                activeRuns.set(sessionId, nextState);
                updateSidebarRunningIndicators();
                if (isCurrent) {
                    if (!isProcessing) setProcessing(true);
                    updateProgressUI(nextState);
                }
                break;
            }
            case "result":
                pendingSubmissions.delete(sessionId);
                handlePipelineResult(msg.data, sessionId);
                break;
            case "cancelled":
                pendingSubmissions.delete(sessionId);
                handlePipelineCancelled(sessionId);
                break;
            case "error":
                handlePipelineError(msg.message, sessionId);
                break;
            case "rate_limited": {
                const pending = pendingSubmissions.get(sessionId);
                if (pending) {
                    rollbackPendingSubmission(sessionId);
                    activeRuns.delete(sessionId);
                    updateSidebarRunningIndicators();
                    if (isCurrent) setProcessing(false);
                    else closeSessionSocket(sessionId);
                }
                showToast(msg.message, "warning");
                break;
            }
            case "already_running":
                rollbackPendingSubmission(sessionId);
                if (isCurrent) {
                    if (!isProcessing) setProcessing(true);
                    showToast(msg.message, "warning");
                }
                break;
            case "pong":
                wsLastPong.set(sessionId, Date.now());
                break;
        }
    };

    socket.onclose = (ev) => {
        if (sessionSockets.get(sessionId) !== socket) return;
        sessionSockets.delete(sessionId);
        wsLastPong.delete(sessionId);
        const rolledBack = rollbackPendingSubmission(sessionId);
        logger(`WebSocket closed for session ${sessionId.slice(0, 8)} (code=${ev?.code ?? "?"})`);
        if (sessionId === currentSessionId) {
            modelStatusIndicator.className = "status-indicator offline";
            modelStatusIndicator.innerHTML = `<i class="fa-solid fa-circle" aria-hidden="true"></i> Offline`;
            if (activeRuns.has(sessionId)) {
                activeRuns.delete(sessionId);
                updateSidebarRunningIndicators();
                setProcessing(false);
                if (rolledBack) {
                    showToast("Connection lost before analysis started. Your draft was restored.", "error");
                } else {
                    showToast("Connection lost during analysis. Reconnecting...", "error");
                }
            }
            // Schedule bounded exponential-backoff reconnect for the active session
            const prevTimer = wsReconnectTimers.get(sessionId);
            if (prevTimer) clearTimeout(prevTimer);
            const attempt = (wsReconnectAttempts.get(sessionId) || 0) + 1;
            if (ev?.code !== 1008 && attempt <= MAX_WS_RECONNECT_ATTEMPTS) {
                wsReconnectAttempts.set(sessionId, attempt);
                const delayMs = Math.min(1000 * Math.pow(2, attempt - 1), 15000);
                const timerId = setTimeout(() => {
                    wsReconnectTimers.delete(sessionId);
                    if (sessionId === currentSessionId && !sessionSockets.has(sessionId)) {
                        connectWebSocket(sessionId);
                    }
                }, delayMs);
                wsReconnectTimers.set(sessionId, timerId);
            }
        } else {
            activeRuns.delete(sessionId);
            updateSidebarRunningIndicators();
        }
        if (sessionSockets.size === 0) {
            stopHeartbeat();
        }
    };

    socket.onerror = (err) => {
        if (sessionSockets.get(sessionId) !== socket) return;
        logger("WebSocket error", err);
    };
}

function closeSessionSocket(sessionId) {
    if (!sessionId) return;
    const pendingTimer = wsReconnectTimers.get(sessionId);
    if (pendingTimer) {
        clearTimeout(pendingTimer);
        wsReconnectTimers.delete(sessionId);
    }
    wsReconnectAttempts.delete(sessionId);
    wsLastPong.delete(sessionId);
    const old = sessionSockets.get(sessionId);
    if (old) {
        sessionSockets.delete(sessionId);
        old.onopen = null;
        old.onmessage = null;
        old.onclose = null;
        old.onerror = null;
        try {
            old.close();
        } catch { /* ignore */ }
    }
    if (sessionSockets.size === 0) {
        stopHeartbeat();
    }
}

function startHeartbeat() {
    if (heartbeatInterval) return;
    heartbeatInterval = setInterval(() => {
        if (sessionSockets.size === 0) {
            stopHeartbeat();
            return;
        }
        const now = Date.now();
        sessionSockets.forEach((sock, sid) => {
            if (sock && sock.readyState === WebSocket.OPEN) {
                const lastPong = wsLastPong.get(sid) || now;
                if ((now - lastPong) > 35000) {
                    logger(`WebSocket pong timeout for session ${sid.slice(0, 8)} — forcing reconnect`);
                    try { sock.close(); } catch { /* ignore */ }
                    return;
                }
                try {
                    sock.send(JSON.stringify({ type: "ping" }));
                } catch { /* ignore */ }
            }
        });
    }, 10000);
}

function stopHeartbeat() {
    if (heartbeatInterval) {
        clearInterval(heartbeatInterval);
        heartbeatInterval = null;
    }
}


// ── Pipeline Control & Submission ────────────────────────────────────────────
function clearRetrySpinners() {
    document.querySelectorAll(".btn-retry-prompt i.fa-spin").forEach(ic => ic.classList.remove("fa-spin"));
}

function rollbackPendingSubmission(sessionId) {
    const pending = pendingSubmissions.get(sessionId);
    if (!pending) return false;
    pendingSubmissions.delete(sessionId);
    if (pending.userRow && pending.userRow.isConnected) {
        pending.userRow.remove();
    }
    if (sessionId === currentSessionId && pending.clearDraft) {
        if (pending.text && !chatInput.value.trim()) {
            chatInput.value = pending.text;
            autoGrowTextarea();
        }
        if (pending.imagePath && !uploadedImagePath) {
            const safeImg = sanitizeUploadPath(pending.imagePath);
            if (safeImg) {
                uploadedImagePath = pending.imagePath;
                imagePreview.src = safeImg;
                imagePreviewContainer.style.display = "inline-flex";
            }
        }
        if (!messagesWindow.querySelector(".message-row")) {
            renderLandingState();
        }
    }
    return true;
}

function waitForSocketOpen(sessionId, timeoutMs = 2000) {
    return new Promise((resolve) => {
        const start = Date.now();
        const check = () => {
            const sock = sessionSockets.get(sessionId);
            if (sock && sock.readyState === WebSocket.OPEN) {
                resolve(sock);
                return;
            }
            if (currentSessionId !== sessionId || (Date.now() - start) >= timeoutMs) {
                resolve(null);
                return;
            }
            setTimeout(check, 60);
        };
        check();
    });
}

async function ensureSocketAndSubmit(text, imagePath, url, clearDraft = true) {
    if (isSessionRunning(currentSessionId)) {
        clearRetrySpinners();
        return;
    }
    if (isUploadingImage) {
        clearRetrySpinners();
        showToast("Please wait for the image upload to finish...", "info");
        return;
    }
    if (!currentSessionId) {
        await startNewSession();
        if (!currentSessionId) {
            clearRetrySpinners();
            showToast("Could not create a session. Please refresh.", "error");
            return;
        }
    }

    const targetSessionId = currentSessionId;
    const activeSock = sessionSockets.get(targetSessionId);
    if (activeSock && activeSock.readyState === WebSocket.OPEN) {
        submitPipeline(text, imagePath, url, clearDraft);
        return;
    }

    showToast("Reconnecting verification socket...", "warning");
    connectWebSocket(targetSessionId);
    const readySock = await waitForSocketOpen(targetSessionId, 2000);
    if (currentSessionId !== targetSessionId) {
        clearRetrySpinners();
        return;
    }
    // Give backend a brief tick to re-sync active progress if pipeline was still running on server
    await new Promise(r => setTimeout(r, 80));
    if (isSessionRunning(targetSessionId)) {
        clearRetrySpinners();
        return;
    }
    if (readySock && readySock.readyState === WebSocket.OPEN) {
        submitPipeline(text, imagePath, url, clearDraft);
    } else {
        clearRetrySpinners();
        showToast("Connection failed. Please retry.", "error");
    }
}

function handleSend() {
    if (isSessionRunning(currentSessionId)) return;
    if (isUploadingImage) {
        showToast("Please wait for the image upload to finish...", "info");
        return;
    }

    const text = chatInput.value.trim();
    const imagePath = uploadedImagePath;
    const url = detectURL(text);

    if (!text && !imagePath) {
        showToast("Please write a claim or attach an image", "warning");
        return;
    }
    if (text.length > MAX_WS_TEXT_CHARS) {
        showToast(`Input is too long (${text.length.toLocaleString()} chars). Max is ${MAX_WS_TEXT_CHARS.toLocaleString()} characters.`, "warning");
        return;
    }

    ensureSocketAndSubmit(text, imagePath, url, true);
}

function submitPipeline(text, imagePath, url, clearDraft = true) {
    const sid = currentSessionId;
    const activeSock = sessionSockets.get(sid);
    if (!sid || !activeSock || activeSock.readyState !== WebSocket.OPEN) {
        clearRetrySpinners();
        showToast("Verification socket is not open. Please retry.", "error");
        setProcessing(false);
        return;
    }

    const payloadStr = JSON.stringify({
        type: "analyze",
        text: text,
        image_path: imagePath,
        url: url
    });
    if (new TextEncoder().encode(payloadStr).length > MAX_WS_PAYLOAD_SAFE_BYTES) {
        clearRetrySpinners();
        showToast("Submission exceeds maximum message size (56 KB). Please shorten the text.", "warning");
        setProcessing(false);
        return;
    }

    bumpSessionEpoch(sid);
    activeRuns.set(sid, {
        step: 1,
        total: 6,
        step_title: "Initializing verification...",
        message: "Starting verification pipeline...",
        stopping: false,
    });
    sessionMessagesCache.delete(sid);
    updateSidebarRunningIndicators();
    setProcessing(true);

    try {
        // 1. Send payload to socket first; roll back UI lock if send fails
        activeSock.send(payloadStr);
    } catch (err) {
        logger("WebSocket send failed", err);
        activeRuns.delete(sid);
        updateSidebarRunningIndicators();
        setProcessing(false);
        showToast("Failed to send request. Reconnecting...", "error");
        connectWebSocket(sid);
        return;
    }

    // 2. Render user message bubble locally and record pending draft for pre-pipeline error rollback
    appendUserBubble(text, imagePath, url);
    const userRow = messagesWindow.lastElementChild;
    pendingSubmissions.set(sid, { text, imagePath, url, clearDraft, userRow });

    // 3. Clear input draft only for fresh sends (preserve draft on Retry/Edit)
    if (clearDraft) {
        chatInput.value = "";
        chatInput.style.height = "auto";
        clearImageAttachment();
    }
}

function stopPipeline() {
    const sid = currentSessionId;
    if (!isSessionRunning(sid)) return;
    const runState = activeRuns.get(sid);
    if (runState) runState.stopping = true;
    if (stopButton) {
        stopButton.disabled = true;
        stopButton.innerHTML = `<i class="fa-solid fa-spinner fa-spin"></i> Stopping...`;
    }
    if (progressMessage) {
        progressMessage.textContent = "Stopping verification...";
    }
    const activeSock = sessionSockets.get(sid);
    if (activeSock && activeSock.readyState === WebSocket.OPEN) {
        try {
            activeSock.send(JSON.stringify({ type: "cancel" }));
            return;
        } catch (err) {
            logger("Cancel send failed", err);
        }
    }
    activeRuns.delete(sid);
    updateSidebarRunningIndicators();
    setProcessing(false);
}

function setProcessing(active) {
    isProcessing = active;
    chatInput.disabled = active;
    chatInput.placeholder = active ? "Running verification pipeline... (you can open another chat anytime)" : "Type a claim, paste a news URL, or drag & drop an image...";
    sendButton.disabled = active || isUploadingImage;
    sendButton.innerHTML = active ? `<i class="fa-solid fa-spinner fa-spin"></i>` : `<i class="fa-solid fa-paper-plane"></i>`;
    if (stopButton) {
        stopButton.disabled = false;
        stopButton.innerHTML = `<i class="fa-solid fa-stop"></i> Stop`;
    }
    
    const fileUploadButtonLabel = document.querySelector(".btn-file-upload");
    if (imageUpload) {
        imageUpload.disabled = active;
    }
    if (fileUploadButtonLabel) {
        fileUploadButtonLabel.style.pointerEvents = active ? "none" : "auto";
        fileUploadButtonLabel.style.opacity = active ? 0.5 : 1;
        fileUploadButtonLabel.setAttribute("tabindex", active ? "-1" : "0");
        fileUploadButtonLabel.setAttribute("aria-disabled", String(active));
    }

    if (active) {
        progressStepText.textContent = "Initializing verification...";
        progressPercent.textContent = "Step 1 of 6";
        progressBarFill.style.width = "8%";
        progressBarFill.setAttribute("aria-valuenow", "8");
        progressMessage.textContent = "Starting verification pipeline...";
        progressContainer.style.display = "block";
    } else {
        progressContainer.style.display = "none";
        progressBarFill.setAttribute("aria-valuenow", "0");
        document.querySelectorAll(".btn-retry-prompt i.fa-spin").forEach(ic => ic.classList.remove("fa-spin"));
    }
}

function updateProgressUI(msg) {
    const step = msg.step || 1;
    const total = msg.total || 6;
    const percent = Math.min((step / total) * 100, 100);

    let title = msg.step_title;
    if (!title) {
        if (step === 1) {
            title = "Deconstructing Core Claims";
        } else if (step === total) {
            title = "Generating Multimodal Synthesis";
        } else if (step === total - 1) {
            title = "Cascading Fusion Decision Engine";
        } else if (step === total - 2) {
            title = "Calibrated Dual-Encoder ML Inference";
        } else {
            title = `Grounding Claim ${step - 1} via DuckDuckGo`;
        }
    }
    progressStepText.textContent = title;
    progressPercent.textContent = `Step ${step} of ${total}`;
    progressBarFill.style.width = `${percent}%`;
    progressBarFill.setAttribute("aria-valuenow", String(Math.round(percent)));
    progressMessage.textContent = msg.message || "Running verification steps...";
}

function handlePipelineResult(data, sessionId = currentSessionId) {
    bumpSessionEpoch(sessionId);
    activeRuns.delete(sessionId);
    sessionMessagesCache.delete(sessionId);
    updateSidebarRunningIndicators();

    if (sessionId === currentSessionId) {
        setProcessing(false);
        if (data && typeof data === "object") {
            appendAssistantBubble(data);
        }
    } else {
        closeSessionSocket(sessionId);
        const verdictLabel = (data && data.verdict) ? String(data.verdict).toUpperCase() : "DONE";
        showToast(`Background investigation finished (${verdictLabel})`, "success");
    }

    const activeQuery = searchInput ? searchInput.value.trim() : "";
    if (activeQuery) {
        runSessionSearch(activeQuery);
    } else {
        loadSessions().then(list => {
            const active = (list || []).find(s => s.id === currentSessionId);
            if (active && active.title) {
                currentChatTitle.textContent = active.title;
            }
        });
    }
}

function handlePipelineCancelled(sessionId = currentSessionId) {
    // Ignore late synthetic "cancelled" reply when pipeline already finished & rendered result
    if (!activeRuns.has(sessionId) && !pendingSubmissions.has(sessionId)) {
        if (sessionId === currentSessionId && isProcessing) {
            setProcessing(false);
        }
        return;
    }
    bumpSessionEpoch(sessionId);
    activeRuns.delete(sessionId);
    sessionMessagesCache.delete(sessionId);
    updateSidebarRunningIndicators();

    if (sessionId !== currentSessionId) {
        closeSessionSocket(sessionId);
        return;
    }

    setProcessing(false);
    const row = document.createElement("div");
    row.className = "message-row assistant";
    row.innerHTML = `
        <div class="assistant-avatar" title="FNDS AI Verifier">
            <i class="fa-solid fa-shield-halved"></i>
        </div>
        <div class="assistant-bubble-wrapper">
            <div class="message-bubble bg-cancelled">
                <div class="message-text" style="color:var(--v-fake);"><i class="fa-solid fa-stop"></i> <em>Investigation stopped by user.</em></div>
            </div>
        </div>
    `;
    messagesWindow.appendChild(row);
    scrollToBottom();
}

function handlePipelineError(errMsg, sessionId = currentSessionId) {
    bumpSessionEpoch(sessionId);
    const rolledBack = rollbackPendingSubmission(sessionId);
    activeRuns.delete(sessionId);
    sessionMessagesCache.delete(sessionId);
    updateSidebarRunningIndicators();

    if (sessionId !== currentSessionId) {
        closeSessionSocket(sessionId);
        showToast(`Background investigation error: ${errMsg}`, "error");
        return;
    }

    setProcessing(false);
    if (rolledBack) {
        showToast(errMsg || "Validation error. Your draft was restored.", "error");
        return;
    }
    const row = document.createElement("div");
    row.className = "message-row assistant";
    row.innerHTML = `
        <div class="assistant-avatar" title="FNDS AI Verifier">
            <i class="fa-solid fa-shield-halved"></i>
        </div>
        <div class="assistant-bubble-wrapper">
            <div class="message-bubble" style="border: 1px solid var(--v-fake); background: var(--v-fake-bg);">
                <div class="message-text" style="color:var(--v-fake)">
                    <i class="fa-solid fa-triangle-exclamation"></i> <strong>Error:</strong> ${escapeHTML(errMsg)}
                </div>
            </div>
        </div>
    `;
    messagesWindow.appendChild(row);
    scrollToBottom();
}


// ── Export Results ───────────────────────────────────────────────────────────
async function exportResult(messageId) {
    const key = String(messageId);
    if (pendingExports.has(key)) return;
    pendingExports.add(key);
    try {
        showToast("Generating HTML report...", "info");
        const response = await fetch(`/api/export/${messageId}`, {
            method: "POST"
        });
        
        if (!response.ok) {
            let errMsg = `Export generation failed (HTTP ${response.status})`;
            try {
                const errJson = await response.json();
                errMsg = formatApiErrorDetail(errJson.detail, errMsg);
            } catch { /* non-JSON */ }
            throw new Error(errMsg);
        }
        
        const blob = await response.blob();
        const url = window.URL.createObjectURL(blob);
        const a = document.createElement("a");
        a.href = url;
        a.download = `fnds_verification_report_${messageId}.html`;
        document.body.appendChild(a);
        a.click();
        a.remove();
        setTimeout(() => window.URL.revokeObjectURL(url), 1000);
        
        showToast("HTML report downloaded successfully", "success");
    } catch (e) {
        showToast(e.message || "Failed to export report", "error");
    } finally {
        pendingExports.delete(key);
    }
}


// ── Feedback (Agree/Disagree Retrain submit) ───────────────────────────────
async function voteFeedback(messageId, type, correctedVerdict = null, note = null, sessionIdOverride = null) {
    const targetSessionId = sessionIdOverride || currentSessionId;
    if (!targetSessionId) {
        showToast("No active session found for feedback", "error");
        return false;
    }
    const voteKey = String(messageId);
    if (pendingFeedbackVotes.has(voteKey)) return false;
    pendingFeedbackVotes.add(voteKey);

    const agreeBtn = document.getElementById(`btn-agree-${messageId}`);
    const disagreeBtn = document.getElementById(`btn-disagree-${messageId}`);
    if (agreeBtn) agreeBtn.disabled = true;
    if (disagreeBtn) disagreeBtn.disabled = true;

    const formData = new FormData();
    formData.append("message_id", messageId);
    formData.append("session_id", targetSessionId);
    formData.append("feedback_type", type);
    if (correctedVerdict) formData.append("corrected_verdict", correctedVerdict);
    if (note) formData.append("feedback_note", note);

    let voteLocked = false;
    try {
        const resp = await fetch("/api/feedback", {
            method: "POST",
            body: formData
        });
        let data = {};
        try { data = await resp.json(); } catch { /* non-JSON error */ }
        if (resp.status === 409) {
            voteLocked = true;
            throw new Error(formatApiErrorDetail(data.detail, "Feedback already submitted for this message."));
        }
        if (!resp.ok) {
            throw new Error(formatApiErrorDetail(data.detail, `Failed to submit feedback (HTTP ${resp.status})`));
        }

        voteLocked = true;
        // Highlight the clicked button and invalidate cache so reload matches persisted vote
        if (type === "positive" && agreeBtn) {
            agreeBtn.classList.add("active-positive");
            if (disagreeBtn) disagreeBtn.classList.remove("active-negative");
        } else if (type === "negative" && disagreeBtn) {
            disagreeBtn.classList.add("active-negative");
            if (agreeBtn) agreeBtn.classList.remove("active-positive");
        }
        sessionMessagesCache.delete(targetSessionId);

        showToast(`Feedback recorded (Score: ${data.genuineness_score})`, "success");
        updateModelStatus();
        return true;
    } catch (e) {
        showToast(e.message || "Failed to submit feedback", "error");
        return false;
    } finally {
        pendingFeedbackVotes.delete(voteKey);
        if (!voteLocked) {
            if (agreeBtn) agreeBtn.disabled = false;
            if (disagreeBtn) disagreeBtn.disabled = false;
        }
    }
}

function openFeedbackModal(messageId) {
    feedbackForm.reset();
    feedbackMessageId.value = messageId;
    feedbackSessionId.value = currentSessionId;
    feedbackNote.value = "";
    const firstRadio = feedbackForm.querySelector('input[name="corrected_verdict"]');
    openModal(feedbackModal, firstRadio);
}

function closeFeedbackModal() {
    closeModal(feedbackModal);
}

async function handleFeedbackSubmit(e) {
    e.preventDefault();
    const msgId = feedbackMessageId.value;
    const targetSessionId = feedbackSessionId.value || currentSessionId;
    const type = document.getElementById("feedback-type").value;
    const checkedRadio = feedbackForm.querySelector('input[name="corrected_verdict"]:checked');
    const corrected = checkedRadio ? checkedRadio.value : "";
    if (!corrected) {
        showToast("Please select REAL or FAKE before submitting", "warning");
        return;
    }
    const note = feedbackNote.value.trim();

    const ok = await voteFeedback(msgId, type, corrected, note, targetSessionId);
    if (ok) {
        closeFeedbackModal();
    }
}


// ── Model Retrain Status ─────────────────────────────────────────────────────
async function updateModelStatus() {
    try {
        const resp = await fetch("/api/model-status");
        if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
        const data = await resp.json();

        if (data.model_loaded) {
            const info = (data.ensemble_info && typeof data.ensemble_info === "object") ? data.ensemble_info : {};
            const rawParams = info.classifier_params_m ?? info.total_params_millions;
            const paramsM = Number.isFinite(Number(rawParams))
                ? `${Math.round(Number(rawParams))}M`
                : null;
            const devRaw = typeof info.device === "string" ? info.device.toUpperCase() : "";
            const precRaw = typeof (info.dtype || info.precision) === "string"
                ? String(info.dtype || info.precision).toUpperCase()
                : "";
            const hwPart = [devRaw, precRaw].filter(Boolean).join(" ");
            const details = [paramsM, hwPart].filter(Boolean).join(" · ");
            statusRoberta.textContent = details ? `🟢 ${details}` : "🟢 Loaded";
            statusRoberta.title = info.ensemble_active
                ? `Dual-Encoder Ensemble (${details || "Loaded"})`
                : "Local ML Model Loaded";
            statusRoberta.className = "badge bg-success";
        } else {
            statusRoberta.textContent = "⚠️ Local Model Absent";
            statusRoberta.title = "Running in search-grounded mode";
            statusRoberta.className = "badge bg-warning";
        }

        if (data.retrain_in_progress) {
            statusFeedbackCount.textContent = "🔄 Retraining...";
            statusFeedbackCount.className = "badge bg-warning";
        } else if (data.retrain_available) {
            statusFeedbackCount.textContent = `${data.unused_feedback_count} / ${data.retrain_threshold} · Ready`;
            statusFeedbackCount.className = "badge bg-success";
        } else {
            statusFeedbackCount.textContent = `${data.unused_feedback_count} / ${data.retrain_threshold}`;
            statusFeedbackCount.className = "badge";
        }
        // Note: modelStatusIndicator tracks live WebSocket connectivity (set in socket.onopen/onclose)
        // so updateModelStatus() only updates the ML telemetry badges without clobbering WS state.
    } catch (e) {
        logger("Failed to update model status", e);
        if (statusRoberta) {
            statusRoberta.textContent = "⚠️ Status Unavailable";
            statusRoberta.className = "badge bg-warning";
        }
    }
}


// ── Delete Session Modal ─────────────────────────────────────────────────────
function openDeleteModal(sessionId) {
    sessionToDelete = sessionId;
    const cancelBtn = deleteModal ? deleteModal.querySelector('[data-action="close-delete-modal"]') : null;
    openModal(deleteModal, cancelBtn);
}

function closeDeleteModal() {
    closeModal(deleteModal);
    sessionToDelete = null;
}

confirmDeleteBtn.addEventListener("click", async () => {
    if (!sessionToDelete) return;
    
    const idToDelete = sessionToDelete;
    const wasActive = (idToDelete === currentSessionId);
    
    // Prevent double clicking
    confirmDeleteBtn.disabled = true;
    confirmDeleteBtn.innerHTML = `<i class="fa-solid fa-spinner fa-spin" aria-hidden="true"></i> Deleting...`;

    try {
        const resp = await fetch(`/api/sessions/${encodeURIComponent(idToDelete)}`, {
            method: "DELETE"
        });
        if (!resp.ok) throw new Error(`Delete failed (HTTP ${resp.status})`);

        // Close modal and clean up client state ONLY after server confirms deletion
        closeDeleteModal();

        activeRuns.delete(idToDelete);
        pendingSubmissions.delete(idToDelete);
        sessionMessagesCache.delete(idToDelete);
        sessionTitleMap.delete(idToDelete);
        sessionMutationEpoch.delete(idToDelete);
        closeSessionSocket(idToDelete);
        updateSidebarRunningIndicators();

        if (wasActive && currentSessionId === idToDelete) {
            currentSessionId = null;
            messagesWindow.innerHTML = "";
            clearImageAttachment();
            setProcessing(false);
        }

        // Remove from pinned storage after server confirms deletion
        let pinned = getPinnedSessions();
        if (pinned.includes(idToDelete)) {
            pinned = pinned.filter(id => id !== idToDelete);
            safeStorageSet("pinnedSessions", JSON.stringify(pinned));
        }
        
        showToast("Investigation deleted", "success");
        
        // Cancel any pending debounced search and reset search field
        if (searchDebounceTimer) {
            clearTimeout(searchDebounceTimer);
            searchDebounceTimer = null;
        }
        if (searchAbortController) {
            searchAbortController.abort();
            searchAbortController = null;
        }
        if (searchInput) searchInput.value = "";
        
        // Reload remaining sessions from server (respect null on transient outage)
        const sessions = await loadSessions();
        if (sessions === null) return;
        
        if (sessions.length === 0) {
            await startNewSession();
        } else if (wasActive && currentSessionId === null) {
            const pinnedList = getPinnedSessions();
            const firstPinned = sessions.find(s => pinnedList.includes(s.id));
            const nextSession = firstPinned || sessions[0];
            await switchSession(nextSession.id);
        } else if (currentSessionId) {
            const stillExists = sessions.some(s => s.id === currentSessionId);
            if (!stillExists) {
                await switchSession(sessions[0].id);
            }
        }
    } catch (e) {
        showToast(e.message || "Failed to delete session", "error");
        closeDeleteModal();
    } finally {
        confirmDeleteBtn.disabled = false;
        confirmDeleteBtn.innerHTML = "Delete";
    }
});


// ── Toast Alert System ───────────────────────────────────────────────────────
function showToast(message, type = "info") {
    const container = document.getElementById("toast-container");
    if (!container) return;

    const icons = {
        success: "circle-check",
        error: "circle-xmark",
        warning: "triangle-exclamation",
        info: "circle-info"
    };
    const safeType = Object.hasOwn(icons, type) ? type : "info";

    // Cap concurrent visible toasts at MAX_VISIBLE_TOASTS
    while (container.children.length >= MAX_VISIBLE_TOASTS) {
        container.firstElementChild.remove();
    }

    const toast = document.createElement("div");
    toast.className = `toast ${safeType}`;
    toast.setAttribute("role", safeType === "error" ? "alert" : "status");

    toast.innerHTML = `
        <i class="fa-solid fa-${icons[safeType]} toast-icon" aria-hidden="true"></i>
        <div class="toast-content">${escapeHTML(message)}</div>
        <button type="button" class="toast-close-btn" aria-label="Dismiss notification">&times;</button>
    `;

    let dismissed = false;
    const dismiss = () => {
        if (dismissed) return;
        dismissed = true;
        toast.classList.add("toast-exit");
        setTimeout(() => toast.remove(), 260);
    };

    const closeBtn = toast.querySelector(".toast-close-btn");
    if (closeBtn) closeBtn.addEventListener("click", dismiss);

    container.appendChild(toast);
    setTimeout(dismiss, 4200);
}


// ── General Utilities ────────────────────────────────────────────────────────
function handleEnterKey(e) {
    if (e.isComposing || e.keyCode === 229) return;
    if (e.key === "Enter" && !e.shiftKey) {
        e.preventDefault();
        handleSend();
    }
}

function detectURL(text) {
    if (!text) return null;
    const trimmed = text.trim();
    // Only promote to top-level `url` when input is a standalone URL so backend's
    // embedded-unsafe-URL text fallback isn't defeated on normal text mentioning a local URL.
    if (/^https?:\/\/[^\s<>"']+$/i.test(trimmed)) {
        return trimmed.replace(/[.,;]+$/, "");
    }
    return null;
}

function sanitizeHttpUrl(raw) {
    if (!raw || typeof raw !== "string") return null;
    const trimmed = raw.trim();
    if (!trimmed) return null;
    try {
        const parsed = new URL(trimmed);
        if (parsed.protocol === "http:" || parsed.protocol === "https:") {
            return parsed.href;
        }
    } catch { /* invalid URL */ }
    return null;
}

function sanitizeUploadPath(raw) {
    if (!raw || typeof raw !== "string") return null;
    const trimmed = raw.trim().replace(/^\/+/, "");
    if (/^uploads\/(?![.]{1,2}$)[a-zA-Z0-9][a-zA-Z0-9._-]*\.(?:png|jpe?g|gif|webp)$/i.test(trimmed)) {
        return "/" + trimmed;
    }
    return null;
}

function escapeHTML(str) {
    if (str === null || str === undefined) return "";
    return String(str)
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;")
        .replace(/"/g, "&quot;")
        .replace(/'/g, "&#039;");
}

function escapeRegExp(str) {
    if (str === null || str === undefined) return "";
    return String(str).replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
}

function logger(...args) {
    console.log("[FNDS]", ...args);
}
