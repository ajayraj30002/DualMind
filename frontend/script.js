/**
 * DualMind - Frontend Application Controller
 * Enterprise Grade UI/UX with Custom In-App Modal Dialogs (No Browser Alert/Confirm Popups)
 */

// API Configuration
let API_URL = window.__ENV__?.BACKEND_URL;
if (!API_URL || API_URL === '${BACKEND_URL}') {
    API_URL = window.location.origin.includes(':5173') || window.location.origin.includes(':5174') || window.location.origin.includes(':5175') || window.location.origin.includes(':5500')
        ? 'http://localhost:8000'
        : window.location.origin;
}

// Global Application State
let token = null;
let refreshToken = null;
let refreshInFlight = null;
let user = null;

async function refreshAccessToken() {
    if (!refreshToken || token === 'demo_token') return false;
    if (refreshInFlight) return await refreshInFlight;

    refreshInFlight = (async () => {
        try {
            const res = await fetch(`${API_URL}/auth/refresh`, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ refresh_token: refreshToken })
            });
            if (!res.ok) return false;
            const data = await res.json();
            if (!data.access_token) return false;
            token = data.access_token;
            localStorage.setItem('dm_token', token);
            if (data.refresh_token) {
                refreshToken = data.refresh_token;
                localStorage.setItem('dm_refresh_token', refreshToken);
            }
            return true;
        } catch (err) {
            console.warn('Silent token refresh failed:', err);
            return false;
        } finally {
            refreshInFlight = null;
        }
    })();

    return await refreshInFlight;
}

async function authFetch(url, options = {}) {
    const buildHeaders = () => {
        const hdrs = { ...(options.headers || {}) };
        if (token) hdrs['Authorization'] = `Bearer ${token}`;
        return hdrs;
    };

    let res = await fetch(url, { ...options, headers: buildHeaders() });
    if (res.status === 401 && refreshToken && token !== 'demo_token') {
        const refreshed = await refreshAccessToken();
        if (refreshed) {
            res = await fetch(url, { ...options, headers: buildHeaders() });
        }
    }
    return res;
}
let currentSessionId = null;
let currentMode = 'hybrid';
let pendingAttachments = [];
let currentSessionDocuments = [];
let nextAttachmentId = 1;
let pendingSignupEmail = null;
let allSessions = [];
let currentSelectedModel = localStorage.getItem('dualmind_model_preference') || 'auto';
let availableModels = [];
let modelsLoadedFromServer = false;
let isIncognito = false;
let cachedDiaryBlocks = {};

// User-scoped fast session cache & in-flight cancellation state (in-memory only for messages)
const SESSION_MSG_CACHE_TTL_MS = 120000;
const MAX_CACHED_SESSIONS = 15;
const sessionMessagesCache = new Map();
let activeSessionAbort = null;
let activeSessionLoadSeq = 0;
let prefetchTimer = null;

function getCacheUserScopeKey() {
    return String(user?.id || user?.user_id || user?.email || '').trim();
}

function getSessionsCacheStorageKey() {
    const scope = getCacheUserScopeKey();
    return scope ? `dm_sessions_cache_v1_${scope}` : null;
}

function readCachedSessionsList() {
    const key = getSessionsCacheStorageKey();
    if (!key) return null;
    try {
        const raw = localStorage.getItem(key);
        if (!raw) return null;
        const parsed = JSON.parse(raw);
        if (!Array.isArray(parsed)) return null;
        // Strict whitelist of safe UI fields only (zero messages/tokens/secrets)
        return parsed
            .filter(s => s && s.id)
            .map(s => ({
                id: String(s.id),
                title: String(s.title || 'New chat').slice(0, 200),
                created_at: s.created_at || null,
                updated_at: s.updated_at || null
            }));
    } catch {
        return null;
    }
}

function writeCachedSessionsList(sessions) {
    const key = getSessionsCacheStorageKey();
    if (!key || isIncognito || token === 'demo_token') return;
    try {
        const slim = (sessions || [])
            .filter(s => s && s.id)
            .slice(0, 100)
            .map(s => ({
                id: String(s.id),
                title: String(s.title || 'New chat').slice(0, 200),
                created_at: s.created_at || null,
                updated_at: s.updated_at || null
            }));
        localStorage.setItem(key, JSON.stringify(slim));
    } catch {
        // Ignore storage quota errors cleanly
    }
}

function clearAllSessionCaches() {
    sessionMessagesCache.clear();
    if (activeSessionAbort) {
        activeSessionAbort.abort();
        activeSessionAbort = null;
    }
    if (prefetchTimer) {
        clearTimeout(prefetchTimer);
        prefetchTimer = null;
    }
    try {
        for (let i = localStorage.length - 1; i >= 0; i--) {
            const k = localStorage.key(i);
            if (k && k.startsWith('dm_sessions_cache_')) {
                localStorage.removeItem(k);
            }
        }
    } catch {
        // Ignore storage access errors
    }
}

function getCachedSessionData(sessionId) {
    if (isIncognito || token === 'demo_token') return null;
    const scope = getCacheUserScopeKey();
    const sid = String(sessionId);
    const entry = sessionMessagesCache.get(sid);
    if (!entry || entry.userId !== scope) return null;
    if ((Date.now() - entry.fetchedAt) > SESSION_MSG_CACHE_TTL_MS) {
        sessionMessagesCache.delete(sid);
        return null;
    }
    // Touch LRU order
    sessionMessagesCache.delete(sid);
    sessionMessagesCache.set(sid, entry);
    return entry;
}

function setCachedSessionData(sessionId, messages, documents = []) {
    if (isIncognito || token === 'demo_token') return;
    const scope = getCacheUserScopeKey();
    if (!scope || !sessionId) return;
    const sid = String(sessionId);
    if (sessionMessagesCache.size >= MAX_CACHED_SESSIONS && !sessionMessagesCache.has(sid)) {
        const oldestKey = sessionMessagesCache.keys().next().value;
        if (oldestKey) sessionMessagesCache.delete(oldestKey);
    }
    sessionMessagesCache.set(sid, {
        userId: scope,
        messages: Array.isArray(messages) ? messages : [],
        documents: Array.isArray(documents) ? documents : [],
        fetchedAt: Date.now()
    });
}

// DOM References
let loginPage, chatPage, sessionListDiv, messagesDiv, messageInput, sendBtn;
let newChatBtn, logoutBtn, chatTitleSpan, attachBtn, fileInput, fileBadge;
let modeBtns, loadingOverlay, sidebar, sidebarToggle, scrollBottomBtn;
let sessionSearchInput, clearSearchBtn;
let isDeepResearchMode = false;

// Modal references
let confirmModal, confirmTitle, confirmMessage, confirmActionBtn, confirmCancelBtn;
let promptModal, promptTitle, promptMessage, promptInput, promptSaveBtn, promptCancelBtn;
let confirmResolveFn = null;
let promptResolveFn = null;

const UI_ICONS = {
    'copy': '<rect width="14" height="14" x="8" y="8" rx="2" ry="2"/><path d="M4 16c-1.1 0-2-.9-2-2V4c0-1.1.9-2 2-2h10c1.1 0 2 .9 2 2"/>',
    'check': '<path d="M20 6 9 17l-5-5"/>',
    'volume': '<polygon points="11 5 6 9 2 9 2 15 6 15 11 19 11 5"/><path d="M15.54 8.46a5 5 0 0 1 0 7.07"/><path d="M19.07 4.93a10 10 0 0 1 0 14.14"/>',
    'thumbs-up': '<path d="M7 10v12"/><path d="M15 5.88 14 10h5.83a2 2 0 0 1 1.92 2.56l-2.33 8A2 2 0 0 1 17.5 22H4a2 2 0 0 1-2-2v-8a2 2 0 0 1 2-2h2.76a2 2 0 0 0 1.79-1.11L12 2a3.13 3.13 0 0 1 3 3.88Z"/>',
    'thumbs-down': '<path d="M17 14V2"/><path d="M9 18.12 10 14H4.17a2 2 0 0 1-1.92-2.56l2.33-8A2 2 0 0 1 6.5 2H20a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2h-2.76a2 2 0 0 0-1.79 1.11L12 22a3.13 3.13 0 0 1-3-3.88Z"/>',
    'ellipsis': '<circle cx="12" cy="12" r="1"/><circle cx="19" cy="12" r="1"/><circle cx="5" cy="12" r="1"/>',
    'pin': '<path d="M12 17v5"/><path d="M9 10.76a2 2 0 0 1-1.11 1.79l-1.78.9A2 2 0 0 0 5 15.24V16a1 1 0 0 0 1 1h12a1 1 0 0 0 1-1v-.76a2 2 0 0 0-1.11-1.79l-1.78-.9A2 2 0 0 1 15 10.76V7a1 1 0 0 1 1-1 2 2 0 0 0 0-4H8a2 2 0 0 0 0 4 1 1 0 0 1 1 1z"/>',
    'pencil': '<path d="M21.174 6.812a1 1 0 0 0-3.986-3.987L3.842 16.174a2 2 0 0 0-.5.83l-1.321 4.352a.5.5 0 0 0 .623.622l4.353-1.32a2 2 0 0 0 .83-.497z"/>',
    'trash': '<path d="M3 6h18"/><path d="M19 6v14c0 1-1 2-2 2H7c-1 0-2-1-2-2V6"/><path d="M8 6V4c0-1 1-2 2-2h4c1 0 2 1 2 2v2"/>',
    'file': '<path d="M15 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V7Z"/><path d="M14 2v4a2 2 0 0 0 2 2h4"/>',
    'globe': '<circle cx="12" cy="12" r="10"/><path d="M12 2a14.5 14.5 0 0 0 0 20 14.5 14.5 0 0 0 0-20"/><path d="M2 12h20"/>',
    'search': '<circle cx="11" cy="11" r="8"/><path d="m21 21-4.3-4.3"/>',
    'alert': '<circle cx="12" cy="12" r="10"/><line x1="12" x2="12" y1="8" y2="12"/><line x1="12" x2="12.01" y1="16" y2="16"/>',
    'info': '<circle cx="12" cy="12" r="10"/><path d="M12 16v-4"/><path d="M12 8h.01"/>',
    'eye': '<path d="M2.062 12.348a1 1 0 0 1 0-.696 10.75 10.75 0 0 1 19.876 0 1 1 0 0 1 0 .696 10.75 10.75 0 0 1-19.876 0"/><circle cx="12" cy="12" r="3"/>',
    'eye-off': '<path d="M10.733 5.076a10.744 10.744 0 0 1 11.205 6.575 1 1 0 0 1 0 .696 10.747 10.747 0 0 1-1.444 2.49"/><path d="M14.084 14.158a3 3 0 0 1-4.242-4.242"/><path d="M17.479 17.499a10.75 10.75 0 0 1-15.417-5.151 1 1 0 0 1 0-.696 10.75 10.75 0 0 1 4.446-5.143"/><path d="m2 2 20 20"/>',
    'x': '<path d="M18 6 6 18M6 6l12 12"/>',
    'external-link': '<path d="M15 3h6v6"/><path d="M10 14 21 3"/><path d="M18 13v6a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h6"/>',
    'sun': '<circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M4.93 4.93l1.41 1.41M17.66 17.66l1.41 1.41M2 12h2M20 12h2M6.34 17.66l-1.41 1.41M19.07 4.93l-1.41 1.41"/>',
    'moon': '<path d="M12 3a6 6 0 0 0 9 9 9 9 0 1 1-9-9Z"/>',
    'download': '<path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="7 10 12 15 17 10"/><line x1="12" x2="12" y1="15" y2="3"/>',
    'file-plus': '<path d="M15 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V7Z"/><path d="M14 2v4a2 2 0 0 0 2 2h4"/><path d="M12 18v-6"/><path d="M9 15h6"/>'
};

function uiIcon(name, extraClass = '') {
    const paths = UI_ICONS[name] || UI_ICONS.info;
    return `<svg class="ui-icon ${extraClass}" viewBox="0 0 24 24" aria-hidden="true">${paths}</svg>`;
}

const BRAND_MARK_SVG = `<img class="assistant-avatar-img" src="dualmind_logo.png?v=4.0.0" width="22" height="22" alt="">`;

function getUserDisplayName() {
    if (!user) return '';
    const explicit = (user.display_name || user.full_name || user.name || '').trim();
    if (explicit) return explicit.split(/\s+/)[0];
    if (!user.email) return '';
    const raw = user.email.split('@')[0].replace(/[0-9_.-]/g, ' ').trim();
    if (!raw) return '';
    const firstWord = raw.split(/\s+/)[0].toLowerCase();
    if (firstWord === 'ajayraj') return 'Ajay';
    return firstWord.charAt(0).toUpperCase() + firstWord.slice(1);
}

function getTimeGreeting(name = null) {
    const hour = new Date().getHours();
    const prefix = hour >= 5 && hour < 12 ? 'Good morning' : hour >= 12 && hour < 17 ? 'Good afternoon' : 'Good evening';
    const first = (name !== null ? name : getUserDisplayName()).trim();
    return first ? `${prefix}, ${first}` : prefix;
}

function syncEmptyState(isEmpty) {
    const stage = document.getElementById('chatStageScroll');
    if (stage) stage.classList.toggle('is-empty', Boolean(isEmpty));
    if (isEmpty) {
        const greetingEl = document.getElementById('welcomeGreeting');
        if (greetingEl) greetingEl.textContent = getTimeGreeting();
    }
}

// ============================================================================
// MODAL FOCUS TRAP & IN-APP DIALOGS (Replaces browser confirm() and prompt())
// ============================================================================
let lastFocusedBeforeModal = null;

function activateModalFocusTrap(modalEl, initialFocusEl = null) {
    if (!modalEl) return;
    lastFocusedBeforeModal = document.activeElement;
    const target = initialFocusEl || modalEl.querySelector('button:not([disabled]), input:not([disabled]), select:not([disabled]), textarea:not([disabled])');
    setTimeout(() => target?.focus(), 0);
}

function restoreFocusAfterModal() {
    if (lastFocusedBeforeModal && typeof lastFocusedBeforeModal.focus === 'function') {
        lastFocusedBeforeModal.focus();
    }
    lastFocusedBeforeModal = null;
}

document.addEventListener('keydown', (e) => {
    if (e.key !== 'Tab') return;
    const openModal = document.querySelector('.custom-modal-overlay:not(.hidden)');
    if (!openModal) return;
    const focusables = [...openModal.querySelectorAll('button:not([disabled]), input:not([disabled]), select:not([disabled]), textarea:not([disabled]), [tabindex]:not([tabindex="-1"])')]
        .filter(el => el.offsetParent !== null);
    if (focusables.length === 0) return;
    const first = focusables[0];
    const last = focusables[focusables.length - 1];
    if (e.shiftKey && document.activeElement === first) {
        e.preventDefault();
        last.focus();
    } else if (!e.shiftKey && document.activeElement === last) {
        e.preventDefault();
        first.focus();
    }
});

function showConfirmDialog(title, message, confirmText = 'Delete', isDanger = true) {
    return new Promise((resolve) => {
        if (!confirmModal) {
            confirmModal = document.getElementById('customConfirmModal');
            confirmTitle = document.getElementById('confirmModalTitle');
            confirmMessage = document.getElementById('confirmModalMessage');
            confirmActionBtn = document.getElementById('confirmModalActionBtn');
            confirmCancelBtn = document.getElementById('confirmModalCancelBtn');
        }

        if (!confirmModal) {
            resolve(false);
            return;
        }

        confirmTitle.textContent = title;
        confirmMessage.textContent = message;
        confirmActionBtn.textContent = confirmText;
        confirmActionBtn.className = isDanger ? 'btn-danger' : 'btn-primary';

        confirmResolveFn = resolve;
        confirmModal.classList.remove('hidden');
        activateModalFocusTrap(confirmModal, confirmCancelBtn);
    });
}

function closeConfirmDialog(result) {
    if (confirmModal) confirmModal.classList.add('hidden');
    if (confirmResolveFn) {
        confirmResolveFn(result);
        confirmResolveFn = null;
        restoreFocusAfterModal();
    }
}

function showPromptDialog(title, message, defaultValue = '') {
    return new Promise((resolve) => {
        if (!promptModal) {
            promptModal = document.getElementById('customPromptModal');
            promptTitle = document.getElementById('promptModalTitle');
            promptMessage = document.getElementById('promptModalMessage');
            promptInput = document.getElementById('promptModalInput');
            promptSaveBtn = document.getElementById('promptModalSaveBtn');
            promptCancelBtn = document.getElementById('promptModalCancelBtn');
        }

        if (!promptModal) {
            resolve(null);
            return;
        }

        promptTitle.textContent = title;
        promptMessage.textContent = message;
        promptInput.value = defaultValue;

        promptResolveFn = resolve;
        promptModal.classList.remove('hidden');
        activateModalFocusTrap(promptModal, promptInput);
        promptInput.select();
    });
}

function closePromptDialog(result) {
    if (promptModal) promptModal.classList.add('hidden');
    if (promptResolveFn) {
        promptResolveFn(result);
        promptResolveFn = null;
        restoreFocusAfterModal();
    }
}

function initCustomModals() {
    confirmModal = document.getElementById('customConfirmModal');
    confirmTitle = document.getElementById('confirmModalTitle');
    confirmMessage = document.getElementById('confirmModalMessage');
    confirmActionBtn = document.getElementById('confirmModalActionBtn');
    confirmCancelBtn = document.getElementById('confirmModalCancelBtn');

    confirmActionBtn?.addEventListener('click', () => closeConfirmDialog(true));
    confirmCancelBtn?.addEventListener('click', () => closeConfirmDialog(false));
    confirmModal?.addEventListener('click', (e) => {
        if (e.target === confirmModal) closeConfirmDialog(false);
    });

    promptModal = document.getElementById('customPromptModal');
    promptTitle = document.getElementById('promptModalTitle');
    promptMessage = document.getElementById('promptModalMessage');
    promptInput = document.getElementById('promptModalInput');
    promptSaveBtn = document.getElementById('promptModalSaveBtn');
    promptCancelBtn = document.getElementById('promptModalCancelBtn');

    promptSaveBtn?.addEventListener('click', () => {
        const val = promptInput?.value.trim();
        closePromptDialog(val || null);
    });
    promptCancelBtn?.addEventListener('click', () => closePromptDialog(null));
    promptInput?.addEventListener('keydown', (e) => {
        if (e.key === 'Enter') {
            e.preventDefault();
            const val = promptInput?.value.trim();
            closePromptDialog(val || null);
        } else if (e.key === 'Escape') {
            closePromptDialog(null);
        }
    });
    promptModal?.addEventListener('click', (e) => {
        if (e.target === promptModal) closePromptDialog(null);
    });
}

// ============================================================================
// TOAST NOTIFICATIONS (top-right, 4s auto-dismiss)
// ============================================================================
function showToast(message, type = 'info', duration = 4000) {
    let container = document.getElementById('toastContainer');
    if (!container) {
        container = document.createElement('div');
        container.id = 'toastContainer';
        container.className = 'toast-container';
        container.setAttribute('aria-live', 'polite');
        document.body.appendChild(container);
    }

    const toast = document.createElement('div');
    toast.className = `toast ${type}`;

    const iconName = type === 'success' ? 'check' : type === 'error' ? 'alert' : 'info';
    toast.innerHTML = `${uiIcon(iconName, 'ui-icon-sm')}<span>${escapeHtml(message)}</span>`;
    container.appendChild(toast);

    setTimeout(() => {
        toast.style.opacity = '0';
        setTimeout(() => toast.remove(), 200);
    }, duration);
}

// Conversation detection
function isCasualConversation(content) {
    if (!content) return false;
    const hasMarkdown = content.includes('##') || content.includes('**') ||
                        content.includes('```') || content.includes('- ') ||
                        content.includes('1. ') || content.includes('> ') ||
                        content.includes('* ') || /^#{1,4}\s/m.test(content);
    if (hasMarkdown) return false;
    if (content.length >= 200) return false;
    const casualPatterns = [
        /^(hey|hi|hello|yo|sup|hiya|good morning|good afternoon|good evening)/i,
        /^(thanks|thank you|great|cool|awesome|nice|bye|goodbye)/i,
        /^how are you/i,
        /^(ok|okay|got it|understood)$/i
    ];
    return casualPatterns.some(pattern => pattern.test(content.toLowerCase().trim()));
}

// Code Copy Buttons & Table Scroll Wrappers
function addCopyButtonsToCodeBlocks() {
    document.querySelectorAll('.md-body table').forEach(table => {
        if (table.parentElement.classList.contains('table-scroll-wrap')) return;
        const wrap = document.createElement('div');
        wrap.className = 'table-scroll-wrap';
        table.parentNode.insertBefore(wrap, table);
        wrap.appendChild(table);
    });

    document.querySelectorAll('.md-body pre').forEach(pre => {
        if (pre.parentElement.classList.contains('code-wrapper')) return;
        const code = pre.querySelector('code');
        if (!code) return;

        let lang = 'code';
        code.classList.forEach(cls => {
            if (cls.startsWith('language-')) lang = cls.replace('language-', '');
        });

        const wrapper = document.createElement('div');
        wrapper.className = 'code-wrapper';

        const header = document.createElement('div');
        header.className = 'code-header-bar';
        header.innerHTML = `
            <span>${escapeHtml(lang)}</span>
            <button type="button" class="copy-btn" aria-label="Copy code">
                ${uiIcon('copy', 'ui-icon-sm')} Copy
            </button>
        `;

        pre.parentNode.insertBefore(wrapper, pre);
        wrapper.appendChild(header);
        wrapper.appendChild(pre);

        const copyBtn = header.querySelector('.copy-btn');
        copyBtn.onclick = async () => {
            try {
                await navigator.clipboard.writeText(code.textContent || '');
                copyBtn.innerHTML = `${uiIcon('check', 'ui-icon-sm')} Copied`;
                copyBtn.classList.add('copied');
                showToast('Code copied', 'success', 2500);
                setTimeout(() => {
                    copyBtn.innerHTML = `${uiIcon('copy', 'ui-icon-sm')} Copy`;
                    copyBtn.classList.remove('copied');
                }, 2000);
            } catch (err) {
                showToast('Failed to copy', 'error');
            }
        };
    });
}

function cleanDualMindResponse(rawText) {
    if (!rawText || typeof rawText !== 'string') return '';
    
    const codeBlocks = [];
    let cleaned = rawText.replace(/```([\s\S]*?)```/g, (match) => {
        const placeholder = `__CODEBLOCK_${codeBlocks.length}__`;
        codeBlocks.push(match);
        return placeholder;
    });
    
    cleaned = cleaned.replace(/^\d+\s*$/gm, '');
    cleaned = cleaned.replace(/^(\d+)\.\s*$/gm, '');
    cleaned = cleaned.replace(/\[(Web Search|PDF Document|RAG|Hybrid)\]/gi, '');
    cleaned = cleaned.replace(/^##([^ #])/gm, '## $1');
    cleaned = cleaned.replace(/^#([^ #])/gm, '# $1');
    cleaned = cleaned.replace(/^•\s*/gm, '- ');
    cleaned = cleaned.replace(/\n{4,}/g, '\n\n');
    cleaned = cleaned.replace(/\[object Object\]/gi, '');
    
    codeBlocks.forEach((block, i) => {
        cleaned = cleaned.replace(`__CODEBLOCK_${i}__`, block);
    });
    
    return cleaned.trim();
}

function setupMarked() {
    if (typeof DOMPurify !== 'undefined' && !setupMarked._hookedPurify) {
        setupMarked._hookedPurify = true;
        DOMPurify.addHook('afterSanitizeAttributes', (node) => {
            if (node.tagName === 'A') {
                const href = node.getAttribute('href') || '';
                if (/^https?:/i.test(href)) {
                    node.setAttribute('target', '_blank');
                    node.setAttribute('rel', 'noopener noreferrer');
                }
            }
        });
    }
    if (typeof marked === 'undefined') return;

    const renderer = new marked.Renderer();
    renderer.code = function(code, language) {
        const rawCode = (code && typeof code === 'object') ? String(code.text ?? '') : String(code ?? '');
        const rawLang = (code && typeof code === 'object') ? (code.lang || '') : (language || '');
        const cleanLang = String(rawLang).trim().split(/\s+/)[0].toLowerCase();
        const lang = (typeof hljs !== 'undefined' && cleanLang && hljs.getLanguage(cleanLang)) ? cleanLang : 'plaintext';

        if (typeof hljs !== 'undefined') {
            try {
                const highlighted = lang !== 'plaintext'
                    ? hljs.highlight(rawCode, { language: lang }).value
                    : escapeHtml(rawCode);
                return `<pre><code class="hljs language-${escapeHtml(cleanLang || lang)}">${highlighted}</code></pre>`;
            } catch (e) {
                // Fall back to escaped plain text below
            }
        }
        return `<pre><code class="hljs language-${escapeHtml(cleanLang || 'plaintext')}">${escapeHtml(rawCode)}</code></pre>`;
    };

    marked.use({ renderer, gfm: true, breaks: true });
}

async function renderMarkdown(text) {
    if (!text) return '<div class="md-body"></div>';
    try {
        // Fail closed to HTML-escaped plain text if DOMPurify or marked failed to load
        if (typeof marked === 'undefined' || typeof marked.parse !== 'function' || typeof DOMPurify === 'undefined') {
            return `<div class="md-body">${escapeHtml(String(text)).replace(/\n/g, '<br>')}</div>`;
        }
        const rawHtml = marked.parse(text);
        if (!rawHtml || typeof rawHtml !== 'string') {
            return `<div class="md-body">${escapeHtml(String(text)).replace(/\n/g, '<br>')}</div>`;
        }

        const safeHtml = DOMPurify.sanitize(rawHtml, {
            ALLOWED_TAGS: [
                'p', 'strong', 'em', 'b', 'i', 'u', 's',
                'code', 'pre', 'blockquote',
                'ul', 'ol', 'li',
                'h1', 'h2', 'h3', 'h4', 'h5', 'h6',
                'a', 'br', 'hr', 'span', 'div',
                'table', 'thead', 'tbody', 'tr', 'th', 'td'
            ],
            ALLOWED_ATTR: ['href', 'class', 'data-highlighted', 'target', 'rel'],
            ALLOWED_URI_REGEXP: /^(https?|mailto):/i
        });

        return `<div class="md-body">${safeHtml}</div>`;
    } catch (e) {
        console.error('renderMarkdown error:', e);
        return `<div class="md-body">${escapeHtml(String(text || '')).replace(/\n/g, '<br>')}</div>`;
    }
}

function buildTelemetryChips(routingMeta) {
    if (!routingMeta || typeof routingMeta !== 'object') return '';
    const chips = [];
    if (routingMeta.incognito) {
        chips.push('<span class="src">Incognito</span>');
    }
    if (routingMeta.cache_hit === 'direct' || routingMeta.cache_hit === 'semantic') {
        chips.push('<span class="src">Cached</span>');
    }
    return chips.join('');
}

function extractDomainLabel(rawUrl) {
    try {
        const parsed = new URL(rawUrl);
        if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') return null;
        return {
            href: parsed.href,
            domain: parsed.hostname.replace(/^www\./i, ''),
        };
    } catch (_) {
        return null;
    }
}

function cleanSourceSnippet(rawSnippet) {
    if (!rawSnippet) return '';
    return String(rawSnippet)
        .replace(/#{1,6}\s*/g, '')
        .replace(/\*\*(.*?)\*\*/g, '$1')
        .replace(/`([^`]*)`/g, '$1')
        .replace(/\[([^\]]+)\]\([^)]+\)/g, '$1')
        .replace(/\s+/g, ' ')
        .trim();
}

function getSourceDisplayMeta(src, fallbackIdx = 0) {
    const isPdf = String(src?.type || src?.source_type || '').toLowerCase().includes('pdf');
    const parsed = src?.url ? extractDomainLabel(String(src.url).trim()) : null;
    const rawTitle = String(src?.title || src?.filename || '').trim();
    const label = parsed ? parsed.domain : (isPdf ? (rawTitle || `Doc ${fallbackIdx + 1}`).slice(0, 22) : `Source ${fallbackIdx + 1}`);
    const title = rawTitle || label;
    const snippet = cleanSourceSnippet(src?.content || '');
    return {
        isPdf,
        href: parsed ? parsed.href : null,
        domain: label,
        initial: (label.replace(/^[^a-z0-9]/i, '')[0] || (isPdf ? 'D' : 'W')).toUpperCase(),
        title,
        snippet,
    };
}

function buildSourcesDrawerBtnHtml(sources) {
    if (!Array.isArray(sources) || sources.length === 0) return '';
    const valid = sources.filter(s => s && typeof s === 'object');
    if (valid.length === 0) return '';
    const dots = valid.slice(0, 3).map((s, idx) => {
        const meta = getSourceDisplayMeta(s, idx);
        const cls = meta.isPdf ? 'doc' : 'web';
        return `<span class="src-mini-avatar ${cls}" aria-hidden="true">${escapeHtml(meta.initial)}</span>`;
    }).join('');
    const countLabel = valid.length === 1 ? '1 source' : `${valid.length} sources`;
    return `<button type="button" class="sources-summary-btn" aria-haspopup="dialog" aria-expanded="false"><span class="src-avatar-stack">${dots}</span><span>${countLabel}</span></button>`;
}

let activeSourcesPopupOverlay = null;
let activeSourcesKeyHandler = null;

function closeSourcesPopup() {
    if (activeSourcesKeyHandler) {
        document.removeEventListener('keydown', activeSourcesKeyHandler);
        activeSourcesKeyHandler = null;
    }
    if (!activeSourcesPopupOverlay) return;
    const overlay = activeSourcesPopupOverlay;
    activeSourcesPopupOverlay = null;
    document.querySelectorAll('.sources-summary-btn[aria-expanded="true"]').forEach((btn) => {
        btn.setAttribute('aria-expanded', 'false');
    });
    overlay.classList.remove('visible');
    setTimeout(() => overlay.remove(), 170);
}

function renderSourcesDrawer(messageEl, sources, highlightIndices = null) {
    if (!Array.isArray(sources) || sources.length === 0) return;

    const indices = Array.isArray(highlightIndices) && highlightIndices.length
        ? highlightIndices.filter(i => i >= 0 && i < sources.length)
        : sources.map((_, idx) => idx);
    if (indices.length === 0) return;

    closeSourcesPopup();

    const cardsHtml = indices.map((idx) => {
        const s = sources[idx];
        const meta = getSourceDisplayMeta(s, idx);
        const num = idx + 1;
        const badgeCls = meta.isPdf ? 'doc' : 'web';
        const domainBadge = `<span class="source-popup-domain">${escapeHtml(meta.domain)}</span>`;
        const extIcon = meta.href ? `<span class="source-popup-ext" aria-hidden="true">${uiIcon('external-link', 'ui-icon-sm')}</span>` : '';
        const bodyInner = `
            <div class="source-popup-head">
                <span class="source-drawer-num ${badgeCls}">${num}</span>
                ${domainBadge}
                ${extIcon}
            </div>
            <div class="source-popup-title">${escapeHtml(meta.title)}</div>
            ${meta.snippet ? `<p class="source-popup-snippet">${escapeHtml(meta.snippet)}</p>` : ''}
        `;
        return meta.href
            ? `<a class="source-popup-card" href="${escapeHtml(meta.href)}" target="_blank" rel="noopener noreferrer">${bodyInner}</a>`
            : `<div class="source-popup-card">${bodyInner}</div>`;
    }).join('');

    const overlay = document.createElement('div');
    overlay.className = 'sources-popup-overlay';
    overlay.setAttribute('role', 'dialog');
    overlay.setAttribute('aria-modal', 'true');
    overlay.setAttribute('aria-label', 'Sources');
    overlay.innerHTML = `
        <div class="sources-popup-card">
            <div class="sources-popup-header">
                <div class="sources-popup-heading">
                    ${uiIcon('globe', 'ui-icon-sm')}
                    <span>${highlightIndices ? `Cited ${indices.length === 1 ? 'source' : `sources (${indices.length})`}` : `Sources (${indices.length})`}</span>
                </div>
                <button type="button" class="sources-drawer-close" aria-label="Close sources">${uiIcon('x', 'ui-icon-sm')}</button>
            </div>
            <div class="sources-popup-body">${cardsHtml}</div>
        </div>
    `;

    overlay.addEventListener('click', (e) => {
        if (e.target === overlay) closeSourcesPopup();
    });
    overlay.querySelector('.sources-drawer-close')?.addEventListener('click', closeSourcesPopup);

    activeSourcesKeyHandler = (e) => {
        if (e.key === 'Escape') closeSourcesPopup();
    };
    document.addEventListener('keydown', activeSourcesKeyHandler);
    document.body.appendChild(overlay);
    activeSourcesPopupOverlay = overlay;
    if (!highlightIndices) {
        messageEl?.querySelector('.sources-summary-btn')?.setAttribute('aria-expanded', 'true');
    }
    requestAnimationFrame(() => overlay.classList.add('visible'));
}

function buildCitePillElement(nums, sources) {
    const primary = getSourceDisplayMeta(sources[nums[0]], nums[0]);
    if (nums.length === 1 && primary.href) {
        const link = document.createElement('a');
        link.className = 'cite-pill';
        link.href = primary.href;
        link.target = '_blank';
        link.rel = 'noopener noreferrer';
        link.title = primary.title;
        link.innerHTML = `<span class="cite-pill-domain">${escapeHtml(primary.domain)}</span>`;
        return link;
    }
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'cite-pill cite-pill-group';
    btn.dataset.citeIndices = nums.join(',');
    btn.title = nums.map(i => getSourceDisplayMeta(sources[i], i).title).join(' · ');
    const extra = nums.length > 1 ? `<span class="cite-pill-more">+${nums.length - 1}</span>` : '';
    btn.innerHTML = `<span class="cite-pill-domain">${escapeHtml(primary.domain)}</span>${extra}`;
    return btn;
}

function parseCitationIndices(rawText, totalSources) {
    const nums = [];
    const numMatches = String(rawText || '').match(/\d+/g) || [];
    for (const rawNum of numMatches) {
        const idx = parseInt(rawNum, 10) - 1;
        if (idx >= 0 && idx < totalSources && !nums.includes(idx)) {
            nums.push(idx);
        }
    }
    return nums;
}

function trimTrailingPunctuationGap(nodeAfterPill) {
    if (nodeAfterPill && nodeAfterPill.nodeType === Node.TEXT_NODE && nodeAfterPill.nodeValue) {
        nodeAfterPill.nodeValue = nodeAfterPill.nodeValue.replace(/^\s+([.,;:!?])/, '$1');
    }
}

function hydrateInlineCitations(containerEl, sources) {
    if (!containerEl || !Array.isArray(sources) || sources.length === 0) return;
    const mdRoot = containerEl.querySelector('.md-body') || containerEl;
    const exactCodeCiteRe = /^(?:\[\s*\d+(?:\s*,\s*\d+)*\s*\](?:\s*)?)+$/;

    // Fallback: convert standalone inline <code>[1][2]</code> citations if LLM wrapped markers in backticks
    mdRoot.querySelectorAll('code').forEach((codeEl) => {
        if (codeEl.closest('pre, a, button, .cite-pill')) return;
        const txt = (codeEl.textContent || '').trim();
        if (!txt || !exactCodeCiteRe.test(txt)) return;
        const nums = parseCitationIndices(txt, sources.length);
        if (nums.length === 0) return;
        const pill = buildCitePillElement(nums, sources);
        const nextSib = codeEl.nextSibling;
        codeEl.replaceWith(pill);
        trimTrailingPunctuationGap(nextSib);
    });

    const walker = document.createTreeWalker(mdRoot, NodeFilter.SHOW_TEXT, null);
    const textNodes = [];
    let node;
    while ((node = walker.nextNode())) {
        const parentTag = node.parentElement?.tagName;
        if (!node.nodeValue || !/\[\d/.test(node.nodeValue)) continue;
        if (parentTag === 'PRE' || parentTag === 'CODE' || parentTag === 'A' || parentTag === 'BUTTON') continue;
        if (node.parentElement?.closest('pre, code, a, button, .cite-pill')) continue;
        textNodes.push(node);
    }

    const groupRe = /((?:\[\s*\d+(?:\s*,\s*\d+)*\s*\](?:\s*(?=\[\s*\d))?)+)/g;
    for (const txtNode of textNodes) {
        const val = txtNode.nodeValue;
        groupRe.lastIndex = 0;
        let match;
        let lastIdx = 0;
        const frag = document.createDocumentFragment();
        let replacedAny = false;

        while ((match = groupRe.exec(val)) !== null) {
            const nums = parseCitationIndices(match[0], sources.length);
            if (nums.length === 0) continue;

            if (match.index > lastIdx) {
                frag.appendChild(document.createTextNode(val.slice(lastIdx, match.index)));
            }
            frag.appendChild(buildCitePillElement(nums, sources));
            lastIdx = match.index + match[0].length;
            replacedAny = true;
        }
        if (replacedAny) {
            if (lastIdx < val.length) {
                const tail = val.slice(lastIdx).replace(/^\s+([.,;:!?])/, '$1');
                frag.appendChild(document.createTextNode(tail));
            }
            const nextSib = txtNode.nextSibling;
            txtNode.parentNode?.replaceChild(frag, txtNode);
            if (lastIdx === val.length) {
                trimTrailingPunctuationGap(nextSib);
            }
        }
    }
}

function inferSearchTypeFromSources(sources) {
    if (!Array.isArray(sources) || sources.length === 0) return '';
    let hasPdf = false;
    let hasWeb = false;
    for (const s of sources) {
        const t = String(s?.type || s?.source_type || '').toLowerCase();
        if (t.includes('pdf') || t.includes('doc')) hasPdf = true;
        if (t.includes('web') || (s?.url && /^https?:/i.test(String(s.url)))) hasWeb = true;
    }
    if (hasPdf && hasWeb) return 'Hybrid Search';
    if (hasPdf) return 'PDF Document';
    if (hasWeb) return 'Web Search';
    return '';
}

function buildSourceBadge(searchTypeUsed, routingMeta = null, sources = null) {
    let baseBadges = '';
    if (searchTypeUsed) {
        const type = String(searchTypeUsed).toLowerCase();
        if (type === 'conversation' || type.includes('direct') || type.includes('no results') || type === 'none') {
            baseBadges = '';
        } else if (type.includes('hybrid')) {
            baseBadges = '<span class="src doc">Documents</span><span class="src web">Web</span>';
        } else if (type.includes('pdf') || type.includes('document') || type.includes('closed')) {
            baseBadges = '<span class="src doc">Documents</span>';
        } else if (type.includes('web') || type.includes('open')) {
            baseBadges = '<span class="src web">Web</span>';
        } else {
            baseBadges = '';
        }
    }
    const sourcesBtn = buildSourcesDrawerBtnHtml(sources);
    return `${baseBadges}${sourcesBtn}${buildTelemetryChips(routingMeta)}`;
}

function buildAssistantActionBar() {
    return `
        <div class="msg-actions-group">
            <button type="button" class="msg-action-icon-btn copy-msg-btn" aria-label="Copy response" title="Copy response">${uiIcon('copy')}</button>
            <button type="button" class="msg-action-icon-btn tts-msg-btn" aria-label="Read aloud" title="Read aloud">${uiIcon('volume')}</button>
            <button type="button" class="msg-action-icon-btn thumbs-up-btn" aria-label="Helpful" aria-pressed="false">${uiIcon('thumbs-up')}</button>
            <button type="button" class="msg-action-icon-btn thumbs-down-btn" aria-label="Not helpful" aria-pressed="false">${uiIcon('thumbs-down')}</button>
        </div>
    `;
}

async function buildMessageElement(role, content, filename = null, searchTypeUsed = null, resumeAnalysis = null, deferCodeCopyScan = false, sources = null) {
    const messageDiv = document.createElement('div');
    let finalContent = content;
    if (role === 'assistant') finalContent = cleanDualMindResponse(content);
    messageDiv.className = `message message-row ${role}`;

    let attachmentHTML = '';
    const attachedList = Array.isArray(filename)
        ? filename.filter(Boolean)
        : (filename ? [filename] : []);
    if (attachedList.length > 0) {
        const itemsHtml = attachedList
            .map(name => `<span class="user-attachment-tag">${uiIcon('file', 'ui-icon-sm')} <span>${escapeHtml(name)}</span></span>`)
            .join('');
        attachmentHTML = `<div class="user-attachment-list">${itemsHtml}</div>`;
    }

    if (role === 'user') {
        messageDiv.innerHTML = `<div class="message-content user-bubble"><span>${escapeHtml(finalContent).replace(/\n/g, '<br>')}</span>${attachmentHTML}</div>`;
    } else {
        const atsData = resumeAnalysis || tryParseResumeAnalysis(finalContent);
        if (atsData && atsData.overall_score) {
            const scoreCardHtml = renderResumeScoreCard(atsData);
            messageDiv.innerHTML = `
                <div class="assistant-avatar" aria-hidden="true">${BRAND_MARK_SVG}</div>
                <div class="message-content assistant-content-col">
                    ${scoreCardHtml}
                    <div class="assistant-footer-row">
                        ${buildAssistantActionBar()}
                        <div class="source-badge-container">
                            <span class="src doc">Documents</span>
                        </div>
                    </div>
                </div>
            `;
        } else {
            const isCasual = isCasualConversation(finalContent);
            let renderedContent;

            if (isCasual) {
                renderedContent = `<div class="md-body">${escapeHtml(finalContent).replace(/\n/g, '<br>')}</div>`;
            } else {
                renderedContent = await renderMarkdown(finalContent);
                if (!deferCodeCopyScan) {
                    setTimeout(() => {
                        addCopyButtonsToCodeBlocks();
                    }, 80);
                }
            }

            const resolvedType = searchTypeUsed || inferSearchTypeFromSources(sources);
            const sourceBadge = buildSourceBadge(resolvedType, null, sources);
            const actionBar = buildAssistantActionBar();

            messageDiv._sourcesList = Array.isArray(sources) ? sources : [];
            messageDiv.innerHTML = `
                <div class="assistant-avatar" aria-hidden="true">${BRAND_MARK_SVG}</div>
                <div class="message-content assistant-content-col">
                    ${renderedContent}
                    <div class="assistant-footer-row">
                        ${actionBar}
                        <div class="source-badge-container">${sourceBadge}</div>
                    </div>
                </div>
            `;
            if (!isCasual) {
                hydrateInlineCitations(messageDiv, messageDiv._sourcesList);
            }
        }

        bindAssistantActions(messageDiv, finalContent);
    }

    return messageDiv;
}

async function addMessageToChat(role, content, filename = null, searchTypeUsed = null, resumeAnalysis = null, sources = null) {
    if (!messagesDiv) return;
    syncEmptyState(false);

    const messageDiv = await buildMessageElement(role, content, filename, searchTypeUsed, resumeAnalysis, false, sources);
    messagesDiv.appendChild(messageDiv);
    messagesDiv.scrollTop = messagesDiv.scrollHeight;
    updateScrollBottomBtn();
}

function bindAssistantActions(messageEl, rawText) {
    const footerRow = messageEl.querySelector('.assistant-footer-row');
    messageEl.querySelector('.sources-summary-btn')?.addEventListener('click', (e) => {
        e.stopPropagation();
        renderSourcesDrawer(messageEl, messageEl._sourcesList || []);
    });
    messageEl.querySelectorAll('.cite-pill-group').forEach((btn) => {
        btn.addEventListener('click', (e) => {
            e.stopPropagation();
            const idxs = (btn.dataset.citeIndices || '')
                .split(',')
                .map(n => parseInt(n, 10))
                .filter(n => !Number.isNaN(n));
            renderSourcesDrawer(messageEl, messageEl._sourcesList || [], idxs.length ? idxs : null);
        });
    });
    const copyBtn = messageEl.querySelector('.copy-msg-btn');
    if (copyBtn) {
        copyBtn.onclick = async () => {
            try {
                await navigator.clipboard.writeText(rawText);
                copyBtn.innerHTML = uiIcon('check');
                copyBtn.classList.add('active');
                showToast('Response copied', 'success', 2000);
                setTimeout(() => {
                    copyBtn.innerHTML = uiIcon('copy');
                    copyBtn.classList.remove('active');
                }, 2000);
            } catch (err) {
                showToast('Failed to copy', 'error');
            }
        };
    }

    const ttsBtn = messageEl.querySelector('.tts-msg-btn');
    if (ttsBtn) {
        ttsBtn.onclick = () => {
            if ('speechSynthesis' in window) {
                if (window.speechSynthesis.speaking) {
                    window.speechSynthesis.cancel();
                    ttsBtn.classList.remove('active');
                    return;
                }
                const clean = rawText.replace(/[#*`_~\[\]]/g, '').slice(0, 1500);
                const utter = new SpeechSynthesisUtterance(clean);
                utter.onend = () => ttsBtn.classList.remove('active');
                utter.onerror = () => ttsBtn.classList.remove('active');
                window.speechSynthesis.speak(utter);
                ttsBtn.classList.add('active');
            }
        };
    }

    const upBtn = messageEl.querySelector('.thumbs-up-btn');
    const downBtn = messageEl.querySelector('.thumbs-down-btn');
    const syncFeedbackRow = () => {
        if (!footerRow) return;
        const anyActive = upBtn?.classList.contains('active') || downBtn?.classList.contains('active');
        footerRow.classList.toggle('has-active-feedback', Boolean(anyActive));
        upBtn?.setAttribute('aria-pressed', String(Boolean(upBtn?.classList.contains('active'))));
        downBtn?.setAttribute('aria-pressed', String(Boolean(downBtn?.classList.contains('active'))));
    };
    if (upBtn) {
        upBtn.onclick = () => {
            upBtn.classList.toggle('active');
            if (downBtn) downBtn.classList.remove('active');
            syncFeedbackRow();
            showToast('Feedback noted', 'info', 1800);
        };
    }
    if (downBtn) {
        downBtn.onclick = () => {
            downBtn.classList.toggle('active');
            if (upBtn) upBtn.classList.remove('active');
            syncFeedbackRow();
            showToast('Feedback noted', 'info', 1800);
        };
    }
}

// ============================================================================
// STREAMING ASSISTANT MESSAGE BUILDER
// ============================================================================
function createStreamingAssistantMessage(initialMode = null) {
    if (!messagesDiv) return null;
    syncEmptyState(false);

    const messageDiv = document.createElement('div');
    messageDiv.className = 'message message-row assistant';

    const avatarDiv = document.createElement('div');
    avatarDiv.className = 'assistant-avatar';
    avatarDiv.setAttribute('aria-hidden', 'true');
    avatarDiv.innerHTML = BRAND_MARK_SVG;

    const contentDiv = document.createElement('div');
    contentDiv.className = 'message-content assistant-content-col';

    const bodyDiv = document.createElement('div');
    bodyDiv.className = 'md-body streaming-body';

    const textSpan = document.createElement('span');
    textSpan.className = 'streaming-text';

    const cursorSpan = document.createElement('span');
    cursorSpan.className = 'streaming-cursor';

    bodyDiv.appendChild(textSpan);
    bodyDiv.appendChild(cursorSpan);

    const footerRow = document.createElement('div');
    footerRow.className = 'assistant-footer-row';

    const actionContainer = document.createElement('div');
    actionContainer.className = 'action-bar-container';

    const badgeContainer = document.createElement('div');
    badgeContainer.className = 'source-badge-container';
    if (initialMode) {
        badgeContainer.innerHTML = buildSourceBadge(initialMode);
    }

    footerRow.appendChild(actionContainer);
    footerRow.appendChild(badgeContainer);

    contentDiv.appendChild(bodyDiv);
    contentDiv.appendChild(footerRow);

    messageDiv.appendChild(avatarDiv);
    messageDiv.appendChild(contentDiv);
    messagesDiv.appendChild(messageDiv);
    messagesDiv.scrollTop = messagesDiv.scrollHeight;
    updateScrollBottomBtn();

    let accumulatedText = '';
    let pendingQueue = '';
    let rafTimer = null;
    let renderedAts = false;

    const flushVisualText = () => {
        textSpan.innerHTML = escapeHtml(accumulatedText).replace(/\n/g, '<br>');
        messagesDiv.scrollTop = messagesDiv.scrollHeight;
        updateScrollBottomBtn();
    };

    const scheduleDrain = () => {
        if (rafTimer !== null) return;
        const step = () => {
            rafTimer = null;
            if (renderedAts || !pendingQueue) return;
            // Adaptive smooth pacing: letter/word cadence when queue is small, catches up fast on bursts
            const qLen = pendingQueue.length;
            let take = qLen > 180 ? Math.ceil(qLen / 5) : (qLen > 48 ? 6 : 3);
            if (take < qLen) {
                const spaceIdx = pendingQueue.indexOf(' ', take);
                if (spaceIdx !== -1 && spaceIdx - take <= 5) {
                    take = spaceIdx + 1;
                }
            }
            accumulatedText += pendingQueue.slice(0, take);
            pendingQueue = pendingQueue.slice(take);
            flushVisualText();
            if (pendingQueue) {
                rafTimer = requestAnimationFrame(step);
            }
        };
        rafTimer = requestAnimationFrame(step);
    };

    return {
        messageEl: messageDiv,
        updateSourceBadge(searchType, routingMeta = null, sources = null) {
            if (Array.isArray(sources)) messageDiv._sourcesList = sources;
            badgeContainer.innerHTML = buildSourceBadge(searchType, routingMeta, messageDiv._sourcesList || sources);
        },
        appendToken(token) {
            if (renderedAts || !token) return;
            pendingQueue += token;
            scheduleDrain();
        },
        renderAtsCard(atsData) {
            renderedAts = true;
            pendingQueue = '';
            if (rafTimer !== null) { cancelAnimationFrame(rafTimer); rafTimer = null; }
            if (cursorSpan.parentNode) cursorSpan.remove();
            bodyDiv.innerHTML = renderResumeScoreCard(atsData);
            badgeContainer.innerHTML = `<span class="src doc">Documents</span>`;
            messagesDiv.scrollTop = messagesDiv.scrollHeight;
            updateScrollBottomBtn();
        },
        async finalize(finalText, searchTypeUsed, resumeData, routingMeta = null, sources = null, artifact = null) {
            if (rafTimer !== null) { cancelAnimationFrame(rafTimer); rafTimer = null; }
            if (pendingQueue) {
                accumulatedText += pendingQueue;
                pendingQueue = '';
            }
            if (cursorSpan.parentNode) cursorSpan.remove();
            const textToUse = finalText || accumulatedText;
            const atsData = resumeData || tryParseResumeAnalysis(textToUse);

            if (atsData && atsData.overall_score) {
                bodyDiv.innerHTML = renderResumeScoreCard(atsData);
                badgeContainer.innerHTML = `<span class="src doc">Documents</span>`;
            } else {
                const clean = cleanDualMindResponse(textToUse);
                const displayClean = (clean && clean.trim())
                    ? clean
                    : 'No response was generated. Please check your model settings and try again.';
                const effectiveText = (textToUse && textToUse.trim()) ? textToUse : displayClean;
                const isCasual = isCasualConversation(displayClean);
                if (isCasual) {
                    bodyDiv.innerHTML = escapeHtml(displayClean).replace(/\n/g, '<br>');
                } else {
                    bodyDiv.innerHTML = await renderMarkdown(displayClean);
                    setTimeout(() => addCopyButtonsToCodeBlocks(), 80);
                }
                if (Array.isArray(sources)) messageDiv._sourcesList = sources;
                const effectiveSources = messageDiv._sourcesList || sources || [];
                if (!isCasual) {
                    hydrateInlineCitations(bodyDiv, effectiveSources);
                }
                badgeContainer.innerHTML = buildSourceBadge(searchTypeUsed, routingMeta, effectiveSources);
                actionContainer.innerHTML = buildAssistantActionBar();
                bindAssistantActions(messageDiv, effectiveText);
                if (artifact && artifact.id) {
                    appendArtifactBanner(messageDiv, artifact);
                }
                messagesDiv.scrollTop = messagesDiv.scrollHeight;
                updateScrollBottomBtn();
                return;
            }

            actionContainer.innerHTML = buildAssistantActionBar();
            bindAssistantActions(messageDiv, textToUse);
            if (artifact && artifact.id) {
                appendArtifactBanner(messageDiv, artifact);
            }
            messagesDiv.scrollTop = messagesDiv.scrollHeight;
            updateScrollBottomBtn();
        }
    };
}

// ============================================================================
// SEND MESSAGE (SSE Streaming with 0ms Optimistic UI)
// ============================================================================
async function sendMessage() {
    const text = messageInput?.value.trim();
    if (!text) return;
    const queuedAttachments = [...pendingAttachments];
    const hasFiles = queuedAttachments.length > 0;
    const displayNames = queuedAttachments.map(a => a.safeFilename || a.filename);
    let uploadedNames = [...displayNames];

    // 1. INSTANT 0ms OPTIMISTIC UI:
    // Immediately clear input & composer badges, append user message, and show typing indicator
    messageInput.value = '';
    messageInput.style.height = 'auto';
    clearComposerAttachments(false);
    updateSendButtonState();
    if (sendBtn) sendBtn.disabled = true;

    await addMessageToChat('user', text, displayNames.length ? displayNames : null);
    const hasPendingUpload = queuedAttachments.some(item => item.status !== 'ready' && item.status !== 'error');
    showTyping({
        uploadingFiles: hasPendingUpload ? queuedAttachments.length : 0,
    });

    // 2. Prepare title for new thread
    const shortTitle = text.length > 32 ? text.substring(0, 32).trim() + '...' : text;
    const isNewChat = !currentSessionId;

    if (isNewChat && chatTitleSpan) {
        chatTitleSpan.innerText = shortTitle;
    }

    // Kick off any pending uploads that didn't eager-upload yet (if session already exists)
    const uploadPromises = queuedAttachments.map(item => {
        if (item.promise && item.status !== 'error') {
            return item.promise
                .then(data => ({ item, data, err: null }))
                .catch(err => ({ item, data: null, err }));
        }
        if (currentSessionId) {
            return uploadFile(item.file, currentSessionId, { silent: true })
                .then(data => ({ item, data, err: null }))
                .catch(err => ({ item, data: null, err }));
        }
        return null;
    });

    // 3. Auto-create session on the fly if starting a new chat (runs concurrently with eager upload)
    if (isNewChat) {
        try {
            const sessRes = await authFetch(`${API_URL}/chat/sessions`, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ title: shortTitle })
            });
            if (sessRes.status === 401) { doLogout(); return; }
            const sessData = await sessRes.json();
            if (sessRes.ok && sessData.session) {
                currentSessionId = sessData.session.id;
                if (!isIncognito) {
                    localStorage.setItem('dm_active_session_id', String(currentSessionId));
                }
                currentSessionDocuments = [];
                // Prepend to allSessions smoothly without full reload/flicker
                const newSessObj = {
                    ...sessData.session,
                    title: sessData.session.title || shortTitle
                };
                allSessions = [newSessObj, ...(allSessions || []).filter(s => s.id !== newSessObj.id)];
                renderSessionList(allSessions);
            } else {
                hideTyping();
                showToast('Failed to start chat session', 'error');
                if (sendBtn) sendBtn.disabled = false;
                return;
            }
        } catch (e) {
            hideTyping();
            showToast('Unable to reach server', 'error');
            if (sendBtn) sendBtn.disabled = false;
            return;
        }
    }

    // 4. Handle multi-file uploads if present
    if (hasFiles) {
        try {
            const resolvedNames = [];
            const settled = await Promise.all(
                queuedAttachments.map(async (item, idx) => {
                    let resObj = uploadPromises[idx] ? await uploadPromises[idx] : null;
                    if (resObj && resObj.err) throw resObj.err;
                    let data = resObj ? resObj.data : null;
                    if (!data) {
                        data = await uploadFile(item.file, currentSessionId, { silent: true });
                    }
                    const finalName = (data && data.filename) ? data.filename : (item.safeFilename || item.filename);
                    item.aborted = true;
                    if (finalName && item.sessionIdAtStart !== currentSessionId && token !== 'demo_token') {
                        await authFetch(`${API_URL}/chat/sessions/${currentSessionId}/attach?filename=${encodeURIComponent(finalName)}`, {
                            method: 'POST'
                        }).catch(() => {});
                    }
                    if (finalName && !currentSessionDocuments.some(d => (d.filename || d) === finalName)) {
                        currentSessionDocuments.push({ filename: finalName });
                    }
                    return finalName;
                })
            );
            for (const nm of settled) {
                if (nm && !resolvedNames.includes(nm)) resolvedNames.push(nm);
            }
            uploadedNames = resolvedNames;
        } catch (err) {
            for (const item of queuedAttachments) item.aborted = true;
            hideTyping();
            await addMessageToChat('assistant', `❌ Document upload failed: ${err.message}`);
            if (sendBtn) sendBtn.disabled = false;
            updateSendButtonState();
            return;
        }
    }

    const primaryUploadedDoc = uploadedNames.length ? uploadedNames[0] : null;
    const attachmentPayloads = uploadedNames.map((name, idx) => ({
        filename: name,
        mime_type: inferAttachmentMimeType(name, queuedAttachments[idx]?.file?.type)
    }));

    // 5. Send message query to LLM via direct SSE HTTP stream (with idle watchdog)
    let streamingMsg = null;
    const sseAbort = new AbortController();
    let sseIdleTimer = null;
    const resetSseWatchdog = () => {
        if (sseIdleTimer) clearTimeout(sseIdleTimer);
        sseIdleTimer = setTimeout(() => sseAbort.abort(), 45000);
    };
    resetSseWatchdog();
    try {
        const streamUrl = `${API_URL}/chat/sessions/${currentSessionId}/messages/stream`;
        const res = await authFetch(streamUrl, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            signal: sseAbort.signal,
            body: JSON.stringify({
                question: text,
                search_type: currentMode,
                include_sources: true,
                uploaded_document: primaryUploadedDoc,
                attachments: attachmentPayloads.length ? attachmentPayloads : undefined,
                model: currentSelectedModel || undefined,
                deep_research: Boolean(isDeepResearchMode),
                incognito: isIncognito
            })
        });

        if (res.status === 401) { doLogout(); return; }

        if (!res.ok) {
            hideTyping();
            const errJson = await res.json().catch(() => ({}));
            const errMsg = errJson.detail || errJson.message || 'Sorry, something went wrong.';
            await addMessageToChat('assistant', errMsg);
            return;
        }

        // Initialize streaming reader
        const reader = res.body.getReader();
        const decoder = new TextDecoder('utf-8');
        let buffer = '';
        let streamStarted = false;
        let lastMetadata = null;
        let atsResult = null;
        let createdArtifact = null;
        let fullAnswer = '';
        let streamErrorMsg = '';
        let receivedDone = false;
        const targetSessionId = currentSessionId;

        while (true) {
            const { value, done } = await reader.read();
            resetSseWatchdog();
            if (value) {
                buffer += decoder.decode(value, { stream: !done });
            } else if (done) {
                buffer += decoder.decode();
            }

            const lines = buffer.split(/\r?\n\r?\n/);
            buffer = done ? '' : (lines.pop() || '');

            for (const line of lines) {
                const trimmed = line.trim();
                if (!trimmed || trimmed.startsWith(':') || !trimmed.startsWith('data:')) continue;
                const jsonStr = trimmed.replace(/^data:\s*/, '').trim();
                if (!jsonStr) continue;

                try {
                    const event = JSON.parse(jsonStr);

                    // If user navigated away to another session during stream, avoid polluting view
                    if (currentSessionId !== targetSessionId) break;

                    if (event.type === 'status') {
                        if (!streamStarted) {
                            updateTypingFromStatus(event);
                        }
                    } else if (event.type === 'metadata') {
                        lastMetadata = event;
                        if (streamingMsg) {
                            streamingMsg.updateSourceBadge(
                                event.search_type_used || '',
                                event.routing_metadata || null,
                                event.sources || null
                            );
                        } else {
                            updateTypingFromMetadata(event);
                        }
                    } else if (event.type === 'token' || event.type === 'ats_card') {
                        if (!streamStarted) {
                            hideTyping();
                            streamingMsg = createStreamingAssistantMessage(
                                lastMetadata?.search_type_used || currentMode
                            );
                            if (lastMetadata && streamingMsg) {
                                streamingMsg.updateSourceBadge(
                                    lastMetadata.search_type_used || '',
                                    lastMetadata.routing_metadata || null,
                                    lastMetadata.sources || null
                                );
                            }
                            streamStarted = true;
                        }
                        if (event.type === 'token') {
                            if (streamingMsg) {
                                streamingMsg.appendToken(event.chunk);
                            }
                            fullAnswer += event.chunk;
                        } else {
                            atsResult = event.resume_analysis;
                            if (streamingMsg) {
                                streamingMsg.renderAtsCard(atsResult);
                            }
                        }
                    } else if (event.type === 'done') {
                        receivedDone = true;
                        if (event.full_answer) fullAnswer = event.full_answer;
                        if (event.resume_analysis) atsResult = event.resume_analysis;
                        if (event.artifact) createdArtifact = event.artifact;
                        if (event.routing_metadata || event.sources || event.search_type_used) {
                            lastMetadata = {
                                ...(lastMetadata || {}),
                                ...(event.routing_metadata ? { routing_metadata: event.routing_metadata } : {}),
                                ...(Array.isArray(event.sources) ? { sources: event.sources } : {}),
                                ...(event.search_type_used ? { search_type_used: event.search_type_used } : {}),
                            };
                        }
                        if (event.session_title && !isIncognito && currentSessionId === targetSessionId) {
                            if (chatTitleSpan) chatTitleSpan.innerText = event.session_title;
                            const titledSess = (allSessions || []).find(s => s.id === targetSessionId);
                            if (titledSess) titledSess.title = event.session_title;
                        }
                        if (streamingMsg) {
                            streamingMsg.updateSourceBadge(
                                event.search_type_used || lastMetadata?.search_type_used || '',
                                event.routing_metadata || lastMetadata?.routing_metadata || null,
                                event.sources || lastMetadata?.sources || null
                            );
                        }
                    } else if (event.type === 'error') {
                        console.error('SSE Stream error:', event.message);
                        streamErrorMsg = event.message || 'Stream error occurred.';
                        if (!streamStarted) {
                            hideTyping();
                            await addMessageToChat('assistant', `\u26a0\ufe0f ${streamErrorMsg}`);
                            streamStarted = true;
                        }
                    }
                } catch (pe) {
                    console.warn('SSE Chunk parse error:', pe, jsonStr);
                }
            }
            if (done) break;
        }

        if (!receivedDone && !fullAnswer.trim() && !atsResult && !streamErrorMsg) {
            streamErrorMsg = 'Response stream ended unexpectedly. Please try again.';
        }

        hideTyping();
        if (streamingMsg && currentSessionId === targetSessionId) {
            const finalSearchType = lastMetadata?.search_type_used || '';
            let finalText = fullAnswer;
            if (streamErrorMsg) {
                finalText = (finalText && finalText.trim())
                    ? `${finalText}\n\n\u26a0\ufe0f ${streamErrorMsg}`
                    : `\u26a0\ufe0f ${streamErrorMsg}`;
            }
            await streamingMsg.finalize(
                finalText,
                finalSearchType,
                atsResult,
                lastMetadata?.routing_metadata || null,
                lastMetadata?.sources || null,
                createdArtifact
            );
        } else if (!streamStarted && currentSessionId === targetSessionId) {
            await addMessageToChat(
                'assistant',
                streamErrorMsg ? `\u26a0\ufe0f ${streamErrorMsg}` : (fullAnswer || 'No response generated.'),
                null,
                lastMetadata?.search_type_used || '',
                atsResult,
                lastMetadata?.sources || null
            );
        }

        // Invalidate cached messages for this session so switching back reflects the saved turn
        if (targetSessionId) sessionMessagesCache.delete(String(targetSessionId));

        // Keep current session at the top of the sidebar list smoothly
        if (allSessions && allSessions.length > 0) {
            const sIdx = allSessions.findIndex(s => s.id === targetSessionId);
            if (sIdx > -1) {
                const [sObj] = allSessions.splice(sIdx, 1);
                sObj.updated_at = new Date().toISOString();
                allSessions.unshift(sObj);
                renderSessionList(allSessions);
                writeCachedSessionsList(allSessions);
            }
        }
    } catch (err) {
        hideTyping();
        console.error('sendMessage stream error:', err);
        const timeoutMsg = err?.name === 'AbortError'
            ? '\u26a0\ufe0f Response timed out after 45s. Please try again.'
            : '\u26a0\ufe0f Connection error. Please check if the server is running.';
        if (streamingMsg) {
            await streamingMsg.finalize(timeoutMsg, 'Conversation', null);
        } else {
            await addMessageToChat('assistant', timeoutMsg, null, 'Conversation');
        }
    } finally {
        if (sseIdleTimer) clearTimeout(sseIdleTimer);
        if (sendBtn) sendBtn.disabled = false;
        updateSendButtonState();
        messageInput?.focus();
    }
}

// ============================================================================
// SESSION MANAGEMENT (With In-App Modals)
// ============================================================================
async function renderMessagesBatch(messages) {
    if (!messagesDiv) return;
    if (!messages || messages.length === 0) {
        messagesDiv.innerHTML = '';
        syncEmptyState(true);
        return;
    }
    syncEmptyState(false);
    const builtNodes = await Promise.all(
        messages.map(msg => {
            const msgSources = Array.isArray(msg.sources) ? msg.sources : (Array.isArray(msg.metadata?.sources) ? msg.metadata.sources : null);
            const searchType = msg.metadata?.search_type_used || inferSearchTypeFromSources(msgSources) || null;
            const rawContent = msg.content || msg.answer || msg.response || '';
            const msgFiles = (Array.isArray(msg.metadata?.filenames) && msg.metadata.filenames.length)
                ? msg.metadata.filenames
                : msg.metadata?.filename;
            return buildMessageElement(msg.role, rawContent, msgFiles, searchType, null, true, msgSources);
        })
    );
    const frag = document.createDocumentFragment();
    for (const node of builtNodes) {
        frag.appendChild(node);
    }
    messagesDiv.innerHTML = '';
    messagesDiv.appendChild(frag);
    addCopyButtonsToCodeBlocks();
    messagesDiv.scrollTop = messagesDiv.scrollHeight;
    updateScrollBottomBtn();
}

function scheduleSessionPrefetch(sessionId) {
    if (!sessionId || isIncognito || token === 'demo_token') return;
    if (getCachedSessionData(sessionId)) return;
    if (prefetchTimer) clearTimeout(prefetchTimer);
    prefetchTimer = setTimeout(async () => {
        prefetchTimer = null;
        if (!token || token === 'demo_token' || isIncognito || currentSessionId === sessionId) return;
        if (getCachedSessionData(sessionId)) return;
        try {
            const res = await authFetch(`${API_URL}/chat/sessions/${sessionId}/messages?include_documents=true`);
            if (!res.ok) return;
            const data = await res.json();
            if (Array.isArray(data.messages)) {
                setCachedSessionData(sessionId, data.messages, data.documents || []);
            }
        } catch {
            // Silent best-effort prefetch
        }
    }, 90);
}

async function loadSession(sessionId) {
    closeLibraryView({ restoreTitle: false });
    if (sessionId === currentSessionId) return;
    if (activeSessionAbort) {
        activeSessionAbort.abort();
        activeSessionAbort = null;
    }
    const loadSeq = ++activeSessionLoadSeq;
    currentSessionId = sessionId;
    if (!isIncognito && token !== 'demo_token') {
        localStorage.setItem('dm_active_session_id', String(sessionId));
    }

    // Immediately show title and highlight active sidebar row (0ms)
    const sessionInfo = allSessions.find(s => s.id === sessionId);
    if (sessionInfo && chatTitleSpan) {
        chatTitleSpan.innerText = sessionInfo.title;
    }
    renderSessionList(allSessions);
    closeMobileSidebar();

    try {
        if (token === 'demo_token') {
            if (messagesDiv) {
                messagesDiv.innerHTML = '';
                if (sessionId === 'sess_1') {
                    await addMessageToChat('user', 'What are the key career highlights and biography of Virat Kohli?', 'virat_kohli_bio.pdf');
                    await addMessageToChat('assistant', `## Career Highlights\n\n- **Made his Test debut in 2011**\n- **Became the captain of the Indian team in 2014**\n- **Plays for Royal Challengers Bengaluru in the Indian Premier League**\n\n## Personal Life and Education\n\nThere is no information available about **Virat Kohli**'s 12th grade details in the provided context. However, it is mentioned that **Ajay Raj** has 12th grade details, but this is not relevant to **Virat Kohli**.\n\n## Biography\n\n**Virat Kohli** is a renowned Indian cricketer, known for his exceptional skills on the field. His biography can be summarized as follows:\n\n- Born on 5 November 1988 in Delhi\n- Developed an interest in cricket at a young age\n- Joined the West Delhi Cricket Academy at nine\n- Made his Test debut in 2011 and became the captain of the Indian team in 2014`, null, 'hybrid');
                } else {
                    await addMessageToChat('user', 'Explain reciprocal rank fusion (RRF) in hybrid RAG architecture.');
                    await addMessageToChat('assistant', `### Reciprocal Rank Fusion (RRF)\n\n**RRF** combines search scores from dense vector search (semantic similarity) and sparse keyword search (BM25):\n\n$$\\text{RRF Score}(d) = \\sum_{m \\in M} \\frac{1}{k + r_m(d)}$$\n\nWhere:\n- $k$ is a ranking constant (usually 60)\n- $r_m(d)$ is the document rank in model $m$\n\nThis ensures balanced, multi-source retrieval with zero single-model bias.`, null, 'hybrid');
                }
                messagesDiv.scrollTop = messagesDiv.scrollHeight;
            }
            return;
        }

        // Instant cached render (SWR) when valid user-scoped entry exists
        const cachedEntry = getCachedSessionData(sessionId);
        let renderedCachedCount = -1;
        if (cachedEntry) {
            currentSessionDocuments = cachedEntry.documents || [];
            await renderMessagesBatch(cachedEntry.messages);
            if (loadSeq !== activeSessionLoadSeq || currentSessionId !== sessionId) return;
            renderedCachedCount = cachedEntry.messages.length;
        } else if (messagesDiv) {
            messagesDiv.innerHTML = '';
        }

        const controller = new AbortController();
        activeSessionAbort = controller;
        const res = await authFetch(
            `${API_URL}/chat/sessions/${sessionId}/messages?include_documents=true`,
            { signal: controller.signal }
        );
        if (loadSeq !== activeSessionLoadSeq || currentSessionId !== sessionId) return;
        if (res.status === 401) { doLogout(); return; }
        if (!res.ok) {
            if (res.status === 404) {
                sessionMessagesCache.delete(String(sessionId));
                localStorage.removeItem('dm_active_session_id');
                currentSessionId = null;
            }
            showToast('Unable to load chat messages right now', 'error');
            return;
        }
        const data = await res.json();
        if (loadSeq !== activeSessionLoadSeq || currentSessionId !== sessionId) return;

        const freshMsgs = Array.isArray(data.messages) ? data.messages : [];
        const freshDocs = Array.isArray(data.documents) ? data.documents : [];
        currentSessionDocuments = freshDocs;
        setCachedSessionData(sessionId, freshMsgs, freshDocs);

        // Only re-render DOM if there wasn't a cache hit or message count changed
        if (renderedCachedCount === -1 || freshMsgs.length !== renderedCachedCount) {
            await renderMessagesBatch(freshMsgs);
        }
    } catch (err) {
        if (err && err.name === 'AbortError') return;
        console.error('Error loading session:', err);
    } finally {
        if (activeSessionAbort && loadSeq === activeSessionLoadSeq) {
            activeSessionAbort = null;
        }
    }
}

function syncSidebarLogoButtonState() {
    const logoBtn = document.getElementById('sidebarBrandLogoBtn');
    if (!logoBtn) return;
    const isCollapsed = window.innerWidth >= 768 && Boolean(sidebar?.classList.contains('collapsed'));
    logoBtn.setAttribute('aria-label', isCollapsed ? 'Expand sidebar' : 'DualMind home');
    logoBtn.setAttribute('title', isCollapsed ? 'Expand sidebar' : 'DualMind');
}

function toggleSidebar() {
    if (!sidebar) return;
    const isMobile = window.innerWidth < 768;
    const backdrop = document.getElementById('drawerBackdrop');
    if (isMobile) {
        const isOpen = sidebar.classList.toggle('open');
        backdrop?.classList.toggle('visible', isOpen);
        document.getElementById('drawerToggleBtn')?.setAttribute('aria-expanded', String(isOpen));
        document.getElementById('railHistoryBtn')?.setAttribute('aria-expanded', String(isOpen));
    } else {
        sidebar.classList.toggle('collapsed');
        const isCollapsed = sidebar.classList.contains('collapsed');
        localStorage.setItem('sidebar_collapsed', String(isCollapsed));
        backdrop?.classList.remove('visible');
        document.getElementById('drawerToggleBtn')?.setAttribute('aria-expanded', String(!isCollapsed));
        document.getElementById('railHistoryBtn')?.setAttribute('aria-expanded', String(!isCollapsed));
    }
    syncSidebarLogoButtonState();
}

function closeMobileSidebar() {
    if (window.innerWidth < 768 && sidebar) {
        sidebar.classList.remove('open');
        document.getElementById('drawerBackdrop')?.classList.remove('visible');
        document.getElementById('drawerToggleBtn')?.setAttribute('aria-expanded', 'false');
        document.getElementById('railHistoryBtn')?.setAttribute('aria-expanded', 'false');
    }
}

function getPinnedSessionIds() {
    try { return new Set(JSON.parse(localStorage.getItem('dualmind_pinned_sessions') || '[]').map(String)); }
    catch { return new Set(); }
}

function savePinnedSessionIds(pinned) {
    localStorage.setItem('dualmind_pinned_sessions', JSON.stringify([...pinned]));
}

function formatRelativeTime(dateInput) {
    if (!dateInput) return '';
    const d = new Date(dateInput);
    if (Number.isNaN(d.getTime())) return '';
    const diffMs = Date.now() - d.getTime();
    const diffMin = Math.floor(diffMs / 60000);
    if (diffMin < 1) return 'now';
    if (diffMin < 60) return `${diffMin}m`;
    const diffHr = Math.floor(diffMin / 60);
    if (diffHr < 24) return `${diffHr}h`;
    const diffDay = Math.floor(diffHr / 24);
    if (diffDay < 7) return `${diffDay}d`;
    return d.toLocaleDateString(undefined, { month: 'short', day: 'numeric' });
}

function getSessionDateGroup(dateInput) {
    if (!dateInput) return 'Older';
    const d = new Date(dateInput);
    if (Number.isNaN(d.getTime())) return 'Older';
    const now = new Date();
    const startOfToday = new Date(now.getFullYear(), now.getMonth(), now.getDate()).getTime();
    const startOfYesterday = startOfToday - 86400000;
    const startOfLast7Days = startOfToday - 7 * 86400000;
    const t = d.getTime();
    if (t >= startOfToday) return 'Today';
    if (t >= startOfYesterday) return 'Yesterday';
    if (t >= startOfLast7Days) return 'Previous 7 Days';
    return 'Older';
}

function formatSessionTitle(rawTitle) {
    const trimmed = String(rawTitle || '').trim();
    if (!trimmed) return 'Untitled';
    return trimmed.replace(/^[a-z]/, ch => ch.toUpperCase());
}

function applyPlatformShortcutHints() {
    const plat = (navigator.userAgentData?.platform || navigator.platform || navigator.userAgent || '').toLowerCase();
    const isMac = /mac|iphone|ipad|ipod/.test(plat);
    const newChatHint = document.getElementById('newChatShortcutHint');
    const searchHint = document.getElementById('searchShortcutHint');
    if (newChatHint) newChatHint.textContent = isMac ? '⌘N' : 'Alt N';
    if (searchHint) searchHint.textContent = isMac ? '⌘K' : 'Ctrl K';
}

function renderSessionSkeletons(count = 6) {
    let html = '';
    for (let i = 0; i < count; i++) {
        html += '<div class="skeleton-row" aria-hidden="true"><div class="skeleton-line title"></div><div class="skeleton-line meta"></div></div>';
    }
    return html;
}

async function loadSessions(shouldSelectFirst = false) {
    if (!sessionListDiv) return;
    const cachedList = readCachedSessionsList();
    if (cachedList && cachedList.length > 0 && (!allSessions || allSessions.length === 0)) {
        allSessions = cachedList;
        renderSessionList(allSessions);
    } else if (!allSessions || allSessions.length === 0) {
        sessionListDiv.innerHTML = renderSessionSkeletons(6);
    }

    try {
        let res = await authFetch(`${API_URL}/chat/sessions`);
        if (!res.ok && res.status !== 401) {
            await new Promise(r => setTimeout(r, 350));
            res = await authFetch(`${API_URL}/chat/sessions`);
        }
        if (res.status === 401) { doLogout(); return; }
        if (!res.ok) {
            if (!allSessions || allSessions.length === 0) {
                sessionListDiv.innerHTML = '<div class="session-empty-state">Unable to load chats</div>';
            }
            return;
        }
        const data = await res.json();
        if (data && Array.isArray(data.sessions) && data.sessions.length > 0) {
            allSessions = data.sessions;
            writeCachedSessionsList(allSessions);
            renderSessionList(allSessions);
            const savedActiveId = localStorage.getItem('dm_active_session_id');
            if (!currentSessionId && savedActiveId) {
                const matched = allSessions.find(s => String(s.id) === String(savedActiveId));
                if (matched) {
                    await loadSession(matched.id);
                    return;
                }
                localStorage.removeItem('dm_active_session_id');
            }
            if (shouldSelectFirst && !currentSessionId && allSessions[0]) {
                await loadSession(allSessions[0].id);
            }
        } else {
            allSessions = [];
            writeCachedSessionsList([]);
            localStorage.removeItem('dm_active_session_id');
            sessionListDiv.innerHTML = '<div class="session-empty-state">No chats yet</div>';
        }
    } catch (err) {
        if (!allSessions || allSessions.length === 0) {
            sessionListDiv.innerHTML = '<div class="session-empty-state">Unable to load chats</div>';
        }
    }
}

function renderSessionList(sessions) {
    if (!sessionListDiv) return;

    const filterQuery = sessionSearchInput?.value.toLowerCase().trim() || '';
    const pinned = getPinnedSessionIds();

    const sanitized = (sessions || []).filter(s => {
        if (!s) return false;
        const title = (s.title || '').trim();
        if (title === 'New Chat' || title === 'New chat' || title === 'New conversation' || title === 'Untitled' || title === '') {
            return s.id === currentSessionId;
        }
        return true;
    });

    const filtered = filterQuery
        ? sanitized.filter(s => (s.title || '').toLowerCase().includes(filterQuery))
        : sanitized;

    filtered.sort((a, b) => {
        const pinDiff = Number(pinned.has(String(b.id))) - Number(pinned.has(String(a.id)));
        if (pinDiff !== 0) return pinDiff;
        const ta = new Date(a.updated_at || a.created_at || 0).getTime() || 0;
        const tb = new Date(b.updated_at || b.created_at || 0).getTime() || 0;
        return tb - ta;
    });

    sessionListDiv.innerHTML = '';

    if (filtered.length === 0) {
        sessionListDiv.innerHTML = '<div class="session-empty-state">No matching chats</div>';
        return;
    }

    const groups = { Today: [], Yesterday: [], 'Previous 7 Days': [], Older: [] };
    filtered.forEach(s => {
        const groupKey = getSessionDateGroup(s.updated_at || s.created_at);
        groups[groupKey].push(s);
    });

    ['Today', 'Yesterday', 'Previous 7 Days', 'Older'].forEach(groupLabel => {
        const items = groups[groupLabel];
        if (!items || items.length === 0) return;

        const heading = document.createElement('div');
        heading.className = 'session-group-label';
        heading.textContent = groupLabel;
        sessionListDiv.appendChild(heading);

        items.forEach(s => {
            const div = document.createElement('div');
            const isActive = currentSessionId === s.id;
            const isPinned = pinned.has(String(s.id));
            const relTime = formatRelativeTime(s.updated_at || s.created_at);
            const displayTitle = formatSessionTitle(s.title);
            div.className = `session-item ${isActive ? 'active' : ''}`;
            div.dataset.id = s.id;
            div.setAttribute('role', 'listitem');
            div.title = relTime ? `${displayTitle} · ${relTime}` : displayTitle;
            div.innerHTML = `
                <div class="session-title-row">
                    ${isPinned ? uiIcon('pin', 'ui-icon-sm session-pin-icon') : ''}
                    <span class="session-title-label">${escapeHtml(displayTitle)}</span>
                </div>
                <div class="session-right-slot">
                    <div class="session-actions">
                        <button class="session-menu-btn" type="button" aria-label="Chat options" aria-haspopup="menu" aria-expanded="false">
                            ${uiIcon('ellipsis')}
                        </button>
                        <div class="session-options-menu hidden" role="menu">
                            <button type="button" class="session-option-item" data-action="pin" role="menuitem">${uiIcon('pin', 'ui-icon-sm')}<span>${isPinned ? 'Unpin' : 'Pin'}</span></button>
                            <button type="button" class="session-option-item" data-action="rename" role="menuitem">${uiIcon('pencil', 'ui-icon-sm')}<span>Rename</span></button>
                            <button type="button" class="session-option-item danger" data-action="delete" role="menuitem">${uiIcon('trash', 'ui-icon-sm')}<span>Delete</span></button>
                        </div>
                    </div>
                </div>
            `;

            div.addEventListener('mouseenter', () => {
                scheduleSessionPrefetch(s.id);
            });

            div.addEventListener('click', (e) => {
                if (e.target.closest('.session-actions')) return;
                loadSession(s.id);
            });

            const menuTrigger = div.querySelector('.session-menu-btn');
            const contextMenu = div.querySelector('.session-options-menu');
            menuTrigger?.addEventListener('click', (e) => {
                e.stopPropagation();
                const willOpen = contextMenu.classList.contains('hidden');
                document.querySelectorAll('.session-options-menu').forEach(menu => menu.classList.add('hidden'));
                document.querySelectorAll('.session-menu-btn').forEach(trigger => trigger.setAttribute('aria-expanded', 'false'));
                if (willOpen) {
                    const rect = menuTrigger.getBoundingClientRect();
                    contextMenu.style.top = `${Math.min(rect.bottom + 4, window.innerHeight - 120)}px`;
                    contextMenu.style.left = `${Math.min(rect.right - 156, window.innerWidth - 170)}px`;
                    contextMenu.classList.remove('hidden');
                    menuTrigger.setAttribute('aria-expanded', 'true');
                    contextMenu.querySelector('.session-option-item')?.focus();
                }
            });

            contextMenu?.addEventListener('click', async (e) => {
                const option = e.target.closest('[data-action]');
                if (!option) return;
                e.stopPropagation();
                contextMenu.classList.add('hidden');
                menuTrigger?.setAttribute('aria-expanded', 'false');
                if (option.dataset.action === 'pin') {
                    const updatedPins = getPinnedSessionIds();
                    if (updatedPins.has(String(s.id))) updatedPins.delete(String(s.id));
                    else updatedPins.add(String(s.id));
                    savePinnedSessionIds(updatedPins);
                    renderSessionList(allSessions);
                    showToast(updatedPins.has(String(s.id)) ? 'Chat pinned' : 'Chat unpinned', 'info', 2000);
                } else if (option.dataset.action === 'rename') {
                    await renameSessionFromSidebar(s.id, s.title || 'Chat');
                } else if (option.dataset.action === 'delete') {
                    await deleteSessionFromSidebar(s.id);
                }
            });

            sessionListDiv.appendChild(div);
        });
    });
}

// IN-APP RENAME POPUP
async function renameSessionFromSidebar(sessionId, currentTitle) {
    const newName = await showPromptDialog('Rename chat', 'Enter a new title for this chat.', currentTitle);
    if (!newName || newName === currentTitle) return;

    try {
        await authFetch(`${API_URL}/chat/sessions/${sessionId}?title=${encodeURIComponent(newName)}`, {
            method: 'PUT'
        });
        const match = allSessions.find(s => String(s.id) === String(sessionId));
        if (match) match.title = newName;
        writeCachedSessionsList(allSessions);
        if (currentSessionId === sessionId && chatTitleSpan) {
            chatTitleSpan.innerText = newName;
        }
        showToast('Chat renamed', 'success');
        await loadSessions();
    } catch (err) {
        showToast('Failed to rename', 'error');
    }

}

// IN-APP DELETE CONFIRMATION POPUP
async function deleteSessionFromSidebar(sessionId) {
    const confirmed = await showConfirmDialog(
        'Delete chat?',
        'This permanently deletes this chat and its messages.',
        'Delete'
    );
    if (!confirmed) return;

    try {
        await authFetch(`${API_URL}/chat/sessions/${sessionId}`, {
            method: 'DELETE'
        });
        sessionMessagesCache.delete(String(sessionId));
        allSessions = (allSessions || []).filter(s => String(s.id) !== String(sessionId));
        writeCachedSessionsList(allSessions);
        const pinned = getPinnedSessionIds();
        pinned.delete(String(sessionId));
        savePinnedSessionIds(pinned);
        showToast('Chat deleted', 'info');
        if (currentSessionId === sessionId) {
            startNewChat();
        }
        await loadSessions();
    } catch (err) {
        showToast('Failed to delete', 'error');
    }
}

function startNewChat() {
    closeLibraryView({ restoreTitle: false });
    if (activeSessionAbort) {
        activeSessionAbort.abort();
        activeSessionAbort = null;
    }
    activeSessionLoadSeq++;
    currentSessionId = null;
    localStorage.removeItem('dm_active_session_id');
    currentSessionDocuments = [];
    if (chatTitleSpan) chatTitleSpan.innerText = 'New chat';
    clearComposerAttachments(true);
    clearMessages();
    renderSessionList(allSessions);
    closeMobileSidebar();
}

async function createNewSession() {
    startNewChat();
}

async function loadSessionDocuments(sessionId) {
    try {
        const res = await authFetch(`${API_URL}/chat/sessions/${sessionId}/documents`);
        if (res.ok) {
            const data = await res.json();
            currentSessionDocuments = data.documents || [];
        }
    } catch (err) {
        currentSessionDocuments = [];
    }
}

function clearMessages() {
    if (!messagesDiv) return;
    messagesDiv.innerHTML = '';
    syncEmptyState(true);
    updateScrollBottomBtn();
}

let typingStepTimers = [];

function clearTypingStepTimers() {
    while (typingStepTimers.length > 0) {
        clearTimeout(typingStepTimers.pop());
    }
}

function buildStatusStepsForStage(stage, detail = {}) {
    const cleanStage = String(stage || '').toLowerCase();
    const files = Array.isArray(detail.files) ? detail.files.filter(Boolean) : [];
    const fileLabel = files.length === 1
        ? files[0]
        : (files.length > 1 ? `${files.length} documents` : 'your documents');
    const rawQuery = typeof detail.query === 'string' ? detail.query.trim() : '';
    const shortQuery = rawQuery ? (rawQuery.length > 48 ? `${rawQuery.slice(0, 48)}…` : rawQuery) : '';
    const docCount = Number.isFinite(Number(detail.count)) ? Number(detail.count) : 0;

    switch (cleanStage) {
        case 'uploading_docs':
            return {
                kind: 'doc',
                steps: [
                    { icon: 'file', text: 'Uploading & indexing attached files…' },
                    { icon: 'search', text: 'Extracting document text…' },
                    { icon: 'file', text: 'Preparing workspace chunks…' },
                ],
            };
        case 'web_search':
            return {
                kind: 'web',
                steps: [
                    { icon: 'globe', text: shortQuery ? `Searching the web for "${shortQuery}"…` : 'Searching the web…' },
                    { icon: 'search', text: 'Crawling top pages…' },
                    { icon: 'globe', text: 'Filtering reliable sources…' },
                    { icon: 'search', text: 'Cross-checking facts…' },
                ],
            };
        case 'web_fallback':
            return {
                kind: 'web',
                steps: [
                    { icon: 'globe', text: 'No exact match in documents — searching the web…' },
                    { icon: 'search', text: 'Scanning live web sources…' },
                    { icon: 'globe', text: 'Filtering relevant results…' },
                ],
            };
        case 'doc_search':
            return {
                kind: 'doc',
                steps: [
                    { icon: 'file', text: `Searching ${fileLabel}…` },
                    { icon: 'search', text: 'Extracting relevant passages…' },
                    { icon: 'file', text: 'Matching key sections…' },
                ],
            };
        case 'reading_documents':
            return {
                kind: 'doc',
                steps: [
                    { icon: 'file', text: `Reading ${fileLabel}…` },
                    { icon: 'search', text: 'Reviewing full document context…' },
                    { icon: 'file', text: 'Organizing key takeaways…' },
                ],
            };
        case 'graph_search':
            return {
                kind: 'doc',
                steps: [
                    { icon: 'search', text: 'Traversing document knowledge graph…' },
                    { icon: 'file', text: 'Connecting related entities & sections…' },
                    { icon: 'search', text: 'Synthesizing cross-document links…' },
                ],
            };
        case 'hybrid_search':
            return {
                kind: 'hybrid',
                steps: [
                    { icon: 'file', text: `Searching ${fileLabel} & live web…` },
                    { icon: 'globe', text: 'Checking live web evidence…' },
                    { icon: 'search', text: 'Cross-referencing document & web facts…' },
                ],
            };
        case 'planning_research':
            return {
                kind: 'hybrid',
                steps: [
                    { icon: 'search', text: 'Planning multi-angle research queries…' },
                    { icon: 'globe', text: 'Preparing parallel web & research feeds…' },
                ],
            };
        case 'searching_lanes':
            return {
                kind: 'web',
                steps: [
                    { icon: 'globe', text: 'Searching official docs & specifications…' },
                    { icon: 'search', text: 'Querying neural research & benchmarks…' },
                    { icon: 'globe', text: 'Scanning recent industry news & field reports…' },
                ],
            };
        case 'extracting_sources':
            return {
                kind: 'web',
                steps: [
                    { icon: 'file', text: docCount ? `Reading ${docCount} top primary sources in full…` : 'Reading top primary sources in full…' },
                    { icon: 'search', text: 'Cross-checking facts across providers…' },
                ],
            };
        case 'synthesizing_report':
            return {
                kind: 'hybrid',
                steps: [
                    { icon: 'search', text: docCount ? `Synthesizing ${docCount} verified sources…` : 'Synthesizing multi-source report…' },
                    { icon: 'file', text: 'Structuring analysis & inline citations…' },
                ],
            };
        case 'deep_research':
            return {
                kind: 'hybrid',
                steps: [
                    { icon: 'search', text: 'Planning multi-step research queries…' },
                    { icon: 'globe', text: 'Gathering deep web & document evidence…' },
                    { icon: 'search', text: 'Synthesizing findings across sources…' },
                ],
            };
        case 'reranking':
            return {
                kind: 'doc',
                steps: [
                    { icon: 'search', text: docCount ? `Reranking ${docCount} candidate passages…` : 'Reranking retrieved passages…' },
                    { icon: 'file', text: 'Expanding surrounding context…' },
                ],
            };
        case 'recalling_memory':
            return {
                kind: 'chat',
                steps: [
                    { icon: 'search', text: 'Checking workspace memory…' },
                    { icon: 'search', text: 'Recalling relevant context…' },
                ],
            };
        case 'writing_code':
            return {
                kind: 'chat',
                steps: [
                    { icon: 'search', text: 'Structuring code logic…' },
                    { icon: 'search', text: 'Drafting implementation…' },
                ],
            };
        case 'ats_analysis':
            return {
                kind: 'doc',
                steps: [
                    { icon: 'file', text: `Evaluating ${fileLabel} against ATS rubric…` },
                    { icon: 'search', text: 'Scoring skills, impact & formatting…' },
                ],
            };
        case 'analyzing_sections':
            return {
                kind: 'doc',
                steps: [
                    { icon: 'file', text: `Analyzing ${fileLabel} across sections…` },
                    { icon: 'search', text: 'Extracting key facts & examples in parallel…' },
                    { icon: 'file', text: 'Consolidating full document coverage…' },
                ],
            };
        case 'drafting_report': {
            const pagesNum = Number(detail.pages || 0);
            const fmtStr = typeof detail.format === 'string' && detail.format ? detail.format.toUpperCase() : '';
            const targetDesc = pagesNum > 0
                ? `Drafting ${pagesNum}-page ${fmtStr || 'structured'} note…`
                : `Drafting structured ${fmtStr || 'report'}…`;
            return {
                kind: 'doc',
                steps: [
                    { icon: 'file', text: targetDesc },
                    { icon: 'search', text: 'Synthesizing sections & key takeaways…' },
                    { icon: 'file', text: fmtStr ? `Formatting ${fmtStr} artifact…` : 'Finalizing note structure…' },
                ],
            };
        }
        default:
            return null;
    }
}

function applyLiveTypingStep(pillEl, step, kind) {
    if (!pillEl || !step) return;
    pillEl.dataset.kind = kind;
    pillEl.innerHTML = `
        <span class="live-status-spinner" aria-hidden="true">${uiIcon(step.icon, 'ui-icon-sm')}</span>
        <span class="live-status-text">${escapeHtml(step.text)}</span>
    `;
}

function runTypingStatusCycle(stage, detail = {}) {
    const typing = document.getElementById('typingIndicator');
    if (!typing) return;
    const spec = buildStatusStepsForStage(stage, detail);
    if (!spec || !Array.isArray(spec.steps) || spec.steps.length === 0) return;

    const stageSig = `${stage}:${JSON.stringify(detail || {})}`;
    if (typing.dataset.stageSig === stageSig) return;
    typing.dataset.stageSig = stageSig;
    typing.dataset.stage = String(stage || '');

    clearTypingStepTimers();
    const col = typing.querySelector('.assistant-content-col');
    if (!col) return;

    let pillEl = col.querySelector('.live-status-pill');
    if (!pillEl) {
        col.innerHTML = '<div class="live-status-pill" aria-live="polite"></div>';
        pillEl = col.querySelector('.live-status-pill');
    }

    applyLiveTypingStep(pillEl, spec.steps[0], spec.kind);
    // Non-looping staggered delays advance naturally while this backend stage remains active
    const stepDelays = [1800, 4000, 6500];
    for (let i = 1; i < spec.steps.length; i++) {
        const delay = stepDelays[i - 1] ?? (1800 + (i - 1) * 2400);
        const timerId = setTimeout(() => {
            const currentPill = document.getElementById('typingIndicator')?.querySelector('.live-status-pill');
            if (!currentPill) return;
            applyLiveTypingStep(currentPill, spec.steps[i], spec.kind);
        }, delay);
        typingStepTimers.push(timerId);
    }
}

function showTyping(opts = {}) {
    if (!messagesDiv) return;
    hideTyping();
    syncEmptyState(false);

    const typing = document.createElement('div');
    typing.className = 'message message-row assistant';
    typing.id = 'typingIndicator';
    typing.innerHTML = `
        <div class="assistant-avatar" aria-hidden="true">${BRAND_MARK_SVG}</div>
        <div class="message-content assistant-content-col">
            <div class="typing-indicator" aria-label="DualMind is thinking">
                <span class="typing-dot"></span>
                <span class="typing-dot"></span>
                <span class="typing-dot"></span>
            </div>
        </div>
    `;

    messagesDiv.appendChild(typing);
    messagesDiv.scrollTop = messagesDiv.scrollHeight;

    if (Number(opts.uploadingFiles || 0) > 0) {
        runTypingStatusCycle('uploading_docs', {});
    }
}

function updateTypingFromStatus(statusEvent) {
    if (!statusEvent || !statusEvent.stage) return;
    runTypingStatusCycle(statusEvent.stage, statusEvent.detail || {});
}

function updateTypingFromMetadata(metaEvent) {
    const typing = document.getElementById('typingIndicator');
    if (!typing || !metaEvent) return;

    const searchUsed = String(metaEvent.search_type_used || '').toLowerCase();
    const sources = Array.isArray(metaEvent.sources) ? metaEvent.sources : [];
    const col = typing.querySelector('.assistant-content-col');
    if (!col) return;

    // For conversational/code responses, preserve clean dots or active writing_code/recalling_memory cycle
    if (!searchUsed.includes('hybrid') && !searchUsed.includes('web') && !searchUsed.includes('pdf') && !searchUsed.includes('document')) {
        return;
    }

    clearTypingStepTimers();
    let pill = col.querySelector('.live-status-pill');
    if (!pill) {
        col.innerHTML = '<div class="live-status-pill" aria-live="polite"></div>';
        pill = col.querySelector('.live-status-pill');
    }

    if (searchUsed.includes('hybrid')) {
        applyLiveTypingStep(pill, {
            icon: 'globe',
            text: sources.length ? `Reviewing ${sources.length} document & web sources…` : 'Synthesizing document & web context…',
        }, 'hybrid');
    } else if (searchUsed.includes('web')) {
        const domains = sources
            .map((s, i) => getSourceDisplayMeta(s, i).domain)
            .filter(Boolean)
            .slice(0, 2);
        const label = domains.length
            ? `Reading ${domains.join(', ')}${sources.length > 2 ? ` +${sources.length - 2}` : ''}…`
            : 'Reading web sources…';
        applyLiveTypingStep(pill, { icon: 'globe', text: label }, 'web');
    } else if (searchUsed.includes('pdf') || searchUsed.includes('document')) {
        applyLiveTypingStep(pill, {
            icon: 'file',
            text: sources.length ? `Synthesizing ${sources.length} document passages…` : 'Reading document passages…',
        }, 'doc');
    }
}

function hideTyping() {
    clearTypingStepTimers();
    const el = document.getElementById('typingIndicator');
    if (el) el.remove();
}

// File Attachment (multi-file support)
function clearComposerAttachments(abortInFlight = true) {
    if (abortInFlight) {
        for (const item of pendingAttachments) {
            item.aborted = true;
        }
    }
    pendingAttachments = [];
    if (fileInput) fileInput.value = '';
    renderAttachmentBadges();
}

function renderAttachmentBadges() {
    if (!fileBadge) return;
    if (!pendingAttachments.length) {
        fileBadge.innerHTML = '';
        fileBadge.classList.add('hidden');
        return;
    }
    fileBadge.innerHTML = pendingAttachments.map(item => {
        const displayName = item.safeFilename || item.filename;
        const label = item.statusLabel ? `${displayName} · ${item.statusLabel}` : displayName;
        return `
            <div class="file-badge-chip" role="listitem">
                ${uiIcon('file', 'ui-icon-sm')}
                <span title="${escapeHtml(label)}">${escapeHtml(label)}</span>
                <button type="button" class="remove-file-btn" data-remove-attach="${item.id}" aria-label="Remove ${escapeHtml(displayName)}">
                    <svg class="ui-icon ui-icon-sm" viewBox="0 0 24 24" aria-hidden="true"><path d="M18 6 6 18M6 6l12 12"/></svg>
                </button>
            </div>
        `;
    }).join('');
    fileBadge.classList.remove('hidden');
    if (!fileBadge._wheelBound) {
        fileBadge._wheelBound = true;
        fileBadge.addEventListener('wheel', (e) => {
            if (fileBadge.scrollWidth > fileBadge.clientWidth && Math.abs(e.deltaY) > Math.abs(e.deltaX)) {
                e.preventDefault();
                fileBadge.scrollLeft += e.deltaY;
            }
        }, { passive: false });
    }
    requestAnimationFrame(() => {
        fileBadge.scrollLeft = fileBadge.scrollWidth;
    });

    fileBadge.querySelectorAll('[data-remove-attach]').forEach(btn => {
        btn.addEventListener('click', () => {
            const targetId = Number(btn.getAttribute('data-remove-attach'));
            removePendingAttachment(targetId);
        });
    });
}

function removePendingAttachment(attachId) {
    const idx = pendingAttachments.findIndex(item => item.id === attachId);
    if (idx === -1) return;
    pendingAttachments[idx].aborted = true;
    pendingAttachments.splice(idx, 1);
    renderAttachmentBadges();
    updateSendButtonState();
    showToast('Attachment removed', 'info', 2000);
}

function startEagerUpload(uploadState) {
    const file = uploadState?.file;
    if (!file || token === 'demo_token' || !token) return null;
    uploadState.status = 'uploading';
    uploadState.statusLabel = 'Indexing...';
    renderAttachmentBadges();

    uploadState.promise = uploadFile(file, currentSessionId, { silent: true })
        .then(data => {
            if (uploadState.aborted) return null;
            uploadState.status = 'ready';
            if (data && data.filename) uploadState.safeFilename = data.filename;
            uploadState.statusLabel = 'Ready';
            renderAttachmentBadges();
            if (!document.getElementById('libraryView')?.classList.contains('hidden')) {
                loadLibraryData();
            }
            return data;
        })
        .catch(err => {
            if (uploadState.aborted) return null;
            uploadState.status = 'error';
            uploadState.error = err;
            uploadState.statusLabel = 'OCR / upload failed';
            renderAttachmentBadges();
            showToast(err?.message || 'Document upload / OCR failed.', 'error', 6500);
            throw err;
        });
    return uploadState;
}

const SUPPORTED_UPLOAD_EXTS = new Set([
    '.pdf', '.xps', '.epub', '.mobi', '.fb2', '.cbz',
    '.docx', '.pptx', '.xlsx', '.odt', '.ods', '.odp',
    '.csv', '.tsv', '.txt', '.md', '.markdown', '.rtf',
    '.json', '.jsonl', '.yaml', '.yml', '.xml', '.html', '.htm', '.xhtml', '.svg',
    '.log', '.eml', '.ini', '.cfg', '.conf',
    '.py', '.js', '.ts', '.jsx', '.tsx', '.sql', '.sh', '.java', '.c', '.cpp', '.go', '.rs',
    '.png', '.jpg', '.jpeg', '.webp', '.bmp', '.tif', '.tiff'
]);

function getFileExtension(name) {
    const dot = (name || '').lastIndexOf('.');
    return dot >= 0 ? name.slice(dot).toLowerCase() : '';
}

function inferAttachmentMimeType(filename, browserMime = '') {
    if (browserMime) return browserMime;
    const ext = getFileExtension(filename);
    const map = {
        '.pdf': 'application/pdf',
        '.csv': 'text/csv',
        '.tsv': 'text/tab-separated-values',
        '.xlsx': 'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',
        '.docx': 'application/vnd.openxmlformats-officedocument.wordprocessingml.document',
        '.pptx': 'application/vnd.openxmlformats-officedocument.presentationml.presentation',
        '.json': 'application/json',
        '.html': 'text/html',
        '.htm': 'text/html',
        '.md': 'text/markdown',
        '.txt': 'text/plain',
        '.png': 'image/png',
        '.jpg': 'image/jpeg',
        '.jpeg': 'image/jpeg',
        '.webp': 'image/webp'
    };
    return map[ext] || 'application/octet-stream';
}

function onFileSelect(e) {
    const chosen = Array.from(e.target.files || []);
    if (!chosen.length) return;
    if (fileInput) fileInput.value = '';

    const MAX_FILES_PER_TURN = 5;
    let addedAny = false;
    for (const file of chosen) {
        const ext = getFileExtension(file.name);
        if (!SUPPORTED_UPLOAD_EXTS.has(ext)) {
            showToast(`Skipped "${file.name}": unsupported file type`, 'error');
            continue;
        }
        if (pendingAttachments.some(a => a.filename === file.name && a.file?.size === file.size)) {
            continue;
        }
        if (pendingAttachments.length >= MAX_FILES_PER_TURN) {
            showToast(`Maximum ${MAX_FILES_PER_TURN} files per message`, 'info');
            break;
        }
        const uploadState = {
            id: nextAttachmentId++,
            file,
            filename: file.name,
            safeFilename: file.name,
            sessionIdAtStart: currentSessionId,
            status: 'pending',
            statusLabel: '',
            aborted: false,
            error: null,
            promise: null
        };
        pendingAttachments.push(uploadState);
        addedAny = true;
        startEagerUpload(uploadState);
    }
    if (addedAny) {
        renderAttachmentBadges();
        updateSendButtonState();
    }
}

function updateSendButtonState() {
    const hasText = Boolean(messageInput && messageInput.value.trim().length > 0);
    const hasDoc = pendingAttachments.length > 0;
    const canSend = hasText || hasDoc;
    const composer = document.getElementById('composerShell');
    if (composer) composer.classList.toggle('has-text', canSend);
    if (sendBtn) {
        sendBtn.disabled = !canSend;
    }
}

function copyConversationTranscript() {
    const messages = messagesDiv?.querySelectorAll('.message');
    if (!messages || messages.length === 0) {
        showToast('No messages to copy', 'info');
        return;
    }
    const title = chatTitleSpan?.innerText || 'New chat';
    let text = `DualMind - ${title}\n` + '='.repeat(40) + '\n\n';
    messages.forEach(msg => {
        const isUser = msg.classList.contains('user');
        const role = isUser ? 'User' : 'DualMind Assistant';
        const content = msg.querySelector('.message-content')?.innerText.trim() || '';
        text += `[${role}]\n${content}\n\n`;
    });
    navigator.clipboard.writeText(text).then(() => {
        showToast('Transcript copied to clipboard', 'success');
    }).catch(() => {
        showToast('Unable to access clipboard', 'error');
    });
}

async function uploadFile(file, sessionId = null, opts = {}) {
    const fd = new FormData();
    fd.append('file', file);
    const query = sessionId ? `?session_id=${encodeURIComponent(sessionId)}` : '';
    const timeoutMs = Number(opts.timeoutMs || 120000);
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), timeoutMs);
    let res;
    try {
        res = await authFetch(`${API_URL}/upload${query}`, {
            method: 'POST',
            body: fd,
            signal: controller.signal
        });
    } catch (err) {
        if (err && err.name === 'AbortError') {
            throw new Error('Document indexing timed out. Please retry or use a smaller/text PDF.');
        }
        throw err;
    } finally {
        clearTimeout(timer);
    }
    if (res.status === 401) { doLogout(); throw new Error('Unauthorized'); }
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
        throw new Error(data.detail || 'Upload failed');
    }
    if (!data.chunk_count || data.chunk_count <= 0) {
        throw new Error(data.detail || 'No readable text could be extracted from this PDF.');
    }
    if (!opts.silent) showToast('Document ready in chat', 'success', 2500);
    return data;
}

async function autoTitle(sessionId, firstMsg) {
    if (!sessionId || !firstMsg) return;
    const rawShort = firstMsg.length > 32 ? firstMsg.substring(0, 32).trim() + '...' : firstMsg.trim();
    const short = formatSessionTitle(rawShort);
    if (chatTitleSpan && currentSessionId === sessionId) {
        chatTitleSpan.innerText = short;
    }
    const existing = allSessions.find(s => s.id === sessionId);
    if (existing) {
        existing.title = short;
        renderSessionList(allSessions);
    }
    try {
        await authFetch(`${API_URL}/chat/sessions/${sessionId}?title=${encodeURIComponent(short)}`, {
            method: 'PUT'
        });
    } catch (err) {
        console.error('Error auto-titling:', err);
    }
}

async function renameSession() {
    const current = chatTitleSpan?.innerText || 'Chat';
    const newName = await showPromptDialog('Rename chat', 'Enter a new title for this chat.', current);
    if (!newName || newName === current || !currentSessionId) return;

    try {
        await authFetch(`${API_URL}/chat/sessions/${currentSessionId}?title=${encodeURIComponent(newName)}`, {
            method: 'PUT'
        });
        if (chatTitleSpan) chatTitleSpan.innerText = newName;
        showToast('Chat renamed', 'success');
        await loadSessions();
    } catch (err) {
        showToast('Failed to rename', 'error');
    }
}

function escapeHtml(str) {
    if (str === null || str === undefined) return '';
    return String(str).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;').replace(/'/g, '&#39;');
}

function exportConversation() {
    const messages = messagesDiv?.querySelectorAll('.message');
    if (!messages || messages.length === 0) {
        showToast('No messages to export', 'info');
        return;
    }

    const title = chatTitleSpan?.innerText || 'Chat';
    let md = `# ${title}\n\n`;

    messages.forEach(msg => {
        const isUser = msg.classList.contains('user');
        const role = isUser ? 'User' : 'Assistant';
        const content = msg.querySelector('.message-content')?.innerText.trim() || '';
        md += `### ${role}\n${content}\n\n`;
    });

    const blob = new Blob([md], { type: 'text/markdown;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `${title.replace(/[^a-z0-9_-]/gi, '_')}.md`;
    a.click();
    URL.revokeObjectURL(a);
    showToast('Exported as Markdown', 'success');
}

// ============================================================================
// ATS RESUME SCORE CARD
// ============================================================================
function getScoreColor(score) {
    if (score >= 8) return '#22c55e';
    if (score >= 6) return '#f59e0b';
    if (score >= 4) return '#f97316';
    return '#ef4444';
}

function getScoreLabel(score) {
    if (score >= 9) return 'Exceptional';
    if (score >= 8) return 'Excellent';
    if (score >= 7) return 'Good';
    if (score >= 5) return 'Average';
    if (score >= 3) return 'Below Average';
    return 'Needs Work';
}

function renderResumeScoreCard(data) {
    if (!data || data.error) {
        return `<div class="ats-error">Unable to analyze resume. Please try again.</div>`;
    }

    const clampScore = (val) => {
        const n = Number(val);
        return Number.isFinite(n) ? Math.max(0, Math.min(10, Math.round(n * 10) / 10)) : 0;
    };
    const overall = clampScore(data.overall_score);
    const overallColor = getScoreColor(overall);
    const overallLabel = escapeHtml(getScoreLabel(overall));
    const circumference = 2 * Math.PI * 45;
    const offset = circumference - (overall / 10) * circumference;

    let sectionsHtml = '';
    if (data.sections && data.sections.length > 0) {
        for (const section of data.sections) {
            const secScore = clampScore(section.score);
            const sColor = getScoreColor(secScore);
            const barWidth = (secScore / 10) * 100;
            sectionsHtml += `
                <div class="ats-section-card">
                    <div class="ats-section-header">
                        <div class="ats-section-title"><span>${escapeHtml(section.name)}</span></div>
                        <div class="ats-section-score" style="color: ${sColor}">${secScore}/10</div>
                    </div>
                    <div class="ats-bar-track"><div class="ats-bar-fill" style="width: ${barWidth}%; background: ${sColor}"></div></div>
                    <p class="ats-section-feedback">${escapeHtml(section.feedback)}</p>
                </div>`;
        }
    }

    let strengthsHtml = '';
    if (data.top_strengths && data.top_strengths.length > 0) {
        strengthsHtml = `<div class="ats-pills-section"><h4>Top Strengths</h4><div class="ats-pills">`;
        for (const s of data.top_strengths) {
            strengthsHtml += `<span class="ats-pill strength">${escapeHtml(s)}</span>`;
        }
        strengthsHtml += `</div></div>`;
    }

    let fixesHtml = '';
    if (data.critical_fixes && data.critical_fixes.length > 0) {
        fixesHtml = `<div class="ats-pills-section"><h4>Critical Improvements</h4><div class="ats-pills">`;
        for (const f of data.critical_fixes) {
            fixesHtml += `<span class="ats-pill fix">${escapeHtml(f)}</span>`;
        }
        fixesHtml += `</div></div>`;
    }

    return `
    <div class="ats-score-card">
        <div class="ats-header">
            <div class="ats-badge">ATS Resume Analysis</div>
        </div>

        <div class="ats-overall">
            <div class="ats-circle-wrap">
                <svg class="ats-circle" viewBox="0 0 100 100">
                    <circle class="ats-circle-bg" cx="50" cy="50" r="45"/>
                    <circle class="ats-circle-progress" cx="50" cy="50" r="45"
                        style="stroke: ${overallColor}; stroke-dasharray: ${circumference}; stroke-dashoffset: ${offset}"/>
                </svg>
                <div class="ats-circle-text">
                    <span class="ats-score-number" style="color: ${overallColor}">${overall}</span>
                    <span class="ats-score-of">/10</span>
                </div>
            </div>
            <div class="ats-overall-info">
                <div class="ats-overall-label" style="color: ${overallColor}">${overallLabel}</div>
                <p class="ats-summary">${escapeHtml(data.summary || '')}</p>
            </div>
        </div>

        <div class="ats-sections">
            <h4>Section Breakdown</h4>
            ${sectionsHtml}
        </div>

        ${strengthsHtml}
        ${fixesHtml}
    </div>`;
}

function tryParseResumeAnalysis(content) {
    if (!content || typeof content !== 'string') return null;
    try {
        const parsed = JSON.parse(content);
        if (parsed && typeof parsed === 'object' && 'overall_score' in parsed && 'sections' in parsed) {
            return parsed;
        }
    } catch (e) {
        // Not JSON
    }
    return null;
}

// Starter chips click handler
function bindStarterChips() {
    document.querySelectorAll('.starter-tall-card, .starter-card').forEach(card => {
        card.addEventListener('click', () => {
            const prompt = card.dataset.prompt;
            const src = card.dataset.src;
            if (src) {
                document.getElementById('searchModeMenu')?.querySelector(`[data-src="${src}"]`)?.click();
            }
            if (prompt && messageInput) {
                messageInput.value = prompt;
                messageInput.focus();
                messageInput.style.height = 'auto';
                messageInput.style.height = Math.min(messageInput.scrollHeight, 150) + 'px';
                updateSendButtonState();
            }
        });
    });
    // Re-initialize 3D Glowing Orb on canvas if present
    if (typeof GlowingOrb !== 'undefined' && document.getElementById('heroOrbCanvas')) {
        window.dualMindOrb = new GlowingOrb('heroOrbCanvas');
    }
}

// ============================================================================
// AUTHENTICATION & GATEWAY HEALTH
// ============================================================================
function setAuthAlert(el, msg) {
    if (!el) return;
    if (!msg) {
        el.innerHTML = '';
        el.classList.add('hidden');
        el.classList.remove('shake');
        return;
    }
    el.innerHTML = `${uiIcon('alert', 'ui-icon-sm')}<span>${escapeHtml(msg)}</span>`;
    el.classList.remove('hidden');
    el.classList.remove('shake');
    void el.offsetWidth;
    el.classList.add('shake');
}

async function doLogin() {
    const email = document.getElementById('loginEmail')?.value.trim();
    const password = document.getElementById('loginPassword')?.value;
    const errorEl = document.getElementById('loginError');
    const btn = document.getElementById('loginBtn');
    const btnText = btn?.querySelector('.btn-text');
    const btnLoader = btn?.querySelector('.btn-loader');

    setAuthAlert(errorEl, null);

    if (!email || !password) {
        setAuthAlert(errorEl, 'Enter your work email and password.');
        return;
    }

    if (!/^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(email)) {
        setAuthAlert(errorEl, 'Enter a valid email address.');
        return;
    }

    if (btn) {
        btn.disabled = true;
        btn.setAttribute('aria-busy', 'true');
    }
    btnText?.classList.add('hidden');
    btnLoader?.classList.remove('hidden');

    try {
        const res = await fetch(`${API_URL}/auth/signin`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ email, password })
        });
        const data = await res.json().catch(() => ({}));

        if (res.ok) {
            token = data.access_token;
            refreshToken = data.refresh_token || null;
            user = { id: data.user_id, email: data.email };
            localStorage.setItem('dm_token', token);
            if (refreshToken) localStorage.setItem('dm_refresh_token', refreshToken);
            localStorage.setItem('dm_user', JSON.stringify(user));
            showToast('Workspace unlocked', 'success');
            showChatUI();
            await loadSessions();
        } else if (res.status === 404) {
            setAuthAlert(errorEl, 'Service unavailable right now. Please try again shortly.');
        } else if (res.status === 422) {
            const firstMsg = Array.isArray(data.detail) ? data.detail[0]?.msg : data.detail;
            setAuthAlert(errorEl, firstMsg || 'Enter a valid email and password.');
        } else {
            const errMsg = typeof data.detail === 'string'
                ? data.detail
                : (Array.isArray(data.detail) ? data.detail[0]?.msg : null);
            setAuthAlert(errorEl, errMsg || 'Invalid email or password.');
        }
    } catch (err) {
        setAuthAlert(errorEl, 'Unable to connect right now. Check your network and try again.');
    } finally {
        if (btn) {
            btn.disabled = false;
            btn.removeAttribute('aria-busy');
        }
        btnText?.classList.remove('hidden');
        btnLoader?.classList.add('hidden');
    }
}

async function doRegister() {
    const name = document.getElementById('registerName')?.value.trim();
    const email = document.getElementById('registerEmail')?.value.trim();
    const password = document.getElementById('registerPassword')?.value;
    const errorEl = document.getElementById('registerError');

    if (errorEl) {
        errorEl.textContent = '';
        errorEl.classList.add('hidden');
    }

    if (!name || !email || !password) {
        if (errorEl) {
            errorEl.textContent = 'Please fill in all fields.';
            errorEl.classList.remove('hidden');
        }
        return;
    }

    if (password.length < 6) {
        if (errorEl) {
            errorEl.textContent = 'Password must be at least 6 characters.';
            errorEl.classList.remove('hidden');
        }
        return;
    }

    showLoading();
    try {
        const res = await fetch(`${API_URL}/auth/signup`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ email, password, full_name: name })
        });
        const data = await res.json();

        if (res.ok) {
            pendingSignupEmail = email;
            showOtpForm(email);
        } else {
            if (errorEl) {
                errorEl.textContent = data.detail || 'Signup failed. Please try again.';
                errorEl.classList.remove('hidden');
            }
        }
    } catch (err) {
        if (errorEl) {
            errorEl.textContent = 'Connection error. Check your network.';
            errorEl.classList.remove('hidden');
        }
    } finally {
        hideLoading();
    }
}

let googleAuthClientId = null;
let googleGsiInitialized = false;
let googleBtnLastWidth = 0;
let googleBtnResizeObserver = null;

function renderGoogleSignInButton(force = false) {
    const host = document.getElementById('googleSignInBtnHost');
    if (!host || !googleGsiInitialized || !window.google?.accounts?.id) return;
    const rectWidth = host.getBoundingClientRect().width || host.clientWidth || 346;
    const targetWidth = Math.min(400, Math.max(220, Math.floor(rectWidth)));
    if (!force && googleBtnLastWidth === targetWidth && host.childElementCount > 0) return;
    googleBtnLastWidth = targetWidth;
    host.innerHTML = '';
    window.google.accounts.id.renderButton(host, {
        theme: getCurrentTheme() === 'dark' ? 'filled_black' : 'outline',
        size: 'large',
        type: 'standard',
        shape: 'rectangular',
        text: 'continue_with',
        logo_alignment: 'center',
        width: targetWidth
    });
}

async function handleGoogleCredentialResponse(response) {
    const idToken = response?.credential;
    const errorEl = document.getElementById('loginError');
    const btn = document.getElementById('loginBtn');
    const btnText = btn?.querySelector('.btn-text');
    const btnLoader = btn?.querySelector('.btn-loader');

    setAuthAlert(errorEl, null);
    if (!idToken) {
        setAuthAlert(errorEl, 'Google did not return a valid credential.');
        return;
    }

    if (btn) {
        btn.disabled = true;
        btn.setAttribute('aria-busy', 'true');
    }
    btnText?.classList.add('hidden');
    btnLoader?.classList.remove('hidden');

    try {
        const res = await fetch(`${API_URL}/auth/google`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ id_token: idToken })
        });
        const data = await res.json().catch(() => ({}));

        if (res.ok) {
            token = data.access_token;
            refreshToken = data.refresh_token || null;
            user = { id: data.user_id, email: data.email };
            localStorage.setItem('dm_token', token);
            if (refreshToken) localStorage.setItem('dm_refresh_token', refreshToken);
            localStorage.setItem('dm_user', JSON.stringify(user));
            showToast('Workspace unlocked', 'success');
            showChatUI();
            await loadSessions();
        } else {
            const errMsg = typeof data.detail === 'string'
                ? data.detail
                : 'Google sign-in failed. Only existing workspace emails are allowed.';
            setAuthAlert(errorEl, errMsg);
        }
    } catch (err) {
        setAuthAlert(errorEl, 'Unable to verify Google sign-in right now. Try again shortly.');
    } finally {
        if (btn) {
            btn.disabled = false;
            btn.removeAttribute('aria-busy');
        }
        btnText?.classList.remove('hidden');
        btnLoader?.classList.add('hidden');
    }
}

function getEnvGoogleClientId() {
    const raw = window.__preloadedGoogleClientId || window.__ENV__?.GOOGLE_CLIENT_ID;
    if (!raw || typeof raw !== 'string') return null;
    const cleaned = raw.trim();
    if (!cleaned || cleaned.includes('GOOGLE_CLIENT_ID') || /\s|[<>]/.test(cleaned)) return null;
    return cleaned;
}

function getCachedGoogleClientId() {
    const envId = getEnvGoogleClientId();
    if (envId) return envId;
    try {
        const cached = localStorage.getItem('dm_google_client_id');
        if (cached && !/\s|[<>]/.test(cached)) return cached;
    } catch (_) {}
    return null;
}

async function initGoogleSignIn() {
    const section = document.getElementById('googleSignInSection');
    if (!section) return;

    const envClientId = getEnvGoogleClientId();
    const cachedId = envClientId || googleAuthClientId || getCachedGoogleClientId();
    if (cachedId) {
        googleAuthClientId = cachedId;
        section.classList.remove('hidden');
    }

    const mountGsi = () => {
        if (!googleAuthClientId) return false;
        if (!window.google?.accounts?.id) return false;
        if (!googleGsiInitialized) {
            window.google.accounts.id.initialize({
                client_id: googleAuthClientId,
                callback: handleGoogleCredentialResponse,
                auto_select: false,
                cancel_on_tap_outside: true,
                use_fedcm_for_prompt: true
            });
            googleGsiInitialized = true;
        }
        section.classList.remove('hidden');
        renderGoogleSignInButton();
        requestAnimationFrame(() => renderGoogleSignInButton());
        const host = document.getElementById('googleSignInBtnHost');
        if (host && typeof ResizeObserver !== 'undefined' && !googleBtnResizeObserver) {
            googleBtnResizeObserver = new ResizeObserver(() => {
                renderGoogleSignInButton();
            });
            googleBtnResizeObserver.observe(host);
        }
        return true;
    };

    const trySetup = (attemptsLeft = 100) => {
        if (mountGsi()) return;
        if (attemptsLeft > 0) {
            setTimeout(() => trySetup(attemptsLeft - 1), 50);
        } else if (!window.google?.accounts?.id) {
            // GSI script blocked or unreachable; hide placeholder instead of stalling on shimmer
            section.classList.add('hidden');
        }
    };

    const gsiScript = document.getElementById('googleGsiScript');
    if (gsiScript && !gsiScript._dmBound) {
        gsiScript._dmBound = true;
        gsiScript.addEventListener('load', () => {
            if (googleAuthClientId) mountGsi();
        });
        gsiScript.addEventListener('error', () => {
            section.classList.add('hidden');
        });
    }

    if (googleAuthClientId && !mountGsi()) {
        trySetup();
    }

    // If GOOGLE_CLIENT_ID was injected at build time on Vercel, skip waiting on backend roundtrip
    if (envClientId) return;

    try {
        const cfg = window.__googleConfigPromise
            ? await window.__googleConfigPromise
            : await fetch(`${API_URL}/auth/google/config`).then(r => (r.ok ? r.json().catch(() => null) : null));
        window.__googleConfigPromise = null;

        if (!cfg || !cfg.enabled || !cfg.client_id) {
            if (!googleAuthClientId || !cfg || cfg.enabled === false) {
                googleAuthClientId = null;
                googleGsiInitialized = false;
                try { localStorage.removeItem('dm_google_client_id'); } catch (_) {}
                section.classList.add('hidden');
            }
            return;
        }

        try { localStorage.setItem('dm_google_client_id', cfg.client_id); } catch (_) {}
        const host = document.getElementById('googleSignInBtnHost');
        if (googleAuthClientId !== cfg.client_id || (host && host.childElementCount === 0)) {
            if (googleAuthClientId !== cfg.client_id) {
                googleAuthClientId = cfg.client_id;
                googleGsiInitialized = false;
                googleBtnLastWidth = 0;
            }
            section.classList.remove('hidden');
            if (!mountGsi()) {
                trySetup();
            }
        }
    } catch (_) {
        if (!googleAuthClientId || !window.google?.accounts?.id) {
            section.classList.add('hidden');
        }
    }
}

function doLogout() {
    clearAllSessionCaches();
    const savedClientId = googleAuthClientId || getCachedGoogleClientId();
    const savedThemePref = getThemePreference();
    token = null;
    refreshToken = null;
    refreshInFlight = null;
    user = null;
    currentSessionId = null;
    currentSessionDocuments = [];
    pendingSignupEmail = null;
    allSessions = [];
    localStorage.clear();
    if (savedClientId) {
        try { localStorage.setItem('dm_google_client_id', savedClientId); } catch (_) {}
    }
    if (savedThemePref) {
        try { localStorage.setItem('dm_theme', savedThemePref); } catch (_) {}
    }
    try {
        window.google?.accounts?.id?.disableAutoSelect?.();
    } catch (_) {}
    showLoginUI();
    showToast('Signed out', 'info');
}

function checkAuth() {
    const urlParams = new URLSearchParams(window.location.search);
    if (urlParams.get('demo') === '1') {
        token = 'demo_token';
        user = { id: 'usr_demo', email: 'ajayraj30002@gmail.com' };
        showChatUI();
        allSessions = [
            { id: 'sess_1', title: 'Virat Kohli career summary' },
            { id: 'sess_2', title: 'Hybrid search notes' }
        ];
        currentSessionId = null;
        renderSessionList(allSessions);
        if (chatTitleSpan) chatTitleSpan.innerText = 'New chat';
        clearMessages();
        return;
    }

    const savedToken = localStorage.getItem('dm_token');
    const savedRefresh = localStorage.getItem('dm_refresh_token');
    const savedUser = localStorage.getItem('dm_user');
    if (savedToken && savedUser) {
        token = savedToken;
        refreshToken = savedRefresh || null;
        user = JSON.parse(savedUser);
        showChatUI();
        loadSessions();
    } else {
        showLoginUI();
    }
}

function showLoginUI() {
    if (loginPage) {
        loginPage.classList.remove('hidden');
        loginPage.classList.add('active');
    }
    if (chatPage) {
        chatPage.classList.add('hidden');
        chatPage.classList.remove('active');
    }
    initGoogleSignIn();
    setTimeout(() => document.getElementById('loginEmail')?.focus(), 50);
}

function showChatUI() {
    if (loginPage) {
        loginPage.classList.add('hidden');
        loginPage.classList.remove('active');
    }
    if (chatPage) {
        chatPage.classList.remove('hidden');
        chatPage.classList.add('active');
    }

    const emailSidebar = document.getElementById('userEmailSidebar');
    const avatarLetter = document.getElementById('userAvatarLetter');
    const displayShort = document.getElementById('userDisplayShort');
    const name = getUserDisplayName();
    const displayFallback = name || 'Workspace';
    if (emailSidebar) emailSidebar.innerText = user?.email || displayFallback;
    if (displayShort) displayShort.innerText = displayFallback;
    if (avatarLetter) avatarLetter.innerText = displayFallback.charAt(0).toUpperCase();

    currentSessionId = null;
    currentSessionDocuments = [];
    if (chatTitleSpan) chatTitleSpan.innerText = 'New chat';
    clearMessages();
    if (!modelsLoadedFromServer) {
        loadAvailableModels(false);
    }
}

function toggleForms(showRegister) {
    document.getElementById('loginForm')?.classList.toggle('active', !showRegister);
    document.getElementById('registerForm')?.classList.toggle('active', showRegister);
    document.getElementById('otpForm')?.classList.remove('active');

    document.getElementById('tabSignIn')?.classList.toggle('active', !showRegister);
    document.getElementById('tabSignUp')?.classList.toggle('active', showRegister);

    const loginError = document.getElementById('loginError');
    const registerError = document.getElementById('registerError');
    const otpError = document.getElementById('otpError');
    if (loginError) loginError.classList.add('hidden');
    if (registerError) registerError.classList.add('hidden');
    if (otpError) otpError.classList.add('hidden');
}

function showOtpForm(email) {
    document.getElementById('registerForm')?.classList.remove('active');
    document.getElementById('loginForm')?.classList.remove('active');
    document.getElementById('otpForm')?.classList.add('active');

    const emailDisplay = document.getElementById('otpEmailDisplay');
    if (emailDisplay) emailDisplay.textContent = email;

    const otpInput = document.getElementById('otpInput');
    if (otpInput) {
        otpInput.value = '';
        otpInput.focus();
    }
}

function hideOtpForm() {
    document.getElementById('otpForm')?.classList.remove('active');
    document.getElementById('loginForm')?.classList.add('active');
    pendingSignupEmail = null;
}

async function verifyOtp() {
    const otp = document.getElementById('otpInput')?.value.trim();
    const errorEl = document.getElementById('otpError');

    if (errorEl) {
        errorEl.textContent = '';
        errorEl.classList.add('hidden');
    }

    if (!otp || otp.length !== 6 || !/^\d{6}$/.test(otp)) {
        if (errorEl) {
            errorEl.textContent = 'Please enter a 6-digit code.';
            errorEl.classList.remove('hidden');
        }
        return;
    }

    if (!pendingSignupEmail) {
        if (errorEl) {
            errorEl.textContent = 'Session expired. Please sign up again.';
            errorEl.classList.remove('hidden');
        }
        return;
    }

    showLoading();
    try {
        const res = await fetch(`${API_URL}/auth/verify-otp`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ email: pendingSignupEmail, otp })
        });
        const data = await res.json();
        hideLoading();

        if (res.ok) {
            token = data.access_token;
            refreshToken = data.refresh_token || null;
            user = { id: data.user_id, email: data.email };
            localStorage.setItem('dm_token', token);
            if (refreshToken) localStorage.setItem('dm_refresh_token', refreshToken);
            localStorage.setItem('dm_user', JSON.stringify(user));

            showToast('Email verified! Launching workspace...', 'success');
            showChatUI();
            loadSessions();
            hideOtpForm();
        } else {
            if (errorEl) {
                errorEl.textContent = data.detail || 'Invalid or expired code.';
                errorEl.classList.remove('hidden');
            }
        }
    } catch (err) {
        hideLoading();
        if (errorEl) {
            errorEl.textContent = 'Connection error.';
            errorEl.classList.remove('hidden');
        }
    }
}

async function resendOtp() {
    const errorEl = document.getElementById('otpError');
    if (errorEl) errorEl.classList.add('hidden');

    if (!pendingSignupEmail) {
        if (errorEl) {
            errorEl.textContent = 'Session expired. Please sign up again.';
            errorEl.classList.remove('hidden');
        }
        return;
    }

    showLoading();
    try {
        const res = await fetch(`${API_URL}/auth/resend-otp`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ email: pendingSignupEmail })
        });
        hideLoading();
        if (res.ok) {
            showToast('New verification code sent', 'success');
            const otpInput = document.getElementById('otpInput');
            if (otpInput) {
                otpInput.value = '';
                otpInput.focus();
            }
        } else {
            const data = await res.json();
            if (errorEl) {
                errorEl.textContent = data.detail || 'Failed to resend code.';
                errorEl.classList.remove('hidden');
            }
        }
    } catch (err) {
        hideLoading();
        if (errorEl) {
            errorEl.textContent = 'Connection error.';
            errorEl.classList.remove('hidden');
        }
    }
}

function showLoading() { if (loadingOverlay) loadingOverlay.classList.remove('hidden'); }
function hideLoading() { if (loadingOverlay) loadingOverlay.classList.add('hidden'); }

function updateScrollBottomBtn() {
    if (!messagesDiv || !scrollBottomBtn) return;
    const isScrollable = messagesDiv.scrollHeight > messagesDiv.clientHeight + 8;
    const distanceFromBottom = messagesDiv.scrollHeight - messagesDiv.scrollTop - messagesDiv.clientHeight;
    const shouldShow = isScrollable && distanceFromBottom > 40;
    scrollBottomBtn.classList.toggle('hidden', !shouldShow);
}

// ============================================================================
// INITIALIZATION
// ============================================================================
function syncMobileViewportHeight() {
    const vv = window.visualViewport;
    const h = vv ? vv.height : window.innerHeight;
    if (h > 200) {
        document.documentElement.style.setProperty('--app-dvh', `${Math.round(h)}px`);
    }
}

function initMobileViewportAndGestures() {
    syncMobileViewportHeight();
    window.visualViewport?.addEventListener('resize', syncMobileViewportHeight, { passive: true });
    window.addEventListener('resize', syncMobileViewportHeight, { passive: true });

    let swipeStartX = 0;
    let swipeStartY = 0;
    document.addEventListener('touchstart', (e) => {
        if (window.innerWidth >= 768 || e.touches.length !== 1) return;
        swipeStartX = e.touches[0].clientX;
        swipeStartY = e.touches[0].clientY;
    }, { passive: true });

    document.addEventListener('touchend', (e) => {
        if (window.innerWidth >= 768 || !sidebar || e.changedTouches.length !== 1) return;
        const dx = e.changedTouches[0].clientX - swipeStartX;
        const dy = Math.abs(e.changedTouches[0].clientY - swipeStartY);
        if (dy > 48) return;
        if (sidebar.classList.contains('open') && dx < -56) {
            closeMobileSidebar();
        } else if (!sidebar.classList.contains('open') && swipeStartX < 28 && dx > 56) {
            toggleSidebar();
        }
    }, { passive: true });
}

document.addEventListener('DOMContentLoaded', () => {
    syncThemeControls();
    setupMarked();
    initCustomModals();
    initMobileViewportAndGestures();

    // Cache DOM
    loginPage = document.getElementById('loginPage');
    chatPage = document.getElementById('chatPage');
    sessionListDiv = document.getElementById('sessionList');
    messagesDiv = document.getElementById('messagesContainer');
    messageInput = document.getElementById('messageInput');
    sendBtn = document.getElementById('sendMsgBtn');
    newChatBtn = document.getElementById('newChatBtn');
    logoutBtn = document.getElementById('logoutSidebarBtn');
    chatTitleSpan = document.getElementById('chatTitle');
    attachBtn = document.getElementById('attachPdfBtn');
    fileInput = document.getElementById('pdfFileInput');
    fileBadge = document.getElementById('fileBadgesList');
    modeBtns = document.querySelectorAll('.mode-pill');
    loadingOverlay = document.getElementById('loadingOverlay');
    // Sidebar / Drawer
    sidebar = document.getElementById('sessionDrawer') || document.getElementById('sidebar');
    sidebarToggle = document.getElementById('sidebarToggle');
    scrollBottomBtn = document.getElementById('scrollBottomBtn');
    sessionSearchInput = document.getElementById('sessionSearchInput');
    clearSearchBtn = document.getElementById('clearSearchBtn');

    const width = window.innerWidth;
    const isTablet = width >= 768 && width <= 1279;
    const savedSidebarState = localStorage.getItem('sidebar_collapsed');
    if (width >= 768 && sidebar) {
        if (savedSidebarState === 'true' || (isTablet && savedSidebarState === null)) {
            sidebar.classList.add('collapsed');
        }
    }
    const sidebarIsOpen = width >= 768 ? !sidebar?.classList.contains('collapsed') : Boolean(sidebar?.classList.contains('open'));
    document.getElementById('drawerToggleBtn')?.setAttribute('aria-expanded', String(sidebarIsOpen));
    syncSidebarLogoButtonState();

    bindStarterChips();
    setupEventListeners();
    applyPlatformShortcutHints();
    loadAvailableModels(false);
    checkAuth();
    // Warm up backend container silently in background
    fetch(`${API_URL}/health`).catch(() => {});
});

// ============================================================================
// DYNAMIC MODEL DISCOVERY SERVICE
// Fetches whatever models are available with the API key in .env, auto-refreshed
// ============================================================================
async function loadAvailableModels(forceRefresh = false) {
    const listContainer = document.getElementById('composerModelList');
    const noteEl = document.getElementById('composerModelNote');

    try {
        const url = `${API_URL}/models${forceRefresh ? '?refresh=1' : ''}`;
        const res = await fetch(url);
        if (res.ok) {
            const data = await res.json();
            if (data.models && Array.isArray(data.models) && data.models.length > 0) {
                modelsLoadedFromServer = true;
                availableModels = data.models;
                renderModelOptions(data.models, data.default);
                if (noteEl) {
                    const readyCount = Math.max(data.models.length - 1, 1);
                    noteEl.textContent = `${readyCount} verified models available`;
                }
                return;
            }
        }
    } catch (err) {
        console.warn('Dynamic model fetch failed, using fallback models:', err);
    }

    // Fallback models when offline, initial load before network, or demo mode
    if (!availableModels || availableModels.length === 0) {
        availableModels = [
            { id: 'auto', name: 'Auto', description: 'Routes each query to the optimal model', badge: 'Smart' },
            { id: 'gemini-2.5-flash', name: 'Gemini 2.5 Flash', description: 'Balanced speed and depth ? 1M context', badge: 'Default' },
            { id: 'gemini-2.5-pro', name: 'Gemini 2.5 Pro', description: 'Deep reasoning for coding, PDFs & analysis', badge: 'Reasoning' },
            { id: 'gemini-2.5-flash-lite', name: 'Gemini 2.5 Flash-Lite', description: 'Ultra-fast responses for quick chat & lookups', badge: 'Fast' }
        ];
        renderModelOptions(availableModels, 'gemini-2.5-flash');
    }
}

function renderModelOptions(models, defaultModelId = 'gemini-2.5-flash') {
    const listContainer = document.getElementById('composerModelList');
    const modelMenu = document.getElementById('composerModelMenu');
    const modelButton = document.getElementById('composerModelBtn');
    const labelSpan = document.getElementById('selectedModelLabel');
    if (!listContainer) return;

    const saved = localStorage.getItem('dualmind_model_preference') || currentSelectedModel || 'auto';
    let matched = models.find(m => m.id.toLowerCase() === saved.toLowerCase() || m.name.toLowerCase() === saved.toLowerCase());
    if (!matched) {
        matched = models.find(m => m.id === 'auto') || models.find(m => m.id === defaultModelId) || models[0];
        if (matched) localStorage.setItem('dualmind_model_preference', matched.id);
    }
    currentSelectedModel = matched ? matched.id : 'auto';

    if (labelSpan && matched) {
        labelSpan.textContent = matched.name;
    }

    listContainer.innerHTML = '';
    models.forEach(m => {
        const isSelected = (m.id.toLowerCase() === currentSelectedModel.toLowerCase() ||
                           (currentSelectedModel === 'auto' && m.id === 'auto'));

        const btn = document.createElement('button');
        btn.type = 'button';
        btn.className = `dropdown-menu-item ${isSelected ? 'active' : ''}`;
        btn.dataset.model = m.id;
        btn.dataset.name = m.name;
        btn.setAttribute('role', 'menuitemradio');
        btn.setAttribute('aria-checked', String(isSelected));

        const descText = m.description ? escapeHtml(m.description) : '';
        btn.innerHTML = `
            <span class="menu-item-body">
                <strong>${escapeHtml(m.name)}</strong>
                ${descText ? `<small>${descText}</small>` : ''}
            </span>
            ${uiIcon('check', 'ui-icon-sm menu-check')}
        `;

        btn.addEventListener('click', (e) => {
            e.stopPropagation();
            currentSelectedModel = m.id;
            localStorage.setItem('dualmind_model_preference', m.id);
            if (labelSpan) labelSpan.textContent = m.name;

            listContainer.querySelectorAll('.dropdown-menu-item').forEach(opt => {
                const sel = (opt === btn);
                opt.classList.toggle('active', sel);
                opt.setAttribute('aria-checked', String(sel));
            });

            if (modelMenu) modelMenu.classList.add('hidden');
            if (modelButton) modelButton.setAttribute('aria-expanded', 'false');
            modelButton?.focus();
            showToast(`Active model: ${m.name}`, 'info', 2000);
        });

        listContainer.appendChild(btn);
    });
}

function enableMenuArrowNavigation(menuEl, triggerBtn = null) {
    if (!menuEl) return;
    menuEl.addEventListener('keydown', (e) => {
        const items = [...menuEl.querySelectorAll('button:not([disabled]), [role="menuitem"], [role="menuitemradio"]')];
        if (items.length === 0) return;
        const idx = items.indexOf(document.activeElement);

        if (e.key === 'ArrowDown') {
            e.preventDefault();
            items[(idx + 1) % items.length].focus();
        } else if (e.key === 'ArrowUp') {
            e.preventDefault();
            items[(idx - 1 + items.length) % items.length].focus();
        } else if (e.key === 'Home') {
            e.preventDefault();
            items[0].focus();
        } else if (e.key === 'End') {
            e.preventDefault();
            items[items.length - 1].focus();
        } else if (e.key === 'Escape') {
            e.preventDefault();
            menuEl.classList.add('hidden');
            triggerBtn?.setAttribute('aria-expanded', 'false');
            triggerBtn?.focus();
        }
    });
}

let themeTransitionTimer = null;
let systemThemeMediaQuery = null;

function getThemePreference() {
    const pref = document.documentElement.dataset.themePref;
    if (pref === 'light' || pref === 'dark' || pref === 'system') return pref;
    try {
        const saved = localStorage.getItem('dm_theme');
        if (saved === 'light' || saved === 'dark' || saved === 'system') return saved;
    } catch (_) {}
    return 'dark';
}

function resolveEffectiveTheme(pref) {
    if (pref === 'system') {
        return window.matchMedia && window.matchMedia('(prefers-color-scheme: light)').matches ? 'light' : 'dark';
    }
    return pref === 'light' ? 'light' : 'dark';
}

function getCurrentTheme() {
    return document.documentElement.dataset.theme === 'light' ? 'light' : 'dark';
}

function syncThemeControls(theme = getCurrentTheme(), pref = getThemePreference()) {
    const isLight = theme === 'light';
    const nextLabel = isLight ? 'Switch to dark theme' : 'Switch to light theme';
    const iconName = isLight ? 'moon' : 'sun';

    const authToggle = document.getElementById('authThemeToggleBtn');
    if (authToggle) {
        authToggle.setAttribute('aria-label', nextLabel);
        authToggle.setAttribute('title', nextLabel);
        authToggle.innerHTML = uiIcon(iconName);
    }

    document.querySelectorAll('#settingsModal [data-theme-choice]').forEach((card) => {
        const selected = card.dataset.themeChoice === pref;
        card.classList.toggle('active', selected);
        card.setAttribute('aria-checked', String(selected));
    });

    const themeMeta = document.querySelector('meta[name="theme-color"]');
    if (themeMeta) {
        themeMeta.setAttribute('content', isLight ? '#f7f8fa' : '#191a1f');
    }
}

function applyTheme(preference, { animate = true, persist = true } = {}) {
    const pref = (preference === 'light' || preference === 'dark' || preference === 'system') ? preference : 'dark';
    const resolved = resolveEffectiveTheme(pref);
    const root = document.documentElement;

    if (animate) {
        if (themeTransitionTimer) clearTimeout(themeTransitionTimer);
        root.classList.add('theme-transitioning');
        void root.offsetWidth;
        themeTransitionTimer = setTimeout(() => {
            root.classList.remove('theme-transitioning');
            themeTransitionTimer = null;
        }, 360);
    }

    root.dataset.themePref = pref;
    root.dataset.theme = resolved;
    if (persist) {
        try { localStorage.setItem('dm_theme', pref); } catch (_) {}
    }
    syncThemeControls(resolved, pref);
    if (googleGsiInitialized && document.getElementById('loginPage')?.classList.contains('active')) {
        renderGoogleSignInButton(true);
    }
}

function toggleTheme() {
    const next = getCurrentTheme() === 'light' ? 'dark' : 'light';
    applyTheme(next, { animate: true, persist: true });
}

function initSettingsModal() {
    const modal = document.getElementById('settingsModal');
    const openBtn = document.getElementById('openSettingsBtn');
    const closeBtn = document.getElementById('closeSettingsModalBtn');
    const userMenu = document.getElementById('userPopupMenu');
    const userAvatarBtn = document.getElementById('railUserAvatarBtn');
    if (!modal) return;

    if (window.matchMedia) {
        systemThemeMediaQuery = window.matchMedia('(prefers-color-scheme: light)');
        const onSystemChange = () => {
            if (getThemePreference() === 'system') {
                applyTheme('system', { animate: true, persist: false });
            }
        };
        if (systemThemeMediaQuery.addEventListener) {
            systemThemeMediaQuery.addEventListener('change', onSystemChange);
        } else if (systemThemeMediaQuery.addListener) {
            systemThemeMediaQuery.addListener(onSystemChange);
        }
    }

    const openSettings = () => {
        userMenu?.classList.add('hidden');
        userAvatarBtn?.setAttribute('aria-expanded', 'false');
        const nameEl = document.getElementById('settingsAccountName');
        const emailEl = document.getElementById('settingsAccountEmail');
        if (nameEl) nameEl.textContent = getUserDisplayName() || 'Workspace account';
        if (emailEl) emailEl.textContent = user?.email || '';
        syncThemeControls();
        modal.classList.remove('hidden');
        activateModalFocusTrap(modal, closeBtn);
    };

    const closeSettings = () => {
        modal.classList.add('hidden');
        restoreFocusAfterModal();
    };

    openBtn?.addEventListener('click', openSettings);
    document.getElementById('mobileSettingsBtn')?.addEventListener('click', () => {
        document.getElementById('mobileHeaderOverflowMenu')?.classList.add('hidden');
        document.getElementById('mobileHeaderOverflowBtn')?.setAttribute('aria-expanded', 'false');
        openSettings();
    });
    closeBtn?.addEventListener('click', closeSettings);
    modal.addEventListener('click', (e) => { if (e.target === modal) closeSettings(); });

    modal.querySelectorAll('[data-theme-choice]').forEach((card) => {
        card.addEventListener('click', () => {
            applyTheme(card.dataset.themeChoice, { animate: true, persist: true });
        });
    });

    document.getElementById('settingsOpenMemoryBtn')?.addEventListener('click', () => {
        closeSettings();
        document.getElementById('memoryConsoleBtn')?.click();
    });
}

function toggleIncognitoState() {
    isIncognito = !isIncognito;
    const incognitoBtn = document.getElementById('incognitoToggleBtn');
    const mobileLabel = document.getElementById('mobileIncognitoLabel');
    const mobilePill = document.getElementById('mobileIncognitoPill');
    incognitoBtn?.setAttribute('aria-pressed', String(isIncognito));
    if (mobileLabel) {
        mobileLabel.textContent = isIncognito ? 'Turn off Incognito' : 'Turn on Incognito';
    }
    mobilePill?.classList.toggle('hidden', !isIncognito);
    showToast(
        isIncognito ? 'Incognito is on' : 'Incognito is off',
        'info',
        2000
    );
}

function setupEventListeners() {
    // Password visibility toggle with aria-pressed sync
    document.querySelectorAll('.password-toggle').forEach(btn => {
        btn.addEventListener('click', () => {
            const targetId = btn.dataset.target;
            const targetInput = document.getElementById(targetId);
            if (targetInput) {
                const reveal = targetInput.type === 'password';
                targetInput.type = reveal ? 'text' : 'password';
                btn.setAttribute('aria-pressed', String(reveal));
                btn.setAttribute('aria-label', reveal ? 'Hide password' : 'Show password');
                btn.innerHTML = uiIcon(reveal ? 'eye-off' : 'eye');
            }
        });
    });

    // Login Form Submit (Enter or button click)
    document.getElementById('loginForm')?.addEventListener('submit', (e) => {
        e.preventDefault();
        doLogin();
    });

    // Chat Composer
    sendBtn?.addEventListener('click', sendMessage);
    messageInput?.addEventListener('keydown', (e) => {
        if (e.key === 'Enter' && !e.shiftKey) {
            e.preventDefault();
            sendMessage();
        }
    });

    messageInput?.addEventListener('input', () => {
        messageInput.style.height = 'auto';
        messageInput.style.height = Math.min(messageInput.scrollHeight, 180) + 'px';
        updateSendButtonState();
    });

    document.getElementById('railNewThreadBtn')?.addEventListener('click', startNewChat);
    document.getElementById('railLibraryBtn')?.addEventListener('click', openLibraryView);
    document.getElementById('railProjectsBtn')?.addEventListener('click', openProjectsView);
    document.getElementById('projectsBackToChatBtn')?.addEventListener('click', startNewChat);

    logoutBtn?.addEventListener('click', async () => {
        const confirmed = await showConfirmDialog('Sign out?', 'Are you sure you want to sign out of DualMind?', 'Sign Out', false);
        if (confirmed) doLogout();
    });

    // Composer '+' Menu (Attach files + UI-triggered Deep Research toggle)
    const composerPlusBtn = document.getElementById('composerPlusBtn');
    const composerPlusMenu = document.getElementById('composerPlusMenu');
    const deepResearchMenuBtn = document.getElementById('toggleDeepResearchMenuBtn');
    const deepResearchPill = document.getElementById('deepResearchPill');
    const composerShellEl = document.getElementById('composerShell');

    function setDeepResearchMode(enabled) {
        isDeepResearchMode = Boolean(enabled);
        deepResearchMenuBtn?.classList.toggle('active', isDeepResearchMode);
        deepResearchMenuBtn?.setAttribute('aria-checked', String(isDeepResearchMode));
        deepResearchPill?.classList.toggle('hidden', !isDeepResearchMode);
        if (composerShellEl) composerShellEl.dataset.deepResearch = String(isDeepResearchMode);
        if (messageInput) {
            messageInput.placeholder = isDeepResearchMode
                ? 'Deep Research active — ask a multi-angle research question'
                : 'Ask about your documents, the web, or a past chat';
        }
    }

    enableMenuArrowNavigation(composerPlusMenu, composerPlusBtn);
    composerPlusBtn?.addEventListener('click', (event) => {
        event.stopPropagation();
        const opening = composerPlusMenu?.classList.contains('hidden');
        composerPlusMenu?.classList.toggle('hidden', !opening);
        composerPlusBtn.setAttribute('aria-expanded', String(Boolean(opening)));
        if (opening) {
            setTimeout(() => composerPlusMenu?.querySelector('.dropdown-menu-item')?.focus(), 0);
        }
    });

    attachBtn?.addEventListener('click', () => fileInput?.click());
    deepResearchMenuBtn?.addEventListener('click', (e) => {
        e.stopPropagation();
        setDeepResearchMode(!isDeepResearchMode);
        composerPlusMenu?.classList.add('hidden');
        composerPlusBtn?.setAttribute('aria-expanded', 'false');
        showToast(
            isDeepResearchMode ? 'Deep Research enabled' : 'Deep Research turned off',
            'info',
            2200
        );
        messageInput?.focus();
    });
    deepResearchPill?.addEventListener('click', () => {
        setDeepResearchMode(false);
        messageInput?.focus();
    });
    fileInput?.addEventListener('change', onFileSelect);

    // Sidebar / Drawer Navigation
    document.getElementById('drawerToggleBtn')?.addEventListener('click', toggleSidebar);
    document.getElementById('sidebarCollapseBtn')?.addEventListener('click', toggleSidebar);
    document.getElementById('sidebarBrandLogoBtn')?.addEventListener('click', () => {
        if (window.innerWidth >= 768 && sidebar?.classList.contains('collapsed')) {
            toggleSidebar();
        } else {
            startNewChat();
        }
    });
    document.getElementById('closeDrawerBtn')?.addEventListener('click', closeMobileSidebar);
    document.getElementById('drawerBackdrop')?.addEventListener('click', closeMobileSidebar);

    window.addEventListener('resize', () => {
        if (window.innerWidth >= 768) {
            document.getElementById('drawerBackdrop')?.classList.remove('visible');
            sidebar?.classList.remove('open');
        }
        syncSidebarLogoButtonState();
    });

    // Incognito & Theme Toggles
    document.getElementById('incognitoToggleBtn')?.addEventListener('click', toggleIncognitoState);
    document.getElementById('authThemeToggleBtn')?.addEventListener('click', toggleTheme);

    // Auth decorative footer links
    const handlePolicyLink = (e) => {
        e.preventDefault();
        showToast('Workspace data stays isolated within your tenant', 'info', 2500);
    };
    document.getElementById('authPrivacyLink')?.addEventListener('click', handlePolicyLink);
    document.getElementById('authTermsLink')?.addEventListener('click', handlePolicyLink);

    // Segmented Source Selector + 2px Composer Rail + Model Picker
    const searchModeMenu = document.getElementById('searchModeMenu');
    const composerShell = document.getElementById('composerShell');
    const modelButton = document.getElementById('composerModelBtn');
    const modelMenu = document.getElementById('composerModelMenu');

    enableMenuArrowNavigation(modelMenu, modelButton);

    searchModeMenu?.querySelectorAll('[data-search-mode]').forEach(option => option.addEventListener('click', () => {
        currentMode = option.dataset.searchMode;
        const srcAttr = option.dataset.src || 'both';
        if (composerShell) composerShell.dataset.sources = srcAttr;
        searchModeMenu.querySelectorAll('[data-search-mode]').forEach(item => {
            item.setAttribute('aria-checked', String(item === option));
        });
    }));

    modelButton?.addEventListener('click', (event) => {
        event.stopPropagation();
        const opening = modelMenu?.classList.contains('hidden');
        modelMenu?.classList.toggle('hidden', !opening);
        modelButton.setAttribute('aria-expanded', String(Boolean(opening)));
        if (opening) {
            loadAvailableModels(false);
            setTimeout(() => modelMenu?.querySelector('.dropdown-menu-item')?.focus(), 0);
        }
    });

    // User Avatar Popup Menu
    const userAvatarBtn = document.getElementById('railUserAvatarBtn');
    const userMenu = document.getElementById('userPopupMenu');
    enableMenuArrowNavigation(userMenu, userAvatarBtn);
    userAvatarBtn?.addEventListener('click', (e) => {
        e.stopPropagation();
        const opening = userMenu?.classList.contains('hidden');
        userMenu?.classList.toggle('hidden', !opening);
        userAvatarBtn.setAttribute('aria-expanded', String(Boolean(opening)));
        if (opening) userMenu?.querySelector('.popup-menu-item')?.focus();
    });

    // Export Dropdown Menu
    const exportBtn = document.getElementById('exportChatBtn');
    const exportDropdown = document.getElementById('exportDropdownMenu');
    enableMenuArrowNavigation(exportDropdown, exportBtn);
    exportBtn?.addEventListener('click', (e) => {
        e.stopPropagation();
        if (!exportDropdown) {
            exportConversation();
            return;
        }
        const opening = exportDropdown.classList.contains('hidden');
        exportDropdown.classList.toggle('hidden', !opening);
        exportBtn.setAttribute('aria-expanded', String(opening));
        if (opening) exportDropdown.querySelector('.dropdown-menu-item')?.focus();
    });
    document.getElementById('exportCopyOption')?.addEventListener('click', () => {
        exportDropdown?.classList.add('hidden');
        exportBtn?.setAttribute('aria-expanded', 'false');
        copyConversationTranscript();
    });
    document.getElementById('exportPrintOption')?.addEventListener('click', () => {
        exportDropdown?.classList.add('hidden');
        exportBtn?.setAttribute('aria-expanded', 'false');
        window.print();
    });

    // Mobile Header Overflow Menu (<768px)
    const overflowBtn = document.getElementById('mobileHeaderOverflowBtn');
    const overflowMenu = document.getElementById('mobileHeaderOverflowMenu');
    enableMenuArrowNavigation(overflowMenu, overflowBtn);
    overflowBtn?.addEventListener('click', (e) => {
        e.stopPropagation();
        const opening = overflowMenu?.classList.contains('hidden');
        overflowMenu?.classList.toggle('hidden', !opening);
        overflowBtn.setAttribute('aria-expanded', String(Boolean(opening)));
        if (opening) overflowMenu?.querySelector('.dropdown-menu-item')?.focus();
    });
    document.getElementById('mobileIncognitoBtn')?.addEventListener('click', () => {
        overflowMenu?.classList.add('hidden');
        overflowBtn?.setAttribute('aria-expanded', 'false');
        toggleIncognitoState();
    });
    document.getElementById('mobileMemoryBtn')?.addEventListener('click', () => {
        overflowMenu?.classList.add('hidden');
        overflowBtn?.setAttribute('aria-expanded', 'false');
        document.getElementById('memoryConsoleBtn')?.click();
    });
    document.getElementById('mobileExportCopyBtn')?.addEventListener('click', () => {
        overflowMenu?.classList.add('hidden');
        overflowBtn?.setAttribute('aria-expanded', 'false');
        copyConversationTranscript();
    });
    document.getElementById('mobileExportPrintBtn')?.addEventListener('click', () => {
        overflowMenu?.classList.add('hidden');
        overflowBtn?.setAttribute('aria-expanded', 'false');
        window.print();
    });

    // Library, Settings Modal & Enterprise Memory Diary, Telemetry & Privacy Console
    initLibraryWorkspace();
    initSettingsModal();
    initEnterpriseConsole();

    // Close all dropdown menus on outside click
    document.addEventListener('click', (e) => {
        if (!e.target.closest('.session-actions')) {
            document.querySelectorAll('.session-options-menu').forEach(menu => menu.classList.add('hidden'));
            document.querySelectorAll('.session-menu-btn').forEach(trigger => trigger.setAttribute('aria-expanded', 'false'));
        }
        if (!e.target.closest('.chip-dropdown-wrapper')) {
            modelMenu?.classList.add('hidden');
            modelButton?.setAttribute('aria-expanded', 'false');
        }
        if (!e.target.closest('.composer-plus-wrap')) {
            composerPlusMenu?.classList.add('hidden');
            composerPlusBtn?.setAttribute('aria-expanded', 'false');
        }
        if (!e.target.closest('.export-dropdown-wrapper')) {
            exportDropdown?.classList.add('hidden');
            exportBtn?.setAttribute('aria-expanded', 'false');
        }
        if (!e.target.closest('.mobile-header-overflow')) {
            overflowMenu?.classList.add('hidden');
            overflowBtn?.setAttribute('aria-expanded', 'false');
        }
        if (userMenu && !userMenu.contains(e.target) && !userAvatarBtn?.contains(e.target)) {
            userMenu.classList.add('hidden');
            userAvatarBtn?.setAttribute('aria-expanded', 'false');
        }
    });

    // Session search
    sessionSearchInput?.addEventListener('input', () => {
        const query = sessionSearchInput.value.trim();
        clearSearchBtn?.classList.toggle('hidden', !query);
        document.getElementById('searchShortcutHint')?.classList.toggle('hidden', Boolean(query));
        renderSessionList(allSessions);
    });

    clearSearchBtn?.addEventListener('click', () => {
        sessionSearchInput.value = '';
        clearSearchBtn.classList.add('hidden');
        document.getElementById('searchShortcutHint')?.classList.remove('hidden');
        renderSessionList(allSessions);
        sessionSearchInput?.focus();
    });

    // Scroll
    scrollBottomBtn?.addEventListener('click', () => {
        if (messagesDiv) messagesDiv.scrollTo({ top: messagesDiv.scrollHeight, behavior: 'smooth' });
    });
    messagesDiv?.addEventListener('scroll', updateScrollBottomBtn);

    updateSendButtonState();

    // Global Keyboard Shortcuts
    window.addEventListener('keydown', (e) => {
        if (((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'n') || (e.altKey && !e.ctrlKey && !e.metaKey && e.key.toLowerCase() === 'n')) {
            e.preventDefault();
            createNewSession();
        } else if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'k') {
            e.preventDefault();
            if (window.innerWidth < 768 && sidebar && !sidebar.classList.contains('open')) {
                toggleSidebar();
            } else if (sidebar?.classList.contains('collapsed')) {
                toggleSidebar();
            }
            sessionSearchInput?.focus();
        } else if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'b') {
            e.preventDefault();
            toggleSidebar();
        } else if (e.key === 'Escape') {
            closeConfirmDialog(false);
            closePromptDialog(null);
            const consoleModal = document.getElementById('enterpriseConsoleModal');
            if (consoleModal && !consoleModal.classList.contains('hidden')) {
                consoleModal.classList.add('hidden');
                restoreFocusAfterModal();
            }
            const settingsModal = document.getElementById('settingsModal');
            if (settingsModal && !settingsModal.classList.contains('hidden')) {
                settingsModal.classList.add('hidden');
                restoreFocusAfterModal();
            }
            modelMenu?.classList.add('hidden');
            modelButton?.setAttribute('aria-expanded', 'false');
            exportDropdown?.classList.add('hidden');
            exportBtn?.setAttribute('aria-expanded', 'false');
            overflowMenu?.classList.add('hidden');
            overflowBtn?.setAttribute('aria-expanded', 'false');
            document.querySelectorAll('.session-options-menu').forEach(menu => menu.classList.add('hidden'));
            userMenu?.classList.add('hidden');
            userAvatarBtn?.setAttribute('aria-expanded', 'false');
            closeMobileSidebar();
        }
    });
}

// ============================================================================
// ENTERPRISE MEMORY DIARY, SHA-256 CACHE TELEMETRY & GDPR CONSOLE
// ============================================================================
async function loadMemoryDiaryBlocks() {
    const selectEl = document.getElementById('diaryBlockSelect');
    const contentEl = document.getElementById('diaryBlockContent');
    if (!token) return;
    try {
        const res = await authFetch(`${API_URL}/memory/diary`);
        if (!res.ok) return;
        const data = await res.json();
        cachedDiaryBlocks = {};
        (data.blocks || []).forEach(b => {
            cachedDiaryBlocks[b.block_label] = b.block_value || '';
        });
        if (selectEl && contentEl) {
            contentEl.value = cachedDiaryBlocks[selectEl.value] || '';
        }
    } catch (err) {
        console.warn('Failed to load memory diary:', err);
    }
}

async function saveActiveDiaryBlock() {
    const selectEl = document.getElementById('diaryBlockSelect');
    const contentEl = document.getElementById('diaryBlockContent');
    const btn = document.getElementById('saveDiaryBtn');
    if (!selectEl || !contentEl || !token) return;
    if (btn) btn.disabled = true;
    try {
        const res = await authFetch(`${API_URL}/memory/diary`, {
            method: 'PUT',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify({
                block_label: selectEl.value,
                action: 'replace',
                content: contentEl.value || ''
            })
        });
        const data = await res.json().catch(() => ({}));
        if (res.ok) {
            cachedDiaryBlocks[selectEl.value] = contentEl.value || '';
            showToast(`Pinned "${selectEl.value}" block saved`, 'success');
        } else {
            showToast(data.detail || 'Failed to save memory block', 'error');
        }
    } catch (err) {
        showToast('Unable to reach server', 'error');
    } finally {
        if (btn) btn.disabled = false;
    }
}

async function loadCacheTelemetryStats() {
    if (!token) return;
    const fmt = (s) => s ? `${s.hits || 0} hits · ${s.size || 0}/${s.max_size || 0}` : '—';
    try {
        const res = await authFetch(`${API_URL}/cache/stats`);
        if (!res.ok) return;
        const data = await res.json();
        const setEl = (id, val) => { const el = document.getElementById(id); if (el) el.textContent = val; };
        setEl('statDirect', fmt(data.direct));
        setEl('statSemantic', fmt(data.semantic));
        setEl('statRetrieval', fmt(data.retrieval));
        setEl('statEmbedding', fmt(data.embedding));
    } catch (err) {
        console.warn('Cache telemetry error:', err);
    }
}

function initEnterpriseConsole() {
    const modal = document.getElementById('enterpriseConsoleModal');
    const memoryBtn = document.getElementById('memoryConsoleBtn');
    if (!modal) return;

    const switchConsoleTab = (tabName) => {
        modal.querySelectorAll('.console-tab-btn').forEach(b => {
            const active = b.dataset.consoleTab === tabName;
            b.classList.toggle('active', active);
            b.setAttribute('aria-selected', String(active));
        });
        const map = { diary: 'consolePanelDiary', telemetry: 'consolePanelTelemetry', privacy: 'consolePanelPrivacy' };
        Object.entries(map).forEach(([k, id]) => {
            const panel = document.getElementById(id);
            if (!panel) return;
            const isMatch = k === tabName;
            panel.classList.toggle('active', isMatch);
            panel.classList.toggle('hidden', !isMatch);
        });
    };

    const openModal = async (defaultTab = 'diary') => {
        modal.classList.remove('hidden');
        switchConsoleTab(defaultTab);
        activateModalFocusTrap(modal, document.getElementById('closeEnterpriseConsoleBtn'));
        await Promise.all([loadMemoryDiaryBlocks(), loadCacheTelemetryStats()]);
    };

    const closeModal = () => {
        modal.classList.add('hidden');
        restoreFocusAfterModal();
    };

    memoryBtn?.addEventListener('click', () => openModal('diary'));
    document.getElementById('closeEnterpriseConsoleBtn')?.addEventListener('click', closeModal);
    modal.addEventListener('click', (e) => { if (e.target === modal) closeModal(); });

    modal.querySelectorAll('.console-tab-btn').forEach(btn => {
        btn.addEventListener('click', () => switchConsoleTab(btn.dataset.consoleTab));
    });

    document.getElementById('diaryBlockSelect')?.addEventListener('change', (e) => {
        const contentEl = document.getElementById('diaryBlockContent');
        if (contentEl) contentEl.value = cachedDiaryBlocks[e.target.value] || '';
    });

    document.getElementById('refreshDiaryBtn')?.addEventListener('click', loadMemoryDiaryBlocks);
    document.getElementById('saveDiaryBtn')?.addEventListener('click', saveActiveDiaryBlock);
    document.getElementById('refreshTelemetryBtn')?.addEventListener('click', loadCacheTelemetryStats);

    document.getElementById('gdprEraseBtn')?.addEventListener('click', async () => {
        const confirmed = await showConfirmDialog(
            'Erase all personal memory?',
            'This permanently deletes your Memory Diary, bi-temporal facts, Supabase history, Neo4j memory graph, and user caches.',
            'Erase Forever',
            true
        );
        if (!confirmed || !token) return;
        try {
            const res = await authFetch(`${API_URL}/memory/gdpr-erase`, {
                method: 'DELETE'
            });
            if (res.ok) {
                cachedDiaryBlocks = {};
                const contentEl = document.getElementById('diaryBlockContent');
                if (contentEl) contentEl.value = '';
                showToast('All personal memory permanently erased', 'success');
                await loadSessions();
                startNewChat();
                closeModal();
            } else {
                showToast('Failed to erase personal memory', 'error');
            }
        } catch (err) {
            showToast('Unable to reach server', 'error');
        }
    });
}


// ============================================================================
// LIBRARY WORKSPACE (Artifacts + Your Files) & REPORT CREATION
// ============================================================================
let libraryState = {
    files: [],
    artifacts: [],
    filter: 'all',
    search: '',
    loading: false,
};

function formatBytes(bytes) {
    if (bytes === null || bytes === undefined || Number.isNaN(Number(bytes))) return '';
    const n = Number(bytes);
    if (n < 1024) return `${n} B`;
    if (n < 1024 * 1024) return `${(n / 1024).toFixed(1)} KB`;
    return `${(n / (1024 * 1024)).toFixed(1)} MB`;
}

function formatLibraryDate(isoStr) {
    if (!isoStr) return '';
    try {
        const dt = new Date(isoStr);
        if (Number.isNaN(dt.getTime())) return '';
        return dt.toLocaleDateString(undefined, { month: 'short', day: 'numeric', year: 'numeric' });
    } catch (_) {
        return '';
    }
}

async function downloadAuthenticatedResource(url, fallbackFilename = 'download') {
    if (!token || token === 'demo_token') {
        showToast('Sign in to download files', 'info');
        return;
    }
    try {
        const res = await authFetch(url);
        if (res.status === 401) { doLogout(); return; }
        if (!res.ok) {
            const err = await res.json().catch(() => ({}));
            showToast(err.detail || 'Download failed', 'error');
            return;
        }
        const blob = await res.blob();
        const disp = res.headers.get('Content-Disposition') || '';
        const match = disp.match(/filename\*?=(?:UTF-8''|")?([^";\n]+)"?/i);
        const filename = match && match[1] ? decodeURIComponent(match[1].trim()) : fallbackFilename;

        const objectUrl = URL.createObjectURL(blob);
        const link = document.createElement('a');
        link.href = objectUrl;
        link.download = filename;
        document.body.appendChild(link);
        link.click();
        link.remove();
        setTimeout(() => URL.revokeObjectURL(objectUrl), 1500);
        showToast(`Downloading ${filename}`, 'success', 2000);
    } catch (err) {
        console.error('Download error:', err);
        showToast('Unable to download file right now', 'error');
    }
}

function appendArtifactBanner(messageEl, artifact) {
    if (!messageEl || !artifact || !artifact.id) return;
    const col = messageEl.querySelector('.assistant-content-col');
    const footer = messageEl.querySelector('.assistant-footer-row');
    if (!col) return;
    col.querySelector('.artifact-inline-banner')?.remove();

    const fmt = String(artifact.format || 'pdf').toUpperCase();
    const banner = document.createElement('div');
    banner.className = 'artifact-inline-banner';
    banner.innerHTML = `
        <div class="artifact-inline-info">
            <span class="lib-ext-badge ext-${escapeHtml(fmt.toLowerCase())}">${escapeHtml(fmt)}</span>
            <div class="artifact-inline-text">
                <strong>${escapeHtml(artifact.title || 'DualMind Report')}</strong>
                <span>Saved to Library &rsaquo; Artifacts${artifact.size_bytes ? ` · ${escapeHtml(formatBytes(artifact.size_bytes))}` : ''}</span>
            </div>
        </div>
        <div class="artifact-inline-actions">
            <button type="button" class="library-dl-btn inline-art-dl">${uiIcon('download', 'ui-icon-sm')}<span>Download</span></button>
            <button type="button" class="btn-secondary inline-art-lib">Library</button>
        </div>
    `;
    banner.querySelector('.inline-art-dl')?.addEventListener('click', () => {
        downloadAuthenticatedResource(
            `${API_URL}/library/artifacts/${encodeURIComponent(artifact.id)}/download`,
            artifact.filename || `report.${fmt.toLowerCase()}`
        );
    });
    banner.querySelector('.inline-art-lib')?.addEventListener('click', () => {
        openLibraryView();
    });
    if (footer) {
        col.insertBefore(banner, footer);
    } else {
        col.appendChild(banner);
    }
}

function syncNavRailActiveState(mode) {
    document.getElementById('railLibraryBtn')?.classList.toggle('active', mode === 'library');
    document.getElementById('railProjectsBtn')?.classList.toggle('active', mode === 'projects');
}

function openLibraryView() {
    const libraryView = document.getElementById('libraryView');
    const projectsView = document.getElementById('projectsView');
    const chatStage = document.getElementById('chatStageScroll');
    if (!libraryView || !chatStage) return;

    chatStage.classList.add('hidden');
    projectsView?.classList.add('hidden');
    libraryView.classList.remove('hidden');
    if (chatTitleSpan) chatTitleSpan.innerText = 'Library';
    syncNavRailActiveState('library');
    document.querySelectorAll('.session-item.active').forEach(el => el.classList.remove('active'));
    closeMobileSidebar();
    loadLibraryData();
}

function openProjectsView() {
    const libraryView = document.getElementById('libraryView');
    const projectsView = document.getElementById('projectsView');
    const chatStage = document.getElementById('chatStageScroll');
    if (!projectsView || !chatStage) return;

    chatStage.classList.add('hidden');
    libraryView?.classList.add('hidden');
    projectsView.classList.remove('hidden');
    if (chatTitleSpan) chatTitleSpan.innerText = 'Projects';
    syncNavRailActiveState('projects');
    document.querySelectorAll('.session-item.active').forEach(el => el.classList.remove('active'));
    closeMobileSidebar();
}

function closeLibraryView({ restoreTitle = true } = {}) {
    const libraryView = document.getElementById('libraryView');
    const projectsView = document.getElementById('projectsView');
    const chatStage = document.getElementById('chatStageScroll');
    if (!chatStage) return;
    const wasOpen = (libraryView && !libraryView.classList.contains('hidden'))
        || (projectsView && !projectsView.classList.contains('hidden'));
    libraryView?.classList.add('hidden');
    projectsView?.classList.add('hidden');
    chatStage.classList.remove('hidden');

    syncNavRailActiveState(currentSessionId ? 'chat' : 'home');
    if (wasOpen && restoreTitle && chatTitleSpan) {
        if (currentSessionId) {
            const activeSess = (allSessions || []).find(s => s.id === currentSessionId);
            chatTitleSpan.innerText = activeSess?.title || 'Chat';
        } else {
            chatTitleSpan.innerText = 'New chat';
        }
    }
}

async function loadLibraryData() {
    if (!token) return;
    if (token === 'demo_token') {
        libraryState.files = [
            { id: 'demo_1', filename: 'virat_kohli_bio.pdf', extension: 'PDF', chunk_count: 14, size_bytes: 245760, has_original: false, uploaded_at: new Date().toISOString() }
        ];
        libraryState.artifacts = [];
        renderLibraryView();
        return;
    }

    libraryState.loading = true;
    renderLibraryView();
    try {
        const res = await authFetch(`${API_URL}/library`);
        if (res.status === 401) { doLogout(); return; }
        if (!res.ok) throw new Error('Failed to load library');
        const data = await res.json();
        libraryState.files = Array.isArray(data.files) ? data.files : [];
        libraryState.artifacts = Array.isArray(data.artifacts) ? data.artifacts : [];
    } catch (err) {
        console.error('Library load error:', err);
        showToast('Could not load Library items', 'error');
    } finally {
        libraryState.loading = false;
        renderLibraryView();
    }
}

function renderLibraryView() {
    const artifactsList = document.getElementById('libraryArtifactsList');
    const filesList = document.getElementById('libraryFilesList');
    const artifactsSec = document.getElementById('libraryArtifactsSection');
    const filesSec = document.getElementById('libraryFilesSection');
    if (!artifactsList || !filesList) return;

    const query = libraryState.search.trim().toLowerCase();
    const filteredArtifacts = libraryState.artifacts.filter(item => {
        if (!query) return true;
        return String(item.title || '').toLowerCase().includes(query)
            || String(item.filename || '').toLowerCase().includes(query)
            || String(item.format || '').toLowerCase().includes(query);
    });
    const filteredFiles = libraryState.files.filter(item => {
        if (!query) return true;
        return String(item.filename || '').toLowerCase().includes(query)
            || String(item.extension || '').toLowerCase().includes(query);
    });

    const setTxt = (id, v) => { const el = document.getElementById(id); if (el) el.textContent = String(v); };
    setTxt('libCountArtifacts', filteredArtifacts.length);
    setTxt('libCountFiles', filteredFiles.length);
    setTxt('libCountAll', filteredArtifacts.length + filteredFiles.length);
    setTxt('libArtifactsMeta', `${filteredArtifacts.length} ${filteredArtifacts.length === 1 ? 'report' : 'reports'}`);
    setTxt('libFilesMeta', `${filteredFiles.length} ${filteredFiles.length === 1 ? 'file' : 'files'}`);

    artifactsSec?.classList.toggle('hidden', libraryState.filter === 'files');
    filesSec?.classList.toggle('hidden', libraryState.filter === 'artifacts');

    if (libraryState.loading && libraryState.artifacts.length === 0 && libraryState.files.length === 0) {
        const skel = '<div class="library-empty-card">Loading workspace library…</div>';
        artifactsList.innerHTML = skel;
        filesList.innerHTML = skel;
        return;
    }

    if (filteredArtifacts.length === 0) {
        artifactsList.innerHTML = `<div class="library-empty-card">${
            query
                ? 'No artifacts match your search.'
                : 'No artifacts yet. Ask DualMind to create a PDF or DOCX report, or click the report button on any response.'
        }</div>`;
    } else {
        artifactsList.innerHTML = filteredArtifacts.map(art => {
            const fmt = String(art.format || 'pdf').toUpperCase();
            const extCls = `ext-${fmt.toLowerCase()}`;
            const sizeTxt = formatBytes(art.size_bytes);
            const dateTxt = formatLibraryDate(art.created_at);
            const metaParts = [
                `<span class="library-meta-pill">${escapeHtml(fmt)} Report</span>`,
                sizeTxt ? `<span>${escapeHtml(sizeTxt)}</span>` : '',
                dateTxt ? `<span>${escapeHtml(dateTxt)}</span>` : '',
            ].filter(Boolean).join('');

            return `
                <article class="library-card" data-artifact-id="${escapeHtml(art.id)}">
                    <div class="library-card-main">
                        <span class="lib-ext-badge ${escapeHtml(extCls)}">${escapeHtml(fmt)}</span>
                        <div class="library-card-body">
                            <div class="library-card-title">${escapeHtml(art.title || art.filename || 'Report')}</div>
                            ${art.preview ? `<p class="library-card-preview">${escapeHtml(art.preview)}</p>` : ''}
                            <div class="library-card-meta">${metaParts}</div>
                        </div>
                    </div>
                    <div class="library-card-actions">
                        <button type="button" class="library-dl-btn" data-dl-artifact="${escapeHtml(art.id)}" data-dl-name="${escapeHtml(art.filename || 'report')}">
                            ${uiIcon('download', 'ui-icon-sm')}<span>Download</span>
                        </button>
                        <button type="button" class="library-del-btn" data-del-artifact="${escapeHtml(art.id)}" aria-label="Delete artifact" title="Delete artifact">
                            ${uiIcon('trash', 'ui-icon-sm')}
                        </button>
                    </div>
                </article>
            `;
        }).join('');
    }

    if (filteredFiles.length === 0) {
        filesList.innerHTML = `<div class="library-empty-card">${
            query
                ? 'No uploaded files match your search.'
                : 'No uploaded files yet. Attach a PDF, Office document, or text file in any chat to see it here.'
        }</div>`;
    } else {
        filesList.innerHTML = filteredFiles.map(file => {
            const ext = String(file.extension || 'FILE').toUpperCase();
            const extCls = `ext-${ext.toLowerCase()}`;
            const sizeTxt = formatBytes(file.size_bytes);
            const dateTxt = formatLibraryDate(file.uploaded_at);
            const chunkCount = Number(file.chunk_count || 0);
            const chunksTxt = chunkCount ? `${chunkCount} ${chunkCount === 1 ? 'chunk' : 'chunks'}` : '';
            const metaParts = [
                sizeTxt ? `<span>${escapeHtml(sizeTxt)}</span>` : '',
                chunksTxt ? `<span>${escapeHtml(chunksTxt)}</span>` : '',
                dateTxt ? `<span>${escapeHtml(dateTxt)}</span>` : '',
            ].filter(Boolean).join('');

            return `
                <article class="library-card" data-file-id="${escapeHtml(file.id)}">
                    <div class="library-card-main">
                        <span class="lib-ext-badge ${escapeHtml(extCls)}">${escapeHtml(ext.slice(0, 5))}</span>
                        <div class="library-card-body">
                            <div class="library-card-title">${escapeHtml(file.filename)}</div>
                            <div class="library-card-meta">${metaParts}</div>
                        </div>
                    </div>
                    <div class="library-card-actions">
                        <button type="button" class="library-dl-btn" data-dl-file="${escapeHtml(file.id)}" data-dl-name="${escapeHtml(file.filename)}">
                            ${uiIcon('download', 'ui-icon-sm')}<span>Download</span>
                        </button>
                        <button type="button" class="library-del-btn" data-del-file="${escapeHtml(file.filename)}" aria-label="Delete uploaded file" title="Delete file">
                            ${uiIcon('trash', 'ui-icon-sm')}
                        </button>
                    </div>
                </article>
            `;
        }).join('');
    }

    artifactsList.querySelectorAll('[data-dl-artifact]').forEach(btn => {
        btn.addEventListener('click', () => {
            const artId = btn.dataset.dlArtifact;
            const fname = btn.dataset.dlName || 'report';
            downloadAuthenticatedResource(`${API_URL}/library/artifacts/${encodeURIComponent(artId)}/download`, fname);
        });
    });

    artifactsList.querySelectorAll('[data-del-artifact]').forEach(btn => {
        btn.addEventListener('click', async () => {
            const artId = btn.dataset.delArtifact;
            const confirmed = await showConfirmDialog('Delete artifact?', 'Remove this generated report from your Library?', 'Delete', true);
            if (!confirmed) return;
            try {
                const res = await authFetch(`${API_URL}/library/artifacts/${encodeURIComponent(artId)}`, { method: 'DELETE' });
                if (res.ok) {
                    libraryState.artifacts = libraryState.artifacts.filter(a => a.id !== artId);
                    renderLibraryView();
                    showToast('Artifact deleted', 'success', 2000);
                } else {
                    showToast('Could not delete artifact', 'error');
                }
            } catch (_) {
                showToast('Unable to reach server', 'error');
            }
        });
    });

    filesList.querySelectorAll('[data-dl-file]').forEach(btn => {
        btn.addEventListener('click', () => {
            const docId = btn.dataset.dlFile;
            const fname = btn.dataset.dlName || 'document';
            downloadAuthenticatedResource(`${API_URL}/library/files/${encodeURIComponent(docId)}/download`, fname);
        });
    });

    filesList.querySelectorAll('[data-del-file]').forEach(btn => {
        btn.addEventListener('click', async () => {
            const fname = btn.dataset.delFile;
            const confirmed = await showConfirmDialog('Delete uploaded file?', `Permanently delete "${fname}" and its indexed chunks?`, 'Delete', true);
            if (!confirmed) return;
            try {
                const res = await authFetch(`${API_URL}/documents/${encodeURIComponent(fname)}`, { method: 'DELETE' });
                if (res.ok) {
                    libraryState.files = libraryState.files.filter(f => f.filename !== fname);
                    currentSessionDocuments = (currentSessionDocuments || []).filter(n => n !== fname);
                    renderLibraryView();
                    showToast('File deleted', 'success', 2000);
                } else {
                    showToast('Could not delete file', 'error');
                }
            } catch (_) {
                showToast('Unable to reach server', 'error');
            }
        });
    });
}

function initLibraryWorkspace() {
    window.addEventListener('focus', () => {
        if (!document.getElementById('libraryView')?.classList.contains('hidden')) {
            loadLibraryData();
        }
    });
    document.getElementById('librarySearchInput')?.addEventListener('input', (e) => {
        libraryState.search = e.target.value || '';
        renderLibraryView();
    });
    document.querySelectorAll('#libraryFilterBar [data-lib-filter]').forEach(btn => {
        btn.addEventListener('click', () => {
            libraryState.filter = btn.dataset.libFilter || 'all';
            document.querySelectorAll('#libraryFilterBar [data-lib-filter]').forEach(b => {
                const active = b === btn;
                b.classList.toggle('active', active);
                b.setAttribute('aria-selected', String(active));
            });
            renderLibraryView();
        });
    });
}
