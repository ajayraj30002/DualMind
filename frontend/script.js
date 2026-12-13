/**
 * DualMind - Frontend Application Controller
 * Enterprise Grade UI/UX with Custom In-App Modal Dialogs (No Browser Alert/Confirm Popups)
 */

// API Configuration
let API_URL = window.__ENV__?.BACKEND_URL;
if (!API_URL || API_URL === '${BACKEND_URL}') {
    API_URL = window.location.origin.includes(':5173') || window.location.origin.includes(':5174') || window.location.origin.includes(':5175')
        ? 'http://localhost:8000'
        : window.location.origin;
}

// Global Application State
let token = null;
let user = null;
let currentSessionId = null;
let currentMode = 'hybrid';
let pendingFile = null;
let currentSessionDocuments = [];
let pendingSignupEmail = null;
let allSessions = [];
let currentSelectedModel = localStorage.getItem('dualmind_model_preference') || 'auto';
let availableModels = [];
let isIncognito = false;
let cachedDiaryBlocks = {};

// DOM References
let loginPage, chatPage, sessionListDiv, messagesDiv, messageInput, sendBtn;
let newChatBtn, logoutBtn, chatTitleSpan, attachBtn, fileInput, fileBadge;
let modeBtns, loadingOverlay, sidebar, sidebarToggle, scrollBottomBtn;
let sessionSearchInput, clearSearchBtn;

// Modal references
let confirmModal, confirmTitle, confirmMessage, confirmActionBtn, confirmCancelBtn;
let promptModal, promptTitle, promptMessage, promptInput, promptSaveBtn, promptCancelBtn;
let confirmResolveFn = null;
let promptResolveFn = null;

function getUserDisplayName() {
    if (!user || !user.email) return 'Analyst';
    const raw = user.email.split('@')[0].replace(/[0-9_.-]/g, ' ').trim();
    if (!raw) return 'Analyst';
    const firstWord = raw.split(/\s+/)[0];
    return firstWord.charAt(0).toUpperCase() + firstWord.slice(1).toLowerCase();
}

function getDynamicCatchUpMessage(userName = 'Analyst') {
    const hour = new Date().getHours();
    let timeGreeting = '';
    let headlinePre = '';
    let headlineHighlight = '';

    if (hour >= 5 && hour < 12) {
        // Morning: High energy, fresh start, productive
        const morningGreetings = [
            `Good morning, ${userName}`,
            `Welcome back, ${userName}`,
            `Bright and early, ${userName}`,
            `Ready to tackle the day, ${userName}?`
        ];
        const morningHeadlines = [
            { pre: 'Ready to dig into your next ', highlight: 'deep inquiry?' },
            { pre: 'What would you like to ', highlight: 'synthesize today?' },
            { pre: 'What intelligence shall we ', highlight: 'uncover this morning?' },
            { pre: 'Ready to turn complex documents into ', highlight: 'clear answers?' }
        ];
        timeGreeting = morningGreetings[Math.floor(Math.random() * morningGreetings.length)];
        const h = morningHeadlines[Math.floor(Math.random() * morningHeadlines.length)];
        headlinePre = h.pre;
        headlineHighlight = h.highlight;
    } else if (hour >= 12 && hour < 17) {
        // Afternoon: Flow state, execution, deep dive
        const afternoonGreetings = [
            `Good afternoon, ${userName}`,
            `Welcome back, ${userName}`,
            `Midday momentum, ${userName}`,
            `Keeping up the pace, ${userName}`
        ];
        const afternoonHeadlines = [
            { pre: 'Ready to dig into your next ', highlight: 'deep inquiry?' },
            { pre: 'What would you like to ', highlight: 'synthesize today?' },
            { pre: 'Where shall we direct your ', highlight: 'focus this afternoon?' },
            { pre: 'What files or live web data shall we ', highlight: 'cross-examine?' }
        ];
        timeGreeting = afternoonGreetings[Math.floor(Math.random() * afternoonGreetings.length)];
        const h = afternoonHeadlines[Math.floor(Math.random() * afternoonHeadlines.length)];
        headlinePre = h.pre;
        headlineHighlight = h.highlight;
    } else if (hour >= 17 && hour < 21) {
        // Evening: Winding down, review, synthesis, clarity
        const eveningGreetings = [
            `Good evening, ${userName}`,
            `Welcome back, ${userName}`,
            `Evening synthesis, ${userName}`,
            `Wrapping up discoveries, ${userName}`
        ];
        const eveningHeadlines = [
            { pre: 'Ready to dig into your next ', highlight: 'deep inquiry?' },
            { pre: "Let's review and synthesize your ", highlight: 'findings tonight.' },
            { pre: 'What final insights would you like to ', highlight: 'uncover today?' },
            { pre: 'What questions shall we ', highlight: 'clarify this evening?' }
        ];
        timeGreeting = eveningGreetings[Math.floor(Math.random() * eveningGreetings.length)];
        const h = eveningHeadlines[Math.floor(Math.random() * eveningHeadlines.length)];
        headlinePre = h.pre;
        headlineHighlight = h.highlight;
    } else {
        // Late Night / Midnight (21:00 - 05:00): Quiet, deep work, curiosity
        const nightGreetings = [
            `Quiet hours, ${userName}`,
            `Welcome back, ${userName}`,
            `Late night deep work, ${userName}`,
            `Midnight inspiration, ${userName}`
        ];
        const nightHeadlines = [
            { pre: 'Ready to dig into your next ', highlight: 'deep inquiry?' },
            { pre: 'Deep focus hours. What are we ', highlight: 'investigating tonight?' },
            { pre: 'Uninterrupted thinking. What shall we ', highlight: 'synthesize tonight?' },
            { pre: 'Midnight breakthroughs start with the ', highlight: 'right question.' }
        ];
        timeGreeting = nightGreetings[Math.floor(Math.random() * nightGreetings.length)];
        const h = nightHeadlines[Math.floor(Math.random() * nightHeadlines.length)];
        headlinePre = h.pre;
        headlineHighlight = h.highlight;
    }

    return {
        greeting: timeGreeting,
        headlineHtml: `${headlinePre}<span class="gradient-orange-text">${headlineHighlight}</span>`
    };
}

function getTimeGreeting(name) {
    return getDynamicCatchUpMessage(name).greeting;
}

const ASSISTANT_BRAIN_SVG = `<svg viewBox="0 0 64 64" fill="none" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
    <path d="M31 15C24.5 15 19.5 19.2 18.8 25.2C15.5 26.6 13.5 30 13.5 34C13.5 38.3 16 42 19.8 43.4C20.6 47.2 23.8 50 27.8 50H31V15Z" stroke="#ff9a3c" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round"/>
    <path d="M33 15C39.5 15 44.5 19.2 45.2 25.2C48.5 26.6 50.5 30 50.5 34C50.5 38.3 48 42 44.2 43.4C43.4 47.2 40.2 50 36.2 50H33V15Z" stroke="#ffad5e" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round"/>
    <circle cx="24" cy="27" r="2.2" fill="#ff9a3c"/>
    <circle cx="40" cy="27" r="2.2" fill="#ffad5e"/>
</svg>`;

function getDynamicBrainMarkup() {
    return `
    <div class="brain-core-stage">
        <div class="brain-core-glow" aria-hidden="true"></div>
        <img class="dualmind-hero-brain" src="dualmind_brain_tight.png?v=2.9.0" alt="DualMind Neural Brain Core" width="120" height="120">
    </div>
    `;
}

// DualMind Workspace Welcome State
function getWelcomeHtml(userName = null) {
    const displayName = userName || getUserDisplayName();
    return `
    <div class="welcome-hero-wrapper" id="welcomeHero">
        ${getDynamicBrainMarkup()}

        <p class="welcome-greeting-text" id="welcomeGreeting">Welcome back, ${escapeHtml(displayName)}</p>
        <h1 class="welcome-headline-text">Ready to dig into your <span class="headline-gradient">deep inquiry?</span></h1>

        <div class="capabilities-grid-block">
            <h2 class="capabilities-section-label">AGENTIC RETRIEVAL CAPABILITIES</h2>
            <div class="starter-tall-grid">
                <button type="button" class="starter-tall-card" data-prompt="Synthesize the core takeaways, methodology, and empirical conclusions from the attached PDF document.">
                    <div class="starter-card-top">
                        <span class="starter-tag"><span class="starter-dot dot-doc"></span>HYBRID RAG</span>
                        <span class="starter-corner-icon"><i class="fas fa-file-lines" aria-hidden="true"></i></span>
                    </div>
                    <div class="starter-card-body">
                        <h3 class="starter-title">Synthesize document findings &amp; methodology</h3>
                        <p class="starter-desc">Multi-vector neural embeddings + BM25 keyword reranking</p>
                    </div>
                    <span class="starter-action"><span>Synthesize</span> <i class="fas fa-arrow-right" aria-hidden="true"></i></span>
                </button>

                <button type="button" class="starter-tall-card" data-prompt="Cross-examine the claims in my attached document against current public industry consensus found online.">
                    <div class="starter-card-top">
                        <span class="starter-tag"><span class="starter-dot dot-web"></span>LIVE INTEL</span>
                        <span class="starter-corner-icon"><i class="fas fa-globe" aria-hidden="true"></i></span>
                    </div>
                    <div class="starter-card-body">
                        <h3 class="starter-title">Cross-examine claims with live web</h3>
                        <p class="starter-desc">Real-time public consensus &amp; source verification</p>
                    </div>
                    <span class="starter-action"><span>Cross-examine</span> <i class="fas fa-arrow-right" aria-hidden="true"></i></span>
                </button>

                <button type="button" class="starter-tall-card" data-prompt="Perform an in-depth ATS resume audit with score breakdown, keyword density, and actionable fixes.">
                    <div class="starter-card-top">
                        <span class="starter-tag"><span class="starter-dot dot-graph"></span>ATS AUDIT</span>
                        <span class="starter-corner-icon"><i class="fas fa-shield-halved" aria-hidden="true"></i></span>
                    </div>
                    <div class="starter-card-body">
                        <h3 class="starter-title">Comprehensive ATS resume audit</h3>
                        <p class="starter-desc">Keyword density, section scoring &amp; structural fixes</p>
                    </div>
                    <span class="starter-action"><span>Audit</span> <i class="fas fa-arrow-right" aria-hidden="true"></i></span>
                </button>

                <button type="button" class="starter-tall-card" data-prompt="Explain the architecture of hybrid reciprocal rank fusion (RRF) and provide a Python implementation.">
                    <div class="starter-card-top">
                        <span class="starter-tag"><span class="starter-dot dot-reason"></span>ARCHITECTURE</span>
                        <span class="starter-corner-icon"><i class="fas fa-code" aria-hidden="true"></i></span>
                    </div>
                    <div class="starter-card-body">
                        <h3 class="starter-title">Hybrid RRF architecture &amp; code</h3>
                        <p class="starter-desc">Reciprocal Rank Fusion formula &amp; runnable Python</p>
                    </div>
                    <span class="starter-action"><span>Explain</span> <i class="fas fa-arrow-right" aria-hidden="true"></i></span>
                </button>
            </div>
        </div>
    </div>
    `;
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
        confirmActionBtn.className = isDanger ? 'btn btn-danger btn-md' : 'btn btn-primary btn-md';
        const confirmIconWrap = document.getElementById('confirmModalIcon');
        const confirmIcon = confirmIconWrap?.querySelector('i');
        const action = confirmText.toLowerCase();
        const icon = action.includes('delete') ? 'fa-trash-can'
            : action.includes('sign out') ? 'fa-right-from-bracket'
            : action.includes('clear') ? 'fa-eraser'
            : 'fa-circle-question';
        if (confirmIcon) confirmIcon.className = `fas ${icon}`;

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

    let iconClass = 'fa-circle-info';
    if (type === 'success') iconClass = 'fa-circle-check';
    if (type === 'error') iconClass = 'fa-circle-exclamation';

    toast.innerHTML = `<i class="fas ${iconClass}" aria-hidden="true"></i><span>${escapeHtml(message)}</span>`;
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
                <i class="fas fa-copy" aria-hidden="true"></i> Copy
            </button>
        `;

        pre.parentNode.insertBefore(wrapper, pre);
        wrapper.appendChild(header);
        wrapper.appendChild(pre);

        const copyBtn = header.querySelector('.copy-btn');
        copyBtn.onclick = async () => {
            try {
                await navigator.clipboard.writeText(code.textContent || '');
                copyBtn.innerHTML = '<i class="fas fa-check" aria-hidden="true"></i> Copied';
                copyBtn.classList.add('copied');
                showToast('Code copied to clipboard', 'success', 2500);
                setTimeout(() => {
                    copyBtn.innerHTML = '<i class="fas fa-copy" aria-hidden="true"></i> Copy';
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
    if (typeof marked === 'undefined') return;

    const renderer = new marked.Renderer();
    renderer.code = function(code, language) {
        const escaped = code
            .replace(/&/g, '&amp;')
            .replace(/</g, '&lt;')
            .replace(/>/g, '&gt;');

        const lang = (language && hljs.getLanguage(language)) ? language : 'plaintext';
        try {
            const highlighted = hljs.highlight(escaped, { language: lang }).value;
            return `<pre><code class="hljs language-${lang}">${highlighted}</code></pre>`;
        } catch (e) {
            return `<pre><code class="hljs">${escaped}</code></pre>`;
        }
    };

    marked.use({ renderer, gfm: true, breaks: true });
}

async function renderMarkdown(text) {
    if (!text) return '<div class="md-body"></div>';
    try {
        if (typeof marked === 'undefined' || typeof marked.parse !== 'function') {
            return `<div class="md-body">${text.replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/\n/g,'<br>')}</div>`;
        }
        const rawHtml = marked.parse(text);
        if (!rawHtml || typeof rawHtml !== 'string') {
            return `<div class="md-body">${text.replace(/\n/g, '<br>')}</div>`;
        }
        
        const safeHtml = typeof DOMPurify !== 'undefined'
            ? DOMPurify.sanitize(rawHtml, {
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
            })
            : rawHtml;
        
        return `<div class="md-body">${safeHtml}</div>`;
    } catch(e) {
        console.error('renderMarkdown error:', e);
        return `<div class="md-body">${(text||'').replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/\n/g,'<br>')}</div>`;
    }
}

function buildTelemetryChips(routingMeta) {
    if (!routingMeta || typeof routingMeta !== 'object') return '';
    const chips = [];
    if (routingMeta.incognito) {
        chips.push('<span class="source-badge-chip" title="No memory or cache persisted"><i class="fas fa-user-secret" aria-hidden="true"></i> Incognito</span>');
    }
    if (routingMeta.cache_hit === 'direct') {
        chips.push('<span class="source-badge-chip" title="Exact SHA-256 Direct Cache hit"><i class="fas fa-bolt" aria-hidden="true"></i> Direct Cache</span>');
    } else if (routingMeta.cache_hit === 'semantic') {
        const sim = routingMeta.semantic_cache_similarity ? ` (${Math.round(routingMeta.semantic_cache_similarity * 100)}%)` : '';
        chips.push(`<span class="source-badge-chip" title="SHA-256 Semantic Cache hit"><i class="fas fa-sparkles" aria-hidden="true"></i> Semantic Cache${sim}</span>`);
    } else if (Array.isArray(routingMeta.retrieval_cache_hits) && routingMeta.retrieval_cache_hits.length > 0) {
        chips.push('<span class="source-badge-chip" title="SHA-256 Retrieval Cache hit"><i class="fas fa-database" aria-hidden="true"></i> Retrieval Cache</span>');
    }
    return chips.join('');
}

function buildSourceBadge(searchTypeUsed, routingMeta = null) {
    let baseBadge = '';
    if (searchTypeUsed && searchTypeUsed !== 'Conversation') {
        let icon, label;
        const type = String(searchTypeUsed).toLowerCase();
        if (type.includes('pdf') || type.includes('document') || type.includes('closed')) {
            icon = 'fa-file-pdf';
            label = 'PDF Document';
        } else if (type.includes('web') || type.includes('open')) {
            icon = 'fa-globe';
            label = 'Web Search';
        } else {
            icon = 'fa-code-branch';
            label = 'Hybrid Search';
        }
        baseBadge = `<span class="source-badge-chip"><i class="fas ${icon}" aria-hidden="true"></i><span>${label}</span></span>`;
    }
    return `${baseBadge}${buildTelemetryChips(routingMeta)}`;
}

function buildAssistantActionBar() {
    return `
        <div class="msg-actions-group">
            <button type="button" class="msg-action-icon-btn copy-msg-btn" aria-label="Copy response" data-tooltip="Copy">
                <i class="fas fa-copy" aria-hidden="true"></i>
            </button>
            <button type="button" class="msg-action-icon-btn tts-msg-btn" aria-label="Read aloud" data-tooltip="Read aloud">
                <i class="fas fa-volume-high" aria-hidden="true"></i>
            </button>
            <button type="button" class="msg-action-icon-btn thumbs-up-btn" aria-label="Helpful" aria-pressed="false" data-tooltip="Helpful">
                <i class="fas fa-thumbs-up" aria-hidden="true"></i>
            </button>
            <button type="button" class="msg-action-icon-btn thumbs-down-btn" aria-label="Not helpful" aria-pressed="false" data-tooltip="Not helpful">
                <i class="fas fa-thumbs-down" aria-hidden="true"></i>
            </button>
        </div>
    `;
}

async function addMessageToChat(role, content, filename = null, searchTypeUsed = null, resumeAnalysis = null) {
    if (!messagesDiv) return;
    const welcome = document.getElementById('welcomeHero');
    if (welcome && role === 'user') welcome.remove();
    messagesDiv.classList.remove('is-empty');

    const messageDiv = document.createElement('div');
    let finalContent = content;
    if (role === 'assistant') finalContent = cleanDualMindResponse(content);
    messageDiv.className = `message message-row ${role}`;

    let attachmentHTML = '';
    if (filename) {
        attachmentHTML = `<div class="user-attachment-tag"><i class="fas fa-file-pdf" aria-hidden="true"></i> ${escapeHtml(filename)}</div>`;
    }

    if (role === 'user') {
        messageDiv.innerHTML = `
            <div class="message-content user-bubble">
                <span>${escapeHtml(finalContent).replace(/\n/g, '<br>')}</span>
                ${attachmentHTML}
            </div>
        `;
    } else {
        const atsData = resumeAnalysis || tryParseResumeAnalysis(finalContent);
        if (atsData && atsData.overall_score) {
            const scoreCardHtml = renderResumeScoreCard(atsData);
            messageDiv.innerHTML = `
                <div class="assistant-avatar" aria-hidden="true">${ASSISTANT_BRAIN_SVG}</div>
                <div class="message-content assistant-content-col">
                    ${scoreCardHtml}
                    <div class="assistant-footer-row">
                        ${buildAssistantActionBar()}
                        <div class="source-badge-container">
                            <span class="source-badge-chip"><i class="fas fa-file-contract" aria-hidden="true"></i><span>ATS Analysis</span></span>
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
                setTimeout(() => {
                    addCopyButtonsToCodeBlocks();
                }, 80);
            }

            const sourceBadge = buildSourceBadge(searchTypeUsed || currentMode);
            const actionBar = buildAssistantActionBar();

            messageDiv.innerHTML = `
                <div class="assistant-avatar" aria-hidden="true">${ASSISTANT_BRAIN_SVG}</div>
                <div class="message-content assistant-content-col">
                    ${renderedContent}
                    <div class="assistant-footer-row">
                        ${actionBar}
                        <div class="source-badge-container">${sourceBadge}</div>
                    </div>
                </div>
            `;
        }

        bindAssistantActions(messageDiv, finalContent);
    }

    messagesDiv.appendChild(messageDiv);
    messagesDiv.scrollTop = messagesDiv.scrollHeight;
    updateScrollBottomBtn();
}

function bindAssistantActions(messageEl, rawText) {
    const footerRow = messageEl.querySelector('.assistant-footer-row');
    const copyBtn = messageEl.querySelector('.copy-msg-btn');
    if (copyBtn) {
        copyBtn.onclick = async () => {
            try {
                await navigator.clipboard.writeText(rawText);
                copyBtn.innerHTML = '<i class="fas fa-check" aria-hidden="true"></i>';
                copyBtn.classList.add('active');
                showToast('Response copied to clipboard', 'success', 2000);
                setTimeout(() => {
                    copyBtn.innerHTML = '<i class="fas fa-copy" aria-hidden="true"></i>';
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
    messagesDiv.classList.remove('is-empty');

    const messageDiv = document.createElement('div');
    messageDiv.className = 'message message-row assistant';

    const avatarDiv = document.createElement('div');
    avatarDiv.className = 'assistant-avatar';
    avatarDiv.setAttribute('aria-hidden', 'true');
    avatarDiv.innerHTML = ASSISTANT_BRAIN_SVG;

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
    let renderedAts = false;

    return {
        messageEl: messageDiv,
        updateSourceBadge(searchType, routingMeta = null) {
            badgeContainer.innerHTML = buildSourceBadge(searchType, routingMeta);
        },
        appendToken(token) {
            if (renderedAts) return;
            accumulatedText += token;
            textSpan.innerHTML = escapeHtml(accumulatedText).replace(/\n/g, '<br>');
            messagesDiv.scrollTop = messagesDiv.scrollHeight;
            updateScrollBottomBtn();
        },
        renderAtsCard(atsData) {
            renderedAts = true;
            if (cursorSpan.parentNode) cursorSpan.remove();
            bodyDiv.innerHTML = renderResumeScoreCard(atsData);
            badgeContainer.innerHTML = '<span class="source-badge-chip"><i class="fas fa-file-contract" aria-hidden="true"></i><span>ATS Analysis</span></span>';
            messagesDiv.scrollTop = messagesDiv.scrollHeight;
            updateScrollBottomBtn();
        },
        async finalize(finalText, searchTypeUsed, resumeData, routingMeta = null) {
            if (cursorSpan.parentNode) cursorSpan.remove();
            const textToUse = finalText || accumulatedText;
            const atsData = resumeData || tryParseResumeAnalysis(textToUse);

            if (atsData && atsData.overall_score) {
                bodyDiv.innerHTML = renderResumeScoreCard(atsData);
                badgeContainer.innerHTML = '<span class="source-badge-chip"><i class="fas fa-file-contract" aria-hidden="true"></i><span>ATS Analysis</span></span>';
            } else {
                const clean = cleanDualMindResponse(textToUse);
                const displayClean = (clean && clean.trim())
                    ? clean
                    : '\u26a0\ufe0f No response was generated. Please verify your API key / model configuration and try again.';
                const effectiveText = (textToUse && textToUse.trim()) ? textToUse : displayClean;
                const isCasual = isCasualConversation(displayClean);
                if (isCasual) {
                    bodyDiv.innerHTML = escapeHtml(displayClean).replace(/\n/g, '<br>');
                } else {
                    bodyDiv.innerHTML = await renderMarkdown(displayClean);
                    setTimeout(() => addCopyButtonsToCodeBlocks(), 80);
                }
                badgeContainer.innerHTML = buildSourceBadge(searchTypeUsed, routingMeta);
                actionContainer.innerHTML = buildAssistantActionBar();
                bindAssistantActions(messageDiv, effectiveText);
                messagesDiv.scrollTop = messagesDiv.scrollHeight;
                updateScrollBottomBtn();
                return;
            }

            actionContainer.innerHTML = buildAssistantActionBar();
            bindAssistantActions(messageDiv, textToUse);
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
    const hasFile = !!pendingFile;
    const uploadedFileObj = pendingFile;
    const uploadedFilename = hasFile ? pendingFile.name : null;

    // 1. INSTANT 0ms OPTIMISTIC UI:
    // Immediately clear input, append user message, and show typing indicator
    messageInput.value = '';
    messageInput.style.height = 'auto';
    updateSendButtonState();
    if (sendBtn) sendBtn.disabled = true;

    await addMessageToChat('user', text, uploadedFilename);
    showTyping();

    // 2. Prepare title for new thread
    const shortTitle = text.length > 32 ? text.substring(0, 32).trim() + '...' : text;
    const isNewChat = !currentSessionId;

    if (isNewChat && chatTitleSpan) {
        chatTitleSpan.innerText = shortTitle;
    }

    // 3. Auto-create session on the fly if starting a new chat
    if (isNewChat) {
        try {
            const sessRes = await fetch(`${API_URL}/chat/sessions`, {
                method: 'POST',
                headers: { 'Authorization': `Bearer ${token}`, 'Content-Type': 'application/json' },
                body: JSON.stringify({ title: shortTitle })
            });
            if (sessRes.status === 401) { doLogout(); return; }
            const sessData = await sessRes.json();
            if (sessRes.ok && sessData.session) {
                currentSessionId = sessData.session.id;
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

    // 4. Handle file upload if present
    if (hasFile) {
        try {
            await uploadFile(uploadedFileObj, currentSessionId);
            pendingFile = null;
            if (fileBadge) fileBadge.classList.add('hidden');
            updateSendButtonState();
        } catch (err) {
            hideTyping();
            await addMessageToChat('assistant', `❌ Document upload failed: ${err.message}`);
            if (sendBtn) sendBtn.disabled = false;
            return;
        }
    }

    // 5. Send message query to LLM via direct SSE HTTP stream
    let streamingMsg = null;
    try {
        const streamUrl = `${API_URL}/chat/sessions/${currentSessionId}/messages/stream`;
        const res = await fetch(streamUrl, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
                'Authorization': `Bearer ${token}`
            },
            body: JSON.stringify({
                question: text,
                search_type: currentMode,
                include_sources: true,
                uploaded_document: uploadedFilename,
                model: currentSelectedModel || undefined,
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
        let fullAnswer = '';
        let streamErrorMsg = '';
        const targetSessionId = currentSessionId;

        while (true) {
            const { value, done } = await reader.read();
            if (value) {
                buffer += decoder.decode(value, { stream: !done });
            } else if (done) {
                buffer += decoder.decode();
            }

            const lines = buffer.split(/\r?\n\r?\n/);
            buffer = done ? '' : (lines.pop() || '');

            for (const line of lines) {
                const trimmed = line.trim();
                if (!trimmed.startsWith('data:')) continue;
                const jsonStr = trimmed.replace(/^data:\s*/, '').trim();
                if (!jsonStr) continue;

                try {
                    const event = JSON.parse(jsonStr);

                    // If user navigated away to another session during stream, avoid polluting view
                    if (currentSessionId !== targetSessionId) break;

                    if (!streamStarted && (event.type === 'metadata' || event.type === 'token' || event.type === 'ats_card')) {
                        hideTyping();
                        streamingMsg = createStreamingAssistantMessage(currentMode);
                        streamStarted = true;
                    }

                    if (event.type === 'metadata') {
                        lastMetadata = event;
                        if (streamingMsg) {
                            streamingMsg.updateSourceBadge(event.search_type_used || currentMode, event.routing_metadata || null);
                        }
                    } else if (event.type === 'token') {
                        if (streamingMsg) {
                            streamingMsg.appendToken(event.chunk);
                        }
                        fullAnswer += event.chunk;
                    } else if (event.type === 'ats_card') {
                        atsResult = event.resume_analysis;
                        if (streamingMsg) {
                            streamingMsg.renderAtsCard(atsResult);
                        }
                    } else if (event.type === 'done') {
                        if (event.full_answer) fullAnswer = event.full_answer;
                        if (event.resume_analysis) atsResult = event.resume_analysis;
                        if (event.routing_metadata) {
                            lastMetadata = { ...(lastMetadata || {}), ...event };
                        }
                        if (streamingMsg) {
                            streamingMsg.updateSourceBadge(event.search_type_used || lastMetadata?.search_type_used || currentMode, event.routing_metadata || lastMetadata?.routing_metadata || null);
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

        hideTyping();
        if (streamingMsg && currentSessionId === targetSessionId) {
            const finalSearchType = lastMetadata?.search_type_used || currentMode;
            let finalText = fullAnswer;
            if (streamErrorMsg) {
                finalText = (finalText && finalText.trim())
                    ? `${finalText}\n\n\u26a0\ufe0f ${streamErrorMsg}`
                    : `\u26a0\ufe0f ${streamErrorMsg}`;
            }
            await streamingMsg.finalize(finalText, finalSearchType, atsResult, lastMetadata?.routing_metadata || null);
        } else if (!streamStarted && currentSessionId === targetSessionId) {
            await addMessageToChat('assistant', streamErrorMsg ? `\u26a0\ufe0f ${streamErrorMsg}` : (fullAnswer || 'No response generated.'));
        }

        // Keep current session at the top of the sidebar list smoothly
        if (allSessions && allSessions.length > 0) {
            const sIdx = allSessions.findIndex(s => s.id === targetSessionId);
            if (sIdx > -1) {
                const [sObj] = allSessions.splice(sIdx, 1);
                sObj.updated_at = new Date().toISOString();
                allSessions.unshift(sObj);
                renderSessionList(allSessions);
            }
        }
    } catch (err) {
        hideTyping();
        console.error('sendMessage stream error:', err);
        if (streamingMsg) {
            await streamingMsg.finalize(null, currentMode, null);
        } else {
            await addMessageToChat('assistant', 'Connection error. Please check if the server is running.');
        }
    } finally {
        if (sendBtn) sendBtn.disabled = false;
        updateSendButtonState();
        messageInput?.focus();
    }
}

// ============================================================================
// SESSION MANAGEMENT (With In-App Modals)
// ============================================================================
async function loadSession(sessionId) {
    if (sessionId === currentSessionId) return;
    currentSessionId = sessionId;

    try {
        if (token === 'demo_token') {
            const sessionInfo = allSessions.find(s => s.id === sessionId);
            if (sessionInfo && chatTitleSpan) chatTitleSpan.innerText = sessionInfo.title;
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
            renderSessionList(allSessions);
            return;
        }

        await loadSessionDocuments(sessionId);
        const res = await fetch(`${API_URL}/chat/sessions/${sessionId}/messages`, {
            headers: { 'Authorization': `Bearer ${token}` }
        });
        if (res.status === 401) { doLogout(); return; }
        const data = await res.json();

        const sessionInfo = allSessions.find(s => s.id === sessionId);
        if (sessionInfo && chatTitleSpan) {
            chatTitleSpan.innerText = sessionInfo.title;
        }

        if (messagesDiv) {
            if (!data.messages || data.messages.length === 0) {
                messagesDiv.classList.add('is-empty');
                messagesDiv.innerHTML = getWelcomeHtml(getUserDisplayName());
                bindStarterChips();
            } else {
                messagesDiv.classList.remove('is-empty');
                messagesDiv.innerHTML = '';
                for (const msg of data.messages) {
                    const searchType = msg.metadata?.search_type_used || null;
                    const rawContent = msg.content || msg.answer || msg.response || '';
                    await addMessageToChat(msg.role, rawContent, msg.metadata?.filename, searchType);
                }
                messagesDiv.scrollTop = messagesDiv.scrollHeight;
            }
        }
        renderSessionList(allSessions);
        closeMobileSidebar();
    } catch (err) {
        console.error('Error loading session:', err);
    }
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
    if (!dateInput) return 'Earlier';
    const d = new Date(dateInput);
    if (Number.isNaN(d.getTime())) return 'Earlier';
    const diffMs = Date.now() - d.getTime();
    const diffMin = Math.floor(diffMs / 60000);
    if (diffMin < 1) return 'Just now';
    if (diffMin < 60) return `${diffMin}m ago`;
    const diffHr = Math.floor(diffMin / 60);
    if (diffHr < 24) return `${diffHr}h ago`;
    const diffDay = Math.floor(diffHr / 24);
    if (diffDay === 1) return 'Yesterday';
    if (diffDay < 7) return `${diffDay}d ago`;
    return d.toLocaleDateString(undefined, { month: 'short', day: 'numeric' });
}

function getSessionDateGroup(dateInput) {
    if (!dateInput) return 'EARLIER';
    const d = new Date(dateInput);
    if (Number.isNaN(d.getTime())) return 'EARLIER';
    const now = new Date();
    const startOfToday = new Date(now.getFullYear(), now.getMonth(), now.getDate()).getTime();
    const startOfYesterday = startOfToday - 86400000;
    const t = d.getTime();
    if (t >= startOfToday) return 'TODAY';
    if (t >= startOfYesterday) return 'YESTERDAY';
    return 'EARLIER';
}

function renderSessionSkeletons(count = 6) {
    let html = '';
    for (let i = 0; i < count; i++) {
        html += `<div class="skeleton-row" aria-hidden="true"><div class="skeleton-line title"></div><div class="skeleton-line meta"></div></div>`;
    }
    return html;
}

async function loadSessions(shouldSelectFirst = false) {
    if (!sessionListDiv) return;
    if (!allSessions || allSessions.length === 0) {
        sessionListDiv.innerHTML = renderSessionSkeletons(6);
    }
    try {
        const res = await fetch(`${API_URL}/chat/sessions`, { headers: { 'Authorization': `Bearer ${token}` } });
        if (res.status === 401) { doLogout(); return; }
        const data = await res.json();
        if (res.ok && data.sessions && data.sessions.length > 0) {
            allSessions = data.sessions;
            renderSessionList(allSessions);
            if (shouldSelectFirst && !currentSessionId && allSessions[0]) {
                await loadSession(allSessions[0].id);
            }
        } else {
            allSessions = [];
            sessionListDiv.innerHTML = '<div class="session-empty-state">No conversations yet</div>';
        }
    } catch (err) {
        if (!allSessions || allSessions.length === 0) {
            sessionListDiv.innerHTML = '<div class="session-empty-state" style="color: var(--danger);">Failed to load conversations</div>';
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
        if (title === 'New Chat' || title === 'New conversation' || title === 'Untitled' || title === '') {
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
        sessionListDiv.innerHTML = '<div class="session-empty-state">No matching conversations</div>';
        return;
    }

    const groups = { TODAY: [], YESTERDAY: [], EARLIER: [] };
    filtered.forEach(s => {
        const groupKey = getSessionDateGroup(s.updated_at || s.created_at);
        groups[groupKey].push(s);
    });

    ['TODAY', 'YESTERDAY', 'EARLIER'].forEach(groupLabel => {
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
            div.className = `session-item ${isActive ? 'active' : ''}`;
            div.dataset.id = s.id;
            div.setAttribute('role', 'listitem');
            div.innerHTML = `
                <div class="session-item-text">
                    <div class="session-title-row">
                        ${isPinned ? '<i class="fas fa-thumbtack session-pin-icon" title="Pinned" aria-hidden="true"></i>' : ''}
                        <span class="session-title-label">${escapeHtml(s.title || 'Untitled')}</span>
                    </div>
                    <span class="session-time-label">${escapeHtml(relTime)}</span>
                </div>
                <div class="session-actions">
                    <button class="session-menu-btn" type="button" aria-label="Conversation options" aria-haspopup="menu" aria-expanded="false">
                        <i class="fas fa-ellipsis" aria-hidden="true"></i>
                    </button>
                    <div class="session-options-menu hidden" role="menu">
                        <button type="button" class="session-option-item" data-action="pin" role="menuitem"><i class="fas fa-thumbtack" aria-hidden="true"></i><span>${isPinned ? 'Unpin' : 'Pin'}</span></button>
                        <button type="button" class="session-option-item" data-action="rename" role="menuitem"><i class="fas fa-pen" aria-hidden="true"></i><span>Rename</span></button>
                        <button type="button" class="session-option-item danger" data-action="delete" role="menuitem"><i class="fas fa-trash-can" aria-hidden="true"></i><span>Delete</span></button>
                    </div>
                </div>
            `;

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
                    contextMenu.style.top = `${Math.min(rect.bottom + 4, window.innerHeight - 130)}px`;
                    contextMenu.style.left = `${Math.min(rect.right - 168, window.innerWidth - 180)}px`;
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
                    showToast(updatedPins.has(String(s.id)) ? 'Thread pinned on this device' : 'Thread unpinned', 'info', 2000);
                } else if (option.dataset.action === 'rename') {
                    await renameSessionFromSidebar(s.id, s.title || 'Conversation');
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
    const newName = await showPromptDialog('Rename conversation', 'Enter a new title for this conversation:', currentTitle);
    if (!newName || newName === currentTitle) return;

    try {
        await fetch(`${API_URL}/chat/sessions/${sessionId}?title=${encodeURIComponent(newName)}`, {
            method: 'PUT', headers: { 'Authorization': `Bearer ${token}` }
        });
        if (currentSessionId === sessionId && chatTitleSpan) {
            chatTitleSpan.innerText = newName;
        }
        showToast('Conversation renamed', 'success');
        await loadSessions();
    } catch (err) {
        showToast('Failed to rename', 'error');
    }

}

// IN-APP DELETE CONFIRMATION POPUP
async function deleteSessionFromSidebar(sessionId) {
    const confirmed = await showConfirmDialog(
        'Delete conversation?',
        'This will permanently delete this conversation and its history. This action cannot be undone.',
        'Delete'
    );
    if (!confirmed) return;

    try {
        await fetch(`${API_URL}/chat/sessions/${sessionId}`, {
            method: 'DELETE', headers: { 'Authorization': `Bearer ${token}` }
        });
        const pinned = getPinnedSessionIds();
        pinned.delete(String(sessionId));
        savePinnedSessionIds(pinned);
        showToast('Conversation deleted', 'info');
        if (currentSessionId === sessionId) {
            startNewChat();
        }
        await loadSessions();
    } catch (err) {
        showToast('Failed to delete', 'error');
    }
}

function startNewChat() {
    currentSessionId = null;
    currentSessionDocuments = [];
    if (chatTitleSpan) chatTitleSpan.innerText = 'New conversation';
    if (fileBadge) fileBadge.classList.add('hidden');
    if (fileInput) fileInput.value = '';
    pendingFile = null;
    clearMessages();
    renderSessionList(allSessions);
    closeMobileSidebar();
    showToast('New thread started', 'info', 1400);
}

async function createNewSession() {
    startNewChat();
}

async function loadSessionDocuments(sessionId) {
    try {
        const res = await fetch(`${API_URL}/chat/sessions/${sessionId}/documents`, {
            headers: { 'Authorization': `Bearer ${token}` }
        });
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
    const displayName = getUserDisplayName();
    messagesDiv.classList.add('is-empty');
    messagesDiv.innerHTML = getWelcomeHtml(displayName);
    bindStarterChips();
    updateScrollBottomBtn();
}

function showTyping() {
    if (!messagesDiv) return;
    hideTyping();
    messagesDiv.classList.remove('is-empty');
    const typing = document.createElement('div');
    typing.className = 'message message-row assistant';
    typing.id = 'typingIndicator';
    typing.innerHTML = `
        <div class="assistant-avatar" aria-hidden="true">${ASSISTANT_BRAIN_SVG}</div>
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
}

function hideTyping() {
    const el = document.getElementById('typingIndicator');
    if (el) el.remove();
}

// File Attachment
function onFileSelect(e) {
    const file = e.target.files[0];
    if (!file || !file.name.toLowerCase().endsWith('.pdf')) {
        showToast('Please select a valid PDF file', 'error');
        return;
    }
    pendingFile = file;
    if (fileBadge) {
        const nameEl = document.getElementById('fileBadgeName');
        if (nameEl) nameEl.textContent = file.name;
        fileBadge.classList.remove('hidden');
    }
    updateSendButtonState();
    showToast(`Attached ${file.name}`, 'info', 2000);
}

function updateSendButtonState() {
    const hasText = Boolean(messageInput && messageInput.value.trim().length > 0);
    const hasDoc = Boolean(pendingFile);
    const canSend = hasText || hasDoc;
    if (sendBtn) {
        sendBtn.disabled = !canSend;
        sendBtn.classList.toggle('has-text', canSend);
    }
}

function copyConversationTranscript() {
    const messages = messagesDiv?.querySelectorAll('.message');
    if (!messages || messages.length === 0) {
        showToast('No messages to copy', 'info');
        return;
    }
    const title = chatTitleSpan?.innerText || 'DualMind Conversation';
    let text = `DualMind Intelligence - ${title}\n` + '='.repeat(40) + '\n\n';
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

async function uploadFile(file, sessionId) {
    const fd = new FormData();
    fd.append('file', file);
    const res = await fetch(`${API_URL}/upload?session_id=${sessionId}`, {
        method: 'POST', headers: { 'Authorization': `Bearer ${token}` }, body: fd
    });
    if (res.status === 401) { doLogout(); throw new Error('Unauthorized'); }
    if (!res.ok) {
        const error = await res.json();
        throw new Error(error.detail || 'Upload failed');
    }
    showToast('Document indexed for RAG search', 'success', 2500);
    return await res.json();
}

async function autoTitle(sessionId, firstMsg) {
    if (!sessionId || !firstMsg) return;
    const short = firstMsg.length > 32 ? firstMsg.substring(0, 32).trim() + '...' : firstMsg.trim();
    if (chatTitleSpan && currentSessionId === sessionId) {
        chatTitleSpan.innerText = short;
    }
    const existing = allSessions.find(s => s.id === sessionId);
    if (existing) {
        existing.title = short;
        renderSessionList(allSessions);
    }
    try {
        await fetch(`${API_URL}/chat/sessions/${sessionId}?title=${encodeURIComponent(short)}`, {
            method: 'PUT', headers: { 'Authorization': `Bearer ${token}` }
        });
    } catch (err) {
        console.error('Error auto-titling:', err);
    }
}

async function renameSession() {
    const current = chatTitleSpan?.innerText || 'Conversation';
    const newName = await showPromptDialog('Rename conversation', 'Enter a new title for this conversation:', current);
    if (!newName || newName === current || !currentSessionId) return;

    try {
        await fetch(`${API_URL}/chat/sessions/${currentSessionId}?title=${encodeURIComponent(newName)}`, {
            method: 'PUT', headers: { 'Authorization': `Bearer ${token}` }
        });
        if (chatTitleSpan) chatTitleSpan.innerText = newName;
        showToast('Conversation renamed', 'success');
        await loadSessions();
    } catch (err) {
        showToast('Failed to rename', 'error');
    }
}

function escapeHtml(str) {
    if (!str) return '';
    return str.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;').replace(/'/g, '&#39;');
}

function exportConversation() {
    const messages = messagesDiv?.querySelectorAll('.message');
    if (!messages || messages.length === 0) {
        showToast('No messages to export', 'info');
        return;
    }

    const title = chatTitleSpan?.innerText || 'Conversation';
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
        return `<div class="ats-error"><i class="fas fa-exclamation-triangle"></i> Unable to analyze resume. Please try again.</div>`;
    }

    const overall = data.overall_score || 0;
    const overallColor = getScoreColor(overall);
    const overallLabel = getScoreLabel(overall);
    const circumference = 2 * Math.PI * 45;
    const offset = circumference - (overall / 10) * circumference;

    let sectionsHtml = '';
    if (data.sections && data.sections.length > 0) {
        const sectionIcons = {
            'Contact Information': 'fa-address-card',
            'Professional Summary': 'fa-file-lines',
            'Work Experience': 'fa-briefcase',
            'Skills & Keywords': 'fa-tags',
            'Education': 'fa-graduation-cap',
            'Formatting & ATS Compatibility': 'fa-align-left',
        };
        for (const section of data.sections) {
            const sColor = getScoreColor(section.score);
            const barWidth = (section.score / 10) * 100;
            const icon = sectionIcons[section.name] || 'fa-check-circle';
            sectionsHtml += `
                <div class="ats-section-card">
                    <div class="ats-section-header">
                        <div class="ats-section-title"><i class="fas ${icon}"></i><span>${escapeHtml(section.name)}</span></div>
                        <div class="ats-section-score" style="color: ${sColor}">${section.score}/10</div>
                    </div>
                    <div class="ats-bar-track"><div class="ats-bar-fill" style="width: ${barWidth}%; background: ${sColor}"></div></div>
                    <p class="ats-section-feedback">${escapeHtml(section.feedback)}</p>
                </div>`;
        }
    }

    let strengthsHtml = '';
    if (data.top_strengths && data.top_strengths.length > 0) {
        strengthsHtml = `<div class="ats-pills-section"><h4><i class="fas fa-star"></i> Top Strengths</h4><div class="ats-pills">`;
        for (const s of data.top_strengths) {
            strengthsHtml += `<span class="ats-pill strength">${escapeHtml(s)}</span>`;
        }
        strengthsHtml += `</div></div>`;
    }

    let fixesHtml = '';
    if (data.critical_fixes && data.critical_fixes.length > 0) {
        fixesHtml = `<div class="ats-pills-section"><h4><i class="fas fa-tools"></i> Critical Improvements</h4><div class="ats-pills">`;
        for (const f of data.critical_fixes) {
            fixesHtml += `<span class="ats-pill fix">${escapeHtml(f)}</span>`;
        }
        fixesHtml += `</div></div>`;
    }

    return `
    <div class="ats-score-card">
        <div class="ats-header">
            <div class="ats-badge"><i class="fas fa-file-contract"></i> ATS Resume Analysis</div>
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
            <h4><i class="fas fa-chart-bar"></i> Section Breakdown</h4>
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
    el.innerHTML = `<i class="fas fa-circle-exclamation" aria-hidden="true"></i><span>${escapeHtml(msg)}</span>`;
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
        setAuthAlert(errorEl, 'Please enter your work email and password.');
        return;
    }

    if (btn) btn.disabled = true;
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
            user = { id: data.user_id, email: data.email };
            localStorage.setItem('dm_token', token);
            localStorage.setItem('dm_user', JSON.stringify(user));
            showToast('Workspace unlocked', 'success');
            showChatUI();
            await loadSessions();
        } else if (res.status === 404) {
            setAuthAlert(errorEl, 'Service unavailable right now. Please try again shortly.');
        } else {
            setAuthAlert(errorEl, data.detail || 'Invalid email or password.');
        }
    } catch (err) {
        setAuthAlert(errorEl, 'Unable to connect right now. Check your network and try again.');
    } finally {
        if (btn) btn.disabled = false;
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

function doLogout() {
    token = null;
    user = null;
    currentSessionId = null;
    currentSessionDocuments = [];
    pendingSignupEmail = null;
    allSessions = [];
    localStorage.clear();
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
            { id: 'sess_1', title: 'Career Highlights & Biography' },
            { id: 'sess_2', title: 'Machine Learning Research' }
        ];
        currentSessionId = null;
        renderSessionList(allSessions);
        if (chatTitleSpan) chatTitleSpan.innerText = 'New conversation';
        clearMessages();
        return;
    }

    const savedToken = localStorage.getItem('dm_token');
    const savedUser = localStorage.getItem('dm_user');
    if (savedToken && savedUser) {
        token = savedToken;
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
    if (emailSidebar) emailSidebar.innerText = user?.email || name;
    if (displayShort) displayShort.innerText = name;
    if (avatarLetter) avatarLetter.innerText = name.charAt(0).toUpperCase();

    currentSessionId = null;
    currentSessionDocuments = [];
    if (chatTitleSpan) chatTitleSpan.innerText = 'New Conversation';
    clearMessages();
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
            user = { id: data.user_id, email: data.email };
            localStorage.setItem('dm_token', token);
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
document.addEventListener('DOMContentLoaded', () => {
    setupMarked();
    initCustomModals();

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
    fileBadge = document.getElementById('fileBadge');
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

    bindStarterChips();
    setupEventListeners();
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
                availableModels = data.models;
                renderModelOptions(data.models, data.default);
                if (noteEl) {
                    const readyCount = Math.max(data.models.length - 1, 1);
                    noteEl.innerHTML = `<span style="display:inline-flex;align-items:center;gap:5px;"><i class="fas fa-bolt" style="color:#65d69a;"></i> Gemini API active</span> <span style="color:#6c7280;font-size:0.65rem;">${readyCount} models</span>`;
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
            { id: 'gemini-2.5-flash', name: 'Gemini 2.5 Flash', description: 'Balanced speed & intelligence · 1M context', badge: 'Default' },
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

        const badgeHtml = m.badge
            ? `<small>${escapeHtml(m.badge)} · ${escapeHtml(m.description || '')}</small>`
            : `<small>${escapeHtml(m.description || '')}</small>`;

        btn.innerHTML = `
            <span class="menu-item-icon"><i class="fas fa-microchip" aria-hidden="true"></i></span>
            <span class="menu-item-body">
                <strong>${escapeHtml(m.name)}</strong>
                ${badgeHtml}
            </span>
            <i class="fas fa-check menu-check" aria-hidden="true"></i>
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

function toggleIncognitoState() {
    isIncognito = !isIncognito;
    const incognitoBtn = document.getElementById('incognitoToggleBtn');
    const activeChip = document.getElementById('incognitoActiveChip');
    const mobileLabel = document.getElementById('mobileIncognitoLabel');
    incognitoBtn?.classList.toggle('active', isIncognito);
    incognitoBtn?.setAttribute('aria-pressed', String(isIncognito));
    activeChip?.classList.toggle('hidden', !isIncognito);
    if (mobileLabel) {
        mobileLabel.textContent = isIncognito ? 'Disable Incognito' : 'Enable Incognito';
    }
    showToast(
        isIncognito ? 'Incognito enabled — memory & caches bypassed' : 'Incognito disabled — memory active',
        'info',
        2500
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
                btn.innerHTML = `<i class="fas fa-${reveal ? 'eye-slash' : 'eye'}" aria-hidden="true"></i>`;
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

    newChatBtn?.addEventListener('click', startNewChat);
    document.getElementById('railNewThreadBtn')?.addEventListener('click', startNewChat);
    document.getElementById('railHomeBtn')?.addEventListener('click', startNewChat);

    logoutBtn?.addEventListener('click', async () => {
        const confirmed = await showConfirmDialog('Sign out?', 'Are you sure you want to sign out of DualMind?', 'Sign Out', false);
        if (confirmed) doLogout();
    });

    // File attachments
    attachBtn?.addEventListener('click', () => fileInput?.click());
    document.getElementById('railDocumentsBtn')?.addEventListener('click', () => fileInput?.click());
    fileInput?.addEventListener('change', onFileSelect);
    document.getElementById('removeFileBtn')?.addEventListener('click', () => {
        pendingFile = null;
        if (fileBadge) fileBadge.classList.add('hidden');
        if (fileInput) fileInput.value = '';
        updateSendButtonState();
        showToast('Attachment removed', 'info', 2000);
    });

    // Sidebar / Drawer Navigation
    document.getElementById('railHistoryBtn')?.addEventListener('click', toggleSidebar);
    document.getElementById('drawerToggleBtn')?.addEventListener('click', toggleSidebar);
    document.getElementById('sidebarCollapseBtn')?.addEventListener('click', toggleSidebar);
    document.getElementById('closeDrawerBtn')?.addEventListener('click', closeMobileSidebar);
    document.getElementById('drawerBackdrop')?.addEventListener('click', closeMobileSidebar);

    document.getElementById('railClearChatBtn')?.addEventListener('click', async () => {
        const confirmed = await showConfirmDialog(
            'Clear this chat view?',
            'This clears the messages from view. Your saved thread remains in conversation history.',
            'Clear chat',
            false
        );
        if (confirmed) {
            clearMessages();
            showToast('Chat view cleared', 'info', 2500);
        }
    });

    window.addEventListener('resize', () => {
        if (window.innerWidth >= 768) {
            document.getElementById('drawerBackdrop')?.classList.remove('visible');
            sidebar?.classList.remove('open');
        }
    });

    // Incognito Toggle
    document.getElementById('incognitoToggleBtn')?.addEventListener('click', toggleIncognitoState);

    // Dropdowns: Search Mode & Model Picker
    const searchModeButton = document.getElementById('writingStyleBtn');
    const searchModeMenu = document.getElementById('searchModeMenu');
    const modelButton = document.getElementById('composerModelBtn');
    const modelMenu = document.getElementById('composerModelMenu');

    enableMenuArrowNavigation(searchModeMenu, searchModeButton);
    enableMenuArrowNavigation(modelMenu, modelButton);

    searchModeButton?.addEventListener('click', (event) => {
        event.stopPropagation();
        const opening = searchModeMenu?.classList.contains('hidden');
        modelMenu?.classList.add('hidden');
        modelButton?.setAttribute('aria-expanded', 'false');
        searchModeMenu?.classList.toggle('hidden', !opening);
        searchModeButton.setAttribute('aria-expanded', String(Boolean(opening)));
        if (opening) searchModeMenu?.querySelector('.dropdown-menu-item')?.focus();
    });

    searchModeMenu?.querySelectorAll('[data-search-mode]').forEach(option => option.addEventListener('click', () => {
        currentMode = option.dataset.searchMode;
        searchModeMenu.querySelectorAll('[data-search-mode]').forEach(item => {
            const selected = item === option;
            item.classList.toggle('active', selected);
            item.setAttribute('aria-checked', String(selected));
        });
        const modeLabels = { hybrid: 'Hybrid search', closed: 'Documents Only', open: 'Live Web' };
        const labelEl = document.getElementById('currentWritingStyle');
        if (labelEl) labelEl.textContent = modeLabels[currentMode] || 'Hybrid search';
        searchModeMenu.classList.add('hidden');
        searchModeButton.setAttribute('aria-expanded', 'false');
        searchModeButton.focus();
    }));

    modelButton?.addEventListener('click', (event) => {
        event.stopPropagation();
        const opening = modelMenu?.classList.contains('hidden');
        searchModeMenu?.classList.add('hidden');
        searchModeButton?.setAttribute('aria-expanded', 'false');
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
    document.getElementById('exportMarkdownOption')?.addEventListener('click', () => {
        exportDropdown?.classList.add('hidden');
        exportBtn?.setAttribute('aria-expanded', 'false');
        exportConversation();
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
    document.getElementById('mobileExportMdBtn')?.addEventListener('click', () => {
        overflowMenu?.classList.add('hidden');
        overflowBtn?.setAttribute('aria-expanded', 'false');
        exportConversation();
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

    // Enterprise Memory Diary, Telemetry & Privacy Console
    initEnterpriseConsole();

    // Close all dropdown menus on outside click
    document.addEventListener('click', (e) => {
        if (!e.target.closest('.session-actions')) {
            document.querySelectorAll('.session-options-menu').forEach(menu => menu.classList.add('hidden'));
            document.querySelectorAll('.session-menu-btn').forEach(trigger => trigger.setAttribute('aria-expanded', 'false'));
        }
        if (!e.target.closest('.chip-dropdown-wrapper')) {
            searchModeMenu?.classList.add('hidden');
            searchModeButton?.setAttribute('aria-expanded', 'false');
            modelMenu?.classList.add('hidden');
            modelButton?.setAttribute('aria-expanded', 'false');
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
        renderSessionList(allSessions);
    });

    clearSearchBtn?.addEventListener('click', () => {
        sessionSearchInput.value = '';
        clearSearchBtn.classList.add('hidden');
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
        if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'k') {
            e.preventDefault();
            createNewSession();
        } else if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'b') {
            e.preventDefault();
            toggleSidebar();
        } else if (e.key === 'Escape') {
            closeConfirmDialog(false);
            closePromptDialog(null);
            const consoleModal = document.getElementById('enterpriseConsoleModal');
            if (consoleModal && !consoleModal.classList.contains('hidden')) {
                consoleModal.classList.add('hidden');
                document.getElementById('memoryConsoleBtn')?.setAttribute('aria-pressed', 'false');
                restoreFocusAfterModal();
            }
            modelMenu?.classList.add('hidden');
            modelButton?.setAttribute('aria-expanded', 'false');
            searchModeMenu?.classList.add('hidden');
            searchModeButton?.setAttribute('aria-expanded', 'false');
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
        const res = await fetch(`${API_URL}/memory/diary`, {
            headers: { 'Authorization': `Bearer ${token}` }
        });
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
        const res = await fetch(`${API_URL}/memory/diary`, {
            method: 'PUT',
            headers: {
                'Authorization': `Bearer ${token}`,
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
        const res = await fetch(`${API_URL}/cache/stats`, {
            headers: { 'Authorization': `Bearer ${token}` }
        });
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
        memoryBtn?.setAttribute('aria-pressed', 'true');
        switchConsoleTab(defaultTab);
        activateModalFocusTrap(modal, document.getElementById('closeEnterpriseConsoleBtn'));
        await Promise.all([loadMemoryDiaryBlocks(), loadCacheTelemetryStats()]);
    };

    const closeModal = () => {
        modal.classList.add('hidden');
        memoryBtn?.setAttribute('aria-pressed', 'false');
        restoreFocusAfterModal();
    };

    memoryBtn?.addEventListener('click', () => openModal('diary'));
    document.getElementById('railSettingsBtn')?.addEventListener('click', () => openModal('telemetry'));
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
            const res = await fetch(`${API_URL}/memory/gdpr-erase`, {
                method: 'DELETE',
                headers: { 'Authorization': `Bearer ${token}` }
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
