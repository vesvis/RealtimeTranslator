// Host page (static/host.html): room setup, the broadcast's socket and recorder, automatic reconnects
// and the live transcript. tests/host_page_env.js runs this module in Node with a fake browser.
window.__rtHostLoaded = true;
import {
    getApiKeys,
    getContextProfiles,
    getUiTheme,
    requireAuth,
    waitForAuthReady,
    auth,
    syncActiveContextToLocalStorage,
    getActiveContextConfig
} from '/static/js/auth.js';

const VU_SEGMENTS = 20;

const el = {
    errorBanner: document.getElementById('errorBanner'),
    errorText: document.getElementById('errorText'),
    reconnectBtn: document.getElementById('reconnectBtn'),
    errorSetupLink: document.getElementById('errorSetupLink'),
    errorSettingsLink: document.getElementById('errorSettingsLink'),
    reconnectBanner: document.getElementById('reconnectBanner'),
    reconnectText: document.getElementById('reconnectText'),
    serviceBanner: document.getElementById('serviceBanner'),
    serviceText: document.getElementById('serviceText'),
    srReconnect: document.getElementById('srReconnect'),
    srService: document.getElementById('srService'),
    srError: document.getElementById('srError'),
    pauseBanner: document.getElementById('pauseBanner'),
    pauseText: document.getElementById('pauseText'),
    resumeBtn: document.getElementById('resumeBtn'),
    srPause: document.getElementById('srPause'),
    toast: document.getElementById('toast'),
    contextBadge: document.getElementById('contextBadge'),
    statusIndicator: document.getElementById('statusIndicator'),
    statusText: document.getElementById('statusText'),
    elapsedTimer: document.getElementById('elapsedTimer'),
    listenerCount: document.getElementById('listenerCount'),
    tallyCodeBadge: document.getElementById('tallyCodeBadge'),
    shareUrl: document.getElementById('shareUrl'),
    copyBtn: document.getElementById('copyBtn'),
    copyIcon: document.getElementById('copyIcon'),
    shareBtn: document.getElementById('shareBtn'),
    qrBtn: document.getElementById('qrBtn'),
    startBtn: document.getElementById('startBtn'),
    startIcon: document.getElementById('startIcon'),
    startLabel: document.getElementById('startLabel'),
    muteMicBtn: document.getElementById('muteMicBtn'),
    muteMicIcon: document.getElementById('muteMicIcon'),
    muteMicLabel: document.getElementById('muteMicLabel'),
    keepAwakeNote: document.getElementById('keepAwakeNote'),
    configPanel: document.getElementById('configPanel'),
    toggleSetupBtn: document.getElementById('toggleSetupBtn'),
    configSummaryText: document.getElementById('configSummaryText'),
    configServiceSummary: document.getElementById('configServiceSummary'),
    configLockHint: document.getElementById('configLockHint'),
    sessionId: document.getElementById('sessionId'),
    sessionName: document.getElementById('sessionName'),
    randomSessionBtn: document.getElementById('randomSessionBtn'),
    sourceLang: document.getElementById('sourceLang'),
    targetLang: document.getElementById('targetLang'),
    ttsService: document.getElementById('ttsService'),
    addSpeakerBtn: document.getElementById('addSpeakerBtn'),
    speakersList: document.getElementById('speakersList'),
    audioSource: document.getElementById('audioSource'),
    micPickerWrap: document.getElementById('micPickerWrap'),
    micSelect: document.getElementById('micSelect'),
    systemAudioHint: document.getElementById('systemAudioHint'),
    testMicBtn: document.getElementById('testMicBtn'),
    testMicLabel: document.getElementById('testMicLabel'),
    vuMeter: document.getElementById('vuMeter'),
    meterStatus: document.getElementById('meterStatus'),
    transcriptFeed: document.getElementById('transcriptFeed'),
    transcriptEmpty: document.getElementById('transcriptEmpty'),
    scrollLatestBtn: document.getElementById('scrollLatestBtn'),
    clearTranscriptBtn: document.getElementById('clearTranscriptBtn'),
    qrModal: document.getElementById('qrModal'),
    qrSessionName: document.getElementById('qrSessionName'),
    qrSvgMount: document.getElementById('qrSvgMount'),
    qrCodeText: document.getElementById('qrCodeText'),
    qrUrlText: document.getElementById('qrUrlText'),
    closeQrBtn: document.getElementById('closeQrBtn'),
    qrCopyBtn: document.getElementById('qrCopyBtn'),
    qrDoneBtn: document.getElementById('qrDoneBtn'),
    stopModal: document.getElementById('stopModal'),
    stopModalBody: document.getElementById('stopModalBody'),
    closeStopModalBtn: document.getElementById('closeStopModalBtn'),
    cancelStopBtn: document.getElementById('cancelStopBtn'),
    confirmStopBtn: document.getElementById('confirmStopBtn')
};

// Build 20-cell VU meter
const vuCells = [];
for (let i = 0; i < VU_SEGMENTS; i++) {
    const cell = document.createElement('div');
    cell.className = `vu-cell ${i >= 17 ? 'zone-clip' : (i >= 13 ? 'zone-warn' : 'zone-ok')}`;
    el.vuMeter.appendChild(cell);
    vuCells.push(cell);
}

function setVuLevel(levelPct) {
    const activeCount = Math.round((Math.max(0, Math.min(100, levelPct)) / 100) * VU_SEGMENTS);
    vuCells.forEach((cell, idx) => cell.classList.toggle('is-on', idx < activeCount));
    el.vuMeter.setAttribute('aria-valuenow', String(levelPct));
}

// Application State
const HOST_ROOM_STORAGE_KEY = 'rt_host_room';
let serverConfig = { host_login_required: true, tier: 'premium', tts_provider: 'openai' };
let broadcastState = 'idle'; // idle | connecting | live | reconnecting
let userRequestedStop = false;
let isMicMuted = false;
let isTestingMic = false;
let setupCollapsedManually = false;
let currentListeners = 0;
let liveStartedAt = 0;
let elapsedInterval = null;
let currentRoomCode = '';
let currentHostSecret = '';
let roomAllocating = false;
let standbyPollTimer = null;
let metadataSyncTimer = null;

let ws = null;
let mediaRecorder = null;
let audioContext = null;
let analyser = null;
let audioCapture = null;
let micStream = null;
let heartbeatTimer = null;
let meterRaf = null;
let silenceFrames = 0;
let wakeLockSentinel = null;
let wakeLockPending = false;
let toastTimer = null;
const TOAST_MS = 4200;
const WARNING_TOAST_MS = 8000; // the server's warnings (a failed segment, a voice fallback) say more
const toastQueue = []; // [message, ms] waiting for the toast on screen to finish
let lastFocusedBeforeModal = null;
const WARNING_REPEAT_MS = 30000;
const warningShownAt = new Map(); // warning text -> when it was last shown
const serviceAlerts = new Map(); // 'translation' | 'voice' -> sticky message while that stage is down

// Automatic reconnect once a broadcast has gone live: keep the mic and the wake lock, open a
// new socket (the server hands the room to the newest connection) with a fresh MediaRecorder.
const RECONNECT_DELAYS_MS = [1000, 2000, 4000, 8000]; // then every 8 s
const RECONNECT_GIVE_UP_MS = 120000;
// The socket is dead when the server stops answering: no reply (any message) to the config within
// CONNECT_TIMEOUT_MS, or to a ping within PONG_TIMEOUT_MS. Silence alone proves nothing: the server
// sends nothing while nobody speaks, and a background tab may run its timers only once a minute.
const PING_INTERVAL_MS = 20000;
const PONG_TIMEOUT_MS = 25000;
const CONNECT_TIMEOUT_MS = 45000;
const WATCHDOG_TICK_MS = 5000;
const HOST_TAKEOVER_CLOSE_CODE = 4010; // a newer connection (another tab or device) took the room
const BROADCAST_ENDED_CLOSE_CODE = 4410; // the broadcast reached the server's MAX_BROADCAST_S
// Never reconnect by itself after these: auth (4001, 4003, 4429, 4403), room or config (4000,
// 4004, 4008), takeover (4010) and the broadcast's end (4410). 4029 (too many sockets from this IP)
// and 1xxx drops (1013 "try again later" included) are retried.
const TERMINAL_CLOSE_CODES = new Set([4000, 4001, 4003, 4004, 4008, HOST_TAKEOVER_CLOSE_CODE, BROADCAST_ENDED_CLOSE_CODE, 4403, 4429]);
// Server errors a new connection can fix: its speech recognition stopped or failed to start, the
// sign-in check couldn't run (login_unavailable: the server couldn't reach Google, the token wasn't
// refused), or the server hit an error. Only retried after the broadcast went live once.
const RETRYABLE_ERROR_CODES = new Set(['stt_failed', 'stt_unavailable', 'login_unavailable', 'server_error']);
let broadcastCode = '';
let broadcastConfig = null; // the config message sent on every connect of this broadcast
let wentLive = false;
let reconnectAttempt = 0;
let reconnectStartedAt = 0;
let reconnectReason = '';
let reconnectTimer = null;
let watchdogTimer = null;
let awaitingReplySince = 0; // when the oldest request (config or ping) the server hasn't answered was sent; 0: none
let connectGeneration = 0; // bumped by every connect and by Stop, so a connect that waited for its token can tell it is stale
let retiredSocket = null; // the live socket after a server error; the new connection takes it over
// The server paused the room after a stretch without speech (AUTO_PAUSE_SILENCE_S) and closed its speech
// recognition: no recorder and no audio until the host presses Resume. A reconnect keeps the pause (the
// server's "ready" says so), so only the host's Resume ever starts speech recognition again.
let autoPaused = false;
let resumePending = false; // Resume sent; the server answers "resumed" or an error

let availableVoices = [];
let speakerCount = 0;
let draftEntryEl = null;
let autoScroll = true;

function getStoredKeys() {
    try { return JSON.parse(localStorage.getItem('rt_api_keys') || '{}'); } catch { return {}; }
}

// The user's own keys for speech-to-text and translation (the server never uses its own).
function hasRequiredKeys(keys) {
    const sttKey = serverConfig.stt_provider === 'soniox' ? keys.soniox : keys.deepgram;
    return Boolean(sttKey && keys.openai);
}

// One toast at a time, each for its full time: a toast that arrives meanwhile (e.g. a voice warning
// right after "Reconnected") waits its turn instead of replacing the one being read.
function showToast(msg, ms = TOAST_MS) {
    if (el.toast.classList.contains('show')) {
        if (el.toast.textContent !== msg && !toastQueue.some(([queued]) => queued === msg)) toastQueue.push([msg, ms]);
        return;
    }
    el.toast.textContent = msg;
    el.toast.classList.add('show');
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => {
        el.toast.classList.remove('show');
        const next = toastQueue.shift();
        if (next) showToast(...next);
    }, ms);
}

// Screen readers: the banners are display:none until shown, and a live region that appears together
// with its text often isn't announced. So each banner's text also goes to an always-rendered,
// visually hidden live region in host.html (srReconnect and srPause polite; srService and srError assertive),
// cleared when the banner hides so the next message is read again.
function announce(region, text) {
    if (region && region.textContent !== text) region.textContent = text;
}

function showError(msg, { showReconnect = false, showKeyLinks = false } = {}) {
    el.errorText.textContent = msg;
    el.reconnectBtn.classList.toggle('hidden', !showReconnect);
    el.errorSetupLink.classList.toggle('hidden', !showKeyLinks);
    el.errorSettingsLink.classList.toggle('hidden', !showKeyLinks);
    el.errorBanner.classList.add('show');
    announce(el.srError, msg);
}

function hideError() {
    el.errorBanner.classList.remove('show');
    announce(el.srError, '');
}

// A server warning (a failing segment, a voice fallback): one toast per distinct message per 30 s,
// so a run of failures doesn't flash the same toast again and again.
function showWarning(msg) {
    if (!msg) return;
    const now = Date.now();
    if (now - (warningShownAt.get(msg) || 0) < WARNING_REPEAT_MS) return;
    warningShownAt.set(msg, now);
    showToast(msg, WARNING_TOAST_MS);
}

// A stage that stopped for a reason retrying won't fix: a sticky banner until the server
// reports that stage works again.
function handleServiceStatus(data) {
    if (data.stage !== 'translation' && data.stage !== 'voice') return;
    const wasDown = serviceAlerts.has(data.stage);
    if (data.ok) {
        serviceAlerts.delete(data.stage);
        if (wasDown) showToast(data.stage === 'voice' ? 'Voice is working again.' : 'Translation is working again.');
    } else {
        serviceAlerts.set(data.stage, data.message || `The ${data.stage} service stopped working.`);
    }
    renderServiceAlerts();
}

function renderServiceAlerts() {
    const text = [...serviceAlerts.values()].join(' ');
    el.serviceText.textContent = text;
    el.serviceBanner.classList.toggle('show', serviceAlerts.size > 0);
    announce(el.srService, text);
}

// 900 -> "15 minutes", 21600 -> "6 hours", 20 -> "20 seconds" (server.py _duration_text says it the same way).
function formatDuration(seconds) {
    const sec = Math.max(0, Math.round(Number(seconds) || 0));
    for (const [size, unit] of [[3600, 'hour'], [60, 'minute']]) {
        if (sec >= size && sec % size === 0) {
            const n = sec / size;
            return `${n} ${unit}${n === 1 ? '' : 's'}`;
        }
    }
    return `${sec} second${sec === 1 ? '' : 's'}`;
}

function formatElapsed(ms) {
    const sec = Math.max(0, Math.floor(ms / 1000));
    const m = String(Math.floor(sec / 60)).padStart(2, '0');
    const s = String(sec % 60).padStart(2, '0');
    return `${m}:${s}`;
}

function updateContextBadge() {
    const { activeName, context, keywords } = getActiveContextConfig();
    if (activeName && (context.trim() || keywords.length > 0)) {
        el.contextBadge.textContent = keywords.length > 0
            ? `Context: ${activeName} · ${keywords.length} terms`
            : `Context: ${activeName}`;
        el.contextBadge.classList.remove('hidden');
    } else {
        el.contextBadge.classList.add('hidden');
    }
}

function updateConfigSummary() {
    const srcName = el.sourceLang.options[el.sourceLang.selectedIndex]?.textContent || 'Turkish';
    const tgtName = el.targetLang.options[el.targetLang.selectedIndex]?.textContent || 'English';
    const formattedCode = currentRoomCode ? AudioUtils.formatSessionCode(currentRoomCode) : '--- ---';
    const title = (el.sessionName.value || '').trim();
    const label = title ? `${title} (${formattedCode})` : formattedCode;
    el.configSummaryText.textContent = `${label}: ${srcName} to ${tgtName}`;
    el.configServiceSummary.textContent = el.ttsService.options[el.ttsService.selectedIndex]?.textContent || el.ttsService.value;
}

function updateShareUrl() {
    const hasCode = AudioUtils.isValidSessionCode(currentRoomCode);
    const formatted = hasCode ? AudioUtils.formatSessionCode(currentRoomCode) : '';
    el.sessionId.value = formatted;
    el.tallyCodeBadge.textContent = hasCode ? formatted : '--- ---';
    el.shareUrl.value = hasCode ? `${window.location.origin}/listen/${currentRoomCode}` : '';
    el.copyBtn.disabled = !hasCode;
    el.shareBtn.disabled = !hasCode;
    el.qrBtn.disabled = !hasCode;
    updateConfigSummary();
}

function readSavedRoom() {
    try {
        const raw = JSON.parse(sessionStorage.getItem(HOST_ROOM_STORAGE_KEY) || 'null');
        if (raw && AudioUtils.isValidSessionCode(raw.code)) return raw;
    } catch {}
    return null;
}

function saveCurrentRoom() {
    if (!AudioUtils.isValidSessionCode(currentRoomCode)) {
        try { sessionStorage.removeItem(HOST_ROOM_STORAGE_KEY); } catch {}
        return;
    }
    try {
        sessionStorage.setItem(HOST_ROOM_STORAGE_KEY, JSON.stringify({
            code: currentRoomCode,
            hostSecret: currentHostSecret || '',
            uid: auth.currentUser ? auth.currentUser.uid : ''
        }));
    } catch {}
}

async function getHostAuthHeaders() {
    const headers = {};
    if (serverConfig.host_login_required) {
        const user = auth.currentUser;
        if (!user) return null;
        const idToken = await user.getIdToken();
        headers['Authorization'] = `Bearer ${idToken}`;
    }
    if (currentHostSecret) {
        headers['X-Host-Secret'] = currentHostSecret;
    }
    return headers;
}

function stopStandbyPoll() {
    if (standbyPollTimer) {
        clearInterval(standbyPollTimer);
        standbyPollTimer = null;
    }
}

function startStandbyPoll() {
    stopStandbyPoll();
    if (broadcastState !== 'idle' || !AudioUtils.isValidSessionCode(currentRoomCode)) return;
    standbyPollTimer = setInterval(async () => {
        if (broadcastState !== 'idle' || !currentRoomCode || document.visibilityState !== 'visible') return;
        try {
            const headers = await getHostAuthHeaders();
            if (!headers) return;
            const res = await fetch(`/api/sessions/${encodeURIComponent(currentRoomCode)}`, { headers });
            if (res.ok) {
                const data = await res.json();
                if (typeof data.listener_count === 'number') {
                    currentListeners = data.listener_count;
                    el.listenerCount.textContent = String(currentListeners);
                }
            } else if (res.status === 404) {
                currentRoomCode = '';
                currentHostSecret = '';
                saveCurrentRoom();
                const ok = await ensureHostRoom({ forceNew: true });
                if (ok) showToast('Room code refreshed — share the new 6-digit code with listeners.');
            }
        } catch {}
    }, 5000);
}

function scheduleMetadataSync() {
    if (broadcastState !== 'idle' || !AudioUtils.isValidSessionCode(currentRoomCode)) return;
    clearTimeout(metadataSyncTimer);
    metadataSyncTimer = setTimeout(async () => {
        if (broadcastState !== 'idle' || !AudioUtils.isValidSessionCode(currentRoomCode)) return;
        try {
            const headers = await getHostAuthHeaders();
            if (!headers) return;
            headers['Content-Type'] = 'application/json';
            await fetch(`/api/sessions/${encodeURIComponent(currentRoomCode)}`, {
                method: 'PATCH',
                headers,
                body: JSON.stringify({
                    name: (el.sessionName.value || '').trim(),
                    source_lang: el.sourceLang.value || 'tr',
                    target_lang: el.targetLang.value || 'en'
                })
            });
        } catch {}
    }, 350);
}

async function ensureHostRoom({ forceNew = false, silent = false } = {}) {
    if (roomAllocating) return false;
    roomAllocating = true;
    el.randomSessionBtn.disabled = true;
    try {
        const headers = await getHostAuthHeaders();
        if (!headers) return false;
        headers['Content-Type'] = 'application/json';

        const body = {
            name: (el.sessionName.value || '').trim(),
            source_lang: el.sourceLang.value || 'tr',
            target_lang: el.targetLang.value || 'en'
        };

        if (forceNew) {
            if (AudioUtils.isValidSessionCode(currentRoomCode)) {
                body.replace_code = currentRoomCode;
                if (currentHostSecret) body.host_secret = currentHostSecret;
            }
        } else {
            const saved = readSavedRoom();
            const currentUid = auth.currentUser ? auth.currentUser.uid : '';
            if (saved && (!serverConfig.host_login_required || !saved.uid || saved.uid === currentUid)) {
                body.resume_code = saved.code;
                if (saved.hostSecret) {
                    body.host_secret = saved.hostSecret;
                    headers['X-Host-Secret'] = saved.hostSecret;
                }
            }
        }

        const res = await fetch('/api/sessions', {
            method: 'POST',
            headers,
            body: JSON.stringify(body)
        });
        if (!res.ok) {
            const errData = await res.json().catch(() => ({}));
            if (!silent) {
                showError(errData.detail || 'Could not generate a room code. Please try again.');
            }
            return false;
        }

        const data = await res.json();
        currentRoomCode = AudioUtils.sanitizeSessionCode(data.session_id || data.id || '');
        currentHostSecret = data.host_secret || '';
        currentListeners = typeof data.listener_count === 'number' ? data.listener_count : 0;
        el.listenerCount.textContent = String(currentListeners);
        if (typeof data.name === 'string' && data.name && !el.sessionName.value.trim()) {
            el.sessionName.value = data.name;
        }
        saveCurrentRoom();
        updateShareUrl();
        startStandbyPoll();
        return true;
    } catch {
        if (!silent) {
            showError('Could not connect to server to generate a room code.');
        }
        return false;
    } finally {
        roomAllocating = false;
        if (broadcastState === 'idle') el.randomSessionBtn.disabled = false;
    }
}

async function generateNewRoomCode() {
    if (broadcastState !== 'idle') return;
    if (currentListeners > 0) {
        const ok = window.confirm(
            `${currentListeners} listener${currentListeners === 1 ? '' : 's'} already waiting in room ${AudioUtils.formatSessionCode(currentRoomCode)}. Generate a new 6-digit code anyway?`
        );
        if (!ok) return;
    }
    const created = await ensureHostRoom({ forceNew: true });
    if (created) {
        showToast(`New room code ready: ${AudioUtils.formatSessionCode(currentRoomCode)}`);
    }
}

async function copyShareLink() {
    const url = el.shareUrl.value;
    if (!url) return;
    try {
        if (navigator.clipboard && navigator.clipboard.writeText) {
            await navigator.clipboard.writeText(url);
        } else {
            el.shareUrl.select();
            document.execCommand('copy');
        }
        el.copyIcon.innerHTML = window.RTTheme.svg('check', 16);
        showToast('Listener link copied to clipboard.');
        setTimeout(() => { el.copyIcon.innerHTML = window.RTTheme.svg('copy', 16); }, 2000);
    } catch {
        showToast('Could not copy automatically — copy the URL manually.');
    }
}

// Phones: open the native share sheet (WhatsApp, Messages, ...); copy the link where it is unavailable,
// and show the QR modal (code + link) where neither exists, e.g. a plain-http LAN address.
async function shareListenerLink() {
    const url = el.shareUrl.value;
    if (!url) return;
    if (typeof navigator.share === 'function') {
        const code = AudioUtils.formatSessionCode(currentRoomCode);
        const sessionName = (el.sessionName.value || '').trim();
        try {
            await navigator.share({
                title: sessionName || 'Live translation',
                text: sessionName
                    ? `Join my live translation of “${sessionName}” — room code ${code}`
                    : `Join my live translation — room code ${code}`,
                url
            });
            return;
        } catch (err) {
            if (err && err.name === 'AbortError') return; // host closed the share sheet
        }
    }
    if (navigator.clipboard && navigator.clipboard.writeText) {
        await copyShareLink();
    } else {
        // The link field is hidden on phones, so the execCommand fallback would copy nothing.
        openQrModal();
    }
}

// ---------- Modals ----------
function openModal(modalEl, focusTarget) {
    lastFocusedBeforeModal = document.activeElement;
    modalEl.classList.remove('hidden');
    if (focusTarget) focusTarget.focus();
}

function closeModal(modalEl) {
    modalEl.classList.add('hidden');
    if (lastFocusedBeforeModal && typeof lastFocusedBeforeModal.focus === 'function') {
        lastFocusedBeforeModal.focus();
    }
}

function openQrModal() {
    if (!AudioUtils.isValidSessionCode(currentRoomCode)) return;
    updateShareUrl();
    const url = el.shareUrl.value;
    const formattedCode = AudioUtils.formatSessionCode(currentRoomCode);
    const title = (el.sessionName.value || '').trim();
    el.qrSessionName.textContent = title;
    el.qrSessionName.classList.toggle('hidden', !title);
    el.qrSvgMount.textContent = '';
    try {
        el.qrSvgMount.appendChild(QRLite.renderSvg(url, 220));
    } catch {
        el.qrSvgMount.textContent = 'Could not generate QR code for this URL.';
    }
    el.qrCodeText.textContent = formattedCode;
    el.qrUrlText.textContent = url;
    openModal(el.qrModal, el.closeQrBtn);
}

// ---------- Languages, Voices & Speakers ----------
async function populateLanguages() {
    const languages = await AudioUtils.fetchLanguages();
    const savedSrc = localStorage.getItem('rt_host_source_lang') || 'tr';
    const savedTgt = localStorage.getItem('rt_host_target_lang') || 'en';

    [el.sourceLang, el.targetLang].forEach((sel, idx) => {
        sel.textContent = '';
        const desired = idx === 0 ? savedSrc : savedTgt;
        languages.forEach((lang) => {
            const opt = document.createElement('option');
            opt.value = lang.code;
            opt.textContent = lang.name;
            if (lang.code === desired) opt.selected = true;
            sel.appendChild(opt);
        });
    });
    updateConfigSummary();
}

function populateVoiceSelect(selectEl, preferredValue) {
    selectEl.textContent = '';
    if (!availableVoices.length) {
        const opt = document.createElement('option');
        opt.value = '';
        opt.textContent = 'Default voice';
        selectEl.appendChild(opt);
        return;
    }
    availableVoices.forEach((v) => {
        const opt = document.createElement('option');
        opt.value = v.id;
        opt.textContent = v.description ? `${v.name} (${v.description})` : v.name;
        if (preferredValue && v.id === preferredValue) opt.selected = true;
        selectEl.appendChild(opt);
    });
}

function addSpeakerRow(speakerIdx, isRemovable = true) {
    const row = document.createElement('div');
    row.className = 'speaker-row';
    row.dataset.speakerId = String(speakerIdx);

    const badge = document.createElement('span');
    badge.className = 'speaker-badge';
    badge.textContent = String(speakerIdx + 1);
    row.appendChild(badge);

    const selectWrap = document.createElement('div');
    selectWrap.className = 'speaker-select-wrap';

    const label = document.createElement('label');
    const selectId = `speaker-voice-${speakerIdx}`;
    label.className = 'form-label';
    label.htmlFor = selectId;
    label.textContent = speakerIdx === 0 ? 'Main speaker voice' : `Speaker ${speakerIdx + 1} voice`;
    selectWrap.appendChild(label);

    const select = document.createElement('select');
    select.id = selectId;
    select.className = 'form-select speaker-voice-select';
    select.dataset.speakerId = String(speakerIdx);
    populateVoiceSelect(select);
    selectWrap.appendChild(select);

    row.appendChild(selectWrap);

    if (isRemovable) {
        const removeBtn = document.createElement('button');
        removeBtn.type = 'button';
        removeBtn.className = 'icon-btn remove-speaker-btn';
        removeBtn.setAttribute('aria-label', `Remove speaker ${speakerIdx + 1}`);
        removeBtn.innerHTML = window.RTTheme.svg('x', 16);
        removeBtn.addEventListener('click', () => row.remove());
        row.appendChild(removeBtn);
    }

    el.speakersList.appendChild(row);
    if (broadcastState !== 'idle') setConfigDisabled(true);
}

async function loadVoices(service) {
    const keys = getStoredKeys();
    const headers = {};
    if (service === 'elevenlabs' && keys.elevenlabs) headers['X-API-Key'] = keys.elevenlabs;
    else if (service === 'deepgram' && keys.deepgram) headers['X-API-Key'] = keys.deepgram;
    else if (service === 'openai' && keys.openai) headers['X-API-Key'] = keys.openai;
    else if (service === 'inworld' && keys.inworld) headers['X-API-Key'] = keys.inworld;

    try {
        const res = await fetch(`/api/voices?service=${encodeURIComponent(service)}`, { headers });
        const data = res.ok ? await res.json() : { voices: [], error: `HTTP ${res.status}` };
        availableVoices = Array.isArray(data.voices) ? data.voices : [];

        if (data.error && service === 'elevenlabs' && !keys.elevenlabs) {
            showToast('No ElevenLabs key saved — Host mode will fall back to Deepgram voices if needed.');
        }

        const existing = el.speakersList.querySelectorAll('.speaker-voice-select');
        if (existing.length === 0) {
            speakerCount = 0;
            addSpeakerRow(speakerCount++, false);
        } else {
            existing.forEach((sel) => populateVoiceSelect(sel, sel.value));
        }
    } catch {
        availableVoices = [];
        if (el.speakersList.children.length === 0) {
            speakerCount = 0;
            addSpeakerRow(speakerCount++, false);
        }
    }
}

// ---------- Microphone Picker & Calibrated Meter ----------
async function refreshMicList() {
    if (!navigator.mediaDevices || !navigator.mediaDevices.enumerateDevices) return;
    try {
        const devices = await navigator.mediaDevices.enumerateDevices();
        const inputs = devices.filter((d) => d.kind === 'audioinput');
        const currentVal = el.micSelect.value;
        el.micSelect.textContent = '';

        const defOpt = document.createElement('option');
        defOpt.value = '';
        defOpt.textContent = 'Default microphone';
        el.micSelect.appendChild(defOpt);

        inputs.forEach((dev, i) => {
            if (!dev.deviceId || dev.deviceId === 'default') return;
            const opt = document.createElement('option');
            opt.value = dev.deviceId;
            opt.textContent = dev.label || `Microphone ${i + 1}`;
            if (dev.deviceId === currentVal) opt.selected = true;
            el.micSelect.appendChild(opt);
        });
    } catch {}
}

function startAudioMeter(stream) {
    stopAudioMeterOnly();
    try {
        audioContext = AudioUtils.createAudioContext();
        analyser = audioContext.createAnalyser();
        analyser.fftSize = 512;
        const src = audioContext.createMediaStreamSource(stream);
        src.connect(analyser);
        const buf = new Float32Array(analyser.fftSize);
        silenceFrames = 0;

        const tick = () => {
            if (!analyser) return;
            if (isMicMuted) {
                setVuLevel(0);
                el.meterStatus.textContent = 'Muted';
                el.meterStatus.className = 'meter-status';
                meterRaf = requestAnimationFrame(tick);
                return;
            }
            const { level, isClipping } = AudioUtils.computeRmsLevel(analyser, buf);
            setVuLevel(level);
            const approxDb = level === 0 ? '-inf' : Math.round(-36 + (level / 100) * 36);

            if (isClipping) {
                silenceFrames = 0;
                el.meterStatus.textContent = 'Clipping (-1 dB)';
                el.meterStatus.className = 'meter-status clipping';
            } else if (level < 2) {
                silenceFrames++;
                el.meterStatus.textContent = silenceFrames > 180 ? 'No mic input' : 'Quiet';
                el.meterStatus.className = 'meter-status';
            } else {
                silenceFrames = 0;
                el.meterStatus.textContent = `Good (${approxDb} dB)`;
                el.meterStatus.className = 'meter-status';
            }
            meterRaf = requestAnimationFrame(tick);
        };
        tick();
    } catch {}
}

function stopAudioMeterOnly() {
    if (meterRaf) { cancelAnimationFrame(meterRaf); meterRaf = null; }
    if (audioContext) { audioContext.close().catch(() => {}); audioContext = null; }
    analyser = null;
    setVuLevel(0);
    el.meterStatus.textContent = 'Idle';
    el.meterStatus.className = 'meter-status';
}

function updateAudioSourceUI() {
    const isSystem = el.audioSource.value === 'system';
    el.micPickerWrap.classList.toggle('hidden', isSystem);
    el.systemAudioHint.classList.toggle('hidden', !isSystem);
    if (!isTestingMic) {
        el.testMicLabel.textContent = isSystem ? 'Test audio' : 'Test mic';
    }
    if (broadcastState === 'live') {
        el.muteMicLabel.textContent = isMicMuted
            ? (isSystem ? 'Unmute audio' : 'Unmute mic')
            : (isSystem ? 'Mute audio' : 'Mute mic');
    }
}

function releaseAudioCapture() {
    if (audioCapture) {
        const cap = audioCapture;
        audioCapture = null;
        cap.stop();
    }
    if (micStream) {
        micStream.getTracks().forEach((t) => t.stop());
        micStream = null;
    }
}

function stopMicTest() {
    if (!isTestingMic) return;
    isTestingMic = false;
    el.testMicBtn.setAttribute('aria-pressed', 'false');
    el.testMicLabel.textContent = el.audioSource.value === 'system' ? 'Test audio' : 'Test mic';
    stopAudioMeterOnly();
    if (broadcastState === 'idle') {
        releaseAudioCapture();
    }
}

async function toggleMicTest() {
    if (broadcastState !== 'idle') return;
    if (isTestingMic) {
        stopMicTest();
        return;
    }
    hideError();
    const source = el.audioSource.value === 'system' ? 'system' : 'mic';
    try {
        audioCapture = await AudioUtils.captureAudioStream({
            source,
            deviceId: source === 'mic' ? el.micSelect.value : '',
            onEnded: () => {
                if (isTestingMic) {
                    stopMicTest();
                    showToast('Shared audio stream stopped.');
                }
            }
        });
        micStream = audioCapture.audioStream;
        if (source === 'mic') await refreshMicList();
        isTestingMic = true;
        el.testMicBtn.setAttribute('aria-pressed', 'true');
        el.testMicLabel.textContent = 'Stop test';
        startAudioMeter(micStream);
    } catch (err) {
        releaseAudioCapture();
        if (err.code === 'NO_SYSTEM_AUDIO' || err.code === 'UNSUPPORTED_SYSTEM_AUDIO') {
            showError(err.message);
        } else if (err.name === 'NotAllowedError' || err.name === 'AbortError') {
            showError(source === 'system'
                ? 'Tab/system audio share was cancelled or blocked. Try again and select a tab with "Share audio" checked.'
                : 'Microphone permission denied. Allow microphone access in your browser.');
        } else {
            showError(`Could not open ${source === 'system' ? 'tab/system audio' : 'microphone'}: ${err.message}`);
        }
    }
}

// ---------- Screen Wake Lock (same pattern as Personal and Listener) ----------
// Phone auto-lock suspends the page and the mic, silently ending the broadcast. Not while auto-paused:
// a phone forgotten on the lectern may sleep then; "resumed" takes the lock again (syncWakeLock).
function wantsWakeLock() {
    return isBroadcasting() && !autoPaused;
}

function syncWakeLock() {
    if (wantsWakeLock()) requestWakeLock();
    else releaseWakeLock();
}

async function requestWakeLock() {
    if (!('wakeLock' in navigator) || wakeLockSentinel || wakeLockPending || !wantsWakeLock()) return;
    wakeLockPending = true;
    try {
        const sentinel = await navigator.wakeLock.request('screen');
        if (!wantsWakeLock()) {
            // The broadcast ended or paused while the request was pending.
            sentinel.release().catch(() => {});
            return;
        }
        wakeLockSentinel = sentinel;
        sentinel.addEventListener('release', () => {
            if (wakeLockSentinel === sentinel) wakeLockSentinel = null;
        });
    } catch {
        // Unsupported, denied (e.g. Low Power Mode) or page hidden: fail quietly.
    } finally {
        wakeLockPending = false;
    }
}

function releaseWakeLock() {
    if (wakeLockSentinel) {
        wakeLockSentinel.release().catch(() => {});
        wakeLockSentinel = null;
    }
}

// ---------- Broadcast Lifecycle ----------
// Live, or reconnecting after a drop (the mic and the wake lock stay on).
function isBroadcasting() {
    return broadcastState === 'live' || broadcastState === 'reconnecting';
}

function setConfigDisabled(disabled) {
    el.sessionName.disabled = disabled;
    el.randomSessionBtn.disabled = disabled || roomAllocating;
    el.sourceLang.disabled = disabled;
    el.targetLang.disabled = disabled;
    el.ttsService.disabled = disabled;
    el.addSpeakerBtn.disabled = disabled;
    el.audioSource.disabled = disabled;
    el.micSelect.disabled = disabled;
    el.testMicBtn.disabled = disabled;
    el.speakersList.querySelectorAll('select, button').forEach((c) => { c.disabled = disabled; });
    el.configLockHint.classList.toggle('hidden', !disabled);
}

function syncSetupCollapse() {
    const shouldCondense = setupCollapsedManually || (isBroadcasting() && document.documentElement.dataset.direction !== 'precision');
    el.configPanel.classList.toggle('is-condensed', shouldCondense);
    el.toggleSetupBtn.textContent = shouldCondense ? 'Configure' : 'Hide';
}

function updateBroadcastUI() {
    if (broadcastState === 'connecting') {
        el.statusIndicator.className = 'status-pill connecting';
        el.statusText.textContent = 'Connecting...';
        el.startBtn.disabled = true;
        el.startBtn.className = 'btn btn-secondary';
        el.startIcon.innerHTML = window.RTTheme.svg('radio', 16);
        el.startLabel.textContent = 'Connecting...';
        el.muteMicBtn.classList.add('hidden');
        setConfigDisabled(true);
    } else if (isBroadcasting()) {
        const isSystem = el.audioSource.value === 'system';
        const reconnecting = broadcastState === 'reconnecting';
        el.statusIndicator.className = (reconnecting || isMicMuted || autoPaused) ? 'status-pill connecting' : 'status-pill on-air';
        el.statusText.textContent = reconnecting
            ? 'Reconnecting...'
            : (autoPaused ? 'Paused' : (isMicMuted ? (isSystem ? 'Audio muted' : 'Mic muted') : 'On air'));
        el.startBtn.disabled = false;
        el.startBtn.className = 'btn btn-danger';
        el.startIcon.innerHTML = window.RTTheme.svg('stop', 16);
        el.startLabel.innerHTML = 'Stop<span class="tally-label-long"> broadcast</span>';
        el.muteMicBtn.classList.remove('hidden');
        el.muteMicBtn.className = isMicMuted ? 'btn btn-primary' : 'btn btn-secondary';
        el.muteMicBtn.setAttribute('aria-pressed', String(isMicMuted));
        el.muteMicIcon.innerHTML = window.RTTheme.svg(isMicMuted ? 'mic' : 'mic-off', 16);
        el.muteMicLabel.textContent = isMicMuted
            ? (isSystem ? 'Unmute audio' : 'Unmute mic')
            : (isSystem ? 'Mute audio' : 'Mute mic');
        setConfigDisabled(true);
    } else {
        el.statusIndicator.className = 'status-pill';
        el.statusText.textContent = 'Standby';
        el.startBtn.disabled = false;
        el.startBtn.className = 'btn btn-primary';
        el.startIcon.innerHTML = window.RTTheme.svg('mic', 16);
        el.startLabel.textContent = 'Start broadcast';
        el.muteMicBtn.classList.add('hidden');
        setConfigDisabled(false);
    }
    const isTouchDevice = Boolean(window.matchMedia && window.matchMedia('(pointer: coarse)').matches);
    el.keepAwakeNote.classList.toggle('hidden', !(isBroadcasting() && isTouchDevice));
    renderPauseBanner();
    syncSetupCollapse();
}

// The pause banner, while the broadcast is auto-paused (also while reconnecting: Resume waits for the socket).
function renderPauseBanner() {
    const shown = autoPaused && isBroadcasting();
    el.pauseBanner.classList.toggle('show', shown);
    el.resumeBtn.disabled = !shown || resumePending || broadcastState !== 'live';
    el.resumeBtn.textContent = resumePending ? 'Resuming...' : 'Resume';
    announce(el.srPause, shown ? el.pauseText.textContent : '');
}

// The server auto-paused the room: its speech recognition is closed and it drops any audio. The recorder
// stops (nothing is recorded or sent); Resume starts a new one, whose first blob is the WebM header the
// new speech-recognition stream needs.
function enterAutoPause(afterS) {
    if (!isBroadcasting()) return;
    stopRecorder();
    autoPaused = true;
    resumePending = false;
    el.pauseText.textContent = `Paused after ${formatDuration(afterS || 900)} without speech, to save your speech-recognition minutes. Press Resume to go on.`;
    updateBroadcastUI();
    syncWakeLock(); // released: the screen may sleep while paused
}

function leaveAutoPause() {
    autoPaused = false;
    resumePending = false;
    updateBroadcastUI();
    syncWakeLock();
}

function requestResume() {
    if (!autoPaused || resumePending || broadcastState !== 'live' || !ws || ws.readyState !== WebSocket.OPEN) return;
    hideError(); // a Resume that failed before (e.g. the speech-recognition key)
    resumePending = true;
    ws.send(JSON.stringify({ type: 'resume' }));
    renderPauseBanner();
}

async function startBroadcast() {
    if (broadcastState !== 'idle') return;
    hideError();
    serviceAlerts.clear(); // the server forgets them on connect and re-reports a stage still down
    renderServiceAlerts();
    stopMicTest();
    stopStandbyPoll();

    const keys = getStoredKeys();
    if (!hasRequiredKeys(keys)) {
        showError('Your API keys are not set up yet. Complete Guided setup or Settings first.', { showKeyLinks: true });
        startStandbyPoll();
        return;
    }

    if (!AudioUtils.isValidSessionCode(currentRoomCode)) {
        const ok = await ensureHostRoom();
        if (!ok || !AudioUtils.isValidSessionCode(currentRoomCode)) return;
    }
    broadcastCode = currentRoomCode;
    updateShareUrl();

    userRequestedStop = false;
    isMicMuted = false;
    wentLive = false;
    broadcastState = 'connecting';
    updateBroadcastUI();

    try {
        if (serverConfig.host_login_required && !auth.currentUser) {
            stopBroadcast({ silent: true });
            showError('Sign in to host a live broadcast.');
            await requireAuth();
            return;
        }

        const source = el.audioSource.value === 'system' ? 'system' : 'mic';
        audioCapture = await AudioUtils.captureAudioStream({
            source,
            deviceId: source === 'mic' ? el.micSelect.value : '',
            onEnded: () => {
                if (broadcastState === 'idle') return;
                if (document.visibilityState === 'hidden') {
                    // A toast would expire unseen; keep the banner up until the host returns.
                    endBroadcastForLostAudio();
                } else {
                    stopBroadcast();
                    showToast('Shared audio stopped — broadcast ended.');
                }
            }
        });
        micStream = audioCapture.audioStream;
        if (source === 'mic') await refreshMicList();

        broadcastConfig = buildBroadcastConfig(keys);
        await connectHostSocket();
    } catch (err) {
        stopBroadcast({ silent: true });
        const isSystem = el.audioSource.value === 'system';
        if (err.code === 'NO_SYSTEM_AUDIO' || err.code === 'UNSUPPORTED_SYSTEM_AUDIO') {
            showError(err.message);
        } else if (err.name === 'NotAllowedError' || err.name === 'AbortError') {
            showError(isSystem
                ? 'Tab/system audio share was cancelled or blocked. Select a tab (e.g. YouTube) and check "Share audio".'
                : 'Microphone access denied. Allow microphone access to broadcast.');
        } else {
            showError(`Could not start broadcast: ${err.message}`);
        }
    }
}

// The config message for this broadcast, sent again unchanged on every reconnect (the setup
// controls are locked while broadcasting). The sign-in token is added per connect.
function buildBroadcastConfig(keys) {
    let ttsService = el.ttsService.value;
    if (ttsService === 'elevenlabs' && !keys.elevenlabs) {
        ttsService = serverConfig.tier === 'budget' ? (keys.inworld ? 'inworld' : 'openai') : 'deepgram';
        showToast(`ElevenLabs key not set — switched voice engine to ${ttsService}.`);
    }

    const speakers = {};
    let primaryVoiceId = '';
    el.speakersList.querySelectorAll('.speaker-voice-select').forEach((sel, idx) => {
        const sid = sel.dataset.speakerId || String(idx);
        speakers[sid] = sel.value;
        if (idx === 0) primaryVoiceId = sel.value;
    });

    const activeCtxCfg = getActiveContextConfig();
    return {
        type: 'config',
        name: (el.sessionName.value || '').trim(),
        api_keys: keys,
        source_lang: el.sourceLang.value,
        target_lang: el.targetLang.value,
        tts_service: ttsService,
        voice_id: primaryVoiceId,
        speakers,
        profile_name: activeCtxCfg.activeName,
        context: activeCtxCfg.context,
        stt_keywords: activeCtxCfg.keywords
    };
}

// Open the host socket for the current broadcast (first connect and every reconnect). Only the
// newest socket drives the page. The live socket kept open after a server error (retiredSocket)
// still delivers its translations until the new one takes over (handleRetiredSocketMessage).
async function connectHostSocket() {
    const generation = ++connectGeneration;
    const code = broadcastCode;
    let idToken = null;
    if (serverConfig.host_login_required) {
        const user = auth.currentUser;
        if (!user) {
            stopBroadcast({ silent: true });
            showError('Session expired — sign in again to host.');
            return;
        }
        idToken = await user.getIdToken(); // refreshed by Firebase when it is about to expire
    }
    // Stopped, or a newer connect started (Stop then Start), while waiting for the token: never a second socket.
    if (generation !== connectGeneration) return;

    const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
    const socket = new WebSocket(`${protocol}//${window.location.host}/ws/host/${encodeURIComponent(code)}`);
    ws = socket;
    awaitingReplySince = Date.now(); // the config, sent on open, is answered with "ready" (or an error)
    startWatchdog(socket);

    socket.onopen = () => {
        if (ws !== socket) return;
        socket.send(JSON.stringify({
            ...broadcastConfig,
            // An automatic reconnect continues this broadcast (the server keeps its time limit and a pause);
            // Start (also Reconnect after an error) begins a new one.
            reconnect: wentLive,
            id_token: idToken,
            host_secret: currentHostSecret || undefined
        }));
    };

    socket.onmessage = (event) => {
        const current = ws === socket;
        if (!current && socket !== retiredSocket) return;
        if (current) awaitingReplySince = 0; // any message answers the config or the pings
        let data;
        try { data = JSON.parse(event.data); } catch { return; }
        if (current) handleHostMessage(socket, data);
        else handleRetiredSocketMessage(data);
    };

    socket.onerror = () => {};

    socket.onclose = (event) => {
        if (ws !== socket) return;
        handleHostClose(event, code);
    };
}

function handleHostMessage(socket, data) {
    const awaitingReady = broadcastState === 'connecting' || broadcastState === 'reconnecting';
    if (data.type === 'ready') {
        if (typeof data.listener_count === 'number') {
            currentListeners = data.listener_count;
            el.listenerCount.textContent = String(currentListeners);
        }
        if (awaitingReady) onHostReady(socket, data);
    } else if (data.type === 'auto_paused') {
        enterAutoPause(data.after_s);
    } else if (data.type === 'resumed') {
        if (!autoPaused) return;
        leaveAutoPause();
        syncRecorderWithMute(); // a new recorder, header first (muted: it starts on unmute)
        showToast('Resumed — listeners can hear you again.');
    } else if (data.type === 'broadcast_ended') {
        // The broadcast reached the server's time limit (its socket closes with 4410): final, no reconnect.
        stopBroadcast({ silent: true });
        showError(data.message || 'The broadcast ended. Press Start broadcast to begin a new one.');
    } else if (data.type === 'status' || data.type === 'pong') {
        if (typeof data.listener_count === 'number') {
            currentListeners = data.listener_count;
            el.listenerCount.textContent = String(currentListeners);
        }
    } else if (data.type === 'transcript') {
        updateDraftTranscript(data.text, data.speaker);
    } else if (data.type === 'translation') {
        finalizeTranscriptEntry(data.text, data.speaker, data.original);
    } else if (data.type === 'warning') {
        showWarning(data.message);
    } else if (data.type === 'service_status') {
        handleServiceStatus(data);
    } else if (data.type === 'error') {
        if (data.code === 'session_not_found') {
            currentRoomCode = '';
            currentHostSecret = '';
            saveCurrentRoom();
            stopBroadcast({ silent: true });
            ensureHostRoom({ forceNew: true, silent: true }).then((ok) => {
                showError(
                    ok
                        ? `Previous room code expired. A new code (${AudioUtils.formatSessionCode(currentRoomCode)}) is ready — share it before starting.`
                        : (data.message || 'Room code expired. Refresh to generate a new code.'),
                    { showReconnect: false }
                );
            });
            return;
        }
        if (autoPaused && data.code === 'stt_unavailable') {
            // Resume could not reopen speech recognition (key, credit, network): still paused, Resume
            // can be pressed again. A reconnect would not fix it.
            resumePending = false;
            showError(data.message || 'Speech recognition could not start again.', {
                showKeyLinks: (data.message || '').toLowerCase().includes('api key')
            });
            renderPauseBanner();
            return;
        }
        if (wentLive && RETRYABLE_ERROR_CODES.has(data.code)) {
            // A live socket stays open: the new connection takes the room over from it, so listeners
            // never see "paused", and the translations it still gets reach this page (retiredSocket).
            beginReconnect(data.message || 'The server stopped listening.', { keepSocket: true });
            return;
        }
        showError(data.message || 'Broadcast error from server.', {
            showReconnect: data.code !== 'login_required',
            showKeyLinks: (data.message || '').toLowerCase().includes('api key')
        });
        stopBroadcast({ silent: true });
    }
}

// The socket kept open after a server error, until the new connection takes the room over: the
// server still sends it the translations of chunks already in progress, the stage status and
// warnings. They belong to this broadcast. Anything about the connection itself (ready, status,
// errors, a close) is left to the new socket.
function handleRetiredSocketMessage(data) {
    if (data.type === 'translation') {
        finalizeTranscriptEntry(data.text, data.speaker, data.original);
    } else if (data.type === 'service_status') {
        handleServiceStatus(data);
    } else if (data.type === 'warning') {
        showWarning(data.message);
    }
}

function handleHostClose(event, code) {
    if (wentLive && !userRequestedStop && !TERMINAL_CLOSE_CODES.has(event.code)) {
        beginReconnect('The connection dropped.');
        return;
    }
    const wasActive = broadcastState !== 'idle';
    stopBroadcast({ silent: true });
    if (!userRequestedStop && wasActive) {
        let msg = 'Broadcast disconnected unexpectedly.';
        let showReconnect = true;
        let showKeyLinks = false;
        if (event.code === 4001) {
            msg = 'Session expired — sign in again to host.';
            showReconnect = false;
        } else if (event.code === 4003) {
            msg = 'Missing required API keys. Update keys in Settings.';
            showReconnect = false;
            showKeyLinks = true;
        } else if (event.code === 4004) {
            msg = 'Room code expired. Generating a new room code.';
            showReconnect = false;
            if (currentRoomCode === code) {
                currentRoomCode = '';
                currentHostSecret = '';
                saveCurrentRoom();
                ensureHostRoom({ forceNew: true, silent: true });
            }
        } else if (event.code === HOST_TAKEOVER_CLOSE_CODE) {
            msg = 'This broadcast continued in another tab or device. Press Start broadcast to take it back here.';
            showReconnect = false;
        } else if (event.code === BROADCAST_ENDED_CLOSE_CODE) {
            msg = 'The broadcast ended. Press Start broadcast to begin a new one.';
            showReconnect = false;
        }
        if (!el.errorBanner.classList.contains('show')) {
            showError(msg, { showReconnect, showKeyLinks });
        }
    }
}

// The socket dropped or the server's speech recognition stopped: keep the mic, the wake lock,
// the transcript and the timer, and connect again after a backoff (1, 2, 4, then every 8 s).
function beginReconnect(reason, { keepSocket = false } = {}) {
    const socket = ws;
    ws = null;
    if (socket) {
        if (keepSocket && broadcastState === 'live' && !retiredSocket) {
            retiredSocket = socket;
        } else {
            try { socket.close(); } catch {}
        }
    }
    stopRecorder();
    clearInterval(heartbeatTimer);
    heartbeatTimer = null;
    clearInterval(watchdogTimer);
    watchdogTimer = null;

    if (!reconnectStartedAt) reconnectStartedAt = Date.now();
    if (reason) reconnectReason = reason;
    const delay = RECONNECT_DELAYS_MS[Math.min(reconnectAttempt, RECONNECT_DELAYS_MS.length - 1)];
    if (Date.now() + delay - reconnectStartedAt > RECONNECT_GIVE_UP_MS) {
        const why = reconnectReason;
        stopBroadcast({ silent: true });
        showError(
            `The broadcast could not reconnect.${why ? ` ${why}` : ''} Press Reconnect to try again.`,
            { showReconnect: true }
        );
        return;
    }
    reconnectAttempt += 1;
    broadcastState = 'reconnecting';
    el.reconnectText.textContent = `Reconnecting — listeners can't hear you.${reconnectReason ? ` ${reconnectReason}` : ''}`;
    el.reconnectBanner.classList.add('show');
    announce(el.srReconnect, el.reconnectText.textContent);
    updateBroadcastUI();

    clearTimeout(reconnectTimer);
    reconnectTimer = setTimeout(() => {
        reconnectTimer = null;
        if (broadcastState !== 'reconnecting') return;
        connectHostSocket().catch(() => {
            // e.g. the sign-in token could not be refreshed while offline
            if (broadcastState === 'reconnecting' && !ws) beginReconnect('');
        });
    }, delay);
}

// The server didn't answer the config (no "ready") or a ping in time: the socket is dead even if
// the browser hasn't noticed yet (Wi-Fi handover, sleeping network). Only a missing reply counts,
// never silence, so a background tab whose timers run once a minute isn't reconnected for nothing.
function startWatchdog(socket) {
    clearInterval(watchdogTimer);
    watchdogTimer = setInterval(() => {
        if (ws !== socket || !awaitingReplySince) return;
        const limit = broadcastState === 'live' ? PONG_TIMEOUT_MS : CONNECT_TIMEOUT_MS;
        if (Date.now() - awaitingReplySince < limit) return;
        if (wentLive) {
            beginReconnect('The server stopped responding.');
        } else {
            stopBroadcast({ silent: true });
            showError('The server did not respond. Press Reconnect to try again.', { showReconnect: true });
        }
    }, WATCHDOG_TICK_MS);
}

// One recorder per speech recognition stream (a socket, and each Resume after an auto-pause): each
// stream needs its own WebM header, which is the recorder's first blob. So the recorder starts at the
// stream's first unmuted moment, mute pauses it (nothing is recorded or sent) and unmute resumes it:
// never a second header on a stream. On failure the broadcast stops with an error, and false is returned.
function startRecorder(socket) {
    try {
        const recorder = AudioUtils.createMediaRecorder(micStream);
        recorder.ondataavailable = (e) => {
            if (mediaRecorder !== recorder) return; // stopped (auto-pause, reconnect, Stop): its last blob goes nowhere
            if (isMicMuted && recorder.state === 'recording') return; // pause() failed: never send muted audio
            if (e.data.size > 0 && ws === socket && socket.readyState === WebSocket.OPEN) {
                socket.send(e.data);
            }
        };
        recorder.start(250);
        mediaRecorder = recorder;
        return true;
    } catch (err) {
        showError(`Browser could not start recording: ${err.message}`);
        stopBroadcast({ silent: true });
        return false;
    }
}

// Mute or unmute the live socket's audio. While reconnecting there is no socket yet: its "ready"
// starts a recorder only if the mic is on by then. While auto-paused nothing records: "resumed" starts it.
function syncRecorderWithMute() {
    if (broadcastState !== 'live' || !ws || autoPaused) return;
    if (!mediaRecorder) {
        if (!isMicMuted) startRecorder(ws); // the socket's first unmuted moment: its header goes first
    } else if (isMicMuted && mediaRecorder.state === 'recording') {
        try { mediaRecorder.pause(); } catch {}
    } else if (!isMicMuted && mediaRecorder.state === 'paused') {
        try { mediaRecorder.resume(); } catch {}
    }
}

function stopRecorder() {
    if (mediaRecorder && mediaRecorder.state !== 'inactive') {
        try { mediaRecorder.stop(); } catch {}
    }
    mediaRecorder = null;
}

function closeRetiredSocket() {
    if (retiredSocket) {
        try { retiredSocket.close(); } catch {}
        retiredSocket = null;
    }
}

// The server is ready for audio on this socket (first connect or a reconnect), unless the room is
// auto-paused (data.paused, then "auto_paused" follows): no recorder until the host presses Resume.
function onHostReady(socket, data) {
    const resumed = broadcastState === 'reconnecting';
    const paused = Boolean(data && data.paused);
    if (!paused && !isMicMuted && !startRecorder(socket)) return; // muted (a reconnect): it starts on unmute
    closeRetiredSocket(); // the server has closed it already (takeover); this is a no-op then
    autoPaused = paused;
    resumePending = false;

    broadcastState = 'live';
    wentLive = true;
    reconnectAttempt = 0;
    reconnectStartedAt = 0;
    reconnectReason = '';
    el.reconnectBanner.classList.remove('show');
    announce(el.srReconnect, '');

    if (resumed) {
        serviceAlerts.clear(); // the server forgot them on connect and re-reports a stage still down
        renderServiceAlerts();
        showToast(paused ? 'Reconnected. The broadcast is still paused.' : 'Reconnected — listeners can hear you again.');
    } else {
        liveStartedAt = Date.now();
        el.elapsedTimer.textContent = '00:00';
        clearInterval(elapsedInterval);
        elapsedInterval = setInterval(() => {
            el.elapsedTimer.textContent = formatElapsed(Date.now() - liveStartedAt);
        }, 1000);
        startAudioMeter(micStream);
    }

    updateBroadcastUI();
    syncWakeLock(); // a reconnect to a paused room lets it go

    clearInterval(heartbeatTimer);
    heartbeatTimer = setInterval(() => {
        if (ws === socket && socket.readyState === WebSocket.OPEN) {
            socket.send(JSON.stringify({ type: 'ping' }));
            if (!awaitingReplySince) awaitingReplySince = Date.now(); // the server answers with a pong
        }
    }, PING_INTERVAL_MS);
}

function stopBroadcast({ silent = false } = {}) {
    if (!silent) userRequestedStop = true;
    connectGeneration += 1; // a connect still waiting for its sign-in token must not open a socket
    clearInterval(heartbeatTimer);
    clearInterval(elapsedInterval);
    clearInterval(watchdogTimer);
    clearTimeout(reconnectTimer);
    heartbeatTimer = null;
    elapsedInterval = null;
    watchdogTimer = null;
    reconnectTimer = null;
    el.elapsedTimer.textContent = '00:00';

    stopRecorder();

    if (ws) {
        const socket = ws;
        ws = null;
        try { socket.close(); } catch {}
    }
    closeRetiredSocket();

    stopAudioMeterOnly();
    releaseAudioCapture();
    releaseWakeLock();

    broadcastState = 'idle';
    broadcastConfig = null;
    wentLive = false;
    reconnectAttempt = 0;
    reconnectStartedAt = 0;
    reconnectReason = '';
    el.reconnectBanner.classList.remove('show');
    announce(el.srReconnect, '');
    isMicMuted = false;
    autoPaused = false;
    resumePending = false;
    // The live text left in the draft will never be translated on this page: no "Translating..." row stays.
    if (draftEntryEl) draftEntryEl.remove();
    draftEntryEl = null;
    updateBroadcastUI();
    startStandbyPoll();
}

// iOS can end the mic track while the screen is locked or another app is in front.
function endBroadcastForLostAudio() {
    stopBroadcast({ silent: true });
    showError(
        'The broadcast stopped because the microphone was cut off while the screen was locked or another app was open. Press Reconnect to go live again.',
        { showReconnect: true }
    );
}

// ---------- Transcript Feed (Supporting both stacked & Editorial side-by-side) ----------
function clearEmptyPlaceholder() {
    if (el.transcriptEmpty) {
        el.transcriptEmpty.remove();
        el.transcriptEmpty = null;
    }
}

function currentTimestamp() {
    return new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit', hour12: false });
}

function updateDraftTranscript(text, speaker) {
    if (!text) return;
    clearEmptyPlaceholder();
    if (!draftEntryEl) {
        draftEntryEl = document.createElement('div');
        draftEntryEl.className = 'transcript-entry is-draft';

        const grid = document.createElement('div');
        grid.className = 'host-entry-grid';

        const margin = document.createElement('div');
        margin.className = 'host-entry-margin transcript-meta';
        const sp = document.createElement('span');
        sp.className = 'host-meta-speaker';
        const tm = document.createElement('span');
        tm.className = 'tabular host-meta-time';
        tm.textContent = 'Listening...';
        margin.appendChild(sp);
        margin.appendChild(tm);

        const src = document.createElement('div');
        src.className = 'host-entry-source transcript-source-text';

        const tgt = document.createElement('div');
        tgt.className = 'host-entry-target transcript-translated-text';
        tgt.style.color = 'var(--ink-muted)';
        tgt.textContent = 'Translating...';

        grid.appendChild(margin);
        grid.appendChild(src);
        grid.appendChild(tgt);
        draftEntryEl.appendChild(grid);
        el.transcriptFeed.appendChild(draftEntryEl);
    }
    draftEntryEl.querySelector('.host-meta-speaker').textContent = speaker || 'Speaker';
    draftEntryEl.querySelector('.host-entry-source').textContent = text;
    scrollTranscriptIfPinned();
}

// A translation gets its own finished row next to the source text it was made from (`original`).
// The draft row only shows live text that hasn't been translated yet: by the time a translation
// arrives, the draft usually shows the next chunk already, so the translation must not land there.
function finalizeTranscriptEntry(translatedText, speaker, original) {
    if (!translatedText) return;
    clearEmptyPlaceholder();

    const source = typeof original === 'string' ? original.trim() : '';
    let entry = source ? null : draftEntryEl; // no `original` (older server): fill the draft as before
    if (entry) {
        entry.classList.remove('is-draft');
        entry.querySelector('.host-meta-speaker').textContent = speaker || 'Speaker';
        entry.querySelector('.host-meta-time').textContent = currentTimestamp();
        const tgt = entry.querySelector('.host-entry-target');
        tgt.style.color = '';
        tgt.textContent = translatedText;
        draftEntryEl = null;
    } else {
        entry = document.createElement('div');
        entry.className = 'transcript-entry';

        const grid = document.createElement('div');
        grid.className = 'host-entry-grid';

        const margin = document.createElement('div');
        margin.className = 'host-entry-margin transcript-meta';
        const sp = document.createElement('span');
        sp.className = 'host-meta-speaker';
        sp.textContent = speaker || 'Speaker';
        const tm = document.createElement('span');
        tm.className = 'tabular host-meta-time';
        tm.textContent = currentTimestamp();
        margin.appendChild(sp);
        margin.appendChild(tm);

        const src = document.createElement('div');
        src.className = 'host-entry-source transcript-source-text';
        src.textContent = source;

        const tgt = document.createElement('div');
        tgt.className = 'host-entry-target transcript-translated-text';
        tgt.textContent = translatedText;

        grid.appendChild(margin);
        grid.appendChild(src);
        grid.appendChild(tgt);
        entry.appendChild(grid);
        // Finished rows stay above the live draft.
        if (draftEntryEl && draftEntryEl.parentNode === el.transcriptFeed) {
            el.transcriptFeed.insertBefore(entry, draftEntryEl);
        } else {
            el.transcriptFeed.appendChild(entry);
        }
        if (source) dropTranslatedTextFromDraft(source);
    }

    while (el.transcriptFeed.children.length > 100) {
        el.transcriptFeed.removeChild(el.transcriptFeed.firstElementChild);
    }
    scrollTranscriptIfPinned();
}

// If a translation arrives before the next transcript update, the draft still shows text just
// translated, so the source isn't shown twice:
// - the draft starts with it: drop those words (and the row, if nothing newer is left);
// - the draft is its end: a merged (carried) chunk, whose source starts with the words of an
//   earlier chunk that failed, and the draft only held the newer chunk; drop the row.
// A draft with other text (the next chunk, another speaker, or a new connection's text after a
// reconnect) is left alone.
function dropTranslatedTextFromDraft(source) {
    if (!draftEntryEl) return;
    const srcEl = draftEntryEl.querySelector('.host-entry-source');
    const draftWords = srcEl.textContent.trim().split(/\s+/);
    const doneWords = source.split(/\s+/);
    const startsWithDone = doneWords.length <= draftWords.length
        && doneWords.every((word, i) => word === draftWords[i]);
    const endsDone = draftWords.length < doneWords.length
        && draftWords.every((word, i) => word === doneWords[doneWords.length - draftWords.length + i]);
    if (!startsWithDone && !endsDone) return;
    const rest = startsWithDone ? draftWords.slice(doneWords.length).join(' ') : '';
    if (rest) {
        srcEl.textContent = rest;
    } else {
        draftEntryEl.remove();
        draftEntryEl = null;
    }
}

function scrollTranscriptIfPinned() {
    if (autoScroll) {
        el.transcriptFeed.scrollTop = el.transcriptFeed.scrollHeight;
    } else {
        el.scrollLatestBtn.classList.remove('hidden');
    }
}

// ---------- Events ----------
el.sessionName.addEventListener('input', () => {
    updateConfigSummary();
    scheduleMetadataSync();
});

el.toggleSetupBtn.addEventListener('click', () => {
    setupCollapsedManually = !el.configPanel.classList.contains('is-condensed');
    el.configPanel.classList.toggle('is-condensed', setupCollapsedManually);
    el.toggleSetupBtn.textContent = setupCollapsedManually ? 'Configure' : 'Hide';
});

el.randomSessionBtn.addEventListener('click', generateNewRoomCode);
el.copyBtn.addEventListener('click', copyShareLink);
el.shareBtn.addEventListener('click', shareListenerLink);
el.qrBtn.addEventListener('click', openQrModal);
el.closeQrBtn.addEventListener('click', () => closeModal(el.qrModal));
el.qrDoneBtn.addEventListener('click', () => closeModal(el.qrModal));
el.qrCopyBtn.addEventListener('click', copyShareLink);

el.sourceLang.addEventListener('change', () => {
    localStorage.setItem('rt_host_source_lang', el.sourceLang.value);
    updateConfigSummary();
    scheduleMetadataSync();
});
el.targetLang.addEventListener('change', () => {
    localStorage.setItem('rt_host_target_lang', el.targetLang.value);
    updateConfigSummary();
    scheduleMetadataSync();
});
el.ttsService.addEventListener('change', () => {
    localStorage.setItem('rt_host_tts_service', el.ttsService.value);
    updateConfigSummary();
    loadVoices(el.ttsService.value);
});

el.addSpeakerBtn.addEventListener('click', () => addSpeakerRow(speakerCount++, true));
el.audioSource.addEventListener('change', () => {
    if (isTestingMic) stopMicTest();
    localStorage.setItem('rt_host_audio_source', el.audioSource.value);
    updateAudioSourceUI();
});
el.testMicBtn.addEventListener('click', toggleMicTest);

el.muteMicBtn.addEventListener('click', () => {
    isMicMuted = !isMicMuted;
    syncRecorderWithMute();
    updateBroadcastUI();
});

el.startBtn.addEventListener('click', () => {
    if (isBroadcasting()) {
        if (currentListeners > 0) {
            el.stopModalBody.textContent = `${currentListeners} listener${currentListeners === 1 ? '' : 's'} currently connected. Stopping will end live audio for everyone in this room.`;
            openModal(el.stopModal, el.cancelStopBtn);
        } else {
            stopBroadcast();
        }
    } else if (broadcastState === 'idle') {
        startBroadcast();
    }
});

el.closeStopModalBtn.addEventListener('click', () => closeModal(el.stopModal));
el.cancelStopBtn.addEventListener('click', () => closeModal(el.stopModal));
el.confirmStopBtn.addEventListener('click', () => {
    closeModal(el.stopModal);
    stopBroadcast();
});

el.resumeBtn.addEventListener('click', requestResume);

el.reconnectBtn.addEventListener('click', () => {
    hideError();
    startBroadcast();
});

el.transcriptFeed.addEventListener('scroll', () => {
    const dist = el.transcriptFeed.scrollHeight - el.transcriptFeed.scrollTop - el.transcriptFeed.clientHeight;
    autoScroll = dist < 44;
    el.scrollLatestBtn.classList.toggle('hidden', autoScroll);
});

el.scrollLatestBtn.addEventListener('click', () => {
    autoScroll = true;
    el.transcriptFeed.scrollTop = el.transcriptFeed.scrollHeight;
    el.scrollLatestBtn.classList.add('hidden');
});

el.clearTranscriptBtn.addEventListener('click', () => {
    el.transcriptFeed.textContent = '';
    draftEntryEl = null;
    const p = document.createElement('p');
    p.className = 'transcript-empty';
    p.id = 'transcriptEmpty';
    p.textContent = 'Transcript cleared.';
    el.transcriptEmpty = p;
    el.transcriptFeed.appendChild(p);
});

document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape') {
        if (!el.qrModal.classList.contains('hidden')) closeModal(el.qrModal);
        if (!el.stopModal.classList.contains('hidden')) closeModal(el.stopModal);
    }
});

window.addEventListener('beforeunload', (e) => {
    if (isBroadcasting()) {
        e.preventDefault();
        e.returnValue = '';
    }
});

// The browser drops the wake lock whenever the page is hidden; take it back on return (not while auto-paused).
document.addEventListener('visibilitychange', () => {
    if (document.visibilityState !== 'visible' || !isBroadcasting()) return;
    if (micStream && micStream.getAudioTracks().some((t) => t.readyState === 'ended')) {
        endBroadcastForLostAudio();
        return;
    }
    requestWakeLock();
});

window.addEventListener('pagehide', releaseWakeLock);

window.addEventListener('pageshow', async (e) => {
    if (!e.persisted || !serverConfig.host_login_required) return;
    const currentUser = auth.currentUser || await waitForAuthReady().catch(() => null);
    if (!currentUser) {
        document.body.classList.add('auth-checking');
        await requireAuth();
    }
});

// ---------- Initialization ----------
async function init() {
    const [cfg, resolvedUser] = await Promise.all([
        fetch('/api/config').then((r) => (r.ok ? r.json() : null)).catch(() => null),
        waitForAuthReady().catch(() => null)
    ]);
    if (cfg) serverConfig = cfg;

    let user = resolvedUser;
    if (serverConfig.host_login_required && !user) {
        user = await requireAuth();
        if (!user) return;
    }

    document.body.classList.remove('auth-checking');
    if (!AudioUtils.supportsSystemAudioCapture()) {
        const sysOpt = el.audioSource.querySelector('option[value="system"]');
        if (sysOpt) {
            sysOpt.disabled = true;
            sysOpt.textContent = 'Tab / System audio (Chrome or Edge desktop only)';
        }
        el.audioSource.value = 'mic';
    } else {
        const savedSource = localStorage.getItem('rt_host_audio_source');
        if (savedSource === 'system' || savedSource === 'mic') {
            el.audioSource.value = savedSource;
        }
    }
    updateAudioSourceUI();
    updateShareUrl();

    await Promise.all([
        populateLanguages(),
        refreshMicList()
    ]);

    await ensureHostRoom();

    const savedService = localStorage.getItem('rt_host_tts_service');
    if (savedService && el.ttsService.querySelector(`option[value="${savedService}"]`)) {
        el.ttsService.value = savedService;
    } else {
        const defaultService = serverConfig.tts_provider || 'openai';
        el.ttsService.value = el.ttsService.querySelector(`option[value="${defaultService}"]`)
            ? defaultService
            : 'openai';
    }
    updateConfigSummary();

    if (user) {
        const [cloudKeys, cloudCtx, cloudTheme] = await Promise.all([
            getApiKeys().catch(() => null),
            getContextProfiles().catch(() => null),
            getUiTheme().catch(() => null)
        ]);
        if (cloudKeys) {
            const merged = { ...getStoredKeys(), ...cloudKeys };
            localStorage.setItem('rt_api_keys', JSON.stringify(merged));
        }
        if (cloudCtx && cloudCtx.profiles) {
            syncActiveContextToLocalStorage(cloudCtx.profiles, cloudCtx.activeProfile || '');
        }
        if (cloudTheme) window.RTTheme.set(cloudTheme);
    }

    updateContextBadge();

    if (!hasRequiredKeys(getStoredKeys())) {
        // Keep a refusal already shown (e.g. the room cap) in front: the host needs to read both.
        const earlier = el.errorBanner.classList.contains('show') ? `${el.errorText.textContent} ` : '';
        showError(`${earlier}Your API keys are not set up yet. Complete Guided setup or Settings to broadcast.`, { showKeyLinks: true });
    } else if (AudioUtils.isValidSessionCode(currentRoomCode)) {
        hideError();
    }

    await loadVoices(el.ttsService.value);
}

init();
