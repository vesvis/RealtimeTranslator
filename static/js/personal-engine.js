/**
 * Browser-only real-time translation engine (STT -> Buffer -> Translate -> TTS).
 * Talks directly to Deepgram, OpenAI, and ElevenLabs using the user's BYOK keys.
 * Reusable ES module with zero backend dependencies.
 */

// ============== Canonical Constants ==============

export const LANGUAGES = [
    { code: 'en', name: 'English' },
    { code: 'es', name: 'Spanish' },
    { code: 'fr', name: 'French' },
    { code: 'de', name: 'German' },
    { code: 'it', name: 'Italian' },
    { code: 'pt', name: 'Portuguese' },
    { code: 'ru', name: 'Russian' },
    { code: 'zh', name: 'Chinese' },
    { code: 'ja', name: 'Japanese' },
    { code: 'ko', name: 'Korean' },
    { code: 'ar', name: 'Arabic' },
    { code: 'tr', name: 'Turkish' },
    { code: 'nl', name: 'Dutch' },
    { code: 'pl', name: 'Polish' },
    { code: 'hi', name: 'Hindi' },
];

const LANG_NAME_BY_CODE = Object.fromEntries(LANGUAGES.map((l) => [l.code, l.name]));

export const OPENAI_VOICES = [
    { id: 'onyx', name: 'Onyx', description: 'Male - Deep, Authoritative' },
    { id: 'echo', name: 'Echo', description: 'Male - Warm, Soft' },
    { id: 'fable', name: 'Fable', description: 'Male - British, Expressive' },
    { id: 'alloy', name: 'Alloy', description: 'Neutral, Versatile' },
    { id: 'nova', name: 'Nova', description: 'Female - Energetic' },
    { id: 'shimmer', name: 'Shimmer', description: 'Female - Clear' },
];

const OPENAI_VOICE_IDS = new Set([
    'alloy', 'echo', 'fable', 'onyx', 'nova', 'shimmer', 'ash', 'sage', 'coral',
]);

export const DEEPGRAM_VOICES = [
    { id: 'aura-2-orion-en', name: 'Orion', description: 'Male - Strong, Confident' },
    { id: 'aura-2-arcas-en', name: 'Arcas', description: 'Male - Warm, Friendly' },
    { id: 'aura-2-apollo-en', name: 'Apollo', description: 'Male - Professional' },
    { id: 'aura-2-zeus-en', name: 'Zeus', description: 'Male - Authoritative' },
    { id: 'aura-2-orpheus-en', name: 'Orpheus', description: 'Male - Expressive' },
    { id: 'aura-2-atlas-en', name: 'Atlas', description: 'Male - Deep' },
    { id: 'aura-2-thalia-en', name: 'Thalia', description: 'Female - Vibrant' },
    { id: 'aura-2-andromeda-en', name: 'Andromeda', description: 'Female - Warm' },
    { id: 'aura-2-helena-en', name: 'Helena', description: 'Female - Clear' },
    { id: 'aura-2-luna-en', name: 'Luna', description: 'Female - Calm' },
];

export const DEEPGRAM_VOICE_MAP = {
    en: 'aura-2-orion-en',
    es: 'aura-2-celeste-es',
    fr: 'aura-2-agathe-fr',
    de: 'aura-2-viktoria-de',
    nl: 'aura-2-beatrix-nl',
    it: 'aura-2-livia-it',
    ja: 'aura-2-fujin-ja',
};

export const DEFAULT_ELEVENLABS_VOICE = '29vD33N1CtxCmqQRPOHJ';
export const DEFAULT_ELEVENLABS_MODEL = 'eleven_flash_v2_5';
export const DEFAULT_TRANSLATION_MODEL = 'gpt-4o-mini';

export const DEFAULT_STYLE_INSTRUCTIONS = `- Preserve the speaker's meaning, tone, and intent accurately.
- Favor natural, idiomatic phrasing in the target language over stiff word-for-word translation.
- Restructure long spoken sentences for clarity while keeping the speaker's logic intact.`;

export function buildSystemPrompt(sourceLangName, targetLangName, userInstructions = '') {
    const cleanedUser = typeof userInstructions === 'string'
        ? userInstructions.trim().slice(0, MAX_CONTEXT_CHARS)
        : '';

    const styleSection = cleanedUser
        ? `**DOMAIN, STYLE & TERMINOLOGY GUIDANCE (prioritize these over generic defaults):**\n${cleanedUser}`
        : `**STYLE & APPROACH:**\n${DEFAULT_STYLE_INSTRUCTIONS}`;

    return (
        `You are an expert simultaneous interpreter translating live spoken ${sourceLangName} into ${targetLangName}.\n\n` +
        `**TRANSLATION DIRECTION:** ${sourceLangName} → ${targetLangName}\n` +
        `You MUST output ONLY in ${targetLangName}. Ignore any conflicting language instructions.\n\n` +
        `**INPUT FORMAT:**\n` +
        `- [CONTEXT]: Previous source sentences (read-only, for continuity and pronoun/topic resolution).\n` +
        `- [TARGET_BATCH]: The current spoken text to translate.\n\n` +
        `**SPOKEN INTERPRETATION MECHANICS:**\n` +
        `1. Read the full [TARGET_BATCH] and locate main verbs before structuring clear target sentences.\n` +
        `2. Silently remove stuttering, false starts, filler words, and speech-recognition repetitions.\n` +
        `3. Infer and repair obvious speech-to-text mishearings from context.\n\n` +
        `${styleSection}\n\n` +
        `**OUTPUT FORMAT (REQUIRED):**\n` +
        `- Output ONLY the translation in ${targetLangName} as plain spoken text (no markdown, bullets, or notes).\n` +
        `- Put each distinct sentence on a NEW LINE.\n` +
        `- Insert "||" on its own line for major topic shifts or transitions.\n`
    );
}

export const DEFAULT_PROMPT = DEFAULT_STYLE_INSTRUCTIONS;

const ELEVENLABS_VOICE_ID_RE = /^[A-Za-z0-9_-]{1,64}$/;
const BREAK_TAG_RE = /\s*<break[^>]*\/>\s*/g;
const SENTENCE_SPLIT_RE = /^((?:[^.!?。？！؟।]|[.!?](?!\s|$))+?(?:[.!?]+(?=\s|$)|[。？！؟।]+))\s*/;
const NO_SPACE_SCRIPT_RE = /[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\u0e00-\u0e7f\u0e80-\u0eff\u1780-\u17ff\u1000-\u109f]/;
const PUNCT_WS_RE = /[\s.!?。？！؟।,;:'"()[\]{}\-—–]+/g;

const MIN_WORDS_TO_PROCESS = 3;
const MIN_NO_SPACE_CHARS = 4;
const MAX_CONTEXT_CHARS = 8000;
const MAX_DEEPGRAM_KEYTERMS = 50;
const MAX_DEEPGRAM_KEYTERM_EST_TOKENS = 280;
const MAX_DEEPGRAM_KEYTERM_QUERY_CHARS = 1400;
const MAX_STT_TERM_CHARS = 80;

const VOICE_CACHE_TTL_MS = 3600 * 1000;
const VOICE_CACHE_MAX = 128;
const REJECTED_MODEL_TTL_MS = 3600 * 1000;

const ELEVENLABS_BASE_URL = 'https://api.elevenlabs.io';
const OPENAI_BASE_URL = 'https://api.openai.com';
const DEEPGRAM_WS_BASE_URL = 'wss://api.deepgram.com';

// ============== Internal Helpers & Caches ==============

const voiceCache = new Map();       // `${service}:${keyHash}` -> { ts, voices }
const modelQuirks = new Map();      // model -> { temperature, maxKey, reasoning }
const rejectedModels = new Map();   // `${model}:${keyHash}` -> expiresAtMs

function nowMs() {
    return typeof performance !== 'undefined' && typeof performance.now === 'function'
        ? performance.now()
        : Date.now();
}

function cleanKey(val) {
    if (typeof val !== 'string') return '';
    let trimmed = val.trim();
    if ((trimmed.startsWith('"') && trimmed.endsWith('"')) || (trimmed.startsWith("'") && trimmed.endsWith("'"))) {
        trimmed = trimmed.slice(1, -1).trim();
    }
    trimmed = trimmed.replace(/^(?:Token|Bearer)\s+/i, '').trim();
    return trimmed && trimmed !== 'dummy_key' ? trimmed : '';
}

/**
 * Produce a short non-reversible hash for cache keys so raw API keys are never stored in Maps.
 */
async function hashKey(secret) {
    const input = String(secret || '');
    if (typeof globalThis.crypto !== 'undefined' && globalThis.crypto.subtle && typeof TextEncoder !== 'undefined') {
        try {
            const bytes = new TextEncoder().encode(input);
            const digest = await globalThis.crypto.subtle.digest('SHA-256', bytes);
            const arr = new Uint8Array(digest);
            let hex = '';
            for (let i = 0; i < 8; i++) {
                hex += arr[i].toString(16).padStart(2, '0');
            }
            return hex;
        } catch {
            // Fall through to synchronous JS hash fallback
        }
    }
    // Non-reversible 64-bit split FNV-1a fallback when WebCrypto subtle is unavailable (e.g. non-localhost HTTP)
    let h1 = 0x811c9dc5;
    let h2 = 0x01000193;
    for (let i = 0; i < input.length; i++) {
        const ch = input.charCodeAt(i);
        h1 = Math.imul(h1 ^ ch, 0x01000193);
        h2 = Math.imul(h2 ^ ((ch + i) & 0xff), 0x85ebca6b);
    }
    return ((h1 >>> 0).toString(16).padStart(8, '0')) + ((h2 >>> 0).toString(16).padStart(8, '0'));
}

function createCombinedSignal(parentSignal, timeoutMs) {
    const controller = new AbortController();
    let timer = null;

    const onParentAbort = () => controller.abort(parentSignal.reason);

    if (parentSignal) {
        if (parentSignal.aborted) {
            controller.abort(parentSignal.reason);
        } else {
            parentSignal.addEventListener('abort', onParentAbort, { once: true });
        }
    }

    if (timeoutMs > 0 && !controller.signal.aborted) {
        timer = setTimeout(() => {
            controller.abort(new Error('Request timed out'));
        }, timeoutMs);
    }

    return {
        signal: controller.signal,
        cleanup() {
            if (timer !== null) {
                clearTimeout(timer);
                timer = null;
            }
            if (parentSignal) {
                parentSignal.removeEventListener('abort', onParentAbort);
            }
        },
    };
}

export function getConfiguredTranslationModel() {
    try {
        if (typeof localStorage !== 'undefined') {
            const override = (localStorage.getItem('rt_personal_translation_model') || '').trim();
            if (override) return override;
        }
    } catch {
        // Ignore storage errors in restricted environments
    }
    return DEFAULT_TRANSLATION_MODEL;
}

export function clearCaches() {
    voiceCache.clear();
    modelQuirks.clear();
    rejectedModels.clear();
}

export function getLanguageName(code, fallback = 'English') {
    const normalized = typeof code === 'string' ? code.trim().toLowerCase() : '';
    return LANG_NAME_BY_CODE[normalized] || fallback;
}

// ============== Text & Voice Utilities ==============

export function hasMinimumContent(text) {
    const cleaned = (typeof text === 'string' ? text : '').trim();
    if (!cleaned) return false;
    if (NO_SPACE_SCRIPT_RE.test(cleaned)) {
        const contentChars = cleaned.replace(PUNCT_WS_RE, '');
        return contentChars.length >= MIN_NO_SPACE_CHARS;
    }
    return cleaned.split(/\s+/).length >= MIN_WORDS_TO_PROCESS;
}

export function effectiveWordUnits(text) {
    const cleaned = (typeof text === 'string' ? text : '').trim();
    if (!cleaned) return 0;
    if (NO_SPACE_SCRIPT_RE.test(cleaned)) {
        const contentChars = cleaned.replace(PUNCT_WS_RE, '');
        return Math.max(1, Math.floor((contentChars.length + 1) / 2));
    }
    return cleaned.split(/\s+/).length;
}

export function formatTextForTts(text) {
    return String(text || '')
        .replace(/\s*\|\|\s*/g, ' <break time="1.5s"/> ')
        .replace(/\n+/g, ' <break time="0.5s"/> ')
        .replace(/\s+/g, ' ')
        .trim();
}

export function cleanPlainTtsText(text) {
    return String(text || '')
        .replace(/\s*\|\|\s*/g, '... ')
        .replace(/\s+/g, ' ')
        .trim();
}

export function isValidVoiceForService(vid, service, targetLang = 'en') {
    if (typeof vid !== 'string') return false;
    const trimmed = vid.trim();
    if (!trimmed) return false;

    const svc = String(service || '').trim().toLowerCase();
    if (svc === 'openai') {
        return OPENAI_VOICE_IDS.has(trimmed);
    }
    if (svc === 'deepgram') {
        if (!trimmed.startsWith('aura-')) return false;
        const lastDash = trimmed.lastIndexOf('-');
        if (lastDash !== -1) {
            const suffix = trimmed.slice(lastDash + 1);
            if (suffix.length === 2 && /^[a-zA-Z]{2}$/.test(suffix)) {
                return suffix.toLowerCase() === String(targetLang || 'en').trim().toLowerCase();
            }
        }
        return true;
    }
    if (svc === 'elevenlabs') {
        if (trimmed.startsWith('aura-') || OPENAI_VOICE_IDS.has(trimmed)) return false;
        return ELEVENLABS_VOICE_ID_RE.test(trimmed);
    }
    return false;
}

export function resolveVoiceForService(service, voiceId, targetLang = 'en') {
    const svc = String(service || 'elevenlabs').trim().toLowerCase();
    const lang = String(targetLang || 'en').trim().toLowerCase();

    if (voiceId && isValidVoiceForService(voiceId, svc, lang)) {
        return voiceId.trim();
    }
    if (svc === 'deepgram') {
        return DEEPGRAM_VOICE_MAP[lang] || 'aura-2-orion-en';
    }
    if (svc === 'openai') {
        return 'onyx';
    }
    return DEFAULT_ELEVENLABS_VOICE;
}

// ============== TranslationBuffer ==============

export class TranslationBuffer {
    constructor({ timeoutMs = 15000, batchThreshold = 10, nowFn = null } = {}) {
        this.pendingText = '';
        this.sentenceQueue = [];
        this.lastFlushTime = null;
        this.history = [];
        this.timeoutMs = timeoutMs;
        this.batchThreshold = batchThreshold;
        this.currentSpeaker = 0;
        this._now = typeof nowFn === 'function' ? nowFn : nowMs;
    }

    hasPending() {
        return this.sentenceQueue.length > 0 || this.pendingText.trim().length > 0;
    }

    addSegment(text, speakerId = 0) {
        const cleaned = (typeof text === 'string' ? text : '').trim();
        if (!cleaned) return;

        const wasEmpty = !this.hasPending();
        this.pendingText = this.pendingText ? `${this.pendingText} ${cleaned}`.trim() : cleaned;
        this.currentSpeaker = speakerId;
        if (wasEmpty) {
            this.lastFlushTime = this._now();
        }
        this._extractSentences();
    }

    _extractSentences() {
        while (this.pendingText) {
            const match = SENTENCE_SPLIT_RE.exec(this.pendingText);
            if (!match) break;
            const sentence = match[1].trim();
            if (sentence) {
                this.sentenceQueue.push(sentence);
            }
            this.pendingText = this.pendingText.slice(match[0].length).trim();
        }
    }

    isTimedOut() {
        if (!this.hasPending() || this.lastFlushTime === null) return false;
        return (this._now() - this.lastFlushTime) >= this.timeoutMs;
    }

    shouldFlush() {
        if (!this.hasPending()) return false;
        if (this.sentenceQueue.length > 0) {
            const totalUnits = this.sentenceQueue.reduce((sum, s) => sum + effectiveWordUnits(s), 0);
            if (totalUnits >= this.batchThreshold || this.sentenceQueue.length >= 2) {
                return true;
            }
        }
        return this.isTimedOut();
    }

    getBufferContent() {
        const queued = this.sentenceQueue.join(' ');
        if (this.pendingText) {
            return queued ? `${queued} ${this.pendingText}`.trim() : this.pendingText.trim();
        }
        return queued;
    }

    getWordCount() {
        const content = this.getBufferContent();
        return content ? effectiveWordUnits(content) : 0;
    }

    getTimeElapsedMs() {
        if (this.lastFlushTime === null) return 0;
        return Math.max(0, this._now() - this.lastFlushTime);
    }

    flush({ forceAll = false } = {}) {
        let content = '';
        if (forceAll) {
            const parts = [...this.sentenceQueue];
            if (this.pendingText.trim()) {
                parts.push(this.pendingText.trim());
            }
            content = parts.join(' ').trim();
            this.sentenceQueue = [];
            this.pendingText = '';
        } else if (this.sentenceQueue.length > 0) {
            content = this.sentenceQueue.join(' ').trim();
            this.sentenceQueue = [];
        } else if (this.pendingText.trim()) {
            content = this.pendingText.trim();
            this.pendingText = '';
        }

        const history = [...this.history];
        const speakerId = this.currentSpeaker;

        if (content) {
            this.history.push(content);
            if (this.history.length > 5) {
                this.history.shift();
            }
        }

        this.lastFlushTime = this.hasPending() ? this._now() : null;
        return { content, speakerId, history };
    }
}

// ============== Direct Client-Side Voice Listing ==============

export async function fetchVoices(service, keys = {}, options = {}) {
    const svc = String(service || 'elevenlabs').trim().toLowerCase();
    const {
        refresh = false,
        fetchImpl = globalThis.fetch,
        timeoutMs = 10000,
        nowFn = nowMs,
    } = options;

    if (svc === 'openai') {
        return { voices: OPENAI_VOICES.map((v) => ({ ...v })) };
    }

    if (svc === 'deepgram') {
        // Static Aura-2 catalog avoids CORS failures against Deepgram's /v1/models endpoint
        return { voices: DEEPGRAM_VOICES.map((v) => ({ ...v })) };
    }

    if (svc !== 'elevenlabs') {
        return { voices: [], error: 'Unknown voice service' };
    }

    const apiKey = cleanKey(keys?.elevenlabs);
    if (!apiKey) {
        return { voices: [], error: 'API key required' };
    }

    const cacheKey = `elevenlabs:${await hashKey(apiKey)}`;
    const now = nowFn();

    if (!refresh && voiceCache.has(cacheKey)) {
        const entry = voiceCache.get(cacheKey);
        if (now - entry.ts < VOICE_CACHE_TTL_MS) {
            return { voices: entry.voices.map((v) => ({ ...v })) };
        }
        voiceCache.delete(cacheKey);
    }

    const { signal, cleanup } = createCombinedSignal(options.signal || null, timeoutMs);
    try {
        const res = await fetchImpl(`${ELEVENLABS_BASE_URL}/v1/voices`, {
            method: 'GET',
            headers: { 'xi-api-key': apiKey },
            signal,
        });
        if (!res.ok) {
            return {
                voices: [],
                error: res.status === 401 ? 'Invalid ElevenLabs API key' : `HTTP ${res.status}`,
            };
        }
        const data = await res.json();
        const voices = [];
        for (const v of (data?.voices || [])) {
            const vid = v?.voice_id;
            if (!vid) continue;
            const labels = v.labels || {};
            let desc = labels.description || v.category || 'generated';
            const gender = labels.gender || '';
            const accent = labels.accent || '';
            if (gender || accent) {
                desc = `${gender} ${accent} - ${desc}`.trim().replace(/\s+/g, ' ');
            }
            voices.push({
                id: vid,
                name: v.name || vid,
                description: desc,
            });
        }

        if (voices.length > 0) {
            // Evict expired entries, then oldest if over cap
            const writeNow = nowFn();
            for (const [k, entry] of voiceCache.entries()) {
                if (writeNow - entry.ts >= VOICE_CACHE_TTL_MS) {
                    voiceCache.delete(k);
                }
            }
            if (!voiceCache.has(cacheKey) && voiceCache.size >= VOICE_CACHE_MAX) {
                let oldestKey = null;
                let oldestTs = Infinity;
                for (const [k, entry] of voiceCache.entries()) {
                    if (entry.ts < oldestTs) {
                        oldestTs = entry.ts;
                        oldestKey = k;
                    }
                }
                if (oldestKey !== null) voiceCache.delete(oldestKey);
            }
            voiceCache.set(cacheKey, { ts: writeNow, voices });
        }

        return { voices: voices.map((v) => ({ ...v })) };
    } catch {
        return { voices: [], error: 'Could not reach ElevenLabs' };
    } finally {
        cleanup();
    }
}

// ============== Direct Deepgram Live STT ==============

function estimateKeytermTokens(term) {
    // Conservative estimate for multilingual/hyphenated terms so we never trip Deepgram Nova-3's 500-token cap
    const separators = (term.match(/[\s\-''’.,/]+/g) || []).length;
    return Math.max(1, Math.ceil(term.length / 3)) + separators;
}

function sanitizeDeepgramKeyterms(raw) {
    const items = Array.isArray(raw)
        ? raw.map((x) => (typeof x === 'string' || typeof x === 'number' ? String(x) : ''))
        : (typeof raw === 'string' ? raw.split(/[\r\n,;]+/) : []);
    const out = [];
    const seen = new Set();
    let estTokens = 0;
    let queryChars = 0;
    for (const item of items) {
        const term = item
            .replace(/\s+/g, ' ')
            .trim()
            .replace(/:[-+]?\d+(?:\.\d+)?$/, '')
            .replace(/[,;]/g, '')
            .slice(0, MAX_STT_TERM_CHARS)
            .trim();
        if (!term) continue;
        const key = term.toLowerCase();
        if (seen.has(key)) continue;

        const termTokens = estimateKeytermTokens(term);
        const termQueryChars = encodeURIComponent(term).length + 9; // '&keyterm='
        if (
            out.length >= MAX_DEEPGRAM_KEYTERMS
            || (estTokens + termTokens) > MAX_DEEPGRAM_KEYTERM_EST_TOKENS
            || (queryChars + termQueryChars) > MAX_DEEPGRAM_KEYTERM_QUERY_CHARS
        ) {
            break;
        }

        seen.add(key);
        out.push(term);
        estTokens += termTokens;
        queryChars += termQueryChars;
    }
    return out;
}

export class DeepgramLiveSTT {
    constructor({
        apiKey,
        language = 'tr',
        diarize = false,
        interimResults = true,
        endpointing = 300,
        keyterms = [],
        encoding = null,
        sampleRate = null,
        channels = null,
        keepAliveMs = 6000,
        connectTimeoutMs = 10000,
        drainTimeoutMs = 450,
        onReady = null,
        onTranscript = null,
        onError = null,
        onClose = null,
        WebSocketImpl = globalThis.WebSocket,
    } = {}) {
        this._apiKey = cleanKey(apiKey);
        this._language = (language || 'tr').trim().toLowerCase();
        this._diarize = Boolean(diarize);
        this._interimResults = Boolean(interimResults);
        this._endpointing = endpointing;
        this._keyterms = sanitizeDeepgramKeyterms(keyterms);
        this._encoding = typeof encoding === 'string' && encoding.trim() ? encoding.trim() : null;
        this._sampleRate = Number.isFinite(Number(sampleRate)) && Number(sampleRate) > 0 ? Number(sampleRate) : null;
        this._channels = Number.isFinite(Number(channels)) && Number(channels) > 0 ? Number(channels) : null;
        this._keepAliveMs = keepAliveMs;
        this._connectTimeoutMs = connectTimeoutMs;
        this._drainTimeoutMs = drainTimeoutMs;
        this._onReady = onReady;
        this._onTranscript = onTranscript;
        this._onError = onError;
        this._onClose = onClose;
        this._WebSocketImpl = WebSocketImpl;

        this._ws = null;
        this._keepAliveTimer = null;
        this._connectTimer = null;
        this._opened = false;
        this._stopping = false;
        this._errorReported = false;
        this._closedEmitted = false;
        this._drainResolver = null;
    }

    buildUrl({ includeKeyterms = true } = {}) {
        const params = new URLSearchParams({
            model: 'nova-3',
            language: this._language,
            smart_format: 'true',
            punctuate: 'true',
            interim_results: this._interimResults ? 'true' : 'false',
            endpointing: String(this._endpointing),
        });
        if (this._encoding) {
            params.set('encoding', this._encoding);
        }
        if (this._sampleRate) {
            params.set('sample_rate', String(this._sampleRate));
        }
        if (this._channels) {
            params.set('channels', String(this._channels));
        }
        if (this._diarize) {
            params.set('diarize', 'true');
            params.set('diarize_version', '3');
        }
        if (includeKeyterms) {
            for (const term of this._keyterms) {
                params.append('keyterm', term);
            }
        }
        return `${DEEPGRAM_WS_BASE_URL}/v1/listen?${params.toString()}`;
    }

    _clearTimers() {
        if (this._keepAliveTimer !== null) {
            clearInterval(this._keepAliveTimer);
            this._keepAliveTimer = null;
        }
        if (this._connectTimer !== null) {
            clearTimeout(this._connectTimer);
            this._connectTimer = null;
        }
    }

    _reportError(message) {
        if (this._errorReported || this._stopping) return;
        this._errorReported = true;
        try {
            this._onError?.(message);
        } catch {
            // Isolate callback errors
        }
    }

    _emitClose(event) {
        if (this._closedEmitted) return;
        this._closedEmitted = true;
        try {
            this._onClose?.(event);
        } catch {
            // Isolate callback errors
        }
    }

    async start() {
        if (!this._apiKey) {
            this._reportError('Missing Deepgram API key. Add it in Settings first.');
            return false;
        }
        if (typeof this._WebSocketImpl !== 'function') {
            this._reportError('WebSocket is not supported in this environment.');
            return false;
        }

        this._stopping = false;
        this._opened = false;
        this._errorReported = false;
        this._closedEmitted = false;

        const hasKeyterms = this._keyterms.length > 0;
        const connected = await this._connectOnce({
            includeKeyterms: hasKeyterms,
            suppressPreOpenError: hasKeyterms,
        });
        if (connected || this._stopping || this._opened || !hasKeyterms) {
            return connected;
        }

        // Retry once without keyterms in case Deepgram rejected handshake query params (e.g. token limit)
        this._errorReported = false;
        this._closedEmitted = false;
        return this._connectOnce({
            includeKeyterms: false,
            suppressPreOpenError: false,
        });
    }

    _connectOnce({ includeKeyterms = true, suppressPreOpenError = false } = {}) {
        return new Promise((resolve) => {
            let settled = false;
            const settle = (ok) => {
                if (settled) return;
                settled = true;
                if (this._connectTimer !== null) {
                    clearTimeout(this._connectTimer);
                    this._connectTimer = null;
                }
                resolve(ok);
            };

            let ws;
            try {
                ws = new this._WebSocketImpl(this.buildUrl({ includeKeyterms }), ['token', this._apiKey]);
            } catch {
                if (!suppressPreOpenError) {
                    this._reportError('Could not open Deepgram speech recognition connection.');
                }
                settle(false);
                return;
            }
            this._ws = ws;

            this._connectTimer = setTimeout(() => {
                if (!this._opened && !this._stopping) {
                    if (!suppressPreOpenError) {
                        this._reportError('Timed out connecting to Deepgram speech recognition. Check your Deepgram API key and network.');
                    }
                    try { ws.close(); } catch {}
                    settle(false);
                }
            }, this._connectTimeoutMs);

            ws.onopen = () => {
                if (this._stopping) {
                    try { ws.close(1000, 'Stopped'); } catch {}
                    settle(false);
                    return;
                }
                this._opened = true;
                this._keepAliveTimer = setInterval(() => {
                    const openState = this._WebSocketImpl.OPEN ?? 1;
                    if (this._ws === ws && ws.readyState === openState && !this._stopping) {
                        try {
                            ws.send(JSON.stringify({ type: 'KeepAlive' }));
                        } catch {
                            // Handled by onerror/onclose
                        }
                    }
                }, this._keepAliveMs);

                try {
                    this._onReady?.();
                } catch {
                    // Isolate callback errors
                }
                settle(true);
            };

            ws.onmessage = (event) => {
                if (typeof event?.data !== 'string') return;
                let msg;
                try {
                    msg = JSON.parse(event.data);
                } catch {
                    return;
                }
                if (!msg || typeof msg !== 'object') return;

                if (msg.type === 'Error' || msg.err_code || msg.error) {
                    this._reportError('Deepgram speech recognition reported an error. Check your Deepgram API key.');
                    return;
                }

                const alt = msg.channel?.alternatives?.[0];
                if (!alt) return;
                const transcript = typeof alt.transcript === 'string' ? alt.transcript : '';
                if (!transcript) return;

                const confidence = typeof alt.confidence === 'number' ? alt.confidence : null;
                const rawSpeaker = alt.words?.[0]?.speaker ?? alt.speaker ?? null;
                const speaker = rawSpeaker !== null && rawSpeaker !== undefined ? Number(rawSpeaker) : null;

                try {
                    this._onTranscript?.({
                        transcript,
                        isFinal: Boolean(msg.is_final),
                        speechFinal: Boolean(msg.speech_final),
                        confidence,
                        speaker: Number.isFinite(speaker) ? speaker : null,
                        raw: msg,
                    });
                } catch {
                    // Isolate callback errors
                }
            };

            ws.onerror = () => {
                if (!this._opened && !this._stopping) {
                    if (!suppressPreOpenError) {
                        this._reportError('Could not connect to Deepgram speech recognition. Check your Deepgram API key and internet connection.');
                    }
                    settle(false);
                }
            };

            ws.onclose = (event) => {
                this._clearTimers();
                if (this._ws === ws) {
                    this._ws = null;
                }
                if (this._drainResolver) {
                    const done = this._drainResolver;
                    this._drainResolver = null;
                    done();
                }
                const preOpenSuppressed = !this._opened && suppressPreOpenError;
                if (!this._stopping && !this._errorReported && !preOpenSuppressed) {
                    if (!this._opened) {
                        this._reportError('Deepgram rejected the connection. Check your Deepgram API key in Settings.');
                    } else if (event?.code === 1008 || event?.code === 4001 || event?.code === 4003) {
                        this._reportError('Deepgram rejected the API key. Check your Deepgram key in Settings.');
                    } else if (event?.code !== 1000) {
                        this._reportError('Speech recognition disconnected unexpectedly.');
                    }
                }
                settle(false);
                if (!preOpenSuppressed) {
                    this._emitClose(event);
                }
            };
        });
    }

    send(audioChunk) {
        const ws = this._ws;
        const openState = this._WebSocketImpl?.OPEN ?? 1;
        if (!ws || ws.readyState !== openState || this._stopping) return false;
        try {
            ws.send(audioChunk);
            return true;
        } catch {
            return false;
        }
    }

    finalize() {
        const ws = this._ws;
        const openState = this._WebSocketImpl?.OPEN ?? 1;
        if (!ws || ws.readyState !== openState || this._stopping) return false;
        try {
            ws.send(JSON.stringify({ type: 'Finalize' }));
            return true;
        } catch {
            return false;
        }
    }

    async stop() {
        if (this._stopping) return;
        this._stopping = true;
        this._clearTimers();

        const ws = this._ws;
        if (!ws) return;

        const openState = this._WebSocketImpl?.OPEN ?? 1;
        const connectingState = this._WebSocketImpl?.CONNECTING ?? 0;

        if (ws.readyState === openState) {
            try {
                ws.send(JSON.stringify({ type: 'CloseStream' }));
            } catch {
                // Ignore send errors on closing socket
            }

            if (this._drainTimeoutMs > 0) {
                await new Promise((resolve) => {
                    const timer = setTimeout(() => {
                        this._drainResolver = null;
                        resolve();
                    }, this._drainTimeoutMs);
                    this._drainResolver = () => {
                        clearTimeout(timer);
                        resolve();
                    };
                });
            }

            if (this._ws === ws && ws.readyState === openState) {
                try {
                    ws.close(1000, 'Session stopped');
                } catch {
                    // Ignore close errors
                }
            }
        } else if (ws.readyState === connectingState) {
            try {
                ws.close();
            } catch {
                // Ignore close errors
            }
        }

        this._ws = null;
    }
}

// ============== Direct OpenAI Translation ==============

export function constructPayload(history = [], current = '') {
    const parts = [];
    if (Array.isArray(history) && history.length > 0) {
        parts.push('[CONTEXT]');
        for (const segment of history.slice(-3)) {
            parts.push(segment);
        }
        parts.push('[/CONTEXT]');
        parts.push('');
    }
    parts.push('[TARGET_BATCH]');
    parts.push(current);
    parts.push('[/TARGET_BATCH]');
    return parts.join('\n');
}

function getModelQuirks(model) {
    if (!modelQuirks.has(model)) {
        const newer = /^(gpt-[5-9]|o\d)/.test(model);
        modelQuirks.set(model, {
            temperature: true,
            maxKey: 'max_tokens',
            reasoning: newer,
        });
    }
    return modelQuirks.get(model);
}

function isModelRejected(rejectKey, now) {
    const expires = rejectedModels.get(rejectKey);
    if (expires === undefined) return false;
    if (expires <= now) {
        rejectedModels.delete(rejectKey);
        return false;
    }
    return true;
}

function markModelRejected(rejectKey, now) {
    for (const [k, exp] of rejectedModels.entries()) {
        if (exp <= now) rejectedModels.delete(k);
    }
    rejectedModels.set(rejectKey, now + REJECTED_MODEL_TTL_MS);
}

class HttpStatusError extends Error {
    constructor(status, message) {
        super(message || `HTTP ${status}`);
        this.status = status;
    }
}

async function chatOnce({
    apiKey,
    model,
    messages,
    temperature,
    maxTokens,
    timeoutMs,
    signal,
    fetchImpl,
}) {
    const q = getModelQuirks(model);
    let lastError = null;

    for (let attempt = 0; attempt < 4; attempt++) {
        const body = { model, messages };
        if (q.temperature) {
            body.temperature = temperature;
        }
        if (q.maxKey === 'max_tokens') {
            body.max_tokens = maxTokens;
        } else {
            body.max_completion_tokens = maxTokens;
        }
        if (q.reasoning) {
            body.reasoning_effort = 'none';
        }

        const { signal: reqSignal, cleanup } = createCombinedSignal(signal, timeoutMs);
        let res;
        try {
            res = await fetchImpl(`${OPENAI_BASE_URL}/v1/chat/completions`, {
                method: 'POST',
                headers: {
                    Authorization: `Bearer ${apiKey}`,
                    'Content-Type': 'application/json',
                },
                body: JSON.stringify(body),
                signal: reqSignal,
            });
        } finally {
            cleanup();
        }

        if (res.ok) {
            const data = await res.json();
            const content = data?.choices?.[0]?.message?.content;
            return typeof content === 'string' ? content.trim() : '';
        }

        let errMsg = '';
        try {
            const errJson = await res.json();
            errMsg = String(errJson?.error?.message || '');
        } catch {
            try {
                errMsg = await res.text();
            } catch {
                errMsg = '';
            }
        }

        const err = new HttpStatusError(res.status, errMsg);
        lastError = err;

        if (res.status !== 400) {
            throw err;
        }

        const lower = errMsg.toLowerCase();
        if (lower.includes('max_tokens') && q.maxKey === 'max_tokens') {
            q.maxKey = 'max_completion_tokens';
        } else if (lower.includes('temperature') && q.temperature) {
            q.temperature = false;
        } else if (lower.includes('reasoning') && q.reasoning) {
            q.reasoning = false;
        } else {
            throw err;
        }
    }

    throw lastError;
}

export async function translateSegment({
    text,
    history = [],
    sourceLangName = 'Turkish',
    targetLangName = 'English',
    userContext = '',
    apiKey = '',
    model = null,
    fallbackModel = DEFAULT_TRANSLATION_MODEL,
    basePrompt = DEFAULT_PROMPT,
    temperature = 0.3,
    maxTokens = 500,
    timeoutMs = 20000,
    signal = null,
    onWarning = null,
    fetchImpl = globalThis.fetch,
    nowFn = nowMs,
} = {}) {
    const key = cleanKey(apiKey);
    if (!key) {
        onWarning?.('Translation skipped: missing OpenAI API key.');
        return null;
    }
    if (!text || !String(text).trim()) {
        return null;
    }
    if (signal?.aborted) {
        return null;
    }

    const safeContext = typeof userContext === 'string'
        ? userContext.trim().slice(0, MAX_CONTEXT_CHARS)
        : '';

    const systemPrompt = buildSystemPrompt(sourceLangName, targetLangName, safeContext);
    const userContent = constructPayload(history, String(text).trim());
    const messages = [
        { role: 'system', content: systemPrompt },
        { role: 'user', content: userContent },
    ];

    const primaryModel = (model || getConfiguredTranslationModel() || DEFAULT_TRANSLATION_MODEL).trim();
    const fallback = (fallbackModel || DEFAULT_TRANSLATION_MODEL).trim();
    const keyHash = await hashKey(key);
    const rejectKey = `${primaryModel}:${keyHash}`;

    const run = (chosenModel) => chatOnce({
        apiKey: key,
        model: chosenModel,
        messages,
        temperature,
        maxTokens,
        timeoutMs,
        signal,
        fetchImpl,
    });

    try {
        let translated;
        if (primaryModel !== fallback && isModelRejected(rejectKey, nowFn())) {
            translated = await run(fallback);
        } else {
            try {
                translated = await run(primaryModel);
            } catch (err) {
                const status = err?.status;
                if (primaryModel !== fallback && (status === 400 || status === 403 || status === 404)) {
                    if (status === 403 || status === 404) {
                        markModelRejected(rejectKey, nowFn());
                    }
                    translated = await run(fallback);
                } else {
                    throw err;
                }
            }
        }
        return translated || null;
    } catch (err) {
        if (signal?.aborted) {
            return null;
        }
        const status = err?.status;
        if (status === 401) {
            onWarning?.('OpenAI rejected the API key. Check your OpenAI key in Settings.');
        } else if (status === 429) {
            onWarning?.('OpenAI rate limit or quota reached for a segment.');
        } else {
            onWarning?.('Translation failed for a segment. Please check your OpenAI key or connection.');
        }
        return null;
    }
}

// ============== Direct Client-Side TTS ==============

async function synthesizeElevenLabs({
    text,
    voiceId,
    targetLang,
    apiKey,
    speed,
    model,
    timeoutMs,
    signal,
    fetchImpl,
}) {
    const key = cleanKey(apiKey);
    if (!key) return null;

    const resolvedVoice = resolveVoiceForService('elevenlabs', voiceId, targetLang);
    if (!ELEVENLABS_VOICE_ID_RE.test(resolvedVoice)) return null;

    const activeModel = (model || DEFAULT_ELEVENLABS_MODEL).trim();
    const v3OrV4 = activeModel.startsWith('eleven_v3') || activeModel.startsWith('eleven_v4');
    const voiceSettings = { stability: 0.5, similarity_boost: 0.75 };

    let finalText = formatTextForTts(text);
    if (v3OrV4) {
        finalText = finalText.replace(BREAK_TAG_RE, ' ... ').trim();
    } else {
        voiceSettings.speed = Math.max(0.7, Math.min(1.2, Number(speed) || 1.0));
    }
    if (!finalText) return null;

    const body = {
        text: finalText,
        model_id: activeModel,
        voice_settings: voiceSettings,
    };

    const englishOnly = activeModel === 'eleven_turbo_v2'
        || activeModel === 'eleven_flash_v2'
        || activeModel === 'eleven_monolingual_v1';
    if (targetLang && !englishOnly && !activeModel.includes('multilingual_v2')) {
        body.language_code = targetLang;
    }

    const { signal: reqSignal, cleanup } = createCombinedSignal(signal, timeoutMs);
    try {
        const res = await fetchImpl(
            `${ELEVENLABS_BASE_URL}/v1/text-to-speech/${encodeURIComponent(resolvedVoice)}?output_format=mp3_44100_128`,
            {
                method: 'POST',
                headers: {
                    'xi-api-key': key,
                    'Content-Type': 'application/json',
                    Accept: 'audio/mpeg',
                },
                body: JSON.stringify(body),
                signal: reqSignal,
            }
        );
        if (!res.ok) return null;
        const buf = await res.arrayBuffer();
        if (!buf || buf.byteLength === 0) return null;
        return new Blob([buf], { type: 'audio/mpeg' });
    } catch {
        return null;
    } finally {
        cleanup();
    }
}

async function synthesizeOpenAI({
    text,
    voiceId,
    targetLang,
    apiKey,
    timeoutMs,
    signal,
    fetchImpl,
}) {
    const key = cleanKey(apiKey);
    if (!key) return null;

    const cleanText = cleanPlainTtsText(text);
    if (!cleanText) return null;

    const resolvedVoice = resolveVoiceForService('openai', voiceId, targetLang);
    const { signal: reqSignal, cleanup } = createCombinedSignal(signal, timeoutMs);
    try {
        const res = await fetchImpl(`${OPENAI_BASE_URL}/v1/audio/speech`, {
            method: 'POST',
            headers: {
                Authorization: `Bearer ${key}`,
                'Content-Type': 'application/json',
            },
            body: JSON.stringify({
                model: 'tts-1',
                voice: resolvedVoice,
                input: cleanText,
                response_format: 'mp3',
            }),
            signal: reqSignal,
        });
        if (!res.ok) return null;
        const buf = await res.arrayBuffer();
        if (!buf || buf.byteLength === 0) return null;
        return new Blob([buf], { type: 'audio/mpeg' });
    } catch {
        return null;
    } finally {
        cleanup();
    }
}

function synthesizeDeepgramWs({
    text,
    voiceId,
    targetLang,
    apiKey,
    timeoutMs = 15000,
    signal = null,
    WebSocketImpl = globalThis.WebSocket,
}) {
    const key = cleanKey(apiKey);
    const cleanText = cleanPlainTtsText(text);
    if (!key || !cleanText || typeof WebSocketImpl !== 'function' || signal?.aborted) {
        return Promise.resolve(null);
    }

    const resolvedVoice = resolveVoiceForService('deepgram', voiceId, targetLang);
    const params = new URLSearchParams({
        model: resolvedVoice,
        encoding: 'mp3',
    });
    const url = `${DEEPGRAM_WS_BASE_URL}/v1/speak?${params.toString()}`;

    return new Promise((resolve) => {
        const chunks = [];
        let settled = false;
        let ws = null;
        let timer = null;

        const finish = (blob) => {
            if (settled) return;
            settled = true;
            if (timer !== null) {
                clearTimeout(timer);
                timer = null;
            }
            if (signal) {
                signal.removeEventListener('abort', onAbort);
            }
            if (ws) {
                const socket = ws;
                ws = null;
                try {
                    const openState = WebSocketImpl.OPEN ?? 1;
                    if (socket.readyState === openState) {
                        socket.send(JSON.stringify({ type: 'Close' }));
                    }
                    socket.close(1000);
                } catch {
                    // Ignore close errors
                }
            }
            resolve(blob);
        };

        const onAbort = () => finish(null);
        if (signal) {
            signal.addEventListener('abort', onAbort, { once: true });
        }

        timer = setTimeout(() => finish(null), timeoutMs);

        try {
            ws = new WebSocketImpl(url, ['token', key]);
            ws.binaryType = 'arraybuffer';
        } catch {
            finish(null);
            return;
        }

        ws.onopen = () => {
            if (settled) return;
            try {
                ws.send(JSON.stringify({ type: 'Speak', text: cleanText }));
                ws.send(JSON.stringify({ type: 'Flush' }));
            } catch {
                finish(null);
            }
        };

        ws.onmessage = (event) => {
            if (settled) return;
            const data = event?.data;
            if (typeof data === 'string') {
                let msg;
                try {
                    msg = JSON.parse(data);
                } catch {
                    return;
                }
                if (msg?.type === 'Flushed') {
                    const blob = chunks.length > 0 ? new Blob(chunks, { type: 'audio/mpeg' }) : null;
                    finish(blob);
                } else if (msg?.type === 'Error' || msg?.err_code) {
                    finish(null);
                }
                return;
            }

            if (data instanceof ArrayBuffer) {
                if (data.byteLength > 0) chunks.push(data);
            } else if (ArrayBuffer.isView(data)) {
                if (data.byteLength > 0) {
                    chunks.push(data.buffer.slice(data.byteOffset, data.byteOffset + data.byteLength));
                }
            } else if (typeof Blob !== 'undefined' && data instanceof Blob) {
                if (data.size > 0) chunks.push(data);
            }
        };

        ws.onerror = () => finish(null);
        ws.onclose = () => finish(null);
    });
}

export async function synthesizeSpeech({
    text,
    service = 'elevenlabs',
    voiceId = '',
    targetLang = 'en',
    keys = {},
    speed = 1.0,
    elevenlabsModel = DEFAULT_ELEVENLABS_MODEL,
    signal = null,
    fetchImpl = globalThis.fetch,
    WebSocketImpl = globalThis.WebSocket,
    timeoutMs = 20000,
    deepgramTimeoutMs = 15000,
} = {}) {
    if (!text || !String(text).trim() || signal?.aborted) {
        return null;
    }

    const svc = String(service || 'elevenlabs').trim().toLowerCase();
    const lang = String(targetLang || 'en').trim().toLowerCase();

    if (svc === 'elevenlabs') {
        return synthesizeElevenLabs({
            text,
            voiceId,
            targetLang: lang,
            apiKey: keys?.elevenlabs,
            speed,
            model: elevenlabsModel,
            timeoutMs,
            signal,
            fetchImpl,
        });
    }

    if (svc === 'openai') {
        return synthesizeOpenAI({
            text,
            voiceId,
            targetLang: lang,
            apiKey: keys?.openai,
            timeoutMs,
            signal,
            fetchImpl,
        });
    }

    if (svc === 'deepgram') {
        // Unsupported language or failed WS -> automatically fall back to OpenAI TTS
        if (!(lang in DEEPGRAM_VOICE_MAP)) {
            return synthesizeOpenAI({
                text,
                voiceId: 'onyx',
                targetLang: lang,
                apiKey: keys?.openai,
                timeoutMs,
                signal,
                fetchImpl,
            });
        }

        const dgBlob = await synthesizeDeepgramWs({
            text,
            voiceId,
            targetLang: lang,
            apiKey: keys?.deepgram,
            timeoutMs: deepgramTimeoutMs,
            signal,
            WebSocketImpl,
        });
        if (dgBlob) return dgBlob;
        if (signal?.aborted) return null;

        return synthesizeOpenAI({
            text,
            voiceId: 'onyx',
            targetLang: lang,
            apiKey: keys?.openai,
            timeoutMs,
            signal,
            fetchImpl,
        });
    }

    return null;
}

// ============== PersonalTranslatorSession ==============

export class PersonalTranslatorSession {
    constructor({
        keys = {},
        sourceLang = 'tr',
        targetLang = 'en',
        ttsService = 'elevenlabs',
        voiceId = '',
        context = '',
        sttKeywords = [],
        muted = false,
        alwaysSynthesize = false,
        encoding = null,
        sampleRate = null,
        channels = null,
        translationModel = null,
        elevenlabsModel = DEFAULT_ELEVENLABS_MODEL,
        maxQueueSize = 20,
        bufferTimeoutMs = 15000,
        batchThreshold = 10,
        watchdogIntervalMs = 500,
        onReady = null,
        onInterimTranscript = null,
        onResult = null,
        onWarning = null,
        onError = null,
        onClose = null,
        fetchImpl = globalThis.fetch,
        WebSocketImpl = globalThis.WebSocket,
        nowFn = null,
    } = {}) {
        this._keys = {
            deepgram: cleanKey(keys?.deepgram),
            openai: cleanKey(keys?.openai),
            elevenlabs: cleanKey(keys?.elevenlabs),
        };
        this._sourceLang = String(sourceLang || 'tr').trim().toLowerCase();
        this._targetLang = String(targetLang || 'en').trim().toLowerCase();
        this._sourceLangName = getLanguageName(this._sourceLang, 'Turkish');
        this._targetLangName = getLanguageName(this._targetLang, 'English');
        this._ttsService = String(ttsService || 'elevenlabs').trim().toLowerCase();
        this._voiceId = typeof voiceId === 'string' ? voiceId.trim() : '';
        this._context = typeof context === 'string' ? context.slice(0, MAX_CONTEXT_CHARS) : '';
        this._sttKeywords = sanitizeDeepgramKeyterms(sttKeywords);
        this._muted = Boolean(muted);
        this._alwaysSynthesize = Boolean(alwaysSynthesize);
        this._encoding = encoding;
        this._sampleRate = sampleRate;
        this._channels = channels;
        this._translationModel = translationModel;
        this._elevenlabsModel = elevenlabsModel;
        this._maxQueueSize = maxQueueSize;
        this._watchdogIntervalMs = watchdogIntervalMs;

        this._onReady = onReady;
        this._onInterimTranscript = onInterimTranscript;
        this._onResult = onResult;
        this._onWarning = onWarning;
        this._onError = onError;
        this._onClose = onClose;

        this._fetchImpl = fetchImpl;
        this._WebSocketImpl = WebSocketImpl;
        this._nowFn = nowFn;

        this._buffer = new TranslationBuffer({
            timeoutMs: bufferTimeoutMs,
            batchThreshold,
            nowFn,
        });

        this._stt = null;
        this._watchdogTimer = null;
        this._abortController = null;
        this._queue = [];
        this._processing = false;
        this._running = false;
        this._currentSpeaker = 0;
    }

    setMuted(muted) {
        this._muted = Boolean(muted);
    }

    isMuted() {
        return this._muted;
    }

    async start() {
        if (this._running) return true;
        if (!this._keys.deepgram || !this._keys.openai) {
            this._onError?.('Missing API keys. Please configure your Deepgram and OpenAI keys in Settings.');
            return false;
        }

        this._abortController = new AbortController();
        this._queue = [];
        this._processing = false;
        this._running = true;

        this._stt = new DeepgramLiveSTT({
            apiKey: this._keys.deepgram,
            language: this._sourceLang,
            diarize: false,
            interimResults: true,
            endpointing: 300,
            keyterms: this._sttKeywords,
            encoding: this._encoding,
            sampleRate: this._sampleRate,
            channels: this._channels,
            WebSocketImpl: this._WebSocketImpl,
            onReady: () => {
                this._startWatchdog();
                this._onReady?.();
            },
            onTranscript: (evt) => this._handleTranscript(evt),
            onError: (msg) => {
                this._onError?.(msg);
            },
            onClose: (ev) => {
                this._stopWatchdog();
                const wasRunning = this._running;
                this._running = false;
                if (wasRunning) {
                    this._onClose?.(ev);
                }
            },
        });

        const connected = await this._stt.start();
        if (!connected) {
            this._running = false;
            this._stopWatchdog();
            if (this._abortController) {
                this._abortController.abort();
                this._abortController = null;
            }
            return false;
        }
        return true;
    }

    sendAudio(audioChunk) {
        if (!this._running || !this._stt) return false;
        return this._stt.send(audioChunk);
    }

    finalizeStt() {
        if (!this._running) return false;
        return Boolean(this._stt?.finalize?.());
    }

    flushBuffer() {
        if (!this._running) return false;
        if (this._buffer.hasPending()) {
            const { content, speakerId, history } = this._buffer.flush({ forceAll: true });
            if (content) {
                this._enqueue(content, speakerId, history);
                return true;
            }
        }
        return false;
    }

    flushPending() {
        this.finalizeStt();
        return this.flushBuffer();
    }

    isIdle() {
        return !this._processing && this._queue.length === 0 && !this._buffer.hasPending();
    }

    async stop() {
        const wasRunning = this._running;
        this._running = false;
        this._stopWatchdog();
        this._queue = [];

        if (this._abortController) {
            this._abortController.abort();
            this._abortController = null;
        }

        const stt = this._stt;
        this._stt = null;
        if (stt) {
            await stt.stop();
        }
        return wasRunning;
    }

    _startWatchdog() {
        this._stopWatchdog();
        this._watchdogTimer = setInterval(() => {
            if (!this._running) return;
            if (this._buffer.isTimedOut()) {
                const { content, speakerId, history } = this._buffer.flush({ forceAll: true });
                if (content) {
                    this._enqueue(content, speakerId, history);
                }
            }
        }, this._watchdogIntervalMs);
    }

    _stopWatchdog() {
        if (this._watchdogTimer !== null) {
            clearInterval(this._watchdogTimer);
            this._watchdogTimer = null;
        }
    }

    _handleTranscript({ transcript, isFinal, confidence, speaker }) {
        if (!this._running || !transcript) return;

        if (confidence !== null && confidence < 0.7 && isFinal) {
            this._onWarning?.('Low audio quality detected. Try moving closer to the speaker or reducing background noise.');
        }

        const speakerId = speaker !== null && speaker !== undefined
            ? Math.min(Math.max(0, speaker), 2)
            : this._currentSpeaker;

        if (isFinal) {
            if (speakerId !== this._currentSpeaker && this._buffer.hasPending()) {
                const { content, speakerId: oldSpeaker, history } = this._buffer.flush({ forceAll: true });
                if (content) {
                    this._enqueue(content, oldSpeaker, history);
                }
            }

            this._currentSpeaker = speakerId;
            this._buffer.addSegment(transcript, speakerId);

            if (this._buffer.shouldFlush()) {
                const { content, speakerId: flushSpeaker, history } = this._buffer.flush({
                    forceAll: this._buffer.isTimedOut(),
                });
                if (content) {
                    this._enqueue(content, flushSpeaker, history);
                }
            } else {
                const bufferContent = this._buffer.getBufferContent();
                this._onInterimTranscript?.({
                    text: bufferContent,
                    isInterim: false,
                    isBuffering: true,
                    wordCount: this._buffer.getWordCount(),
                    timeElapsed: Math.round(this._buffer.getTimeElapsedMs() / 100) / 10,
                });
            }
        } else {
            const bufferContent = this._buffer.getBufferContent();
            const current = bufferContent ? `${bufferContent} ${transcript}` : transcript;
            this._onInterimTranscript?.({
                text: current,
                isInterim: true,
                isBuffering: false,
            });
        }
    }

    _enqueue(text, speakerId, history) {
        if (!this._running) return;
        if (this._queue.length >= this._maxQueueSize) {
            this._queue.shift();
        }
        this._queue.push({ text, speakerId, history });
        if (!this._processing) {
            this._drainQueue();
        }
    }

    async _drainQueue() {
        this._processing = true;
        try {
            while (this._running && this._queue.length > 0) {
                const item = this._queue.shift();
                await this._processSegment(item);
            }
        } finally {
            this._processing = false;
        }
    }

    async _processSegment({ text, history }) {
        const signal = this._abortController?.signal || null;
        if (!this._running || signal?.aborted) return;
        if (!hasMinimumContent(text)) return;

        const clock = this._nowFn || nowMs;
        const tStart = clock();

        const translation = await translateSegment({
            text,
            history,
            sourceLangName: this._sourceLangName,
            targetLangName: this._targetLangName,
            userContext: this._context,
            apiKey: this._keys.openai,
            model: this._translationModel,
            signal,
            onWarning: (msg) => {
                if (this._running) this._onWarning?.(msg);
            },
            fetchImpl: this._fetchImpl,
            nowFn: clock,
        });

        const translateMs = Math.max(0, Math.round(clock() - tStart));
        if (!this._running || signal?.aborted || !translation) return;

        let audioBlob = null;
        let ttsMs = 0;
        const shouldSynthesize = this._alwaysSynthesize || !this._muted;
        if (shouldSynthesize) {
            const tTts = clock();
            audioBlob = await synthesizeSpeech({
                text: translation,
                service: this._ttsService,
                voiceId: this._voiceId,
                targetLang: this._targetLang,
                keys: this._keys,
                elevenlabsModel: this._elevenlabsModel,
                signal,
                fetchImpl: this._fetchImpl,
                WebSocketImpl: this._WebSocketImpl,
            });
            ttsMs = Math.max(0, Math.round(clock() - tTts));

            if (!this._running || signal?.aborted) return;

            if (!audioBlob && !this._muted) {
                this._onWarning?.('Voice synthesis unavailable for a segment; captions were still delivered.');
            }
        }

        if (!this._running || signal?.aborted) return;

        this._onResult?.({
            original: text,
            translation,
            audioBlob: shouldSynthesize ? audioBlob : null,
            metrics: {
                translateMs,
                ttsMs,
                totalMs: Math.max(0, Math.round(clock() - tStart)),
            },
        });
    }
}
