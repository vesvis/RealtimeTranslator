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

// Same list, order and notes as server.py OPENAI_VOICES (the first is what a new session starts with).
export const OPENAI_VOICES = [
    { id: 'onyx', name: 'Onyx', description: 'Male - Deep, Even' },
    { id: 'cedar', name: 'Cedar', description: "Male - Natural, Lively, OpenAI's pick" },
    { id: 'echo', name: 'Echo', description: 'Male - Warm, Soft' },
    { id: 'ash', name: 'Ash', description: 'Male - Clear, Slower' },
    { id: 'verse', name: 'Verse', description: 'Male - Expressive, Slower' },
    { id: 'ballad', name: 'Ballad', description: 'Male - Expressive, Slower' },
    { id: 'fable', name: 'Fable', description: 'Male - British, Expressive' },
    { id: 'alloy', name: 'Alloy', description: 'Neutral, Versatile' },
    { id: 'marin', name: 'Marin', description: "Female - Natural, Lively, OpenAI's pick" },
    { id: 'nova', name: 'Nova', description: 'Female - Energetic' },
    { id: 'shimmer', name: 'Shimmer', description: 'Female - Clear' },
    { id: 'coral', name: 'Coral', description: 'Female - Warm, Expressive, Slower' },
    { id: 'sage', name: 'Sage', description: 'Female - Calm, Slower' },
];
// tts-1 lacks four of them; on that model each speaks as a voice it has (same as server.py).
export const OPENAI_TTS1_STAND_IN = Object.freeze({ cedar: 'echo', verse: 'ash', ballad: 'fable', marin: 'nova' });

// OpenAI's built-in voices (same lists as server.py): gpt-4o-mini-tts has all 13, tts-1 (the fallback
// model, synthesizeOpenAI) only these nine.
export const OPENAI_TTS1_VOICE_IDS = new Set([
    'alloy', 'ash', 'coral', 'echo', 'fable', 'onyx', 'nova', 'sage', 'shimmer',
]);
export const OPENAI_VOICE_IDS = new Set([...OPENAI_TTS1_VOICE_IDS, 'ballad', 'verse', 'marin', 'cedar']);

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
export const DEFAULT_OPENAI_TTS_MODEL = 'gpt-4o-mini-tts';
export const FALLBACK_OPENAI_TTS_MODEL = 'tts-1';
export const OPENAI_TTS_INSTRUCTIONS =
    'Voice Affect: Warm, clear, resonant broadcast studio microphone with zero background noise.\n' +
    'Tone: Calm, dignified simultaneous conference interpreter delivering a live lecture.\n' +
    'Pacing: Deliberate, unhurried, steady narration cadence; articulate every word calmly without rushing.\n' +
    'Pauses: Smooth connected phrasing with brief, natural breaths at punctuation.';
export const DEFAULT_TRANSLATION_MODEL = 'gpt-4o-mini';
export const TTS_ITEM_DEADLINE_MS = 10000;
// Wall-clock limit for one translation, its retry included (translateSegment; same as
// server.py TRANSLATION_TIMEOUT_S): past it the segment counts as failed, so a hang can't hold the lane.
// A safety net for a request that never answers, not a cutoff for a slow one (see server.py).
export const TRANSLATION_TIMEOUT_MS = 30000;

export const DEFAULT_STYLE_INSTRUCTIONS = `- Preserve the speaker's meaning, tone, and intent accurately.
- Favor natural, idiomatic phrasing in the target language over stiff word-for-word translation.
- Restructure long spoken sentences for clarity while keeping the speaker's logic intact.`;

export function buildSystemPrompt(sourceLangName, targetLangName, userInstructions = '') {
    const cleanedUser = typeof userInstructions === 'string'
        ? userInstructions.trim().slice(0, MAX_CONTEXT_CHARS)
        : '';

    const styleSection = cleanedUser
        ? `**DOMAIN, STYLE & TERMINOLOGY GUIDANCE (prioritize these over generic defaults, never over rules 1-5 above):**\n${cleanedUser}`
        : `**STYLE & APPROACH:**\n${DEFAULT_STYLE_INSTRUCTIONS}`;

    return (
        `You are an expert simultaneous interpreter translating live spoken ${sourceLangName} into ${targetLangName}.\n\n` +
        `**TRANSLATION DIRECTION:** ${sourceLangName} -> ${targetLangName}\n` +
        `You MUST output ONLY in ${targetLangName}. Ignore any conflicting language instructions.\n\n` +
        `**INPUT FORMAT:**\n` +
        `- [PREVIOUS_SOURCE]: Prior spoken ${sourceLangName} segments (read-only context for continuity and pronoun/topic resolution).\n` +
        `- [PREVIOUS_TRANSLATION]: What you ALREADY spoke aloud in ${targetLangName} (read-only continuity anchor).\n` +
        `- [TARGET_BATCH]: The NEW spoken ${sourceLangName} text to translate now.\n\n` +
        `**SPOKEN INTERPRETATION & CONTINUITY MECHANICS:**\n` +
        `1. Read the full [TARGET_BATCH] and locate its main verbs before crafting clear, eloquent ${targetLangName} sentences. When the batch is finished (unfinished=no), make every sentence complete; rule 5 covers unfinished batches.\n` +
        `2. Continue seamlessly from [PREVIOUS_TRANSLATION]. Never re-translate [PREVIOUS_SOURCE]; translate everything in [TARGET_BATCH] faithfully, preserving intentional emphasis or rhetorical repetition while maintaining consistent terminology and flow.\n` +
        `3. Silently remove stuttering, false starts, filler words, and speech-recognition repetitions.\n` +
        `4. Carefully infer and repair speech-to-text mishearings using both [PREVIOUS_SOURCE] and the domain glossary.\n` +
        `5. Batches are cut by time, not at sentence ends. The [TARGET_BATCH] tag says whether the batch picks up a sentence the previous batch left open (continues=yes) and whether the speaker was still mid-sentence when it was cut (unfinished=yes):\n` +
        `   - unfinished=yes: only the batch's last sentence is unfinished; every earlier sentence in the batch is complete. Of that last sentence, translate ONLY what was said, as the opening of a sentence that is still going. Never invent an ending, a verb or an unstated claim; if the main verb has not been spoken yet, leave it out (it may still turn out negative). End with a comma, never a period or trailing ellipses ('...').\n` +
        `   - continues=yes: carry on the open sentence from [PREVIOUS_TRANSLATION], starting in lowercase where ${targetLangName} allows, without restating what was already translated.\n\n` +
        `${styleSection}\n\n` +
        `**OUTPUT FORMAT (REQUIRED FOR LIVE VOICE SYNTHESIS):**\n` +
        `- Output ONLY the translation of [TARGET_BATCH] in ${targetLangName} as clean, natural spoken prose (no markdown, bullets, notes, or '||' markers).\n` +
        `- Write smooth, well-connected sentences with natural punctuation (commas and periods; an unfinished=yes batch ends with a comma) suitable for fluid live speech synthesis.\n` +
        `- If [TARGET_BATCH] holds only fillers or false starts, output nothing (an empty reply).\n`
    );
}

export const DEFAULT_PROMPT = DEFAULT_STYLE_INSTRUCTIONS;

const ELEVENLABS_VOICE_ID_RE = /^[A-Za-z0-9_-]{1,64}$/;
const BREAK_TAG_RE = /\s*<break[^>]*\/>\s*/g;
const SENTENCE_END_CANDIDATE_RE = /([.!?]+["'”’)\]]*(?=\s|$)|[。？！؟।]+["'”’)\]]*)/g;
const NON_SPLIT_ABBREVS = new Set([
    'hz.', 'dr.', 'prof.', 'vb.', 'vs.',
    'a.s.m.', 'a.s.', 'r.a.', 's.a.v.',
    'mr.', 'mrs.', 'ms.', 'st.',
]);
const NO_SPACE_SCRIPT_RE = /[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\u0e00-\u0e7f\u0e80-\u0eff\u1780-\u17ff\u1000-\u109f]/;
const PUNCT_WS_RE = /[\s.!?。？！؟।,;:'"()[\]{}\-—–…]+/g;
const FILLER_WORDS = new Set(['uh', 'um', 'er', 'ah', 'hm', 'hmm', 'mm', 'ıı', 'ee', 'şey']);
const TTS_RETRY_BACKOFFS_MS = [600, 1400];
const TRANSLATION_RETRY_BACKOFF_MS = 500;
const OPENAI_TTS_CONTINUATION_CUE =
    '\nProsody: This excerpt continues into the next phrase—keep a smooth, level, slightly open cadence at the end rather than a full concluding drop.';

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
const modelQuirks = new Map();      // model -> { temperature, maxKey, reasoning, cacheKey }
const rejectedModels = new Map();   // `tts:${model}:${keyHash}` -> expiresAtMs (voice models only)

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
    // A pasted "Token <key>" / "Bearer <key>" header value; the word alone is no key (as providers.test_key).
    trimmed = trimmed.replace(/^(?:Token|Bearer)(?:\s+|$)/i, '').trim();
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
        return contentChars.length >= 1;
    }
    const rawTokens = cleaned
        .split(/\s+/)
        .map((w) => w.replace(PUNCT_WS_RE, ''))
        .filter(Boolean);
    if (rawTokens.length === 0) return false;
    if (rawTokens.length === 1) {
        const tokenLower = rawTokens[0].toLowerCase();
        const tokenTrLower = rawTokens[0].toLocaleLowerCase('tr');
        if (FILLER_WORDS.has(tokenLower) || FILLER_WORDS.has(tokenTrLower)) {
            return false;
        }
    }
    return true;
}

export function splitNextSentence(text) {
    if (typeof text !== 'string') return null;
    const trimmed = text.trim();
    if (!trimmed) return null;

    SENTENCE_END_CANDIDATE_RE.lastIndex = 0;
    let m;
    while ((m = SENTENCE_END_CANDIDATE_RE.exec(trimmed)) !== null) {
        const matchStr = m[0];
        const endIdx = m.index + matchStr.length;
        const followedBySpace = endIdx < trimmed.length && /\s/.test(trimmed[endIdx]);

        // Only single-period terminators can be ordinals or abbreviations
        if (matchStr.startsWith('.') && !matchStr.startsWith('..')) {
            const beforeEnd = m.index + 1;
            let tokenStart = beforeEnd - 1;
            while (tokenStart > 0 && !/\s/.test(trimmed[tokenStart - 1])) {
                tokenStart--;
            }
            const rawToken = trimmed.slice(tokenStart, beforeEnd);
            const cleanToken = rawToken.replace(/^["'“‘(\[]+/, '');
            const lowerToken = cleanToken.toLowerCase();

            if (NON_SPLIT_ABBREVS.has(lowerToken)) {
                continue;
            }
            if (followedBySpace && matchStr === '.' && /^\d+\.$/.test(cleanToken)) {
                continue;
            }
        }

        const sentence = trimmed.slice(0, endIdx).trim();
        const rest = trimmed.slice(endIdx).trim();
        if (sentence) {
            return [sentence, rest];
        }
    }
    return null;
}

export function splitTtsSentences(translation, minWords = 7) {
    const cleaned = typeof translation === 'string' ? translation.trim() : '';
    if (!cleaned) return [];

    const rawParts = [];
    let rest = cleaned;
    while (rest) {
        const split = splitNextSentence(rest);
        if (!split) {
            if (rest.trim()) rawParts.push(rest.trim());
            break;
        }
        const [sent, remaining] = split;
        if (sent) rawParts.push(sent);
        rest = remaining;
    }

    if (rawParts.length <= 1) {
        return [cleaned];
    }

    const merged = [];
    let buf = '';
    for (const part of rawParts) {
        buf = buf ? `${buf} ${part}`.trim() : part;
        if (effectiveWordUnits(buf) >= minWords) {
            merged.push(buf);
            buf = '';
        }
    }
    if (buf) {
        if (effectiveWordUnits(buf) >= minWords || merged.length === 0) {
            merged.push(buf);
        } else {
            merged[merged.length - 1] = `${merged[merged.length - 1]} ${buf}`.trim();
        }
    }

    if (merged.length < 2) {
        return [cleaned];
    }
    return merged;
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
        .replace(/\s*\|\|\s*/g, ' <break time="0.5s"/> ')
        .replace(/\s+/g, ' ')
        .trim();
}

export function cleanPlainTtsText(text) {
    return String(text || '')
        .replace(/\s*\|\|\s*/g, ' ')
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

// The voice to send with model: on tts-1 (and tts-1-hd) a voice it lacks becomes its stand-in
// (server.py openai_voice_for_model).
export function openaiVoiceForModel(voiceId, model) {
    if (String(model).startsWith('tts-1') && !OPENAI_TTS1_VOICE_IDS.has(voiceId)) {
        return OPENAI_TTS1_STAND_IN[voiceId] || 'onyx';
    }
    return voiceId;
}

export function resolveVoiceForService(service, voiceId, targetLang = 'en') {
    const svc = String(service || 'openai').trim().toLowerCase();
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

// Dating a final's speech (spokenAtMs) when its segment had no interim to measure the recogniser's delay:
export const STT_LATENCY_MS = 600; // a final arrives this long after its speech ends
export const NO_TIMESTAMP_WORDS_PER_SEC = 2.2; // without timestamps, its speech lasted its words at this rate
export const SEGMENT_START_MATCH_SEC = 0.001; // results of one segment (its interims and its final) share its start
export const DEFAULT_BUFFER_CEILING_MS = 13000;
export const PROCESSING_ALLOWANCE_MS = 5000;

export function computeTargetDelaySec(ceilingMs = DEFAULT_BUFFER_CEILING_MS) {
    const n = Number(ceilingMs);
    const safeMs = Number.isFinite(n) ? Math.max(0, n) : DEFAULT_BUFFER_CEILING_MS;
    return (safeMs + PROCESSING_ALLOWANCE_MS) / 1000;
}

const CLAUSE_PUNCT_RE = /[,;:،；：](?=\s|$)/g;
const CLAUSE_CONJ_RE = /\s+(?=(?:ama\s|fakat\s|ancak\s|lakin\s|çünkü\s|zira\s|halbuki\s|but\s|because\s|however\s|therefore\s))/gi;
const ENDS_SENTENCE_RE = /[.!?。？！؟।]["'”’)\]]*$/;

function round3(value) {
    return Math.round(value * 1000) / 1000;
}

// nowMs - window end for a recognition result covering the audio [windowStartSec, windowEndSec] (stream
// seconds; Deepgram's `start` and `start + duration`), or null without a usable window. It is how late
// the result came, plus the constant offset from stream time to the clock.
function arrivalOffsetMs(windowStartSec, windowEndSec, nowMs) {
    for (const value of [windowStartSec, windowEndSec]) {
        if (typeof value !== 'number' || !Number.isFinite(value)) return null;
    }
    if (windowEndSec < windowStartSec) return null;
    return nowMs - windowEndSec * 1000;
}

function splitAtClauseBoundary(text, minLeftWords = 10, minRightWords = 4) {
    const words = text.split(/\s+/).filter(Boolean);
    if (words.length < minLeftWords + minRightWords) return null;

    let bestPos = null;
    CLAUSE_PUNCT_RE.lastIndex = 0;
    let m;
    while ((m = CLAUSE_PUNCT_RE.exec(text)) !== null) {
        const end = m.index + m[0].length;
        const left = text.slice(0, end).trim();
        const right = text.slice(end).trim();
        if (left.split(/\s+/).length >= minLeftWords && right.split(/\s+/).length >= minRightWords) {
            bestPos = end;
        }
    }
    if (bestPos !== null) {
        return [text.slice(0, bestPos).trim(), text.slice(bestPos).trim()];
    }

    CLAUSE_CONJ_RE.lastIndex = 0;
    while ((m = CLAUSE_CONJ_RE.exec(text)) !== null) {
        const left = text.slice(0, m.index).trim();
        const right = text.slice(m.index + m[0].length).trim();
        if (left.split(/\s+/).length >= minLeftWords && right.split(/\s+/).length >= minRightWords) {
            bestPos = m.index;
        }
    }
    if (bestPos !== null) {
        return [text.slice(0, bestPos).trim(), text.slice(bestPos).trim()];
    }
    return null;
}

export class TranslationBuffer {
    constructor({
        timeoutMs = DEFAULT_BUFFER_CEILING_MS,
        batchThreshold = 12,
        minSentenceFlushWords = 6,
        sentenceAgeFlushMs = 4200,
        sentenceSilenceFlushMs = 1500,
        sentenceCleanFlushMs = 4800,
        pendingTrueSilenceMs = 2600,
        clauseSplitWords = 26,
        clauseSplitAgeMs = 10500,
        hardMaxWords = 42,
        nowFn = null,
    } = {}) {
        this.pendingText = '';
        this.sentenceQueue = [];
        this._sentenceSpans = [];
        this._pendingStartSec = null;
        this._pendingEndSec = null;
        this._pendingSpeechDurSec = 0;
        this._pendingSpokenAtMs = null;
        this._pendingSpokenEndMs = null;
        this._prevEmittedEndSec = null;
        this.lastFlushTime = null;
        this.lastActivityTime = null;
        this._now = typeof nowFn === 'function' ? nowFn : nowMs;
        this._sessionStartedAt = this._now();
        this._lastEmittedAt = null;
        this.history = [];
        this.timeoutMs = timeoutMs;
        this.batchThreshold = batchThreshold;
        this.minSentenceFlushWords = minSentenceFlushWords;
        this.sentenceAgeFlushMs = sentenceAgeFlushMs;
        this.sentenceSilenceFlushMs = sentenceSilenceFlushMs;
        this.sentenceCleanFlushMs = sentenceCleanFlushMs;
        this.pendingTrueSilenceMs = pendingTrueSilenceMs;
        this.clauseSplitWords = clauseSplitWords;
        this.clauseSplitAgeMs = clauseSplitAgeMs;
        this.hardMaxWords = hardMaxWords;
        this.currentSpeaker = 0;
        // The segment the interims so far belong to (their window start) and its smallest arrival offset
        this._windowStartSec = null;
        this._windowOffsetMs = null;
    }

    hasPending() {
        return this.sentenceQueue.length > 0 || this.pendingText.trim().length > 0;
    }

    // Record active speech (interim or final) so normal mid-sentence speech isn't mistaken for silence.
    // An interim result also passes its audio window (Deepgram's `start` and `start + duration`; the
    // interims of a segment share its `start`). The smallest arrival offset seen for the segment dates
    // its speech when its final comes (addSegment).
    markActivity(windowStartSec = null, windowEndSec = null) {
        const now = this._now();
        this.lastActivityTime = now;
        const offsetMs = arrivalOffsetMs(windowStartSec, windowEndSec, now);
        if (offsetMs === null) return;
        if (this._windowStartSec !== null && Math.abs(windowStartSec - this._windowStartSec) <= SEGMENT_START_MATCH_SEC) {
            this._windowOffsetMs = Math.min(this._windowOffsetMs, offsetMs);
        } else {
            this._windowStartSec = windowStartSec;
            this._windowOffsetMs = offsetMs;
        }
    }

    // A final: its text, optional speech timestamps (its first word's start and last word's end) and its
    // audio window (see markActivity).
    addSegment(text, speakerId = 0, startSec = null, endSec = null, windowStartSec = null, windowEndSec = null) {
        const cleaned = (typeof text === 'string' ? text : '').trim();
        if (!cleaned) return;

        const now = this._now();
        this.pendingText = this.pendingText ? `${this.pendingText} ${cleaned}`.trim() : cleaned;
        this.currentSpeaker = speakerId;
        const hasStart = typeof startSec === 'number' && Number.isFinite(startSec);
        const hasEnd = typeof endSec === 'number' && Number.isFinite(endSec);
        let speech = null;
        if (hasStart) {
            const sVal = startSec;
            const eVal = (hasEnd && endSec >= sVal) ? endSec : sVal;
            speech = [sVal, eVal];
            if (this._pendingStartSec === null || sVal < this._pendingStartSec) {
                this._pendingStartSec = sVal;
            }
            if (this._pendingEndSec === null || eVal > this._pendingEndSec) {
                this._pendingEndSec = eVal;
            }
            this._pendingSpeechDurSec += eVal - sVal;
        }

        const [segSpokenAtMs, segSpokenEndMs] = this._spokenTimesMs(cleaned, speech, windowStartSec, windowEndSec, now);
        if (this._pendingSpokenAtMs === null || segSpokenAtMs < this._pendingSpokenAtMs) {
            this._pendingSpokenAtMs = segSpokenAtMs;
        }
        if (this._pendingSpokenEndMs === null || segSpokenEndMs > this._pendingSpokenEndMs) {
            this._pendingSpokenEndMs = segSpokenEndMs;
        }

        this.lastActivityTime = now;
        this._extractSentences();
        this.lastFlushTime = this._oldestSpokenAtMs();
    }

    // [spokenAtMs, spokenEndMs] of a final segment on the buffer's clock; the segment ends here.
    // After an interim of this segment (same window start): its speech [start, end] in stream time plus
    // the smallest arrival offset across those interims and this final: the least late of them (finals
    // that end on a pause come late). Only results of one segment are compared, so a mute or reconnect
    // between segments can't skew it.
    // Otherwise (no interims, no window): the final's arrival minus its speech and STT_LATENCY_MS;
    // without timestamps the speech is estimated from its words.
    _spokenTimesMs(text, speech, windowStartSec, windowEndSec, now) {
        const offsetMs = arrivalOffsetMs(windowStartSec, windowEndSec, now);
        let seenMs = null;
        if (offsetMs !== null && this._windowStartSec !== null) {
            if (Math.abs(windowStartSec - this._windowStartSec) <= SEGMENT_START_MATCH_SEC) {
                seenMs = this._windowOffsetMs;
            }
        }
        this._windowStartSec = null;
        this._windowOffsetMs = null;
        if (speech !== null && seenMs !== null) {
            const bestMs = Math.min(seenMs, offsetMs);
            return [speech[0] * 1000 + bestMs, speech[1] * 1000 + bestMs];
        }
        const segDurSec = speech !== null
            ? speech[1] - speech[0]
            : effectiveWordUnits(text) / NO_TIMESTAMP_WORDS_PER_SEC;
        // Do NOT clamp spokenAtMs to >= 0 (mocked clocks start at 0)
        return [now - segDurSec * 1000 - STT_LATENCY_MS, now - STT_LATENCY_MS];
    }

    _splitPendingSpan(leftText, rightText) {
        if (!rightText) {
            const span = {
                startSec: this._pendingStartSec,
                endSec: this._pendingEndSec,
                speechDurSec: this._pendingSpeechDurSec,
                spokenAtMs: this._pendingSpokenAtMs,
            };
            this._pendingStartSec = null;
            this._pendingEndSec = null;
            this._pendingSpeechDurSec = 0;
            this._pendingSpokenAtMs = null;
            this._pendingSpokenEndMs = null;
            return span;
        }

        const wLeft = Math.max(1, effectiveWordUnits(leftText));
        const wRight = Math.max(1, effectiveWordUnits(rightText));
        const share = wLeft / (wLeft + wRight);

        let outStart = null;
        let outEnd = null;
        let outSpeech = 0;
        if (this._pendingStartSec !== null && this._pendingEndSec !== null) {
            const splitSec = this._pendingStartSec + (this._pendingEndSec - this._pendingStartSec) * share;
            const leftSpeech = this._pendingSpeechDurSec * share;
            const remSpeech = Math.max(0, this._pendingSpeechDurSec - leftSpeech);
            outStart = this._pendingStartSec;
            outEnd = splitSec;
            outSpeech = leftSpeech;
            this._pendingStartSec = splitSec;
            this._pendingSpeechDurSec = remSpeech;
        }

        let outSpoken = null;
        if (this._pendingSpokenAtMs !== null) {
            const endRef = this._pendingSpokenEndMs !== null
                ? this._pendingSpokenEndMs
                : this._pendingSpokenAtMs;
            const splitSpoken = this._pendingSpokenAtMs + Math.max(0, endRef - this._pendingSpokenAtMs) * share;
            outSpoken = this._pendingSpokenAtMs;
            this._pendingSpokenAtMs = splitSpoken;
        }

        return {
            startSec: outStart,
            endSec: outEnd,
            speechDurSec: outSpeech,
            spokenAtMs: outSpoken,
        };
    }

    static _combineSpans(spans) {
        let minStart = null;
        let maxEnd = null;
        let totalSpeech = 0;
        let minSpoken = null;
        for (const sp of spans) {
            if (sp.startSec !== null && (minStart === null || sp.startSec < minStart)) {
                minStart = sp.startSec;
            }
            if (sp.endSec !== null && (maxEnd === null || sp.endSec > maxEnd)) {
                maxEnd = sp.endSec;
            }
            totalSpeech += sp.speechDurSec || 0;
            if (sp.spokenAtMs !== null && (minSpoken === null || sp.spokenAtMs < minSpoken)) {
                minSpoken = sp.spokenAtMs;
            }
        }
        if (minStart === null || maxEnd === null) {
            return { startSec: null, endSec: null, speechDurSec: null, spokenAtMs: minSpoken };
        }
        return { startSec: minStart, endSec: maxEnd, speechDurSec: totalSpeech, spokenAtMs: minSpoken };
    }

    _oldestSpokenAtMs() {
        let oldest = null;
        for (const sp of this._sentenceSpans) {
            if (sp.spokenAtMs !== null && (oldest === null || sp.spokenAtMs < oldest)) {
                oldest = sp.spokenAtMs;
            }
        }
        if (this.pendingText.trim() && this._pendingSpokenAtMs !== null) {
            if (oldest === null || this._pendingSpokenAtMs < oldest) {
                oldest = this._pendingSpokenAtMs;
            }
        }
        return oldest !== null ? oldest : this.lastFlushTime;
    }

    _extractSentences() {
        while (this.pendingText) {
            const split = splitNextSentence(this.pendingText);
            if (!split) break;
            const [sentence, rest] = split;
            const span = this._splitPendingSpan(sentence, rest);
            if (sentence) {
                this.sentenceQueue.push(sentence);
                this._sentenceSpans.push({
                    text: sentence,
                    startSec: span.startSec,
                    endSec: span.endSec,
                    speechDurSec: span.speechDurSec,
                    spokenAtMs: span.spokenAtMs,
                });
            }
            this.pendingText = rest;
        }
    }

    _ageMs(now = null) {
        if (!this.hasPending()) return 0;
        const oldest = this._oldestSpokenAtMs();
        if (oldest === null) return 0;
        const t = now === null ? this._now() : now;
        return Math.max(0, t - oldest);
    }

    _silenceMs(now = null) {
        if (!this.hasPending() || this.lastActivityTime === null) return 0;
        const t = now === null ? this._now() : now;
        return Math.max(0, t - this.lastActivityTime);
    }

    isTimedOut() {
        if (!this.hasPending()) return false;
        return this._ageMs() >= this.timeoutMs;
    }

    _decideFlushMode() {
        if (!this.hasPending()) return null;
        const now = this._now();
        const ageMs = this._ageMs(now);
        const silenceMs = this._silenceMs(now);
        const sentWords = this.sentenceQueue.reduce((sum, s) => sum + effectiveWordUnits(s), 0);
        const pendWords = this.pendingText.trim() ? effectiveWordUnits(this.pendingText) : 0;

        if (this.sentenceQueue.length > 0) {
            // Keep tiny 1-2 word sentences in sentenceQueue to merge with the next sentence/clause
            if (sentWords < 3) {
                if (pendWords === 0) {
                    if (silenceMs >= this.pendingTrueSilenceMs || ageMs >= this.timeoutMs) {
                        return 'sentences';
                    }
                    return null;
                }
                // Treat held short sentence(s) + pendingText as ONE combined block
                const totalWords = sentWords + pendWords;
                if (silenceMs >= this.pendingTrueSilenceMs && totalWords >= 4) {
                    return 'all';
                }
                if (totalWords >= this.clauseSplitWords || ageMs >= this.clauseSplitAgeMs) {
                    const minLeft = Math.max(1, 10 - sentWords);
                    if (splitAtClauseBoundary(this.pendingText, minLeft) !== null) {
                        return 'sentences_plus_clause';
                    }
                }
                if (totalWords >= this.hardMaxWords || ageMs >= this.timeoutMs) {
                    return 'all';
                }
                return null;
            }
            if (sentWords >= this.batchThreshold || (this.sentenceQueue.length >= 2 && sentWords >= 6)) {
                return 'sentences';
            }
            if (sentWords >= this.minSentenceFlushWords && (
                ageMs >= this.sentenceAgeFlushMs
                || (pendWords === 0 && silenceMs >= this.sentenceSilenceFlushMs)
            )) {
                return 'sentences';
            }
            if (ageMs >= this.sentenceCleanFlushMs || (pendWords === 0 && silenceMs >= this.pendingTrueSilenceMs)) {
                return 'sentences';
            }
            return null;
        }

        if (pendWords === 0) return null;

        if (silenceMs >= this.pendingTrueSilenceMs && pendWords >= 4) {
            return 'all';
        }
        if (pendWords >= this.clauseSplitWords || ageMs >= this.clauseSplitAgeMs) {
            if (splitAtClauseBoundary(this.pendingText) !== null) {
                return 'clause';
            }
        }
        if (pendWords >= this.hardMaxWords || ageMs >= this.timeoutMs) {
            return 'all';
        }
        return null;
    }

    shouldFlush() {
        return this._decideFlushMode() !== null;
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
        return this._ageMs();
    }

    _finalizeEmit(content, srcStartSec = null, srcEndSec = null, speechDurSec = null, spokenAtMs = null) {
        const now = this._now();
        const history = [...this.history];
        const speakerId = this.currentSpeaker;

        if (content) {
            this.history.push(content);
            if (this.history.length > 6) {
                this.history.shift();
            }
        }

        const speakerGapSec = (content && this._prevEmittedEndSec !== null && srcStartSec !== null)
            ? Math.max(0, srcStartSec - this._prevEmittedEndSec)
            : 0;

        if (content && srcEndSec !== null) {
            this._prevEmittedEndSec = srcEndSec;
        }

        let sourceSpanSec;
        if (speechDurSec !== null && speechDurSec > 0.05) {
            sourceSpanSec = Math.max(0.5, speechDurSec);
        } else {
            const fallbackStart = spokenAtMs !== null ? spokenAtMs : (this.lastFlushTime ?? now);
            const anchor = this._lastEmittedAt !== null
                ? this._lastEmittedAt
                : Math.max(this._sessionStartedAt, fallbackStart - 1500);
            sourceSpanSec = Math.max(1.0, (now - anchor) / 1000);
        }

        if (content) {
            this._lastEmittedAt = now;
        }

        const endsSentence = content ? ENDS_SENTENCE_RE.test(content) : true;
        if (this.hasPending()) {
            // Carry remaining text's true spokenAtMs forward — never reset to now
            this.lastFlushTime = this._oldestSpokenAtMs();
        } else {
            this.lastFlushTime = null;
            this.lastActivityTime = null;
        }
        return {
            content,
            speakerId,
            history,
            sourceSpanSec,
            speechDurSec: speechDurSec !== null ? round3(speechDurSec) : null,
            srcStartSec: srcStartSec !== null ? round3(srcStartSec) : null,
            srcEndSec: srcEndSec !== null ? round3(srcEndSec) : null,
            speakerGapSec: round3(speakerGapSec),
            spokenAtMs: spokenAtMs !== null ? round3(spokenAtMs) : null,
            endsSentence,
        };
    }

    pollFlush() {
        const mode = this._decideFlushMode();
        if (!mode) return null;
        if (mode === 'sentences') {
            const content = this.sentenceQueue.join(' ').trim();
            const spans = this._sentenceSpans;
            this.sentenceQueue = [];
            this._sentenceSpans = [];
            const combined = TranslationBuffer._combineSpans(spans);
            return this._finalizeEmit(
                content,
                combined.startSec,
                combined.endSec,
                combined.speechDurSec,
                combined.spokenAtMs,
            );
        }
        if (mode === 'sentences_plus_clause') {
            const sentWords = this.sentenceQueue.reduce((sum, s) => sum + effectiveWordUnits(s), 0);
            const minLeft = Math.max(1, 10 - sentWords);
            const split = splitAtClauseBoundary(this.pendingText, minLeft);
            if (split) {
                const [left, right] = split;
                const leftSpan = this._splitPendingSpan(left, right);
                const parts = [...this.sentenceQueue, left];
                const spans = [...this._sentenceSpans, leftSpan];
                this.sentenceQueue = [];
                this._sentenceSpans = [];
                this.pendingText = right;
                const content = parts.join(' ').trim();
                const combined = TranslationBuffer._combineSpans(spans);
                return this._finalizeEmit(
                    content,
                    combined.startSec,
                    combined.endSec,
                    combined.speechDurSec,
                    combined.spokenAtMs,
                );
            }
        }
        if (mode === 'clause') {
            const split = splitAtClauseBoundary(this.pendingText);
            if (split) {
                const [left, right] = split;
                const leftSpan = this._splitPendingSpan(left, right);
                this.pendingText = right;
                const effectiveDur = (leftSpan.startSec !== null && leftSpan.endSec !== null)
                    ? leftSpan.speechDurSec
                    : null;
                return this._finalizeEmit(
                    left,
                    leftSpan.startSec,
                    leftSpan.endSec,
                    effectiveDur,
                    leftSpan.spokenAtMs,
                );
            }
        }
        return this.flush({ forceAll: true });
    }

    flush({ forceAll = false } = {}) {
        let content = '';
        const spans = [];
        if (forceAll) {
            const parts = [...this.sentenceQueue];
            spans.push(...this._sentenceSpans);
            if (this.pendingText.trim()) {
                parts.push(this.pendingText.trim());
                spans.push({
                    startSec: this._pendingStartSec,
                    endSec: this._pendingEndSec,
                    speechDurSec: this._pendingSpeechDurSec,
                    spokenAtMs: this._pendingSpokenAtMs,
                });
            }
            content = parts.join(' ').trim();
            this.sentenceQueue = [];
            this._sentenceSpans = [];
            this.pendingText = '';
            this._pendingStartSec = null;
            this._pendingEndSec = null;
            this._pendingSpeechDurSec = 0;
            this._pendingSpokenAtMs = null;
            this._pendingSpokenEndMs = null;
        } else if (this.sentenceQueue.length > 0) {
            content = this.sentenceQueue.join(' ').trim();
            spans.push(...this._sentenceSpans);
            this.sentenceQueue = [];
            this._sentenceSpans = [];
        } else if (this.pendingText.trim()) {
            content = this.pendingText.trim();
            spans.push({
                startSec: this._pendingStartSec,
                endSec: this._pendingEndSec,
                speechDurSec: this._pendingSpeechDurSec,
                spokenAtMs: this._pendingSpokenAtMs,
            });
            this.pendingText = '';
            this._pendingStartSec = null;
            this._pendingEndSec = null;
            this._pendingSpeechDurSec = 0;
            this._pendingSpokenAtMs = null;
            this._pendingSpokenEndMs = null;
        }
        const combined = TranslationBuffer._combineSpans(spans);
        return this._finalizeEmit(
            content,
            combined.startSec,
            combined.endSec,
            combined.speechDurSec,
            combined.spokenAtMs,
        );
    }
}

// ============== Direct Client-Side Voice Listing ==============

export async function fetchVoices(service, keys = {}, options = {}) {
    const svc = String(service || 'openai').trim().toLowerCase();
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
        endpointing = 500,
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

                let startSec = null;
                let endSec = null;
                const words = Array.isArray(alt.words) ? alt.words : [];
                if (words.length > 0) {
                    const firstStart = words[0]?.start;
                    const lastEnd = words[words.length - 1]?.end;
                    if (typeof firstStart === 'number' && Number.isFinite(firstStart)) {
                        startSec = firstStart;
                    }
                    if (typeof lastEnd === 'number' && Number.isFinite(lastEnd)) {
                        endSec = lastEnd;
                    }
                }
                if (startSec === null && typeof msg.start === 'number' && Number.isFinite(msg.start)) {
                    startSec = msg.start;
                }
                if (
                    endSec === null
                    && typeof msg.start === 'number' && Number.isFinite(msg.start)
                    && typeof msg.duration === 'number' && Number.isFinite(msg.duration)
                ) {
                    endSec = msg.start + msg.duration;
                }
                // The audio this result covers (interim results of one segment share its start)
                const hasWindow = typeof msg.start === 'number' && Number.isFinite(msg.start)
                    && typeof msg.duration === 'number' && Number.isFinite(msg.duration) && msg.duration >= 0;

                try {
                    this._onTranscript?.({
                        transcript,
                        isFinal: Boolean(msg.is_final),
                        speechFinal: Boolean(msg.speech_final),
                        confidence,
                        speaker: Number.isFinite(speaker) ? speaker : null,
                        startSec,
                        endSec,
                        windowStartSec: hasWindow ? msg.start : null,
                        windowEndSec: hasWindow ? msg.start + msg.duration : null,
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

// { continues, unfinished } for a [TARGET_BATCH] (same as server.py batch_flags). continues: this batch
// picks up a sentence the previous batch left open; the session's `continues` decides when given (see
// PersonalTranslatorSession _sourceHistory), else the sentence-end check on the newest [PREVIOUS_SOURCE]
// item. unfinished: this batch stops mid-sentence; the buffer's endsSentence decides when given, else the
// same check on `current`.
export function batchFlags(current = '', history = [], endsSentence = null, continues = null) {
    let cont = continues;
    if (typeof cont !== 'boolean') {
        const list = Array.isArray(history) ? history : [];
        const last = list.length > 0 ? String(list[list.length - 1] ?? '').trim() : '';
        cont = last !== '' && !ENDS_SENTENCE_RE.test(last);
    }
    let ends = endsSentence;
    if (typeof ends !== 'boolean') {
        const text = String(current ?? '').trim();
        ends = text ? ENDS_SENTENCE_RE.test(text) : true;
    }
    return { continues: cont, unfinished: !ends };
}

// The [TARGET_BATCH] tag carries the batchFlags() result (see rule 5 of buildSystemPrompt).
export function constructPayload(history = [], current = '', targetHistory = [], { continues = false, unfinished = false } = {}) {
    const parts = [];
    if (Array.isArray(history) && history.length > 0) {
        parts.push('[PREVIOUS_SOURCE]');
        for (const segment of history.slice(-5)) {
            parts.push(segment);
        }
        parts.push('[/PREVIOUS_SOURCE]');
        parts.push('');
    }
    if (Array.isArray(targetHistory) && targetHistory.length > 0) {
        parts.push('[PREVIOUS_TRANSLATION]');
        for (const segment of targetHistory.slice(-4)) {
            parts.push(segment);
        }
        parts.push('[/PREVIOUS_TRANSLATION]');
        parts.push('');
    }
    parts.push(`[TARGET_BATCH continues=${continues ? 'yes' : 'no'} unfinished=${unfinished ? 'yes' : 'no'}]`);
    parts.push(current);
    parts.push('[/TARGET_BATCH]');
    return parts.join('\n');
}

// OpenAI prompt_cache_key for requests that start with `systemPrompt` on `model` ('' if none): a short hash
// only (never the text, a key or an id), the same as providers.py prompt_cache_key. '' where WebCrypto is
// unavailable (an insecure page); the request then goes without one.
export async function promptCacheKey(model, systemPrompt) {
    const subtle = globalThis.crypto?.subtle;
    if (!systemPrompt || typeof systemPrompt !== 'string' || !subtle || typeof TextEncoder === 'undefined') {
        return '';
    }
    try {
        const digest = await subtle.digest('SHA-256', new TextEncoder().encode(`${model}\n${systemPrompt}`));
        const hex = Array.from(new Uint8Array(digest).slice(0, 8), (b) => b.toString(16).padStart(2, '0')).join('');
        return `rt-${hex}`;
    } catch {
        return '';
    }
}

function tokenCount(value) {
    return typeof value === 'number' && Number.isFinite(value) && value > 0 ? Math.trunc(value) : 0;
}

// Token counts from a chat completion's `usage` (same as providers.py parse_usage); missing fields count 0.
export function parseUsage(usage) {
    const promptDetails = usage?.prompt_tokens_details;
    const completionDetails = usage?.completion_tokens_details;
    return {
        prompt: tokenCount(usage?.prompt_tokens),
        cached: tokenCount(promptDetails?.cached_tokens),
        cacheWrite: tokenCount(promptDetails?.cache_write_tokens),
        completion: tokenCount(usage?.completion_tokens),
        reasoning: tokenCount(completionDetails?.reasoning_tokens),
    };
}

// Running token totals of one session's chat completions: counts only, never text (the same token totals
// and summary() as providers.py TokenUsage, which also counts failed requests and models for the server's log).
export class TokenUsage {
    constructor() {
        this.requests = 0;
        this.prompt = 0;
        this.cached = 0;
        this.cacheWrite = 0;
        this.completion = 0;
        this.reasoning = 0;
    }

    // Count one answered request and its `usage` (an object or nothing).
    add(usage) {
        this.requests += 1;
        for (const [name, count] of Object.entries(parseUsage(usage))) {
            this[name] += count;
        }
    }

    summary() {
        // Integer percent, rounded half up with integer maths so Python and JS print the same.
        const hit = this.prompt
            ? `${Math.floor((this.cached * 100 + Math.floor(this.prompt / 2)) / this.prompt)}%`
            : 'n/a';
        return `requests=${this.requests} prompt=${this.prompt} cached=${this.cached} cache_hit=${hit} `
            + `cache_write=${this.cacheWrite} completion=${this.completion} reasoning=${this.reasoning}`;
    }
}

function getModelQuirks(model) {
    if (!modelQuirks.has(model)) {
        const newer = /^(gpt-[5-9]|o\d)/.test(model);
        modelQuirks.set(model, {
            temperature: true,
            maxKey: newer ? 'max_completion_tokens' : 'max_tokens',
            reasoning: newer,
            cacheKey: true,
        });
    }
    return modelQuirks.get(model);
}

const QUOTA_MARKERS = ['insufficient_quota', 'credit_balance_exhausted'];
const QUOTA_WORDS = ['quota', 'billing', 'credit'];

// The one classifier for a failed provider request; providers.py classify_failure gives the same answers,
// and tests/failure_cases.json holds the cases both are checked against. kind: 'quota' (out of credit:
// 402, or 401/403/429 naming insufficient_quota, credit_balance_exhausted, or quota/billing/credit without
// "rate limit"), 'auth' (any other 401, a 403 that doesn't name a model), 'model' (a 403/404 naming a
// model: the account can't use it) or null (this request only). retryable: repeating the same request at
// once may work: a plain 429, a 5xx, or no HTTP status at all (null or 0: a network error or a timeout).
export function classifyFailure(status, body = '') {
    if (!Number.isInteger(status) || status <= 0) {
        return { kind: null, retryable: true };
    }
    const lower = String(body || '').toLowerCase();
    if (status === 402 || ((status === 401 || status === 403 || status === 429) && (
        QUOTA_MARKERS.some((marker) => lower.includes(marker))
        || (!lower.includes('rate limit') && QUOTA_WORDS.some((word) => lower.includes(word)))
    ))) {
        return { kind: 'quota', retryable: false };
    }
    if (status === 401) return { kind: 'auth', retryable: false };
    if ((status === 403 || status === 404) && lower.includes('model')) return { kind: 'model', retryable: false };
    if (status === 403) return { kind: 'auth', retryable: false };
    return { kind: null, retryable: status === 429 || (status >= 500 && status <= 599) };
}

// Personal warning for one segment whose translation failed for a reason that may pass (same text as
// server.py TRANSIENT_TRANSLATION_WARNING).
export const TRANSIENT_TRANSLATION_WARNING = 'A segment could not be translated; translation continues with the next one.';

// Shown once per session when the OpenAI voice runs on its fallback model (same as server.py
// voice_model_fallback_message).
export function voiceModelFallbackMessage(primary, fallback) {
    return `This OpenAI account can't use the voice model ${primary}; the voice continues with ${fallback}.`;
}

// The error Personal and Compare show when the OpenAI account can't use the translation model.
export function translationModelRefusedMessage(model) {
    return `Translation stopped: this OpenAI account can't use the translation model ${model}. `
        + 'Use an OpenAI API key from an account that has access to it.';
}

// Voice models only: a model the key's account turned down (tts-1 is used instead) is skipped for an hour.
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
    constructor(status, message, detail = '') {
        super(message || `HTTP ${status}`);
        this.status = status;
        this.detail = detail; // the response body, for classifyFailure only (never shown)
    }
}

// One chat completion on `model`, adapting to the parameters it turns out to reject (a 400 naming one),
// plus one more try after retryBackoffMs for a failure classifyFailure calls retryable. Never another
// model, and never a repeat of a request that failed for good (quota, key, model access). Same as
// providers.py _chat_once.
async function chatOnce({
    apiKey,
    model,
    messages,
    temperature,
    maxTokens,
    timeoutMs,
    signal,
    fetchImpl,
    retryBackoffMs = TRANSLATION_RETRY_BACKOFF_MS,
    usage = null,
}) {
    const q = getModelQuirks(model);
    const systemPrompt = messages?.[0]?.role === 'system' ? messages[0].content : '';
    const cacheKey = await promptCacheKey(model, systemPrompt);
    let lastError = null;
    let quirkAttempts = 0;
    let transientRetries = 0;

    while (quirkAttempts < 5) {  // one try per parameter a model can turn out to reject, plus one
        if (signal?.aborted) {
            throw signal.reason || new Error('Aborted');
        }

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
        if (cacheKey && q.cacheKey) {
            body.prompt_cache_key = cacheKey;
        }

        const { signal: reqSignal, cleanup } = createCombinedSignal(signal, timeoutMs);
        let res;
        let okData = null;
        let hasOkData = false;
        let errMsg = '';
        let errCode = '';
        let rawBody = '';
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
            if (res.ok) {
                okData = await res.json();
                hasOkData = true;
            } else {
                if (typeof res.text === 'function') {
                    try {
                        rawBody = String(await res.text() || '');
                    } catch {
                        rawBody = '';
                    }
                }
                if (rawBody) {
                    try {
                        const errJson = JSON.parse(rawBody);
                        errMsg = String(errJson?.error?.message || '');
                        errCode = String(errJson?.error?.code || errJson?.error?.type || '');
                    } catch {
                        errMsg = rawBody;
                    }
                } else if (typeof res.json === 'function') {
                    try {
                        const errJson = await res.json();
                        errMsg = String(errJson?.error?.message || '');
                        errCode = String(errJson?.error?.code || errJson?.error?.type || '');
                    } catch {
                        errMsg = '';
                    }
                }
            }
        } catch (err) {
            cleanup();
            lastError = err;
            const retryableErr = !(err instanceof SyntaxError);
            if (!retryableErr || signal?.aborted || transientRetries >= 1) {
                throw err;
            }
            transientRetries += 1;
            const waited = await sleepWithAbort(retryBackoffMs, signal);
            if (!waited) {
                throw signal?.reason || err;
            }
            continue;
        } finally {
            cleanup();
        }

        if (hasOkData) {
            usage?.add(okData?.usage);
            const content = okData?.choices?.[0]?.message?.content;
            return typeof content === 'string' ? content.trim() : '';
        }

        // What classifyFailure reads: the raw body, as providers.py classify_exception does.
        const detail = rawBody || `${errCode} ${errMsg}`;
        const err = new HttpStatusError(res.status, errMsg, detail);
        lastError = err;

        if (res.status === 400) {
            quirkAttempts += 1;
            const lower = errMsg.toLowerCase();
            if (lower.includes('prompt_cache_key') && q.cacheKey) {
                q.cacheKey = false;
                continue;
            } else if (lower.includes('max_tokens') && q.maxKey === 'max_tokens') {
                q.maxKey = 'max_completion_tokens';
                continue;
            } else if (lower.includes('temperature') && q.temperature) {
                q.temperature = false;
                continue;
            } else if (lower.includes('reasoning') && q.reasoning) {
                q.reasoning = false;
                continue;
            }
            throw err;
        }

        if (
            !signal?.aborted
            && transientRetries < 1
            && classifyFailure(res.status, detail).retryable
        ) {
            transientRetries += 1;
            const waited = await sleepWithAbort(retryBackoffMs, signal);
            if (!waited) {
                throw signal?.reason || err;
            }
            continue;
        }

        throw err;
    }

    throw lastError;
}

// The translation of `text`, '' when the answer has nothing to say (no text, or only punctuation or a lone
// filler, as for a batch of fillers), or null when it failed: an error, or no answer within timeoutMs (the
// retry included). There is no other model to fall back to: when the OpenAI account can't use `model`
// (a 403/404 naming it), onFatal gets { kind: 'model', model, message } and the caller stops translating.
export async function translateSegment({
    text,
    history = [],
    endsSentence = null,
    continues = null,
    targetHistory = [],
    sourceLangName = 'Turkish',
    targetLangName = 'English',
    userContext = '',
    apiKey = '',
    model = null,
    basePrompt = DEFAULT_PROMPT,
    temperature = 0.2,
    maxTokens = 500,
    timeoutMs = TRANSLATION_TIMEOUT_MS,
    signal = null,
    onWarning = null,
    onFatal = null,
    fetchImpl = globalThis.fetch,
    usage = null,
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
    const current = String(text).trim();
    const userContent = constructPayload(
        history, current, targetHistory, batchFlags(current, history, endsSentence, continues),
    );
    const messages = [
        { role: 'system', content: systemPrompt },
        { role: 'user', content: userContent },
    ];

    const activeModel = (model || getConfiguredTranslationModel() || DEFAULT_TRANSLATION_MODEL).trim();
    // One deadline for every attempt (each attempt also has its own timeoutMs).
    const budget = createCombinedSignal(signal, timeoutMs);

    try {
        const translated = await chatOnce({
            apiKey: key,
            model: activeModel,
            messages,
            temperature,
            maxTokens,
            timeoutMs,
            signal: budget.signal,
            fetchImpl,
            usage,
        });
        // No text, or only punctuation or a lone filler (the model may answer ','): nothing to say.
        return hasMinimumContent(translated) ? translated : '';
    } catch (err) {
        if (signal?.aborted) {
            return null;
        }
        const status = Number.isInteger(err?.status) ? err.status : null;
        const { kind } = classifyFailure(status, err?.detail || '');
        if (kind === 'model') {
            onFatal?.({ kind, model: activeModel, message: translationModelRefusedMessage(activeModel) });
        } else if (kind === 'auth') {
            onWarning?.('OpenAI rejected the API key. Check your OpenAI key in Settings.');
        } else if (kind === 'quota') {
            onWarning?.('The OpenAI account has no credit left (quota). Add credit to the OpenAI account.');
        } else if (status === 429) {
            onWarning?.('OpenAI rate limit reached for a segment.');
        } else {
            onWarning?.(TRANSIENT_TRANSLATION_WARNING);
        }
        return null;
    } finally {
        budget.cleanup();
    }
}

// ============== Direct Client-Side TTS ==============

function sleepWithAbort(ms, signal) {
    if (signal?.aborted) return Promise.resolve(false);
    return new Promise((resolve) => {
        const timer = setTimeout(() => {
            if (signal) signal.removeEventListener('abort', onAbort);
            resolve(true);
        }, ms);
        const onAbort = () => {
            clearTimeout(timer);
            resolve(false);
        };
        if (signal) {
            signal.addEventListener('abort', onAbort, { once: true });
        }
    });
}

// The attempt result for a voice request that got a non-OK HTTP answer: classifyFailure decides whether
// to repeat it and whether the account can't use the model (the body is read for that, never shown).
async function failedTtsResult(res) {
    let errBody = '';
    try { errBody = String(await res.text() || ''); } catch {}
    const { kind, retryable } = classifyFailure(res.status, errBody);
    return { ok: false, status: res.status, value: null, retryable, kind };
}

async function runTtsWithRetries(attemptFn, {
    maxRetries = TTS_RETRY_BACKOFFS_MS.length,
    backoffsMs = TTS_RETRY_BACKOFFS_MS,
    signal = null,
} = {}) {
    let lastResult = null;
    for (let attempt = 0; attempt <= maxRetries; attempt++) {
        if (signal?.aborted) {
            return { ok: false, status: 0, value: null, retryable: false };
        }
        lastResult = await attemptFn(attempt);
        if (lastResult.ok || !lastResult.retryable || signal?.aborted || attempt >= maxRetries) {
            return lastResult;
        }
        const delayMs = backoffsMs[Math.min(attempt, backoffsMs.length - 1)] ?? 600;
        const waited = await sleepWithAbort(delayMs, signal);
        if (!waited) {
            return { ok: false, status: 0, value: null, retryable: false };
        }
    }
    return lastResult || { ok: false, status: 0, value: null, retryable: false };
}

async function synthesizeElevenLabs({
    text,
    voiceId,
    targetLang,
    apiKey,
    speed,
    model,
    previousText = '',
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
        finalText = finalText.replace(BREAK_TAG_RE, ' ').trim();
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
    if (previousText && !v3OrV4) {
        const prevClean = String(previousText).replace(/\s+/g, ' ').trim().slice(-250);
        if (prevClean) body.previous_text = prevClean;
    }

    const result = await runTtsWithRetries(async () => {
        const { signal: reqSignal, cleanup } = createCombinedSignal(signal, timeoutMs);
        try {
            const res = await fetchImpl(
                `${ELEVENLABS_BASE_URL}/v1/text-to-speech/${encodeURIComponent(resolvedVoice)}?output_format=mp3_44100_64`,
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
            if (!res.ok) {
                return failedTtsResult(res);
            }
            const buf = await res.arrayBuffer();
            if (!buf || buf.byteLength === 0) {
                return { ok: false, status: 200, value: null, retryable: false };
            }
            return { ok: true, status: 200, value: new Blob([buf], { type: 'audio/mpeg' }), retryable: false };
        } catch {
            return { ok: false, status: 0, value: null, retryable: !signal?.aborted };
        } finally {
            cleanup();
        }
    }, { maxRetries: 2, backoffsMs: TTS_RETRY_BACKOFFS_MS, signal });

    return result.ok ? result.value : null;
}

async function synthesizeOpenAI({
    text,
    voiceId,
    targetLang,
    apiKey,
    speed = 1.0,
    ttsModel = DEFAULT_OPENAI_TTS_MODEL,
    endsSentence = true,
    onFallbackModel = null,
    timeoutMs,
    signal,
    fetchImpl,
    nowFn = nowMs,
}) {
    const key = cleanKey(apiKey);
    if (!key) return null;

    const cleanText = cleanPlainTtsText(text);
    if (!cleanText) return null;

    const resolvedVoice = resolveVoiceForService('openai', voiceId, targetLang);
    const clampedSpeed = Math.max(0.75, Math.min(1.25, Number(speed) || 1.0));
    const primary = (ttsModel || DEFAULT_OPENAI_TTS_MODEL).trim();
    const fallback = FALLBACK_OPENAI_TTS_MODEL;
    const rejectKey = `tts:${primary}:${await hashKey(key)}`;

    const attemptModel = async (chosenModel) => {
        // gpt-4o-mini-tts applies post-hoc DSP time-stretching whenever speed != 1.0, adding
        // audible metallic artifacts; keep it at native 1.0 and steer pace cleanly via instructions.
        const effectiveSpeed = chosenModel === 'gpt-4o-mini-tts' ? 1.0 : clampedSpeed;
        const body = {
            model: chosenModel,
            voice: openaiVoiceForModel(resolvedVoice, chosenModel),
            input: cleanText,
            response_format: 'mp3',
            speed: effectiveSpeed,
        };
        if (chosenModel === 'gpt-4o-mini-tts') {
            body.instructions = endsSentence
                ? OPENAI_TTS_INSTRUCTIONS
                : `${OPENAI_TTS_INSTRUCTIONS}${OPENAI_TTS_CONTINUATION_CUE}`;
        }

        return runTtsWithRetries(async () => {
            const { signal: reqSignal, cleanup } = createCombinedSignal(signal, timeoutMs);
            try {
                const res = await fetchImpl(`${OPENAI_BASE_URL}/v1/audio/speech`, {
                    method: 'POST',
                    headers: {
                        Authorization: `Bearer ${key}`,
                        'Content-Type': 'application/json',
                    },
                    body: JSON.stringify(body),
                    signal: reqSignal,
                });
                if (!res.ok) {
                    return failedTtsResult(res);
                }
                const buf = await res.arrayBuffer();
                if (!buf || buf.byteLength === 0) {
                    return { ok: false, status: 200, value: null, retryable: false };
                }
                return { ok: true, status: 200, value: new Blob([buf], { type: 'audio/mpeg' }), retryable: false };
            } catch {
                return { ok: false, status: 0, value: null, retryable: !signal?.aborted };
            } finally {
                cleanup();
            }
        }, { maxRetries: 2, backoffsMs: TTS_RETRY_BACKOFFS_MS, signal });
    };

    // onFallbackModel(fallback, primary): the voice runs on the fallback model (the caller tells the user once).
    if (primary !== fallback && isModelRejected(rejectKey, nowFn())) {
        onFallbackModel?.(fallback, primary);
        const res = await attemptModel(fallback);
        return res.value;
    }

    const first = await attemptModel(primary);
    if (first.ok) return first.value;
    if (signal?.aborted) return null;
    if (primary !== fallback && first.kind === 'model') {
        markModelRejected(rejectKey, nowFn());
        onFallbackModel?.(fallback, primary);
        const second = await attemptModel(fallback);
        return second.value;
    }
    return null;
}

function synthesizeDeepgramWsOnce({
    cleanText,
    resolvedVoice,
    key,
    timeoutMs = TTS_ITEM_DEADLINE_MS,
    signal = null,
    WebSocketImpl = globalThis.WebSocket,
}) {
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

        const finish = (result) => {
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
            resolve(result);
        };

        const onAbort = () => finish({ ok: false, status: 0, value: null, retryable: false });
        if (signal) {
            signal.addEventListener('abort', onAbort, { once: true });
        }

        timer = setTimeout(() => finish({ ok: false, status: 0, value: null, retryable: !signal?.aborted }), timeoutMs);

        try {
            ws = new WebSocketImpl(url, ['token', key]);
            ws.binaryType = 'arraybuffer';
        } catch {
            finish({ ok: false, status: 0, value: null, retryable: !signal?.aborted });
            return;
        }

        ws.onopen = () => {
            if (settled) return;
            try {
                ws.send(JSON.stringify({ type: 'Speak', text: cleanText }));
                ws.send(JSON.stringify({ type: 'Flush' }));
            } catch {
                finish({ ok: false, status: 0, value: null, retryable: !signal?.aborted });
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
                    finish({ ok: Boolean(blob), status: 200, value: blob, retryable: false });
                } else if (msg?.type === 'Error' || msg?.err_code) {
                    const errText = [msg?.err_code, msg?.err_msg, msg?.description, msg?.message]
                        .filter(Boolean).map(String).join(' ');
                    // The HTTP status in the error text; an error naming the key or credit without one is
                    // the socket's form of a 401. classifyFailure decides the rest.
                    const statusMatch = errText.match(/\b([45]\d\d)\b/);
                    const status = statusMatch
                        ? Number(statusMatch[1])
                        : (/auth|quota|credit/i.test(errText) ? 401 : null);
                    const { retryable } = classifyFailure(status, errText);
                    finish({ ok: false, status: status || 0, value: null, retryable: retryable && !signal?.aborted });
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

        ws.onerror = () => finish({ ok: false, status: 0, value: null, retryable: !signal?.aborted });
        ws.onclose = (event) => {
            const authCode = event?.code === 1008 || event?.code === 4001 || event?.code === 4003;
            finish({ ok: false, status: 0, value: null, retryable: !authCode && !signal?.aborted });
        };
    });
}

async function synthesizeDeepgramWs({
    text,
    voiceId,
    targetLang,
    apiKey,
    timeoutMs = TTS_ITEM_DEADLINE_MS,
    signal = null,
    WebSocketImpl = globalThis.WebSocket,
}) {
    const key = cleanKey(apiKey);
    const cleanText = cleanPlainTtsText(text);
    if (!key || !cleanText || typeof WebSocketImpl !== 'function' || signal?.aborted) {
        return null;
    }

    const resolvedVoice = resolveVoiceForService('deepgram', voiceId, targetLang);
    const result = await runTtsWithRetries(
        () => synthesizeDeepgramWsOnce({
            cleanText,
            resolvedVoice,
            key,
            timeoutMs,
            signal,
            WebSocketImpl,
        }),
        { maxRetries: 1, backoffsMs: [600], signal }
    );
    return result.ok ? result.value : null;
}

export async function synthesizeSpeech({
    text,
    service = 'openai',
    voiceId = '',
    targetLang = 'en',
    keys = {},
    speed = 1.0,
    previousText = '',
    endsSentence = true,
    elevenlabsModel = DEFAULT_ELEVENLABS_MODEL,
    openaiTtsModel = DEFAULT_OPENAI_TTS_MODEL,
    onFallbackModel = null,
    signal = null,
    fetchImpl = globalThis.fetch,
    WebSocketImpl = globalThis.WebSocket,
    timeoutMs = TTS_ITEM_DEADLINE_MS,
    deepgramTimeoutMs = TTS_ITEM_DEADLINE_MS,
    nowFn = nowMs,
} = {}) {
    if (!text || !String(text).trim() || signal?.aborted) {
        return null;
    }

    const svc = String(service || 'openai').trim().toLowerCase();
    const lang = String(targetLang || 'en').trim().toLowerCase();

    if (svc === 'elevenlabs') {
        return synthesizeElevenLabs({
            text,
            voiceId,
            targetLang: lang,
            apiKey: keys?.elevenlabs,
            speed,
            model: elevenlabsModel,
            previousText,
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
            speed,
            ttsModel: openaiTtsModel,
            endsSentence,
            onFallbackModel,
            timeoutMs,
            signal,
            fetchImpl,
            nowFn,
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
                speed,
                ttsModel: openaiTtsModel,
                endsSentence,
                onFallbackModel,
                timeoutMs,
                signal,
                fetchImpl,
                nowFn,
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
            speed,
            ttsModel: openaiTtsModel,
            endsSentence,
            onFallbackModel,
            timeoutMs,
            signal,
            fetchImpl,
            nowFn,
        });
    }

    return null;
}

// ============== Closed-Loop Speaking-Rate Controller ==============

class ClosedLoopRateController {
    constructor({ initialSpeed = 0.95, minSpeed = 0.88, maxSpeed = 1.08 } = {}) {
        this.speed = initialSpeed;
        this.minSpeed = minSpeed;
        this.maxSpeed = maxSpeed;
        this.cumSrcSec = 0;
        this.cumTtsSec = 0;
    }

    getSpeed() {
        return Math.round(Math.max(this.minSpeed, Math.min(this.maxSpeed, this.speed)) * 100) / 100;
    }

    observe(speechDurSec, estimatedAudioSec) {
        if (!estimatedAudioSec || estimatedAudioSec <= 0.2) return;
        const decay = 0.72;
        const clampedSrc = Math.min(14.0, Math.max(1.5, speechDurSec || 4.0));
        const effTts = Math.max(0.4, estimatedAudioSec - 0.30);
        this.cumSrcSec = this.cumSrcSec * decay + clampedSrc;
        this.cumTtsSec = this.cumTtsSec * decay + effTts;
        if (this.cumSrcSec > 0) {
            const ratio = this.cumTtsSec / this.cumSrcSec;
            const target = Math.max(this.minSpeed, Math.min(this.maxSpeed, this.speed * ratio));
            this.speed = Math.max(this.minSpeed, Math.min(this.maxSpeed, 0.55 * this.speed + 0.45 * target));
        }
    }
}

// ============== PersonalTranslatorSession ==============

export class PersonalTranslatorSession {
    constructor({
        keys = {},
        sourceLang = 'tr',
        targetLang = 'en',
        ttsService = 'openai',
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
        openaiTtsModel = DEFAULT_OPENAI_TTS_MODEL,
        maxQueueSize = 20,
        bufferTimeoutMs = DEFAULT_BUFFER_CEILING_MS,
        batchThreshold = 12,
        watchdogIntervalMs = 250,
        ttsDeadlineMs = TTS_ITEM_DEADLINE_MS,
        translationTimeoutMs = TRANSLATION_TIMEOUT_MS,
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
        this._ttsService = String(ttsService || 'openai').trim().toLowerCase();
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
        this._openaiTtsModel = openaiTtsModel;
        this._openaiTtsFallback = false;
        this._maxQueueSize = maxQueueSize;
        this._watchdogIntervalMs = watchdogIntervalMs;
        const parsedTtsDeadline = Number(ttsDeadlineMs);
        this._ttsDeadlineMs = Number.isFinite(parsedTtsDeadline) && parsedTtsDeadline >= 0
            ? parsedTtsDeadline
            : TTS_ITEM_DEADLINE_MS;
        const parsedTranslationTimeout = Number(translationTimeoutMs);
        this._translationTimeoutMs = Number.isFinite(parsedTranslationTimeout) && parsedTranslationTimeout > 0
            ? parsedTranslationTimeout
            : TRANSLATION_TIMEOUT_MS;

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
        this._rateController = new ClosedLoopRateController();
        this._targetHistory = [];
        // What this session translated since start(), for the next request (same as server.py
        // TranslationProcessor _sources/_open_speaker): the source texts ([PREVIOUS_SOURCE], newest last)
        // and the speaker whose sentence the last one left open (continues=yes for that speaker's next
        // segment; null after a finished sentence or a lost segment). Segments never translated (failed,
        // dropped, fillers, empty replies) are in neither.
        this._sourceHistory = [];
        this._openSpeaker = null;
        // The full queue dropped a segment that was due after the one being translated (see _enqueue)
        this._queueDropped = false;
        // Translation token totals since start(), logged once by stop()
        this._usage = new TokenUsage();

        this._stt = null;
        this._watchdogTimer = null;
        this._abortController = null;
        this._queue = [];
        this._deliveryQueue = [];
        this._activeDeliveryEntry = null;
        this._processing = false;
        this._delivering = false;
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
        this._deliveryQueue = [];
        this._activeDeliveryEntry = null;
        this._targetHistory = [];
        this._sourceHistory = [];
        this._openSpeaker = null;
        this._queueDropped = false;
        this._usage = new TokenUsage();
        this._rateController = new ClosedLoopRateController();
        this._openaiTtsFallback = false;
        this._processing = false;
        this._delivering = false;
        this._running = true;

        this._stt = new DeepgramLiveSTT({
            apiKey: this._keys.deepgram,
            language: this._sourceLang,
            diarize: false,
            interimResults: true,
            endpointing: 500,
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
            const flushed = this._buffer.flush({ forceAll: true });
            if (flushed.content) {
                this._enqueue(flushed);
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
        return !this._processing && !this._delivering && this._queue.length === 0 && this._deliveryQueue.length === 0 && !this._buffer.hasPending();
    }

    async stop() {
        const wasRunning = this._running;
        this._running = false;
        this._stopWatchdog();
        this._queue = [];
        const pendingDeliveries = this._deliveryQueue;
        this._deliveryQueue = [];
        for (const entry of pendingDeliveries) {
            entry?.abortItem?.(new Error('Session stopped'));
        }
        if (this._activeDeliveryEntry) {
            this._activeDeliveryEntry.abortItem?.(new Error('Session stopped'));
            this._activeDeliveryEntry = null;
        }

        if (this._abortController) {
            this._abortController.abort();
            this._abortController = null;
        }

        // One line per session with the token counts (no text): whether prompt caching is hitting.
        const usage = this._usage;
        this._usage = new TokenUsage();
        if (usage.requests > 0) {
            console.info(`Translation usage (Personal session): ${usage.summary()}`);
        }

        const stt = this._stt;
        this._stt = null;
        if (stt) {
            await stt.stop();
        }
        return wasRunning;
    }

    // A failure every later segment would hit too (the OpenAI account can't use the translation model):
    // report it through onError, the path the pages already use for fatal errors, and stop the session,
    // so no further request is sent.
    _stopForFatal(message) {
        if (!this._running) return;
        this._onError?.(message);
        this.stop().catch(() => {});
    }

    _startWatchdog() {
        this._stopWatchdog();
        this._watchdogTimer = setInterval(() => {
            if (!this._running) return;
            const flushed = this._buffer.pollFlush();
            if (flushed && flushed.content) {
                this._enqueue(flushed);
            }
        }, this._watchdogIntervalMs);
    }

    _stopWatchdog() {
        if (this._watchdogTimer !== null) {
            clearInterval(this._watchdogTimer);
            this._watchdogTimer = null;
        }
    }

    _handleTranscript({
        transcript, isFinal, confidence, speaker, startSec = null, endSec = null, windowStartSec = null, windowEndSec = null,
    }) {
        if (!this._running || !transcript) return;

        // Mark active speech on EVERY interim or final transcript. An interim's audio window also dates its
        // segment's speech (the final's goes to addSegment).
        if (isFinal) {
            this._buffer.markActivity();
        } else {
            this._buffer.markActivity(windowStartSec, windowEndSec);
        }

        if (confidence !== null && confidence < 0.7 && isFinal) {
            this._onWarning?.('Low audio quality detected. Try moving closer to the speaker or reducing background noise.');
        }

        const speakerId = speaker !== null && speaker !== undefined
            ? Math.min(Math.max(0, speaker), 2)
            : this._currentSpeaker;

        if (isFinal) {
            if (speakerId !== this._currentSpeaker && this._buffer.hasPending()) {
                const flushed = this._buffer.flush({ forceAll: true });
                if (flushed.content) {
                    this._enqueue(flushed);
                }
            }

            this._currentSpeaker = speakerId;
            this._buffer.addSegment(transcript, speakerId, startSec, endSec, windowStartSec, windowEndSec);

            const flushed = this._buffer.pollFlush();
            if (flushed && flushed.content) {
                this._enqueue(flushed);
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

    _enqueue(itemOrText, speakerId = 0, sourceSpanSec = 4.0, endsSentence = true) {
        if (!this._running) return;
        let item;
        if (itemOrText && typeof itemOrText === 'object') {
            const span = itemOrText.sourceSpanSec ?? 4.0;
            item = {
                text: itemOrText.content ?? itemOrText.text ?? '',
                speakerId: itemOrText.speakerId ?? 0,
                sourceSpanSec: span,
                speechDurSec: itemOrText.speechDurSec ?? span,
                srcStartSec: itemOrText.srcStartSec ?? null,
                srcEndSec: itemOrText.srcEndSec ?? null,
                speakerGapSec: itemOrText.speakerGapSec ?? 0,
                spokenAtMs: itemOrText.spokenAtMs ?? null,
                endsSentence: itemOrText.endsSentence ?? true,
            };
        } else {
            item = {
                text: itemOrText,
                speakerId,
                sourceSpanSec,
                speechDurSec: sourceSpanSec,
                srcStartSec: null,
                srcEndSec: null,
                speakerGapSec: 0,
                spokenAtMs: null,
                endsSentence,
            };
        }
        if (!item.text) return;
        if (this._queue.length >= this._maxQueueSize) {
            this._queue.shift();
            this._queueDropped = true;
        }
        this._queue.push(item);
        if (!this._processing) {
            this._drainQueue();
        }
    }

    async _drainQueue() {
        this._processing = true;
        try {
            while (this._running && this._queue.length > 0) {
                const item = this._queue.shift();
                await this._translateAndDispatchTts(item);
            }
        } finally {
            this._processing = false;
        }
    }

    async _translateAndDispatchTts({
        text,
        speakerId,
        sourceSpanSec,
        speechDurSec,
        srcStartSec,
        srcEndSec,
        speakerGapSec,
        spokenAtMs,
        endsSentence,
    }) {
        const signal = this._abortController?.signal || null;
        if (!this._running || signal?.aborted) return;
        if (this._queueDropped) { // a segment between the last one and this one was never translated
            this._queueDropped = false;
            this._openSpeaker = null;
        }
        if (!hasMinimumContent(text)) return;

        const clock = this._nowFn || nowMs;
        const tStart = clock();
        const prevTranslation = this._targetHistory.length > 0
            ? this._targetHistory[this._targetHistory.length - 1]
            : '';

        // The context is what this session translated; continues only if that left this speaker's
        // sentence open (see _sourceHistory).
        const translation = await translateSegment({
            text,
            history: [...this._sourceHistory],
            endsSentence,
            continues: this._openSpeaker === speakerId,
            targetHistory: this._targetHistory.slice(-4),
            sourceLangName: this._sourceLangName,
            targetLangName: this._targetLangName,
            userContext: this._context,
            apiKey: this._keys.openai,
            model: this._translationModel,
            timeoutMs: this._translationTimeoutMs,
            signal,
            onWarning: (msg) => {
                if (this._running) this._onWarning?.(msg);
            },
            onFatal: ({ message }) => this._stopForFatal(message),
            fetchImpl: this._fetchImpl,
            usage: this._usage,
        });

        const translateMs = Math.max(0, Math.round(clock() - tStart));
        if (!this._running || signal?.aborted) return;
        if (translation === null) {
            // Failed (translateSegment warned): Personal mode doesn't retry a segment, so it is lost.
            this._openSpeaker = null;
            return;
        }
        // The answer had nothing to say (fillers only, see translateSegment). Not a failure, and not a
        // translated segment: like a lone filler, it leaves the continuity as it was.
        if (!translation) return;

        this._sourceHistory.push(text);
        if (this._sourceHistory.length > 6) {
            this._sourceHistory.shift();
        }
        this._openSpeaker = endsSentence ? null : speakerId;
        this._targetHistory.push(translation);
        if (this._targetHistory.length > 6) {
            this._targetHistory.shift();
        }

        const ttsParts = splitTtsSentences(translation, 7);
        if (ttsParts.length === 0) return;

        const shouldSynthesize = this._alwaysSynthesize || !this._muted;
        const speed = this._rateController.getSpeed();
        const totalChars = ttsParts.reduce((sum, p) => sum + Math.max(1, p.length), 0);
        const hasTimestamps = typeof srcStartSec === 'number' && Number.isFinite(srcStartSec)
            && typeof srcEndSec === 'number' && Number.isFinite(srcEndSec);
        const spanDur = hasTimestamps ? Math.max(0, srcEndSec - srcStartSec) : 0;
        const spanForSpokenMs = hasTimestamps ? spanDur * 1000 : Math.max(0, sourceSpanSec) * 1000;
        const hasSpokenAt = typeof spokenAtMs === 'number' && Number.isFinite(spokenAtMs);
        const effSpeechDur = typeof speechDurSec === 'number' && Number.isFinite(speechDurSec)
            ? speechDurSec
            : sourceSpanSec;

        let cumFrac = 0;
        for (let i = 0; i < ttsParts.length; i++) {
            const partText = ttsParts[i];
            const isFirst = i === 0;
            const isLast = i === ttsParts.length - 1;
            const partEndsSentence = isLast ? endsSentence : true;
            const partPrevText = isFirst ? prevTranslation : ttsParts[i - 1];
            const frac = Math.max(1, partText.length) / totalChars;

            const partSrcStart = hasTimestamps ? srcStartSec + spanDur * cumFrac : null;
            const partSrcEnd = hasTimestamps
                ? (isLast ? srcEndSec : srcStartSec + spanDur * (cumFrac + frac))
                : null;
            const partSpokenAtMs = hasSpokenAt ? round3(spokenAtMs + spanForSpokenMs * cumFrac) : null;
            cumFrac += frac;

            const partSpeechDur = Math.max(0.4, effSpeechDur * frac);
            const partSourceSpan = Math.max(0.5, sourceSpanSec * frac);
            const partSpeakerGap = isFirst ? (speakerGapSec || 0) : 0;
            const partOriginal = isFirst ? text : '';

            const createdAt = clock();
            const deadline = createdAt + this._ttsDeadlineMs;
            const tTts = createdAt;
            const entry = {
                text: partOriginal,
                translation: partText,
                sourceSpanSec: partSourceSpan,
                speechDurSec: partSpeechDur,
                srcStartSec: partSrcStart,
                srcEndSec: partSrcEnd,
                speakerGapSec: partSpeakerGap,
                spokenAtMs: partSpokenAtMs,
                endsSentence: partEndsSentence,
                shouldSynthesize,
                tStart,
                tTts,
                translateMs,
                deadline,
                settled: !shouldSynthesize,
                settledResult: { audioBlob: null, ttsMs: 0, timedOut: false },
                ttsPromise: null,
                abortItem: () => {},
                speed,
            };

            if (shouldSynthesize) {
                const itemController = new AbortController();
                let deadlineTimer = null;
                let cleanedUp = false;

                const cleanupItem = () => {
                    if (cleanedUp) return;
                    cleanedUp = true;
                    if (deadlineTimer !== null) {
                        clearTimeout(deadlineTimer);
                        deadlineTimer = null;
                    }
                    if (signal) {
                        signal.removeEventListener('abort', onParentAbort);
                    }
                };

                const onParentAbort = () => {
                    if (!itemController.signal.aborted) {
                        itemController.abort(signal?.reason);
                    }
                    cleanupItem();
                };

                const abortItem = (reason = new Error('TTS deadline exceeded')) => {
                    if (!itemController.signal.aborted) {
                        itemController.abort(reason);
                    }
                    cleanupItem();
                };

                if (signal) {
                    if (signal.aborted) {
                        itemController.abort(signal.reason);
                    } else {
                        signal.addEventListener('abort', onParentAbort, { once: true });
                    }
                }

                if (!itemController.signal.aborted) {
                    deadlineTimer = setTimeout(() => {
                        deadlineTimer = null;
                        if (!itemController.signal.aborted) {
                            itemController.abort(new Error('TTS deadline exceeded'));
                        }
                    }, this._ttsDeadlineMs);
                }

                entry.abortItem = abortItem;

                const activeOpenAiModel = this._openaiTtsFallback
                    ? FALLBACK_OPENAI_TTS_MODEL
                    : this._openaiTtsModel;
                entry.ttsPromise = synthesizeSpeech({
                    text: partText,
                    service: this._ttsService,
                    voiceId: this._voiceId,
                    targetLang: this._targetLang,
                    keys: this._keys,
                    speed,
                    previousText: partPrevText,
                    endsSentence: partEndsSentence,
                    elevenlabsModel: this._elevenlabsModel,
                    openaiTtsModel: activeOpenAiModel,
                    onFallbackModel: (fallback, primary) => {
                        if (this._openaiTtsFallback) return;
                        this._openaiTtsFallback = true;
                        // Once per session, as a warning: the voice goes on with the fallback model.
                        if (this._running) this._onWarning?.(voiceModelFallbackMessage(primary, fallback));
                    },
                    signal: itemController.signal,
                    timeoutMs: this._ttsDeadlineMs,
                    deepgramTimeoutMs: this._ttsDeadlineMs,
                    fetchImpl: this._fetchImpl,
                    WebSocketImpl: this._WebSocketImpl,
                    nowFn: clock,
                }).then((audioBlob) => {
                    const res = {
                        audioBlob,
                        ttsMs: Math.max(0, Math.round(clock() - tTts)),
                        timedOut: Boolean(!audioBlob && itemController.signal.aborted && !signal?.aborted),
                    };
                    entry.settled = true;
                    entry.settledResult = res;
                    return res;
                }).catch(() => {
                    const res = {
                        audioBlob: null,
                        ttsMs: Math.max(0, Math.round(clock() - tTts)),
                        timedOut: Boolean(itemController.signal.aborted && !signal?.aborted),
                    };
                    entry.settled = true;
                    entry.settledResult = res;
                    return res;
                }).finally(() => {
                    cleanupItem();
                });
            } else {
                entry.ttsPromise = Promise.resolve(entry.settledResult);
            }

            if (this._deliveryQueue.length >= this._maxQueueSize) {
                const evicted = this._deliveryQueue.shift();
                evicted?.abortItem?.(new Error('Delivery queue overflow'));
            }
            this._deliveryQueue.push(entry);
        }

        if (!this._delivering) {
            this._drainDeliveryQueue();
        }
    }

    async _drainDeliveryQueue() {
        this._delivering = true;
        const clock = this._nowFn || nowMs;
        try {
            while (this._running && this._deliveryQueue.length > 0) {
                const entry = this._deliveryQueue.shift();
                const signal = this._abortController?.signal || null;
                this._activeDeliveryEntry = entry;
                let result;
                try {
                    if (entry.settled) {
                        result = entry.settledResult;
                    } else {
                        const remainingMs = Math.max(0, entry.deadline - clock());
                        if (remainingMs <= 0) {
                            entry.abortItem?.(new Error('TTS deadline exceeded'));
                            result = {
                                audioBlob: null,
                                ttsMs: Math.max(0, Math.round(clock() - entry.tTts)),
                                timedOut: true,
                            };
                        } else {
                            result = await new Promise((resolve) => {
                                let done = false;
                                let raceTimer = null;
                                const finish = (val) => {
                                    if (done) return;
                                    done = true;
                                    if (raceTimer !== null) {
                                        clearTimeout(raceTimer);
                                        raceTimer = null;
                                    }
                                    if (signal) {
                                        signal.removeEventListener('abort', onParentStop);
                                    }
                                    resolve(val);
                                };
                                const onParentStop = () => {
                                    entry.abortItem?.(signal?.reason);
                                    finish({
                                        audioBlob: null,
                                        ttsMs: Math.max(0, Math.round(clock() - entry.tTts)),
                                        timedOut: false,
                                    });
                                };
                                if (signal) {
                                    if (signal.aborted) {
                                        onParentStop();
                                        return;
                                    }
                                    signal.addEventListener('abort', onParentStop, { once: true });
                                }
                                raceTimer = setTimeout(() => {
                                    raceTimer = null;
                                    entry.abortItem?.(new Error('TTS deadline exceeded'));
                                    finish({
                                        audioBlob: null,
                                        ttsMs: Math.max(0, Math.round(clock() - entry.tTts)),
                                        timedOut: true,
                                    });
                                }, remainingMs);
                                entry.ttsPromise.then(finish, () => finish({
                                    audioBlob: null,
                                    ttsMs: Math.max(0, Math.round(clock() - entry.tTts)),
                                    timedOut: false,
                                }));
                            });
                        }
                    }
                } finally {
                    if (this._activeDeliveryEntry === entry) {
                        this._activeDeliveryEntry = null;
                    }
                }
                const { audioBlob, ttsMs } = result;
                if (!this._running || signal?.aborted) return;

                if (entry.shouldSynthesize && !audioBlob && !this._muted) {
                    this._onWarning?.('Voice synthesis unavailable for a segment; captions were still delivered.');
                }
                if (audioBlob && audioBlob.size > 0) {
                    // Estimate duration (~160 WPM at 1.0x / speed) for closed-loop rate feedback
                    const wordCount = Math.max(1, entry.translation.trim().split(/\s+/).length);
                    const estDurSec = ((wordCount / 160) * 60) / (entry.speed || 1.0) + 0.35;
                    this._rateController.observe(entry.speechDurSec ?? entry.sourceSpanSec, estDurSec);
                }

                this._onResult?.({
                    original: entry.text,
                    translation: entry.translation,
                    endsSentence: entry.endsSentence,
                    srcStartSec: entry.srcStartSec,
                    srcEndSec: entry.srcEndSec,
                    speakerGapSec: entry.speakerGapSec,
                    spokenAtMs: entry.spokenAtMs,
                    audioBlob: entry.shouldSynthesize ? audioBlob : null,
                    metrics: {
                        translateMs: entry.translateMs,
                        ttsMs,
                        totalMs: Math.max(0, Math.round(clock() - entry.tStart)),
                    },
                });
            }
        } finally {
            this._delivering = false;
        }
    }
}
