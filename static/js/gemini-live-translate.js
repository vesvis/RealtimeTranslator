/**
 * Browser-direct Google Gemini 3.5 Live Translate engine.
 *
 * Streams raw 16 kHz mono 16-bit PCM audio over the Gemini Live API WebSocket
 * (v1beta BidiGenerateContent) to `gemini-3.5-live-translate-preview` and receives
 * continuous 24 kHz mono 16-bit PCM translated audio alongside live input/output
 * transcriptions and usage telemetry.
 */

export const GEMINI_LIVE_TRANSLATE_MODEL = 'gemini-3.5-live-translate-preview';
export const GEMINI_LIVE_38_MODEL = 'gemini-3.8-live';
export const GEMINI_WS_BASE_URL =
    'wss://generativelanguage.googleapis.com/ws/google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent';

export const GEMINI_INPUT_SAMPLE_RATE = 16000;
export const GEMINI_OUTPUT_SAMPLE_RATE = 24000;

// Official paid-tier pricing (25 tokens/sec audio):
// - gemini-3.5-live-translate-preview: $3.50/1M in (~$0.0053/min), $21.00/1M out (~$0.0315/min) -> ~$0.0368/min
// - gemini-3.8-live:                   $3.00/1M in (~$0.005/min),  $12.00/1M out (~$0.018/min)  -> ~$0.023/min
export const GEMINI_INPUT_USD_PER_MTOK = 3.50;
export const GEMINI_OUTPUT_USD_PER_MTOK = 21.00;
export const GEMINI_EST_USD_PER_MIN = 0.0368;

export const GEMINI_PRICING_BY_MODEL = {
    'gemini-3.5-live-translate-preview': { inputPerMTok: 3.50, outputPerMTok: 21.00, estPerMin: 0.0368 },
    'gemini-3.8-live': { inputPerMTok: 3.00, outputPerMTok: 12.00, estPerMin: 0.0230 },
};

export const GEMINI_LIVE_VOICES = [
    { id: 'Charon', name: 'Charon', description: 'Male - Informative, calm' },
    { id: 'Orus', name: 'Orus', description: 'Male - Firm, articulate' },
    { id: 'Fenrir', name: 'Fenrir', description: 'Male - Deep, authoritative' },
    { id: 'Puck', name: 'Puck', description: 'Male - Upbeat, clear' },
    { id: 'Kore', name: 'Kore', description: 'Female - Firm, clear' },
    { id: 'Aoede', name: 'Aoede', description: 'Female - Warm, natural' },
    { id: 'Leda', name: 'Leda', description: 'Female - Smooth, composed' },
    { id: 'Zephyr', name: 'Zephyr', description: 'Bright, expressive' },
];

export function isLiveTranslateModel(model) {
    return String(model || '').toLowerCase().includes('live-translate');
}

export function getGeminiPricing(model) {
    const clean = String(model || '').trim().replace(/^models\//, '');
    return GEMINI_PRICING_BY_MODEL[clean] || GEMINI_PRICING_BY_MODEL[GEMINI_LIVE_38_MODEL];
}

const GEMINI_LANG_MAP = {
    zh: 'zh-Hans',
    'zh-cn': 'zh-Hans',
    'zh-tw': 'zh-Hant',
    pt: 'pt-BR',
};

const MAX_SYSTEM_INSTRUCTION_CHARS = 4000;

function nowMs() {
    return typeof performance !== 'undefined' && typeof performance.now === 'function'
        ? performance.now()
        : Date.now();
}

function cleanKey(val) {
    if (typeof val !== 'string') return '';
    const trimmed = val.trim();
    return trimmed && trimmed !== 'dummy_key' ? trimmed : '';
}

/**
 * Normalize app language code to a Gemini Live Translate BCP-47 code.
 */
export function toGeminiLanguageCode(code) {
    const raw = String(code || 'en').trim();
    if (!raw) return 'en';
    const lower = raw.toLowerCase();
    if (Object.prototype.hasOwnProperty.call(GEMINI_LANG_MAP, lower)) {
        return GEMINI_LANG_MAP[lower];
    }
    return raw;
}

/**
 * Encode a Uint8Array (or ArrayBuffer / TypedArray) to base64 without call-stack limits.
 */
export function uint8ToBase64(input) {
    let bytes;
    if (input instanceof Uint8Array) {
        bytes = input;
    } else if (ArrayBuffer.isView(input)) {
        bytes = new Uint8Array(input.buffer, input.byteOffset, input.byteLength);
    } else if (input instanceof ArrayBuffer) {
        bytes = new Uint8Array(input);
    } else {
        return '';
    }
    if (bytes.byteLength === 0) return '';

    const CHUNK = 0x8000;
    const parts = [];
    for (let i = 0; i < bytes.byteLength; i += CHUNK) {
        const sub = bytes.subarray(i, Math.min(i + CHUNK, bytes.byteLength));
        parts.push(String.fromCharCode.apply(null, sub));
    }
    return globalThis.btoa(parts.join(''));
}

/**
 * Decode a base64 string into a Uint8Array.
 */
export function base64ToUint8(base64) {
    if (!base64 || typeof base64 !== 'string') return new Uint8Array(0);
    let cleaned = base64.trim().replace(/\s+/g, '').replace(/-/g, '+').replace(/_/g, '/');
    while (cleaned.length % 4 !== 0) {
        cleaned += '=';
    }
    const bin = globalThis.atob(cleaned);
    const out = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) {
        out[i] = bin.charCodeAt(i);
    }
    return out;
}

/**
 * Concatenate an array of Uint8Arrays into one Uint8Array.
 */
export function concatUint8Arrays(chunks) {
    if (!Array.isArray(chunks) || chunks.length === 0) return new Uint8Array(0);
    let total = 0;
    for (const c of chunks) {
        if (c && c.byteLength) total += c.byteLength;
    }
    const out = new Uint8Array(total);
    let offset = 0;
    for (const c of chunks) {
        if (!c || !c.byteLength) continue;
        out.set(c, offset);
        offset += c.byteLength;
    }
    return out;
}

/**
 * Wrap raw little-endian 16-bit mono PCM bytes in a standard RIFF/WAVE header Blob.
 */
export function pcm16ToWavBlob(pcmInput, sampleRate = GEMINI_OUTPUT_SAMPLE_RATE, channels = 1) {
    const pcmBytes = Array.isArray(pcmInput)
        ? concatUint8Arrays(pcmInput)
        : (pcmInput instanceof Uint8Array
            ? pcmInput
            : ArrayBuffer.isView(pcmInput)
                ? new Uint8Array(pcmInput.buffer, pcmInput.byteOffset, pcmInput.byteLength)
                : pcmInput instanceof ArrayBuffer
                    ? new Uint8Array(pcmInput)
                    : new Uint8Array(0));

    // Ensure even byte length (16-bit samples)
    const dataLength = pcmBytes.byteLength - (pcmBytes.byteLength % 2);
    const buffer = new ArrayBuffer(44 + dataLength);
    const view = new DataView(buffer);

    const writeStr = (offset, str) => {
        for (let i = 0; i < str.length; i++) {
            view.setUint8(offset + i, str.charCodeAt(i));
        }
    };

    const byteRate = sampleRate * channels * 2;
    const blockAlign = channels * 2;

    writeStr(0, 'RIFF');
    view.setUint32(4, 36 + dataLength, true);
    writeStr(8, 'WAVE');
    writeStr(12, 'fmt ');
    view.setUint32(16, 16, true); // PCM fmt chunk size
    view.setUint16(20, 1, true); // PCM format
    view.setUint16(22, channels, true);
    view.setUint32(24, sampleRate, true);
    view.setUint32(28, byteRate, true);
    view.setUint16(32, blockAlign, true);
    view.setUint16(34, 16, true); // bits per sample
    writeStr(36, 'data');
    view.setUint32(40, dataLength, true);

    new Uint8Array(buffer, 44).set(pcmBytes.subarray(0, dataLength));
    return new Blob([buffer], { type: 'audio/wav' });
}

/**
 * Downsample Float32 mono audio from `fromRate` to `toRate` using linear interpolation
 * and convert directly to little-endian Int16 PCM bytes.
 */
export function downsampleFloat32ToPcm16(float32Samples, fromRate, toRate = GEMINI_INPUT_SAMPLE_RATE) {
    if (!float32Samples || float32Samples.length === 0) return new Uint8Array(0);

    let samples = float32Samples;
    if (fromRate && toRate && Math.abs(fromRate - toRate) > 1) {
        const ratio = fromRate / toRate;
        const outLen = Math.max(1, Math.round(float32Samples.length / ratio));
        const resampled = new Float32Array(outLen);
        for (let i = 0; i < outLen; i++) {
            const pos = i * ratio;
            const idx = Math.floor(pos);
            const frac = pos - idx;
            const s0 = float32Samples[idx] || 0;
            const s1 = float32Samples[Math.min(idx + 1, float32Samples.length - 1)] || 0;
            resampled[i] = s0 + (s1 - s0) * frac;
        }
        samples = resampled;
    }

    const buf = new ArrayBuffer(samples.length * 2);
    const view = new DataView(buf);
    for (let i = 0; i < samples.length; i++) {
        const clamped = Math.max(-1, Math.min(1, samples[i]));
        const int16 = clamped < 0 ? Math.round(clamped * 0x8000) : Math.round(clamped * 0x7FFF);
        view.setInt16(i * 2, int16, true);
    }
    return new Uint8Array(buf);
}

/**
 * Decode an uploaded audio File/ArrayBuffer and resample it cleanly to 16 kHz mono PCM16.
 * Uses OfflineAudioContext when available for high-quality anti-aliased resampling.
 */
export async function decodeAudioBufferTo16kPcm(arrayBuffer) {
    const AudioCtx = globalThis.AudioContext || globalThis.webkitAudioContext;
    if (!AudioCtx) {
        throw new Error('Web Audio API is not supported in this browser.');
    }

    const decodeCtx = new AudioCtx();
    let decoded;
    try {
        decoded = await decodeCtx.decodeAudioData(arrayBuffer.slice(0));
    } finally {
        decodeCtx.close().catch(() => {});
    }

    // Mix down to mono
    const numChannels = decoded.numberOfChannels || 1;
    const monoLength = decoded.length;
    const mono = new Float32Array(monoLength);
    for (let ch = 0; ch < numChannels; ch++) {
        const chData = decoded.getChannelData(ch);
        for (let i = 0; i < monoLength; i++) {
            mono[i] += chData[i] / numChannels;
        }
    }

    let pcm16Bytes;
    const OfflineCtx = globalThis.OfflineAudioContext || globalThis.webkitOfflineAudioContext;
    if (OfflineCtx && Math.abs(decoded.sampleRate - GEMINI_INPUT_SAMPLE_RATE) > 1) {
        const targetLength = Math.max(1, Math.ceil(decoded.duration * GEMINI_INPUT_SAMPLE_RATE));
        const offline = new OfflineCtx(1, targetLength, GEMINI_INPUT_SAMPLE_RATE);
        const srcBuf = offline.createBuffer(1, monoLength, decoded.sampleRate);
        srcBuf.copyToChannel(mono, 0);
        const src = offline.createBufferSource();
        src.buffer = srcBuf;
        src.connect(offline.destination);
        src.start(0);
        const rendered = await offline.startRendering();
        pcm16Bytes = downsampleFloat32ToPcm16(rendered.getChannelData(0), GEMINI_INPUT_SAMPLE_RATE, GEMINI_INPUT_SAMPLE_RATE);
    } else {
        pcm16Bytes = downsampleFloat32ToPcm16(mono, decoded.sampleRate, GEMINI_INPUT_SAMPLE_RATE);
    }

    return {
        pcmBytes: pcm16Bytes,
        sampleRate: GEMINI_INPUT_SAMPLE_RATE,
        durationSec: pcm16Bytes.byteLength / (GEMINI_INPUT_SAMPLE_RATE * 2),
    };
}

/**
 * Gapless Web Audio streaming player for 24 kHz mono 16-bit PCM chunks.
 */
export class PcmStreamPlayer {
    constructor({ sampleRate = GEMINI_OUTPUT_SAMPLE_RATE, muted = false } = {}) {
        this._sampleRate = sampleRate;
        this._muted = Boolean(muted);
        this._ctx = null;
        this._gain = null;
        this._nextTime = 0;
        this._activeSources = new Set();
    }

    _ensureContext() {
        if (!this._ctx) {
            const Ctx = globalThis.AudioContext || globalThis.webkitAudioContext;
            if (!Ctx) return null;
            this._ctx = new Ctx({ sampleRate: this._sampleRate });
            this._gain = this._ctx.createGain();
            this._gain.gain.value = this._muted ? 0 : 1;
            this._gain.connect(this._ctx.destination);
            this._nextTime = 0;
        }
        if (this._ctx.state === 'suspended') {
            this._ctx.resume().catch(() => {});
        }
        return this._ctx;
    }

    unlock() {
        this._ensureContext();
    }

    setMuted(muted) {
        this._muted = Boolean(muted);
        if (this._gain && this._ctx) {
            this._gain.gain.setTargetAtTime(this._muted ? 0 : 1, this._ctx.currentTime, 0.015);
        }
    }

    isMuted() {
        return this._muted;
    }

    enqueuePcm16(pcmBytes) {
        if (!pcmBytes || pcmBytes.byteLength < 2) return;
        const ctx = this._ensureContext();
        if (!ctx || !this._gain) return;

        const sampleCount = Math.floor(pcmBytes.byteLength / 2);
        const view = new DataView(pcmBytes.buffer, pcmBytes.byteOffset, sampleCount * 2);
        const audioBuffer = ctx.createBuffer(1, sampleCount, this._sampleRate);
        const channel = audioBuffer.getChannelData(0);
        for (let i = 0; i < sampleCount; i++) {
            channel[i] = view.getInt16(i * 2, true) / 32768;
        }

        const src = ctx.createBufferSource();
        src.buffer = audioBuffer;
        src.connect(this._gain);

        const now = ctx.currentTime;
        const startAt = Math.max(now + 0.03, this._nextTime);
        this._nextTime = startAt + audioBuffer.duration;

        this._activeSources.add(src);
        src.onended = () => {
            this._activeSources.delete(src);
        };
        try {
            src.start(startAt);
        } catch {
            this._activeSources.delete(src);
        }
    }

    stop() {
        for (const src of this._activeSources) {
            try {
                src.stop();
                src.disconnect();
            } catch {
                // Ignore already-stopped nodes
            }
        }
        this._activeSources.clear();
        this._nextTime = 0;
    }

    async close() {
        this.stop();
        const ctx = this._ctx;
        this._ctx = null;
        this._gain = null;
        if (ctx) {
            try {
                await ctx.close();
            } catch {
                // Ignore close errors
            }
        }
    }
}

/**
 * Compute normalized RMS energy (0.0 .. 1.0) of a little-endian 16-bit PCM chunk.
 */
export function computePcm16Rms(pcmBytes) {
    if (!pcmBytes || pcmBytes.byteLength < 2) return 0;
    const sampleCount = Math.floor(pcmBytes.byteLength / 2);
    const view = new DataView(pcmBytes.buffer, pcmBytes.byteOffset, sampleCount * 2);
    let sumSq = 0;
    for (let i = 0; i < sampleCount; i++) {
        const s = view.getInt16(i * 2, true) / 32768;
        sumSq += s * s;
    }
    return Math.sqrt(sumSq / sampleCount);
}

/**
 * Build the BidiGenerateContentSetup payload for Gemini Live models:
 * - `gemini-3.5-live-translate-preview`: uses `generationConfig.translationConfig` (full-duplex)
 * - `gemini-3.8-live`: uses `generationConfig.speechConfig`, manual VAD (`automaticActivityDetection.disabled: true`),
 *   `NO_INTERRUPTION`, and `contextWindowCompression` for lossless queued turns across long lectures.
 */
export function buildLiveTranslateSetup({
    model = GEMINI_LIVE_TRANSLATE_MODEL,
    targetLang = 'en',
    echoTargetLanguage = false,
    voiceName = 'Charon',
    silenceDurationMs = 650,
    manualVad = true,
    systemInstruction = '',
} = {}) {
    const cleanModel = String(model || GEMINI_LIVE_TRANSLATE_MODEL).trim().replace(/^models\//, '');
    const translateMode = isLiveTranslateModel(cleanModel);

    const generationConfig = {
        responseModalities: ['AUDIO'],
    };

    const setup = {
        model: `models/${cleanModel}`,
        inputAudioTranscription: {},
        outputAudioTranscription: {},
        generationConfig,
    };

    if (translateMode) {
        generationConfig.translationConfig = {
            targetLanguageCode: toGeminiLanguageCode(targetLang),
            echoTargetLanguage: Boolean(echoTargetLanguage),
        };
    } else {
        const cleanVoice = typeof voiceName === 'string' && voiceName.trim() ? voiceName.trim() : 'Charon';
        generationConfig.speechConfig = {
            voiceConfig: {
                prebuiltVoiceConfig: {
                    voiceName: cleanVoice,
                },
            },
        };
        if (manualVad) {
            setup.realtimeInputConfig = {
                activityHandling: 'NO_INTERRUPTION',
                automaticActivityDetection: {
                    disabled: true,
                },
            };
        } else {
            const vadMs = Math.max(200, Math.min(3000, Number(silenceDurationMs) || 650));
            setup.realtimeInputConfig = {
                activityHandling: 'NO_INTERRUPTION',
                automaticActivityDetection: {
                    disabled: false,
                    silenceDurationMs: vadMs,
                },
            };
        }
        setup.contextWindowCompression = {
            slidingWindow: {},
        };
    }

    const instr = typeof systemInstruction === 'string'
        ? systemInstruction.trim().slice(0, MAX_SYSTEM_INSTRUCTION_CHARS)
        : '';
    if (instr) {
        setup.systemInstruction = {
            parts: [{ text: instr }],
        };
    }
    return { setup };
}

/**
 * Decode a WebSocket message payload (string, Blob, or ArrayBuffer) to parsed JSON.
 */
async function decodeWsJson(data) {
    let text = '';
    if (typeof data === 'string') {
        text = data;
    } else if (typeof Blob !== 'undefined' && data instanceof Blob) {
        text = await data.text();
    } else if (data instanceof ArrayBuffer) {
        text = new TextDecoder('utf-8').decode(data);
    } else if (ArrayBuffer.isView(data)) {
        text = new TextDecoder('utf-8').decode(data);
    } else {
        return null;
    }
    if (!text) return null;
    try {
        return JSON.parse(text);
    } catch {
        return null;
    }
}

/**
 * Live bidirectional WebSocket session for Gemini 3.5 Live Translate.
 */
export class GeminiLiveTranslateSession {
    constructor({
        apiKey,
        model = GEMINI_LIVE_TRANSLATE_MODEL,
        targetLang = 'en',
        echoTargetLanguage = false,
        voiceName = 'Charon',
        silenceDurationMs = 650,
        manualVad = true,
        speechRmsThreshold = 0.014,
        minSpeechMs = 1200,
        maxTurnMs = 12000,
        systemInstruction = '',
        connectTimeoutMs = 12000,
        onReady = null,
        onInputTranscript = null,
        onOutputTranscript = null,
        onAudioChunk = null,
        onTurnComplete = null,
        onUsage = null,
        onError = null,
        onClose = null,
        WebSocketImpl = globalThis.WebSocket,
        nowFn = null,
    } = {}) {
        this._apiKey = cleanKey(apiKey);
        this._model = String(model || GEMINI_LIVE_TRANSLATE_MODEL).trim();
        this._targetLang = String(targetLang || 'en').trim();
        this._echoTargetLanguage = Boolean(echoTargetLanguage);
        this._voiceName = typeof voiceName === 'string' && voiceName.trim() ? voiceName.trim() : 'Charon';
        this._silenceDurationMs = Math.max(250, Math.min(3000, Number(silenceDurationMs) || 650));
        this._useManualVad = !isLiveTranslateModel(this._model) && Boolean(manualVad);
        this._speechRmsThreshold = Number(speechRmsThreshold) || 0.014;
        this._minSpeechMs = Number(minSpeechMs) || 1200;
        this._maxTurnMs = Number(maxTurnMs) || 12000;
        this._systemInstruction = typeof systemInstruction === 'string' ? systemInstruction.trim() : '';
        this._connectTimeoutMs = connectTimeoutMs;

        this._onReady = onReady;
        this._onInputTranscript = onInputTranscript;
        this._onOutputTranscript = onOutputTranscript;
        this._onAudioChunk = onAudioChunk;
        this._onTurnComplete = onTurnComplete;
        this._onUsage = onUsage;
        this._onError = onError;
        this._onClose = onClose;

        this._WebSocketImpl = WebSocketImpl;
        this._nowFn = nowFn || nowMs;

        this._ws = null;
        this._connectTimer = null;
        this._setupComplete = false;
        this._running = false;
        this._stopping = false;
        this._errorReported = false;

        // Per-turn accumulators
        this._turnInputText = '';
        this._turnOutputText = '';
        this._turnAudioChunks = [];
        this._turnInputStartedAt = null;
        this._turnFirstOutputAt = null;

        // Session-wide accumulators & telemetry
        this._allAudioChunks = [];
        this._inputAudioBytesSent = 0;
        this._outputAudioBytesRecv = 0;
        this._firstAudioSentAt = null;
        this._firstTranscriptAt = null;
        this._firstAudioRecvAt = null;
        this._lastUsage = null;
        this._msgQueue = Promise.resolve();

        // Manual-VAD speech segmenter & lossless serial turn queue (used by gemini-3.8-live)
        this._preRollChunks = [];
        this._activeSpeechChunks = [];
        this._activeSpeechMs = 0;
        this._trailingSilenceMs = 0;
        this._inSpeech = false;
        this._turnQueue = [];
        this._awaitingTurnComplete = false;
        this._turnTimeoutTimer = null;
    }

    _clearTurnTimeout() {
        if (this._turnTimeoutTimer !== null) {
            clearTimeout(this._turnTimeoutTimer);
            this._turnTimeoutTimer = null;
        }
    }

    _clearConnectTimer() {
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

    buildUrl() {
        return `${GEMINI_WS_BASE_URL}?key=${encodeURIComponent(this._apiKey)}`;
    }

    start() {
        if (this._running) return Promise.resolve(true);
        if (!this._apiKey) {
            this._reportError('Missing Google Gemini API key. Add it in Settings or Lab Settings.');
            return Promise.resolve(false);
        }
        if (typeof this._WebSocketImpl !== 'function') {
            this._reportError('WebSocket is not supported in this browser.');
            return Promise.resolve(false);
        }

        this._stopping = false;
        this._setupComplete = false;
        this._errorReported = false;
        this._turnInputText = '';
        this._turnOutputText = '';
        this._turnAudioChunks = [];
        this._turnInputStartedAt = null;
        this._turnFirstOutputAt = null;
        this._allAudioChunks = [];
        this._inputAudioBytesSent = 0;
        this._outputAudioBytesRecv = 0;
        this._firstAudioSentAt = null;
        this._firstTranscriptAt = null;
        this._firstAudioRecvAt = null;
        this._lastUsage = null;
        this._preRollChunks = [];
        this._activeSpeechChunks = [];
        this._activeSpeechMs = 0;
        this._trailingSilenceMs = 0;
        this._inSpeech = false;
        this._turnQueue = [];
        this._awaitingTurnComplete = false;
        this._clearTurnTimeout();

        return new Promise((resolve) => {
            let settled = false;
            const settle = (ok) => {
                if (settled) return;
                settled = true;
                this._clearConnectTimer();
                resolve(ok);
            };

            let ws;
            try {
                ws = new this._WebSocketImpl(this.buildUrl());
            } catch {
                this._reportError('Could not open Gemini Live Translate WebSocket.');
                settle(false);
                return;
            }
            this._ws = ws;

            this._connectTimer = setTimeout(() => {
                if (!this._setupComplete && !this._stopping) {
                    this._reportError('Timed out connecting to Gemini Live Translate. Check your Gemini API key and network.');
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
                const setupMsg = buildLiveTranslateSetup({
                    model: this._model,
                    targetLang: this._targetLang,
                    echoTargetLanguage: this._echoTargetLanguage,
                    voiceName: this._voiceName,
                    silenceDurationMs: this._silenceDurationMs,
                    manualVad: this._useManualVad,
                    systemInstruction: this._systemInstruction,
                });
                try {
                    ws.send(JSON.stringify(setupMsg));
                } catch {
                    this._reportError('Failed to send Gemini Live Translate setup configuration.');
                    settle(false);
                }
            };

            ws.onmessage = (event) => {
                // Serialize async Blob decoding so message order is strictly preserved
                this._msgQueue = this._msgQueue
                    .then(() => decodeWsJson(event?.data))
                    .then((msg) => {
                        if (!msg || typeof msg !== 'object') return;
                        this._handleServerMessage(msg, settle);
                    })
                    .catch(() => {});
            };

            ws.onerror = () => {
                if (!this._setupComplete && !this._stopping) {
                    this._reportError('Could not connect to Gemini Live Translate. Verify your Gemini API key.');
                    settle(false);
                }
            };

            ws.onclose = (event) => {
                this._clearConnectTimer();
                if (this._ws === ws) {
                    this._ws = null;
                }
                const wasSetup = this._setupComplete;
                this._running = false;
                if (!this._stopping && !this._errorReported) {
                    const reason = event?.reason ? ` (${event.reason})` : '';
                    if (!wasSetup) {
                        this._reportError(`Gemini Live Translate rejected the connection${reason}. Check your Gemini API key and model access.`);
                    } else if (event?.code !== 1000) {
                        this._reportError(`Gemini Live Translate disconnected${reason}.`);
                    }
                }
                settle(false);
                try {
                    this._onClose?.(event);
                } catch {
                    // Isolate callback errors
                }
            };
        });
    }

    _handleServerMessage(msg, settle) {
        if (msg.setupComplete !== undefined) {
            this._setupComplete = true;
            this._running = true;
            settle(true);
            try {
                this._onReady?.();
            } catch {
                // Isolate callback errors
            }
            return;
        }

        if (msg.error) {
            const detail = msg.error?.message || 'Gemini Live Translate returned an error.';
            this._reportError(detail);
            settle(false);
            return;
        }

        if (msg.usageMetadata) {
            const u = msg.usageMetadata;
            const pricing = getGeminiPricing(this._model);
            const promptTokens = Number(u.promptTokenCount || 0);
            const responseTokens = Number(u.responseTokenCount || 0);
            const totalTokens = Number(u.totalTokenCount || (promptTokens + responseTokens));
            const estimatedCostUsd =
                (promptTokens / 1_000_000) * pricing.inputPerMTok +
                (responseTokens / 1_000_000) * pricing.outputPerMTok;
            this._lastUsage = {
                promptTokenCount: promptTokens,
                responseTokenCount: responseTokens,
                totalTokenCount: totalTokens,
                estimatedCostUsd,
            };
            try {
                this._onUsage?.(this._lastUsage);
            } catch {
                // Isolate callback errors
            }
        }

        const sc = msg.serverContent;
        if (!sc || typeof sc !== 'object') return;

        const now = this._nowFn();

        if (sc.inputTranscription && typeof sc.inputTranscription.text === 'string' && sc.inputTranscription.text) {
            const chunk = sc.inputTranscription.text;
            if (this._turnInputStartedAt === null) {
                this._turnInputStartedAt = now;
            }
            if (this._firstTranscriptAt === null) {
                this._firstTranscriptAt = now;
            }
            this._turnInputText += chunk;
            try {
                this._onInputTranscript?.({
                    chunk,
                    text: this._turnInputText.trim(),
                    languageCode: sc.inputTranscription.languageCode || null,
                });
            } catch {
                // Isolate callback errors
            }
        }

        if (sc.outputTranscription && typeof sc.outputTranscription.text === 'string' && sc.outputTranscription.text) {
            const chunk = sc.outputTranscription.text;
            if (this._turnFirstOutputAt === null) {
                this._turnFirstOutputAt = now;
            }
            this._turnOutputText += chunk;
            try {
                this._onOutputTranscript?.({
                    chunk,
                    text: this._turnOutputText.trim(),
                    languageCode: sc.outputTranscription.languageCode || null,
                });
            } catch {
                // Isolate callback errors
            }
        }

        const parts = sc.modelTurn?.parts;
        if (Array.isArray(parts)) {
            for (const part of parts) {
                const inline = part?.inlineData;
                if (!inline || typeof inline.data !== 'string' || !inline.data) continue;
                const pcmBytes = base64ToUint8(inline.data);
                if (pcmBytes.byteLength === 0) continue;

                if (this._firstAudioRecvAt === null) {
                    this._firstAudioRecvAt = now;
                }
                if (this._turnFirstOutputAt === null) {
                    this._turnFirstOutputAt = now;
                }

                this._turnAudioChunks.push(pcmBytes);
                this._allAudioChunks.push(pcmBytes);
                this._outputAudioBytesRecv += pcmBytes.byteLength;

                const chunkDurationMs = Math.round((pcmBytes.byteLength / (GEMINI_OUTPUT_SAMPLE_RATE * 2)) * 1000);
                try {
                    this._onAudioChunk?.({
                        pcmBytes,
                        sampleRate: GEMINI_OUTPUT_SAMPLE_RATE,
                        chunkDurationMs,
                    });
                } catch {
                    // Isolate callback errors
                }
            }
        }

        if (sc.turnComplete || sc.generationComplete) {
            this._flushTurn();
            if (this._useManualVad && this._awaitingTurnComplete) {
                this._awaitingTurnComplete = false;
                this._clearTurnTimeout();
                this._pumpTurnQueue();
            }
        }
    }

    _flushTurn() {
        const inputText = this._turnInputText.trim();
        const outputText = this._turnOutputText.trim();
        const audioChunks = this._turnAudioChunks;

        if (!inputText && !outputText && audioChunks.length === 0) {
            return;
        }

        const pcm = concatUint8Arrays(audioChunks);
        const audioBlob = pcm.byteLength > 0 ? pcm16ToWavBlob(pcm, GEMINI_OUTPUT_SAMPLE_RATE) : null;
        const audioDurationMs = Math.round((pcm.byteLength / (GEMINI_OUTPUT_SAMPLE_RATE * 2)) * 1000);
        const refStart = this._turnInputStartedAt ?? this._firstAudioSentAt;
        const latencyMs =
            refStart !== null && this._turnFirstOutputAt !== null
                ? Math.max(0, Math.round(this._turnFirstOutputAt - refStart))
                : null;

        this._turnInputText = '';
        this._turnOutputText = '';
        this._turnAudioChunks = [];
        this._turnInputStartedAt = null;
        this._turnFirstOutputAt = null;

        try {
            this._onTurnComplete?.({
                inputText,
                outputText,
                audioBlob,
                audioDurationMs,
                latencyMs,
            });
        } catch {
            // Isolate callback errors
        }
    }

    /**
     * Send a chunk of raw 16 kHz mono 16-bit little-endian PCM bytes.
     * - Full-duplex `gemini-3.5-live-translate-preview`: streams directly immediately.
     * - `gemini-3.8-live` (manual VAD): segments cleanly on speaker pauses and queues turns
     *   serially (`activityStart` -> PCM -> `activityEnd`) so zero words are dropped while speaking.
     */
    sendAudio(pcmBytes) {
        const ws = this._ws;
        const openState = this._WebSocketImpl?.OPEN ?? 1;
        if (!this._running || !ws || ws.readyState !== openState || this._stopping) {
            return false;
        }
        const bytes = pcmBytes instanceof Uint8Array
            ? pcmBytes
            : ArrayBuffer.isView(pcmBytes)
                ? new Uint8Array(pcmBytes.buffer, pcmBytes.byteOffset, pcmBytes.byteLength)
                : pcmBytes instanceof ArrayBuffer
                    ? new Uint8Array(pcmBytes)
                    : null;
        if (!bytes || bytes.byteLength === 0) return false;

        if (this._firstAudioSentAt === null) {
            this._firstAudioSentAt = this._nowFn();
        }

        if (this._useManualVad) {
            this._ingestManualVadChunk(new Uint8Array(bytes));
            return true;
        }

        return this._sendRawAudioFrame(bytes);
    }

    _sendRawAudioFrame(bytes) {
        const ws = this._ws;
        const openState = this._WebSocketImpl?.OPEN ?? 1;
        if (!ws || ws.readyState !== openState || this._stopping) return false;
        const b64 = uint8ToBase64(bytes);
        if (!b64) return false;
        this._inputAudioBytesSent += bytes.byteLength;
        try {
            ws.send(JSON.stringify({
                realtimeInput: {
                    audio: {
                        data: b64,
                        mimeType: `audio/pcm;rate=${GEMINI_INPUT_SAMPLE_RATE}`,
                    },
                },
            }));
            return true;
        } catch {
            return false;
        }
    }

    _ingestManualVadChunk(chunk) {
        const chunkMs = (chunk.byteLength / (GEMINI_INPUT_SAMPLE_RATE * 2)) * 1000;
        const rms = computePcm16Rms(chunk);
        const isSpeech = rms >= this._speechRmsThreshold;

        if (!this._inSpeech) {
            if (isSpeech) {
                this._inSpeech = true;
                this._activeSpeechChunks = [...this._preRollChunks, chunk];
                this._activeSpeechMs = this._preRollChunks.reduce(
                    (acc, c) => acc + (c.byteLength / (GEMINI_INPUT_SAMPLE_RATE * 2)) * 1000,
                    chunkMs,
                );
                this._trailingSilenceMs = 0;
                this._preRollChunks = [];
            } else {
                // Keep 200ms (2x100ms) pre-roll so initial consonants never clip
                this._preRollChunks.push(chunk);
                if (this._preRollChunks.length > 2) {
                    this._preRollChunks.shift();
                }
            }
            return;
        }

        // Currently accumulating an utterance
        this._activeSpeechChunks.push(chunk);
        this._activeSpeechMs += chunkMs;

        if (isSpeech) {
            this._trailingSilenceMs = 0;
        } else {
            this._trailingSilenceMs += chunkMs;
        }

        const hitNaturalPause =
            this._activeSpeechMs >= this._minSpeechMs && this._trailingSilenceMs >= this._silenceDurationMs;
        const hitSoftMax =
            this._activeSpeechMs >= this._maxTurnMs && this._trailingSilenceMs >= 200;
        const hitHardMax = this._activeSpeechMs >= this._maxTurnMs + 3000;

        if (hitNaturalPause || hitSoftMax || hitHardMax) {
            this._enqueueActiveSpeech();
        }
    }

    _enqueueActiveSpeech() {
        if (!this._inSpeech || this._activeSpeechChunks.length === 0) {
            this._inSpeech = false;
            this._activeSpeechChunks = [];
            this._activeSpeechMs = 0;
            this._trailingSilenceMs = 0;
            return;
        }
        const combined = concatUint8Arrays(this._activeSpeechChunks);
        this._inSpeech = false;
        this._activeSpeechChunks = [];
        this._activeSpeechMs = 0;
        this._trailingSilenceMs = 0;
        this._preRollChunks = [];

        if (combined.byteLength >= 3200) {
            this._turnQueue.push(combined);
            this._pumpTurnQueue();
        }
    }

    _pumpTurnQueue() {
        const ws = this._ws;
        const openState = this._WebSocketImpl?.OPEN ?? 1;
        if (!this._running || !ws || ws.readyState !== openState || this._stopping) return;
        if (this._awaitingTurnComplete || this._turnQueue.length === 0) return;

        const segment = this._turnQueue.shift();
        this._awaitingTurnComplete = true;
        this._turnInputStartedAt = this._nowFn();
        this._turnFirstOutputAt = null;

        try {
            ws.send(JSON.stringify({ realtimeInput: { activityStart: {} } }));
            // Burst the buffered utterance in 400ms (12.8 KB) PCM16 frames
            const FRAME_BYTES = 12800;
            for (let off = 0; off < segment.byteLength; off += FRAME_BYTES) {
                const slice = segment.subarray(off, Math.min(off + FRAME_BYTES, segment.byteLength));
                this._sendRawAudioFrame(slice);
            }
            ws.send(JSON.stringify({ realtimeInput: { activityEnd: {} } }));
        } catch {
            this._awaitingTurnComplete = false;
            return;
        }

        // Safety watchdog: if a turn ever fails to emit turnComplete (e.g. silent noise), release queue
        this._clearTurnTimeout();
        this._turnTimeoutTimer = setTimeout(() => {
            if (this._awaitingTurnComplete && !this._stopping) {
                this._flushTurn();
                this._awaitingTurnComplete = false;
                this._pumpTurnQueue();
            }
        }, 25000);
    }

    /**
     * Signal end of an audio stream (e.g. end of uploaded clip) so Gemini flushes trailing output.
     */
    endAudioStream() {
        const ws = this._ws;
        const openState = this._WebSocketImpl?.OPEN ?? 1;
        if (!this._running || !ws || ws.readyState !== openState || this._stopping) {
            return false;
        }
        if (this._useManualVad) {
            this._enqueueActiveSpeech();
            this._pumpTurnQueue();
            return true;
        }
        try {
            ws.send(JSON.stringify({
                realtimeInput: {
                    audioStreamEnd: true,
                },
            }));
            return true;
        } catch {
            return false;
        }
    }

    /**
     * Returns true when all manual-VAD queued turns have been translated (or always true in continuous mode).
     */
    isIdle() {
        if (!this._useManualVad) return true;
        return !this._awaitingTurnComplete && this._turnQueue.length === 0 && !this._inSpeech;
    }

    /**
     * Assemble the full session's translated 24 kHz PCM output into a playable WAV Blob.
     */
    getFullAudioBlob() {
        if (this._allAudioChunks.length === 0) return null;
        return pcm16ToWavBlob(this._allAudioChunks, GEMINI_OUTPUT_SAMPLE_RATE);
    }

    /**
     * Return current session audio durations, latency, and estimated cost metrics.
     */
    getStats() {
        const pricing = getGeminiPricing(this._model);
        const inputSec = this._inputAudioBytesSent / (GEMINI_INPUT_SAMPLE_RATE * 2);
        const outputSec = this._outputAudioBytesRecv / (GEMINI_OUTPUT_SAMPLE_RATE * 2);
        // If usageMetadata wasn't sent yet, compute from official 25 tokens/sec audio pricing
        const estCostFromAudio =
            ((inputSec * 25) / 1_000_000) * pricing.inputPerMTok +
            ((outputSec * 25) / 1_000_000) * pricing.outputPerMTok;
        const estimatedCostUsd = this._lastUsage ? this._lastUsage.estimatedCostUsd : estCostFromAudio;

        return {
            inputAudioSec: inputSec,
            outputAudioSec: outputSec,
            ttftMs:
                this._firstAudioSentAt !== null && this._firstTranscriptAt !== null
                    ? Math.max(0, Math.round(this._firstTranscriptAt - this._firstAudioSentAt))
                    : null,
            ttfaMs:
                this._firstAudioSentAt !== null && this._firstAudioRecvAt !== null
                    ? Math.max(0, Math.round(this._firstAudioRecvAt - this._firstAudioSentAt))
                    : null,
            usage: this._lastUsage,
            estimatedCostUsd,
        };
    }

    async stop() {
        if (this._stopping) return;
        this._stopping = true;
        this._running = false;
        this._clearConnectTimer();
        this._clearTurnTimeout();
        this._turnQueue = [];
        this._awaitingTurnComplete = false;
        this._inSpeech = false;
        this._activeSpeechChunks = [];
        this._preRollChunks = [];

        // Emit any remaining buffered transcript/audio before closing
        this._flushTurn();

        const ws = this._ws;
        this._ws = null;
        if (ws) {
            try {
                ws.close(1000, 'Session stopped');
            } catch {
                // Ignore close errors
            }
        }
    }
}
