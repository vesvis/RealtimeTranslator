/**
 * Shared Audio, MediaRecorder, Language & Session Utilities
 * Exposed on window.AudioUtils for both classic scripts and ES modules.
 */
(function (global) {
    'use strict';

    // 44-byte valid PCM silent WAV (1 sample at 8kHz mono) for iOS Safari audio unlock
    const SILENT_WAV_DATA_URI =
        'data:audio/wav;base64,UklGRigAAABXQVZFZm10IBIAAAABAAEARKwAAIhYAQACABAAAABkYXRhAgAAAAEA';

    const FALLBACK_LANGUAGES = [
        { code: 'tr', name: 'Turkish' },
        { code: 'en', name: 'English' },
        { code: 'es', name: 'Spanish' },
        { code: 'fr', name: 'French' },
        { code: 'de', name: 'German' },
        { code: 'ar', name: 'Arabic' },
        { code: 'ru', name: 'Russian' },
        { code: 'zh', name: 'Chinese' },
        { code: 'ja', name: 'Japanese' },
        { code: 'ko', name: 'Korean' },
        { code: 'pt', name: 'Portuguese' },
        { code: 'it', name: 'Italian' }
    ];

    class AudioUtils {
        /**
         * Pick the best supported MediaRecorder MIME type (Safari/iOS safe).
         */
        static getSupportedAudioMimeType() {
            if (typeof MediaRecorder === 'undefined') {
                return '';
            }
            if (typeof MediaRecorder.isTypeSupported !== 'function') {
                return '';
            }
            const candidates = [
                'audio/webm;codecs=opus',
                'audio/webm',
                'audio/ogg;codecs=opus',
                'audio/mp4',
                'audio/aac'
            ];
            for (const mime of candidates) {
                try {
                    if (MediaRecorder.isTypeSupported(mime)) {
                        return mime;
                    }
                } catch {
                    // Continue checking next candidate
                }
            }
            return '';
        }

        /**
         * Check whether this browser supports capturing tab / system audio via getDisplayMedia.
         */
        static supportsSystemAudioCapture() {
            return Boolean(
                global.navigator &&
                global.navigator.mediaDevices &&
                typeof global.navigator.mediaDevices.getDisplayMedia === 'function'
            );
        }

        /**
         * Capture an audio stream from either the microphone ('mic') or a browser tab / system ('system').
         * Returns { stream, audioStream, source, label, stop() } where audioStream contains ONLY audio tracks
         * (safe for audio-only MediaRecorder and AudioContext analysers).
         */
        static async captureAudioStream({ source = 'mic', deviceId = '', onEnded = null } = {}) {
            if (!global.navigator || !global.navigator.mediaDevices) {
                throw new Error('Audio capture is not supported in this browser.');
            }

            if (source === 'system') {
                if (!AudioUtils.supportsSystemAudioCapture()) {
                    const err = new Error('Tab and system audio capture is not supported in this browser. Use Chrome or Edge on desktop.');
                    err.code = 'UNSUPPORTED_SYSTEM_AUDIO';
                    throw err;
                }

                const displayStream = await global.navigator.mediaDevices.getDisplayMedia({
                    video: true,
                    audio: {
                        echoCancellation: false,
                        noiseSuppression: false,
                        autoGainControl: false
                    },
                    systemAudio: 'include',
                    surfaceSwitching: 'include',
                    selfBrowserSurface: 'exclude'
                });

                const audioTracks = displayStream.getAudioTracks();
                if (!audioTracks || audioTracks.length === 0) {
                    displayStream.getTracks().forEach((t) => t.stop());
                    const err = new Error(
                        'No audio track was shared. Pick a browser tab (such as YouTube) or Entire Screen and make sure "Share audio" is checked.'
                    );
                    err.code = 'NO_SYSTEM_AUDIO';
                    throw err;
                }

                const audioStream = new MediaStream(audioTracks);
                let stopped = false;
                const stop = () => {
                    if (stopped) return;
                    stopped = true;
                    displayStream.getTracks().forEach((t) => {
                        t.onended = null;
                        try { t.stop(); } catch {}
                    });
                };

                const handleTrackEnded = () => {
                    if (stopped) return;
                    stop();
                    if (typeof onEnded === 'function') onEnded();
                };

                displayStream.getTracks().forEach((track) => {
                    track.onended = handleTrackEnded;
                });

                const videoTracks = displayStream.getVideoTracks ? displayStream.getVideoTracks() : [];
                const displaySurface = (videoTracks[0] && typeof videoTracks[0].getSettings === 'function')
                    ? (videoTracks[0].getSettings().displaySurface || 'unknown')
                    : 'unknown';

                return {
                    stream: displayStream,
                    audioStream,
                    source: 'system',
                    displaySurface,
                    label: audioTracks[0].label || 'Tab / System audio',
                    stop
                };
            }

            const audioConstraints = {
                echoCancellation: true,
                noiseSuppression: true,
                autoGainControl: true
            };
            if (deviceId) {
                audioConstraints.deviceId = { exact: deviceId };
            }

            let micStream;
            try {
                micStream = await global.navigator.mediaDevices.getUserMedia({ audio: audioConstraints });
            } catch (err) {
                if (deviceId && (err.name === 'OverconstrainedError' || err.name === 'NotFoundError')) {
                    delete audioConstraints.deviceId;
                    micStream = await global.navigator.mediaDevices.getUserMedia({ audio: audioConstraints });
                } else {
                    throw err;
                }
            }
            let stopped = false;
            const stop = () => {
                if (stopped) return;
                stopped = true;
                micStream.getTracks().forEach((t) => {
                    t.onended = null;
                    try { t.stop(); } catch {}
                });
            };

            const handleTrackEnded = () => {
                if (stopped) return;
                stop();
                if (typeof onEnded === 'function') onEnded();
            };

            micStream.getAudioTracks().forEach((track) => {
                track.onended = handleTrackEnded;
            });

            return {
                stream: micStream,
                audioStream: micStream,
                source: 'mic',
                label: micStream.getAudioTracks()[0]?.label || 'Microphone',
                stop
            };
        }

        /**
         * Create a MediaRecorder with safe MIME fallback across Chromium, Firefox, and Safari/iOS.
         */
        static createMediaRecorder(stream) {
            if (typeof MediaRecorder === 'undefined') {
                throw new Error('MediaRecorder is not supported in this browser.');
            }
            const mimeType = AudioUtils.getSupportedAudioMimeType();
            if (mimeType) {
                try {
                    return new MediaRecorder(stream, { mimeType });
                } catch {
                    // Fallback to browser default if codec hint fails
                }
            }
            return new MediaRecorder(stream);
        }

        /**
         * Create an AudioContext with webkit fallback and resume if suspended.
         */
        static createAudioContext(options) {
            const Ctx = global.AudioContext || global.webkitAudioContext;
            if (!Ctx) {
                throw new Error('AudioContext not supported');
            }
            const ctx = options ? new Ctx(options) : new Ctx();
            if (ctx.state === 'suspended' && typeof ctx.resume === 'function') {
                ctx.resume().catch(() => {});
            }
            return ctx;
        }

        /**
         * Compute time-domain RMS audio meter level (0-100) and clipping flag.
         */
        static computeRmsLevel(analyser, buffer) {
            if (!analyser) return { level: 0, peak: 0, isClipping: false };
            const len = analyser.fftSize;
            const samples = buffer && buffer.length === len ? buffer : new Float32Array(len);

            if (typeof analyser.getFloatTimeDomainData === 'function') {
                analyser.getFloatTimeDomainData(samples);
            } else {
                const bytes = new Uint8Array(len);
                analyser.getByteTimeDomainData(bytes);
                for (let i = 0; i < len; i++) {
                    samples[i] = (bytes[i] - 128) / 128;
                }
            }

            let sumSq = 0;
            let peak = 0;
            for (let i = 0; i < samples.length; i++) {
                const abs = Math.abs(samples[i]);
                if (abs > peak) peak = abs;
                sumSq += abs * abs;
            }
            const rms = Math.sqrt(sumSq / samples.length);
            // Scale speech RMS (~0.02..0.28) cleanly onto 0..100
            const level = Math.min(100, Math.round(rms * 320));
            return { level, peak, isClipping: peak >= 0.96 };
        }

        /**
         * Convert Float32 audio samples to little-endian 16-bit PCM.
         */
        static floatTo16BitPCM(float32Array) {
            if (!float32Array || !float32Array.length) {
                return new Int16Array(0);
            }
            const buffer = new ArrayBuffer(float32Array.length * 2);
            const view = new DataView(buffer);
            for (let i = 0; i < float32Array.length; i++) {
                const s = Math.max(-1, Math.min(1, float32Array[i]));
                const val = s < 0 ? Math.round(s * 0x8000) : Math.round(s * 0x7FFF);
                view.setInt16(i * 2, val, true);
            }
            return new Int16Array(buffer);
        }

        /**
         * Safely decode base64 (handles data URI prefixes, whitespace, and URL-safe variants).
         */
        static base64ToArrayBuffer(base64) {
            if (!base64 || typeof base64 !== 'string') {
                throw new Error('Empty audio payload');
            }
            let cleaned = base64.trim();
            const commaIdx = cleaned.indexOf(',');
            if (cleaned.startsWith('data:') && commaIdx !== -1) {
                cleaned = cleaned.slice(commaIdx + 1);
            }
            cleaned = cleaned.replace(/\s+/g, '').replace(/-/g, '+').replace(/_/g, '/');
            while (cleaned.length % 4 !== 0) {
                cleaned += '=';
            }
            const binaryString = global.atob(cleaned);
            const len = binaryString.length;
            const bytes = new Uint8Array(len);
            for (let i = 0; i < len; i++) {
                bytes[i] = binaryString.charCodeAt(i);
            }
            return bytes.buffer;
        }

        /**
         * Create a Blob Object URL from base64 audio data.
         */
        static base64ToBlobUrl(base64, mimeType = 'audio/mpeg') {
            const buffer = AudioUtils.base64ToArrayBuffer(base64);
            const blob = new Blob([buffer], { type: mimeType });
            return URL.createObjectURL(blob);
        }

        /**
         * Tiny silent WAV URI for unlocking iOS Safari HTMLAudioElement inside a click gesture.
         */
        static getSilentWavDataUri() {
            return SILENT_WAV_DATA_URI;
        }

        /**
         * Unlock an HTMLAudioElement synchronously inside a user gesture (iOS Safari compatible).
         */
        static async unlockAudioElement(audioEl) {
            if (!audioEl) return false;
            try {
                const prevMuted = audioEl.muted;
                audioEl.muted = true;
                audioEl.src = SILENT_WAV_DATA_URI;
                audioEl.load();
                const playPromise = audioEl.play();
                if (playPromise && typeof playPromise.then === 'function') {
                    await playPromise;
                }
                audioEl.pause();
                audioEl.currentTime = 0;
                audioEl.muted = prevMuted;
                return true;
            } catch {
                return false;
            }
        }

        /**
         * Normalize a 6-digit numeric room code (strips spaces, hyphens, and non-digits).
         */
        static sanitizeSessionCode(raw) {
            if (!raw || typeof raw !== 'string') return '';
            return raw.replace(/\D/g, '').slice(0, 6);
        }

        /**
         * Return true iff the value contains a valid 6-digit numeric room code.
         */
        static isValidSessionCode(raw) {
            return /^\d{6}$/.test(AudioUtils.sanitizeSessionCode(raw));
        }

        /**
         * Format a 6-digit room code as "123 456" for readable display.
         */
        static formatSessionCode(raw) {
            const digits = AudioUtils.sanitizeSessionCode(raw);
            if (digits.length === 6) return `${digits.slice(0, 3)} ${digits.slice(3)}`;
            return digits;
        }

        /**
         * Backwards-compatible alias for sanitizeSessionCode.
         */
        static sanitizeSessionId(raw) {
            return AudioUtils.sanitizeSessionCode(raw);
        }

        /**
         * Fetch canonical languages list from /api/languages with safe fallback.
         */
        static async fetchLanguages() {
            try {
                const res = await fetch('/api/languages');
                if (!res.ok) throw new Error('HTTP ' + res.status);
                const data = await res.json();
                if (Array.isArray(data.languages) && data.languages.length > 0) {
                    return data.languages;
                }
            } catch {
                // Fallback below
            }
            return FALLBACK_LANGUAGES.slice();
        }

        /**
         * Monotonic clock in milliseconds (matches personal-engine.js nowMs()).
         */
        static nowMs() {
            const perf = (global && global.performance) || (typeof performance !== 'undefined' ? performance : null);
            return perf && typeof perf.now === 'function' ? perf.now() : Date.now();
        }

        /**
         * Derive target playback timeline delay D (seconds) from buffer ceiling + processing allowance.
         */
        static computeTargetDelaySec(ceilingSec = AudioUtils.DEFAULT_BUFFER_CEILING_S) {
            const n = Number(ceilingSec);
            const safeSec = Number.isFinite(n) ? Math.max(0, n) : AudioUtils.DEFAULT_BUFFER_CEILING_S;
            return Math.round((safeSec + AudioUtils.PROCESSING_ALLOWANCE_S) * 1000) / 1000;
        }
    }

    AudioUtils.DEFAULT_BUFFER_CEILING_S = 13.0;
    AudioUtils.PROCESSING_ALLOWANCE_S = 5.0;

    // ============== Adaptive Gapless Pitch-Preserved Playout Engine ==============

    function _setPreservesPitch(audioEl) {
        if (!audioEl) return;
        try {
            if ('preservesPitch' in audioEl) audioEl.preservesPitch = true;
            if ('mozPreservesPitch' in audioEl) audioEl.mozPreservesPitch = true;
            if ('webkitPreservesPitch' in audioEl) audioEl.webkitPreservesPitch = true;
        } catch {}
    }

    function _encodeTrimmedWav(audioBuffer, startSample, endSample, trailPadSamples) {
        const sr = audioBuffer.sampleRate;
        const ch = audioBuffer.numberOfChannels;
        const bodyLen = Math.max(0, endSample - startSample);
        const totalSamples = bodyLen + Math.max(0, trailPadSamples);
        const mono = new Int16Array(totalSamples);
        const fadeInLen = Math.min(Math.floor(sr * 0.008), bodyLen);
        const fadeOutLen = Math.min(Math.floor(sr * 0.010), bodyLen);

        if (ch === 1) {
            const data = audioBuffer.getChannelData(0);
            for (let i = 0; i < bodyLen; i++) {
                let s = data[startSample + i];
                if (i < fadeInLen) s *= i / fadeInLen;
                if (i >= bodyLen - fadeOutLen) s *= (bodyLen - i) / fadeOutLen;
                s = Math.max(-1, Math.min(1, s));
                mono[i] = s < 0 ? Math.round(s * 0x8000) : Math.round(s * 0x7FFF);
            }
        } else {
            const channels = [];
            for (let c = 0; c < ch; c++) channels.push(audioBuffer.getChannelData(c));
            const invCh = 1 / ch;
            for (let i = 0; i < bodyLen; i++) {
                let s = 0;
                for (let c = 0; c < ch; c++) s += channels[c][startSample + i];
                s *= invCh;
                if (i < fadeInLen) s *= i / fadeInLen;
                if (i >= bodyLen - fadeOutLen) s *= (bodyLen - i) / fadeOutLen;
                s = Math.max(-1, Math.min(1, s));
                mono[i] = s < 0 ? Math.round(s * 0x8000) : Math.round(s * 0x7FFF);
            }
        }

        const dataBytes = mono.byteLength;
        const buf = new ArrayBuffer(44 + dataBytes);
        const view = new DataView(buf);
        const writeStr = (offset, str) => {
            for (let i = 0; i < str.length; i++) view.setUint8(offset + i, str.charCodeAt(i));
        };
        writeStr(0, 'RIFF');
        view.setUint32(4, 36 + dataBytes, true);
        writeStr(8, 'WAVE');
        writeStr(12, 'fmt ');
        view.setUint32(16, 16, true);
        view.setUint16(20, 1, true); // PCM
        view.setUint16(22, 1, true); // mono
        view.setUint32(24, sr, true);
        view.setUint32(28, sr * 2, true);
        view.setUint16(32, 2, true);
        view.setUint16(34, 16, true);
        writeStr(36, 'data');
        view.setUint32(40, dataBytes, true);
        new Uint8Array(buf, 44).set(new Uint8Array(mono.buffer));

        return {
            blob: new Blob([buf], { type: 'audio/wav' }),
            durationSec: totalSamples / sr,
        };
    }

    function _trimSilenceFromAudioBuffer(audioBuffer, endsSentence) {
        const sr = audioBuffer.sampleRate;
        const data = audioBuffer.getChannelData(0);
        const frameLen = Math.max(1, Math.floor(sr * 0.01)); // 10ms frames
        const nFrames = Math.floor(data.length / frameLen);
        if (nFrames < 6) {
            return { blob: null, durationSec: audioBuffer.duration };
        }

        const thresholdRms = 0.008; // ~ -42 dBFS
        let firstActive = 0;
        while (firstActive < nFrames) {
            let sum = 0;
            const base = firstActive * frameLen;
            for (let i = 0; i < frameLen; i++) {
                const v = data[base + i];
                sum += v * v;
            }
            if (Math.sqrt(sum / frameLen) >= thresholdRms) break;
            firstActive++;
        }

        if (firstActive >= nFrames) {
            return { blob: null, durationSec: audioBuffer.duration };
        }

        let lastActive = nFrames - 1;
        while (lastActive > firstActive) {
            let sum = 0;
            const base = lastActive * frameLen;
            for (let i = 0; i < frameLen; i++) {
                const v = data[base + i];
                sum += v * v;
            }
            if (Math.sqrt(sum / frameLen) >= thresholdRms) break;
            lastActive--;
        }

        const targetLeadFrames = 2; // ~20ms natural attack cushion
        const targetTrailMs = endsSentence ? 130 : 55;
        const targetTrailFrames = Math.round(targetTrailMs / 10);

        const startFrame = Math.max(0, firstActive - targetLeadFrames);
        const existingTrailFrames = (nFrames - 1) - lastActive;
        const keepEndFrame = Math.min(nFrames, lastActive + 1 + Math.min(existingTrailFrames, targetTrailFrames));
        const extraPadFrames = Math.max(0, targetTrailFrames - existingTrailFrames);

        return _encodeTrimmedWav(
            audioBuffer,
            startFrame * frameLen,
            keepEndFrame * frameLen,
            extraPadFrames * frameLen
        );
    }

    function _toFiniteNumber(val) {
        if (typeof val === 'number') return Number.isFinite(val) ? val : null;
        if (typeof val === 'string' && val.trim() !== '') {
            const n = Number(val);
            return Number.isFinite(n) ? n : null;
        }
        return null;
    }

    // Timeline rules (review round 7 T1-T3; round 5 #5)
    // A new sentence starts at least this long after the previous one ended, so a player running
    // behind its slots still breathes between sentences (the trimmed clips keep only ~150 ms).
    // Never inside a sentence.
    const SENTENCE_BREATH_MS = 250;
    // A captions-only item (its voice failed) holds its caption for about as long as its words
    // would take to say, as a silent item on the timeline.
    const CAPTION_WORDS_PER_SEC = 2.5;
    const MIN_CAPTION_SEC = 1.0;

    function _captionDurationSec(text) {
        const words = String(text || '').trim().split(/\s+/).filter(Boolean).length;
        return Math.max(MIN_CAPTION_SEC, words / CAPTION_WORDS_PER_SEC);
    }

    // Catch-up (review round 7 T0, the owner's choice). On dense lectures the English takes about 1.18x
    // as long to say as the speech, so a player behind its slots plays faster (pitch preserved). The rate
    // is set per clip when it starts, never changes mid-clip and never goes below 1.0x. A piece that leaves
    // its sentence open catches up only when its continuation is already queued (no gap inside a sentence;
    // see _computePlaybackRate). Tune here: the listener, Personal and Compare pages use these defaults.
    // Normal catch-up: 1.0x on its slot, rising linearly to CATCHUP_MAX_RATE at CATCHUP_FULL_BEHIND_S behind.
    const CATCHUP_MAX_RATE = 1.15;
    const CATCHUP_FULL_BEHIND_S = 2;
    // Recovery, only far behind: from CATCHUP_MAX_RATE at RECOVERY_START_BEHIND_S behind, rising linearly
    // to RECOVERY_MAX_RATE at RECOVERY_FULL_BEHIND_S. Never faster than RECOVERY_MAX_RATE.
    const RECOVERY_START_BEHIND_S = 15;
    const RECOVERY_MAX_RATE = 1.25;
    const RECOVERY_FULL_BEHIND_S = 30;
    // The queue holds up to this much audio (by duration, not a count), within a memory bound. Over it,
    // the oldest queued item is dropped (onItemEnd with {dropped: true}; the page keeps its caption).
    const MAX_QUEUED_AUDIO_S = 180;
    const MAX_QUEUED_AUDIO_BYTES = 32 * 1024 * 1024;

    AudioUtils.PLAYBACK_LIMITS = Object.freeze({
        CATCHUP_MAX_RATE,
        CATCHUP_FULL_BEHIND_S,
        RECOVERY_START_BEHIND_S,
        RECOVERY_MAX_RATE,
        RECOVERY_FULL_BEHIND_S,
        MAX_QUEUED_AUDIO_S,
        MAX_QUEUED_AUDIO_BYTES,
    });

    // The memory an item holds: its playable blob, plus the payload it came as (kept for re-queueing).
    function _payloadBytes(payload) {
        if (!payload) return 0;
        if (typeof payload === 'string') return payload.length;
        return Number(payload.size) || 0;
    }

    /**
     * AdaptiveAudioPlayer:
     * - Decodes & trims dead MP3 leading/trailing padding into crisp natural breaths
     * - Schedules playout against a fixed monotonic spoken-at timeline (localSpokenAtMs + D,
     *   where D = ceiling + processing allowance) whenever spoken timestamps are present,
     *   replacing startup cushion and avoiding origin drift across mutes/reconnects
     * - Never inserts artificial pauses mid-sentence (skipped wait is absorbed at the next sentence boundary):
     *   an item plays right after the one before it when that one left its sentence open and this is its
     *   continuation (the server's next `seq`, from the same connection; see breakContinuity). A piece
     *   that ends mid-sentence and whose continuation hasn't arrived starts late by the part of its
     *   source span its audio doesn't fill, so it ends where its continuation is due (end-align)
     * - Breathes SENTENCE_BREATH_MS between sentences when running behind
     * - Plays captions-only items (enqueue with `silent: true`) as silent items on their slots
     * - Falls back to startup playout cushion + elastic inter-sentence breaths when timestamps are absent or D === 0
     * - Preloads the next chunk in a standby HTMLAudioElement for near-0ms gapless transitions
     * - Plays at pure 1.0x on its slot and catches up when behind it (see CATCHUP_MAX_RATE and RECOVERY_MAX_RATE):
     *   up to maxPlaybackRate at CATCHUP_FULL_BEHIND_S behind, and far behind up to recoveryMaxPlaybackRate;
     *   a piece that leaves its sentence open only when its continuation is already queued
     * - Queues up to maxQueuedSec of audio (and maxQueuedBytes); over that the oldest item is dropped
     */
    class AdaptiveAudioPlayer {
        constructor({
            primaryAudioEl,
            maxQueueSize = Infinity, // an item count limit, if a page wants one on top of the two below
            maxQueuedSec = MAX_QUEUED_AUDIO_S,
            maxQueuedBytes = MAX_QUEUED_AUDIO_BYTES,
            minChunksBeforeStart = 2,
            initialBufferSec = 10.5,
            maxStartupHoldMs = 12000,
            targetDelaySec = AudioUtils.computeTargetDelaySec(AudioUtils.DEFAULT_BUFFER_CEILING_S),
            minPlaybackRate = 1.0,
            maxPlaybackRate = CATCHUP_MAX_RATE,
            recoveryMaxPlaybackRate = RECOVERY_MAX_RATE,
            rebufferIdleMs = 12000,
            rebufferAfterGapMs = 1500,
            maxExtraSentenceBreathMs = 500,
            breathLowBufferSec = 3.5,
            breathFullBufferSec = 9.0,
            nowFn = null,
            onItemStart = null,
            onItemEnd = null,
            onQueueChange = null,
            onAutoplayBlocked = null,
            onBufferingChange = null,
        } = {}) {
            this._els = [primaryAudioEl, this._createStandbyAudio(primaryAudioEl)];
            this._activeIdx = 0;
            this._urls = [null, null];
            this._preloadedItem = null;

            this._maxQueueSize = maxQueueSize;
            this._maxQueuedSec = maxQueuedSec;
            this._maxQueuedBytes = maxQueuedBytes;
            this._droppedCount = 0; // items dropped over the queue's limits
            this._minChunksBeforeStart = minChunksBeforeStart;
            this._initialBufferSec = initialBufferSec;
            this._maxStartupHoldMs = maxStartupHoldMs;
            const parsedDelay = _toFiniteNumber(targetDelaySec);
            this._targetDelaySec = parsedDelay !== null
                ? Math.max(0, parsedDelay)
                : AudioUtils.computeTargetDelaySec(AudioUtils.DEFAULT_BUFFER_CEILING_S);
            this._minPlaybackRate = minPlaybackRate;
            this._maxPlaybackRate = maxPlaybackRate;
            this._recoveryMaxPlaybackRate = recoveryMaxPlaybackRate;
            this._rebufferIdleMs = rebufferIdleMs;
            this._rebufferAfterGapMs = rebufferAfterGapMs;
            this._maxExtraSentenceBreathMs = maxExtraSentenceBreathMs;
            this._breathLowBufferSec = breathLowBufferSec;
            this._breathFullBufferSec = breathFullBufferSec;
            this._now = typeof nowFn === 'function' ? nowFn : () => AudioUtils.nowMs();

            this._onItemStart = onItemStart;
            this._onItemEnd = onItemEnd;
            this._onQueueChange = onQueueChange;
            this._onAutoplayBlocked = onAutoplayBlocked;
            this._onBufferingChange = onBufferingChange;

            this._decodeCtx = null;
            this._queue = [];          // Ready-to-play items, in enqueue order (strict FIFO)
            this._pendingSeq = 0;
            this._nextInsertSeq = 0;
            this._staging = new Map(); // enqueue order -> item (preserves order while async decoding)

            this._isPlaying = false;
            this._currentItem = null;
            this._lastFinishedItem = null;
            // Items enqueued in different epochs never continue each other (see breakContinuity)
            this._continuityEpoch = 0;
            this._silentTimer = null;   // ends the silent (captions-only) item now "playing"
            this._hasPlayedAny = false;
            this._unlocked = false;
            this._muted = false;
            this._volume = 1.0;

            this._needsCushion = true;
            this._isRebuffering = false;
            this._cushionTimer = null;
            this._breathTimer = null;
            this._lastPlayedEndedAt = null;

            this._bindAudioEvents();
        }

        setTargetDelaySec(sec) {
            const parsed = _toFiniteNumber(sec);
            if (parsed === null || parsed < 0) return;
            const prev = this._targetDelaySec;
            this._targetDelaySec = parsed;
            if (prev !== parsed && !this._isPlaying && this._breathTimer !== null && this._queue.length > 0) {
                const head = this._queue[0];
                const wasTimeline = prev > 0 && Number.isFinite(head?.localSpokenAtMs);
                if (wasTimeline || this._isTimelineItem(head)) {
                    this._clearBreathTimer();
                    this._maybeStartPlayback();
                }
            }
        }

        _createStandbyAudio(primaryEl) {
            const el = document.createElement('audio');
            el.preload = 'auto';
            el.setAttribute('playsinline', '');
            el.setAttribute('webkit-playsinline', '');
            if (primaryEl && primaryEl.parentNode) {
                el.style.display = 'none';
                primaryEl.parentNode.appendChild(el);
            }
            _setPreservesPitch(primaryEl);
            _setPreservesPitch(el);
            return el;
        }

        _bindAudioEvents() {
            // A silent item uses no element: a late event from the clip before it must not end it.
            const isCurrent = (idx) => idx === this._activeIdx && this._isPlaying && !this._currentItem?.silent;
            this._els.forEach((audioEl, idx) => {
                if (!audioEl) return;
                audioEl.addEventListener('ended', () => {
                    if (!isCurrent(idx)) return;
                    this._handleCurrentEnded();
                });
                audioEl.addEventListener('error', () => {
                    if (!isCurrent(idx)) return;
                    this._handleCurrentEnded();
                });
            });
        }

        /**
         * The listener's connection was replaced (a reconnect): items it missed meanwhile are gone, and a
         * restarted room numbers its items from 1 again. Nothing enqueued from now on plays as the
         * continuation of an item enqueued before; it waits for its own slot.
         */
        breakContinuity() {
            this._continuityEpoch++;
        }

        async unlock() {
            if (this._unlocked) {
                try {
                    if (!this._decodeCtx || this._decodeCtx.state === 'closed') {
                        this._decodeCtx = AudioUtils.createAudioContext();
                    } else if (this._decodeCtx.state === 'suspended') {
                        this._decodeCtx.resume().catch(() => {});
                    }
                } catch {}
                this._maybeStartPlayback();
                return true;
            }
            const results = await Promise.all(
                this._els.map((el) => (el ? AudioUtils.unlockAudioElement(el) : Promise.resolve(true)))
            );
            try {
                if (!this._decodeCtx || this._decodeCtx.state === 'closed') {
                    this._decodeCtx = AudioUtils.createAudioContext();
                } else if (this._decodeCtx.state === 'suspended') {
                    this._decodeCtx.resume().catch(() => {});
                }
            } catch {}
            this._unlocked = results.some(Boolean) || true;
            this._maybeStartPlayback();
            return this._unlocked;
        }

        setUnlocked(val) {
            this._unlocked = Boolean(val);
            if (this._unlocked) this._maybeStartPlayback();
        }

        isUnlocked() {
            return this._unlocked;
        }

        setVolume(volume01, muted) {
            this._volume = Math.max(0, Math.min(1, Number(volume01)));
            this._muted = Boolean(muted);
            this._els.forEach((el) => {
                if (!el) return;
                el.muted = this._muted;
                try { el.volume = this._volume; } catch {}
            });
        }

        getQueueCount() {
            return this._queue.length + this._staging.size;
        }

        getBufferedSeconds() {
            let total = 0;
            const activeEl = this._els[this._activeIdx];
            // A silent item plays no element: the active one still holds the clip before it.
            if (this._isPlaying && !this._currentItem?.silent && activeEl
                && Number.isFinite(activeEl.duration) && activeEl.duration > 0) {
                total += Math.max(0, activeEl.duration - (activeEl.currentTime || 0));
            }
            for (const item of this._queue) {
                total += item.durationSec || 4.0;
            }
            return total;
        }

        /**
         * For the listener's lag report: behindSec, how far past its slot the item now playing started
         * (with nothing playing, how far past its slot the next one already is; 0 when on time or idle);
         * queuedSec, the audio still to play; dropped, the items dropped over the queue's limits so far.
         */
        getLagReport() {
            let behindMs = 0;
            const current = this._isPlaying ? this._currentItem : null;
            if (current) {
                if (Number.isFinite(current.startBehindMs)) behindMs = current.startBehindMs;
            } else if (this._queue.length > 0 && this._isTimelineItem(this._queue[0])) {
                behindMs = this._behindMs(this._queue[0]);
            }
            return {
                behindSec: Math.max(0, behindMs) / 1000,
                queuedSec: this.getBufferedSeconds(),
                dropped: this._droppedCount,
            };
        }

        /**
         * Queue a clip (audioPayload: Blob or base64) or, with meta.silent, a captions-only item (no
         * audio; it holds meta.text's caption for about as long as the words take to say). meta.seq is
         * the server's item number: an item continues the one before it only if its seq is the next.
         */
        enqueue(audioPayload, meta = {}) {
            const enqueueNowMs = this._now();
            const order = this._pendingSeq++;
            const epoch = this._continuityEpoch;
            const silent = Boolean(meta.silent);
            const itemSeq = Number.isInteger(meta.seq) ? meta.seq : null;
            const endsSentence = meta.endsSentence !== undefined ? Boolean(meta.endsSentence) : true;
            const srcStartSec = _toFiniteNumber(meta.srcStartSec);
            const srcEndSec = _toFiniteNumber(meta.srcEndSec);
            const speakerGapSec = _toFiniteNumber(meta.speakerGapSec);
            const explicitLocalSpokenAtMs = _toFiniteNumber(meta.localSpokenAtMs);
            const spokenAgeMs = _toFiniteNumber(meta.spokenAgeMs);
            const localSpokenAtMs = explicitLocalSpokenAtMs !== null
                ? explicitLocalSpokenAtMs
                : (spokenAgeMs !== null ? enqueueNowMs - spokenAgeMs : null);
            const preparing = silent
                ? Promise.resolve({ blob: null, durationSec: _captionDurationSec(meta.text), durationMeasured: false })
                : this._prepareItem(audioPayload, endsSentence);
            preparing.then((prepared) => {
                if (order < this._nextInsertSeq) return; // Discarded by stop() while decoding
                this._staging.set(order, {
                    ...meta,
                    endsSentence,
                    srcStartSec,
                    srcEndSec,
                    speakerGapSec,
                    localSpokenAtMs,
                    seq: itemSeq,
                    silent,
                    epoch,
                    audioPayload,
                    blob: prepared.blob,
                    durationSec: prepared.durationSec,
                    durationMeasured: prepared.durationMeasured,
                    bytes: _payloadBytes(prepared.blob) + (prepared.blob === audioPayload ? 0 : _payloadBytes(audioPayload)),
                });
                this._flushStagingInOrder();
            }).catch(() => {
                if (order < this._nextInsertSeq) return; // Discarded by stop() while decoding
                this._staging.set(order, null);
                this._flushStagingInOrder();
            });
        }

        async _prepareItem(audioPayload, endsSentence) {
            let rawBlob = null;
            let arrayBuf = null;
            if (typeof Blob !== 'undefined' && audioPayload instanceof Blob) {
                rawBlob = audioPayload;
                try { arrayBuf = await audioPayload.arrayBuffer(); } catch {}
            } else if (typeof audioPayload === 'string' && audioPayload) {
                arrayBuf = AudioUtils.base64ToArrayBuffer(audioPayload);
                rawBlob = new Blob([arrayBuf], { type: 'audio/mpeg' });
            } else {
                throw new Error('Empty audio payload');
            }

            if (arrayBuf && arrayBuf.byteLength > 0) {
                try {
                    if (!this._decodeCtx || this._decodeCtx.state === 'closed') {
                        this._decodeCtx = AudioUtils.createAudioContext();
                    }
                    const decoded = await this._decodeCtx.decodeAudioData(arrayBuf.slice(0));
                    const trimmed = _trimSilenceFromAudioBuffer(decoded, endsSentence);
                    if (trimmed.blob) {
                        return { ...trimmed, durationMeasured: true };
                    }
                    return { blob: rawBlob, durationSec: decoded.duration || 4.0, durationMeasured: Boolean(decoded.duration) };
                } catch {
                    // Fall back cleanly to original MP3 blob if Web Audio decode isn't available
                }
            }
            // A guessed duration: good enough for queue estimates, not for end-align
            return { blob: rawBlob, durationSec: 4.0, durationMeasured: false };
        }

        _flushStagingInOrder() {
            while (this._staging.has(this._nextInsertSeq)) {
                const item = this._staging.get(this._nextInsertSeq);
                this._staging.delete(this._nextInsertSeq);
                this._nextInsertSeq++;
                if (!item) continue;

                this._queue.push(item);
                this._dropOverQueueLimits();
            }

            this._notifyQueueChange();
            if (this._isPlaying) {
                this._preloadNext();
            } else {
                this._maybeStartPlayback();
            }
        }

        // Over the queue's limits (queued audio duration, its memory, an optional item count), the oldest
        // queued items are dropped, never the one just added. The page gets each through onItemEnd with
        // {dropped: true} (the listener keeps its caption) and it is counted for the lag report.
        _dropOverQueueLimits() {
            let queuedSec = 0;
            let queuedBytes = 0;
            for (const it of this._queue) {
                queuedSec += it.durationSec || 4.0;
                queuedBytes += it.bytes || 0;
            }
            while (this._queue.length > 1 && (
                queuedSec > this._maxQueuedSec
                || queuedBytes > this._maxQueuedBytes
                || this._queue.length > this._maxQueueSize
            )) {
                const dropped = this._queue.shift();
                queuedSec -= dropped.durationSec || 4.0;
                queuedBytes -= dropped.bytes || 0;
                this._droppedCount++;
                if (!this._isPlaying && this._breathTimer !== null) {
                    this._clearBreathTimer();
                }
                if (this._preloadedItem === dropped) {
                    this._clearStandbyPreload();
                }
                if (typeof this._onItemEnd === 'function') {
                    this._onItemEnd(dropped, { dropped: true });
                }
            }
        }

        _isTimelineItem(item) {
            return this._targetDelaySec > 0 && Number.isFinite(item?.localSpokenAtMs);
        }

        // How far past its planned start an item is at nowMs (negative: before it). The planned start is
        // its slot, or for a piece end-align started later on purpose, that later start: the deliberate
        // wait is not lateness (a faster rate would make the piece end early and leave a mid-sentence gap).
        _behindMs(item, nowMs = this._now()) {
            const plannedMs = Number.isFinite(item.plannedStartMs)
                ? item.plannedStartMs
                : item.localSpokenAtMs + this._targetDelaySec * 1000;
            return nowMs - plannedMs;
        }

        // The catch-up rate for an item starting behindSec past its planned start (see CATCHUP_MAX_RATE).
        _catchUpRate(behindSec) {
            const max = Math.max(1.0, this._maxPlaybackRate);
            const top = Math.max(max, this._recoveryMaxPlaybackRate);
            if (!(behindSec > 0)) return 1.0;
            let rate = 1.0 + (max - 1.0) * Math.min(1, behindSec / CATCHUP_FULL_BEHIND_S);
            if (behindSec > RECOVERY_START_BEHIND_S) {
                const span = RECOVERY_FULL_BEHIND_S - RECOVERY_START_BEHIND_S;
                rate = max + (top - max) * Math.min(1, (behindSec - RECOVERY_START_BEHIND_S) / span);
            }
            return Math.min(top, Math.max(1.0, rate));
        }

        /**
         * True when `item` is the next piece of the sentence `prev` left open, so it plays right after it
         * (no wait for its slot). With the server's item numbers that needs the very next seq: a skipped
         * number means something in between never arrived (a lost chunk, a filler, an empty reply, a
         * host reconnect), and the item waits for its own slot. Items from different connections never
         * continue each other (breakContinuity). Without numbers (an older server, Personal, Compare)
         * any item after an open sentence continues it, as before.
         */
        _continues(item, prev) {
            if (!item || !prev || prev.endsSentence) return false;
            if (item.epoch !== prev.epoch) return false;
            const itemHasSeq = Number.isInteger(item.seq);
            const prevHasSeq = Number.isInteger(prev.seq);
            if (itemHasSeq && prevHasSeq) return item.seq === prev.seq + 1;
            return !itemHasSeq && !prevHasSeq;
        }

        // How much later than its slot a piece that ends mid-sentence starts so that it ends where its
        // continuation is due: the part of its source span its (measured) audio doesn't fill.
        _endAlignMs(item) {
            if (!item.durationMeasured || !Number.isFinite(item.srcStartSec) || !Number.isFinite(item.srcEndSec)) return 0;
            const shortfallSec = (item.srcEndSec - item.srcStartSec) - item.durationSec;
            return shortfallSec > 0 ? shortfallSec * 1000 : 0;
        }

        _computeTimelineWaitMs(item, finishedItem = null, nowMs = this._now()) {
            if (!this._isTimelineItem(item)) return null;
            // Its planned start, which its catch-up rate is measured from (_behindMs): its slot unless
            // end-aligned below.
            item.plannedStartMs = null;
            // Mid-sentence guard: zero artificial pause mid-sentence; skipped wait is absorbed
            // automatically at the next sentence boundary via the next item's own slot.
            if (this._continues(item, finishedItem)) {
                return 0;
            }
            const dMs = this._targetDelaySec * 1000;
            const slotMs = item.localSpokenAtMs + dMs;
            let desiredStartMs = slotMs;
            // End-align (T1): a piece that ends mid-sentence, on time, whose continuation hasn't arrived.
            // Its audio is shorter than its source, so at its slot it would end early and the player would
            // wait mid-sentence for the continuation; the shortfall goes before the piece instead (where a
            // pause sounds natural). A piece already at or past its slot is never held back. It then plays
            // at 1.0x (it is on time for its planned start), so it ends where its continuation is due.
            if (!item.endsSentence && nowMs < slotMs) {
                const idx = this._queue.indexOf(item);
                const next = idx >= 0 ? this._queue[idx + 1] : undefined;
                if (!this._continues(next, item)) {
                    desiredStartMs = slotMs + this._endAlignMs(item);
                    item.plannedStartMs = desiredStartMs;
                }
            }
            // A breath between sentences, also when running behind (only after a sentence end).
            if (finishedItem && finishedItem.endsSentence && Number.isFinite(this._lastPlayedEndedAt)) {
                desiredStartMs = Math.max(desiredStartMs, this._lastPlayedEndedAt + SENTENCE_BREATH_MS);
            }
            const rawWaitMs = Math.max(0, desiredStartMs - nowMs);
            const sanityCapMs = (this._targetDelaySec + 10.0) * 1000;
            return Math.min(rawWaitMs, sanityCapMs);
        }

        _maybeStartPlayback() {
            if (this._isPlaying || this._breathTimer !== null || !this._unlocked || this._queue.length === 0) return;

            const now = this._now();
            const head = this._queue[0];

            // Fixed-delay timeline replaces startup cushion and gap re-buffering when timestamps exist
            if (this._isTimelineItem(head)) {
                this._clearCushionTimer();
                this._needsCushion = false;
                this._isRebuffering = false;
                const waitMs = this._computeTimelineWaitMs(head, this._lastFinishedItem, now);
                if (waitMs >= 15) {
                    if (!this._hasPlayedAny) {
                        this._onBufferingChange?.(true);
                    }
                    this._preloadNext();
                    this._clearBreathTimer();
                    this._breathTimer = setTimeout(() => {
                        this._breathTimer = null;
                        this._onBufferingChange?.(false);
                        this._playNext();
                    }, waitMs);
                    return;
                }
                this._onBufferingChange?.(false);
                this._playNext();
                return;
            }

            // Legacy path (when timestamps are absent or targetDelaySec === 0):
            // Re-arm startup cushion after long idle, or brief re-buffer after a >= 1.5s underrun
            if (!this._needsCushion && !this._isRebuffering && this._lastPlayedEndedAt !== null) {
                const idleMs = now - this._lastPlayedEndedAt;
                if (idleMs >= this._rebufferIdleMs && this._initialBufferSec > 0 && this._maxStartupHoldMs > 0) {
                    this._needsCushion = true;
                } else if (
                    this._rebufferAfterGapMs > 0
                    && idleMs >= this._rebufferAfterGapMs
                    && this._initialBufferSec > 0
                    && this._maxStartupHoldMs > 0
                ) {
                    this._isRebuffering = true;
                }
            }

            if (this._needsCushion || this._isRebuffering) {
                const queuedSec = this._queue.reduce((acc, it) => acc + (it.durationSec || 4.0), 0);
                const targetSec = this._needsCushion
                    ? this._initialBufferSec
                    : Math.min(4.0, this._initialBufferSec);
                const minChunks = this._needsCushion ? this._minChunksBeforeStart : 1;
                const holdMs = this._needsCushion
                    ? this._maxStartupHoldMs
                    : Math.min(4500, this._maxStartupHoldMs);
                const readyEnough =
                    this._queue.length >= minChunks
                    && queuedSec >= targetSec;

                if (!readyEnough) {
                    this._onBufferingChange?.(true);
                    if (this._cushionTimer === null) {
                        this._cushionTimer = setTimeout(() => {
                            this._cushionTimer = null;
                            this._needsCushion = false;
                            this._isRebuffering = false;
                            this._onBufferingChange?.(false);
                            this._playNext();
                        }, holdMs);
                    }
                    return;
                }
                this._clearCushionTimer();
                this._needsCushion = false;
                this._isRebuffering = false;
                this._onBufferingChange?.(false);
            }

            this._playNext();
        }

        _clearCushionTimer() {
            if (this._cushionTimer !== null) {
                clearTimeout(this._cushionTimer);
                this._cushionTimer = null;
            }
        }

        _clearBreathTimer() {
            if (this._breathTimer !== null) {
                clearTimeout(this._breathTimer);
                this._breathTimer = null;
            }
        }

        // The rate an item starts at (set once per clip); remembers how late it started, for getLagReport.
        _startRate(item) {
            item.startBehindMs = this._isTimelineItem(item) ? this._behindMs(item) : null;
            return this._computePlaybackRate(item);
        }

        _computePlaybackRate(currentItemOrDurationSec) {
            const isItem = currentItemOrDurationSec && typeof currentItemOrDurationSec === 'object';
            const item = isItem ? currentItemOrDurationSec : null;
            const currentDurationSec = isItem ? (item.durationSec || 4.0) : (Number(currentItemOrDurationSec) || 4.0);

            if (item && this._isTimelineItem(item)) {
                // No catch-up gap inside a sentence: a piece that leaves its sentence open is sped up only
                // when its continuation is already queued (it then plays right after it, so ending early
                // leaves no gap); otherwise it plays at 1.0x. A piece that ends its sentence catches up.
                // (At its start the item has left the queue, so its continuation would be the head.)
                if (!item.endsSentence && !this._continues(this._queue[0], item)) return 1.0;
                // Compare against the item's planned start (its slot) so an on-time D-second buffer never
                // speeds up spuriously
                return Math.round(this._catchUpRate(this._behindMs(item) / 1000) * 1000) / 1000;
            }

            const queuedAhead = currentDurationSec + this._queue.reduce((acc, it) => acc + (it.durationSec || 4.0), 0);
            let rate = 1.0;
            if (this._minPlaybackRate < 1.0) {
                if (queuedAhead <= 3.5) {
                    rate = this._minPlaybackRate;
                } else if (queuedAhead < 6.0) {
                    rate = this._minPlaybackRate + (1.0 - this._minPlaybackRate) * ((queuedAhead - 3.5) / 2.5);
                }
            }
            if (this._maxPlaybackRate > 1.0) {
                if (queuedAhead >= 22.0) {
                    rate = this._maxPlaybackRate;
                } else if (queuedAhead > 15.0) {
                    rate = 1.0 + (this._maxPlaybackRate - 1.0) * ((queuedAhead - 15.0) / 7.0);
                }
            }
            return Math.round(rate * 1000) / 1000;
        }

        _computeExtraBreathMs(finishedItem) {
            if (!finishedItem || !finishedItem.endsSentence || this._maxExtraSentenceBreathMs <= 0) {
                return 0;
            }
            const ahead = this._queue.reduce((acc, it) => acc + (it.durationSec || 4.0), 0);
            if (ahead >= this._breathFullBufferSec) return 0;
            if (ahead <= this._breathLowBufferSec) return this._maxExtraSentenceBreathMs;
            const span = Math.max(0.5, this._breathFullBufferSec - this._breathLowBufferSec);
            return Math.round(this._maxExtraSentenceBreathMs * ((this._breathFullBufferSec - ahead) / span));
        }

        _computeInterItemWaitMs(finishedItem, nextItem, nowMs = this._now()) {
            if (this._isTimelineItem(nextItem)) {
                return this._computeTimelineWaitMs(nextItem, finishedItem, nowMs);
            }
            const hasSpeakerPause = Number.isFinite(nextItem?.speakerGapSec) && nextItem.speakerGapSec >= 1.5;
            // Never insert an artificial pause in the middle of a split sentence unless the speaker paused
            if (finishedItem && !finishedItem.endsSentence && !hasSpeakerPause) {
                return 0;
            }

            let breathMs = 0;
            if (finishedItem && finishedItem.endsSentence) {
                breathMs = this._computeExtraBreathMs(finishedItem);
                if (this._maxExtraSentenceBreathMs > 0 && hasSpeakerPause) {
                    const gapBreathMs = Math.min(2500, Math.round(nextItem.speakerGapSec * 550));
                    breathMs = Math.max(breathMs, gapBreathMs);
                }
            }

            return breathMs;
        }

        _preloadNext() {
            if (this._queue.length === 0) return;
            const nextItem = this._queue[0];
            if (this._preloadedItem === nextItem) return;

            const standbyIdx = 1 - this._activeIdx;
            const standbyEl = this._els[standbyIdx];
            if (!standbyEl || !nextItem.blob) return;

            this._revokeSlotUrl(standbyIdx);
            try {
                const url = URL.createObjectURL(nextItem.blob);
                this._urls[standbyIdx] = url;
                this._preloadedItem = nextItem;
                standbyEl.src = url;
                standbyEl.load();
            } catch {
                this._preloadedItem = null;
            }
        }

        _clearStandbyPreload() {
            const standbyIdx = 1 - this._activeIdx;
            this._revokeSlotUrl(standbyIdx);
            this._preloadedItem = null;
        }

        _revokeSlotUrl(slotIdx) {
            if (this._urls[slotIdx]) {
                try { URL.revokeObjectURL(this._urls[slotIdx]); } catch {}
                this._urls[slotIdx] = null;
            }
        }

        _playNext() {
            if (this._isPlaying || !this._unlocked || this._queue.length === 0) return;

            const item = this._queue.shift();
            this._notifyQueueChange();
            this._isPlaying = true;
            this._currentItem = item;

            if (item.silent) {
                this._playSilent(item);
                return;
            }

            const standbyIdx = 1 - this._activeIdx;
            let targetIdx = this._activeIdx;
            if (this._preloadedItem === item && this._urls[standbyIdx]) {
                // Swap to the already-preloaded standby element for near-0ms transition!
                this._revokeSlotUrl(this._activeIdx);
                this._activeIdx = standbyIdx;
                targetIdx = standbyIdx;
                this._preloadedItem = null;
            } else {
                this._revokeSlotUrl(targetIdx);
                let url;
                try {
                    url = URL.createObjectURL(item.blob);
                } catch {
                    this._isPlaying = false;
                    this._currentItem = null;
                    this._playNext();
                    return;
                }
                this._urls[targetIdx] = url;
                this._els[targetIdx].src = url;
            }

            const audioEl = this._els[targetIdx];
            const rate = this._startRate(item);
            _setPreservesPitch(audioEl);
            audioEl.muted = this._muted;
            try { audioEl.volume = this._volume; } catch {}
            try { audioEl.playbackRate = rate; } catch {}

            const hadPlayedAny = this._hasPlayedAny;
            this._hasPlayedAny = true;

            this._onItemStart?.(item);
            this._preloadNext();

            const playPromise = audioEl.play();
            if (playPromise && typeof playPromise.catch === 'function') {
                playPromise.catch((err) => {
                    if (err && err.name === 'NotAllowedError') {
                        this._isPlaying = false;
                        this._unlocked = false;
                        this._currentItem = null;
                        if (!hadPlayedAny) {
                            this._hasPlayedAny = false;
                        }
                        this._queue.unshift(item);
                        this._notifyQueueChange();
                        this._onAutoplayBlocked?.(item);
                    } else {
                        this._handleCurrentEnded();
                    }
                });
            }
        }

        // A captions-only item: its caption shows (onItemStart) and it "plays" for its estimated duration,
        // at the same rate a clip would, without touching the audio elements.
        _playSilent(item) {
            this._hasPlayedAny = true;
            const rate = this._startRate(item);
            this._onItemStart?.(item);
            this._preloadNext();
            this._silentTimer = setTimeout(() => {
                this._silentTimer = null;
                if (this._isPlaying && this._currentItem === item) this._handleCurrentEnded();
            }, Math.round((item.durationSec * 1000) / (rate || 1)));
        }

        _clearSilentTimer() {
            if (this._silentTimer !== null) {
                clearTimeout(this._silentTimer);
                this._silentTimer = null;
            }
        }

        _handleCurrentEnded() {
            const finished = this._currentItem;
            this._currentItem = null;
            this._isPlaying = false;
            const now = this._now();
            this._lastPlayedEndedAt = now;
            this._lastFinishedItem = finished;
            this._onItemEnd?.(finished, { dropped: false });
            this._notifyQueueChange();

            if (this._queue.length > 0) {
                const next = this._queue[0];
                const isTimeline = this._isTimelineItem(next);
                const waitMs = isTimeline
                    ? this._computeTimelineWaitMs(next, finished, now)
                    : this._computeInterItemWaitMs(finished, next, now);
                const minTimerMs = isTimeline ? 15 : 25;
                if (waitMs >= minTimerMs) {
                    this._preloadNext();
                    this._clearBreathTimer();
                    this._breathTimer = setTimeout(() => {
                        this._breathTimer = null;
                        this._playNext();
                    }, waitMs);
                } else {
                    this._playNext();
                }
            } else {
                this._revokeSlotUrl(this._activeIdx);
            }
        }

        jumpToLive() {
            this._clearCushionTimer();
            this._clearBreathTimer();
            this._needsCushion = false;
            this._isRebuffering = false;
            this._lastFinishedItem = null;
            this._onBufferingChange?.(false);
            const dropped = [];
            if (this._queue.length > 1) {
                const removed = this._queue.splice(0, this._queue.length - 1);
                removed.forEach((it) => {
                    if (this._preloadedItem === it) this._clearStandbyPreload();
                    dropped.push(it);
                });
            }
            this._notifyQueueChange();
            if (!this._isPlaying && this._unlocked && this._queue.length > 0) {
                this._playNext();
            } else if (this._isPlaying) {
                this._preloadNext();
            }
            return dropped;
        }

        drainQueue() {
            this._clearCushionTimer();
            this._clearBreathTimer();
            this._onBufferingChange?.(false);
            this._clearStandbyPreload();
            const items = this._queue.splice(0, this._queue.length);
            this._notifyQueueChange();
            return items;
        }

        stop({ resetCushion = true } = {}) {
            this._clearCushionTimer();
            this._clearBreathTimer();
            this._clearSilentTimer();
            this._onBufferingChange?.(false);
            this._queue = [];
            this._staging.clear();
            this._nextInsertSeq = this._pendingSeq;
            this._preloadedItem = null;
            this._currentItem = null;
            this._isPlaying = false;
            if (resetCushion) {
                this._needsCushion = true;
                this._isRebuffering = false;
                this._lastPlayedEndedAt = null;
                this._lastFinishedItem = null;
                this._hasPlayedAny = false;
            }
            this._els.forEach((el, idx) => {
                if (el) {
                    try {
                        el.pause();
                        el.removeAttribute('src');
                        el.load();
                    } catch {}
                }
                this._revokeSlotUrl(idx);
            });
            this._notifyQueueChange();
        }

        _notifyQueueChange() {
            this._onQueueChange?.(this.getQueueCount());
        }
    }

    AudioUtils.AdaptiveAudioPlayer = AdaptiveAudioPlayer;
    global.AudioUtils = AudioUtils;
})(window);
