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

                return {
                    stream: displayStream,
                    audioStream,
                    source: 'system',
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
    }

    global.AudioUtils = AudioUtils;
})(window);
