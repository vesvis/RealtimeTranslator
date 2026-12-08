/**
 * Realtime Translator — Listener Client
 * WebSocket playback, iOS-safe audio unlock, Target/Bilingual captions,
 * Studio pinned teleprompter sync, Wake Lock, Media Session, and backoff reconnect.
 */
(function () {
    'use strict';

    const MAX_HISTORY_ITEMS = 100;
    const PREFS_KEY = 'rt_listener_prefs';

    let websocket = null;
    let sessionCode = null;
    let isConnected = false;
    let isSessionLive = false;
    let audioUnlocked = false;
    let isMuted = false;
    let captionsOnly = false;
    let showBilingual = false;
    let savedVolume = 100;
    let captionSizeRem = 1.125;

    // Phones and tablets have hardware volume buttons (and iOS ignores page volume),
    // so the slider is hidden there and playback stays at full in-app volume.
    const usesHardwareVolume = Boolean(window.matchMedia && window.matchMedia('(pointer: coarse)').matches);

    let player = null;
    let activeTranscriptEntry = null;
    let autoScroll = true;

    let reconnectTimeout = null;
    // The server accepts every socket before it refuses one (it closes right after), so an open
    // socket proves nothing: the backoffs start over on session_info (a join succeeded), not on open.
    let reconnectAttempt = 0;
    // Close code 4029 (room full or a per-IP limit on shared Wi-Fi) is retried on its own, slower schedule.
    const BUSY_RETRY_DELAYS_MS = [15000, 30000, 60000];
    let busyRetryAttempt = 0;
    // When the busy retry is due (Date.now() ms; 0: none pending). `online` and `visibilitychange` don't
    // reconnect before it: a full room or a per-network limit isn't fixed by a network change.
    let busyRetryAt = 0;
    let heartbeatInterval = null;
    // Dead-socket watchdog: the page pings every HEARTBEAT_INTERVAL_MS and the server answers "pong",
    // so even a silent room sends something. No message of any kind for SILENCE_LIMIT_MS means the
    // socket is half-dead (e.g. after a Wi-Fi to cellular handover): it is dropped and reconnected.
    const HEARTBEAT_INTERVAL_MS = 25000;
    const SILENCE_LIMIT_MS = 60000;
    const WATCHDOG_TICK_MS = 5000;
    let watchdogInterval = null;
    let lastMessageAt = 0;
    // While audio plays, the page tells the server every LAG_REPORT_INTERVAL_MS how far behind the
    // speech its player is ({"type": "lag", behind_s, queued_s, dropped}); the server logs each room's
    // median and maximum. The server ignores a report sooner than 10 s after the last one.
    const LAG_REPORT_INTERVAL_MS = 30000;
    let lagReportInterval = null;
    let queueDropLogged = false;
    // Closes that end the visit: 4000 (invalid code), 4004 (room not found), 4403 (the server
    // refused this page's origin) and 4410 (the broadcast ended: its host has been gone for an hour).
    // They stop playback and release the wake lock; every other close is retried and keeps both.
    const BROADCAST_ENDED_CLOSE_CODE = 4410;
    const TERMINAL_CLOSE_CODES = new Set([4000, 4004, 4403, BROADCAST_ENDED_CLOSE_CODE]);
    // The room's broadcast ended at its time limit (a status with `ended`) and no new one has gone live
    // since: the socket stays open, but the screen may sleep (no wake lock).
    let broadcastEnded = false;
    let wakeLockSentinel = null;
    let wakeLockPending = false;
    // False once the visit has ended: the listener left, or a terminal close. Nothing reopens the
    // socket by itself then (no backoff timer, `online` or `visibilitychange`); only the user can,
    // with Retry, another code or a reload.
    let shouldReconnect = true;
    // Stages the server reports as stopped ('translation' | 'voice' -> text). Cleared on every
    // (re)connect and room status message. The server sends any still down when a listener joins and
    // after each live status; a paused or ended status leaves them cleared.
    const serviceNotices = new Map();

    const el = {};

    function loadPrefs() {
        try {
            const raw = JSON.parse(localStorage.getItem(PREFS_KEY) || '{}');
            if (typeof raw.volume === 'number' && raw.volume >= 0 && raw.volume <= 100) savedVolume = raw.volume;
            if (typeof raw.muted === 'boolean') isMuted = raw.muted;
            if (typeof raw.captionsOnly === 'boolean') captionsOnly = raw.captionsOnly;
            if (typeof raw.showBilingual === 'boolean') showBilingual = raw.showBilingual;
            if (typeof raw.captionSizeRem === 'number' && raw.captionSizeRem >= 0.85 && raw.captionSizeRem <= 1.75) {
                captionSizeRem = raw.captionSizeRem;
            }
        } catch {}
    }

    function savePrefs() {
        try {
            localStorage.setItem(PREFS_KEY, JSON.stringify({
                volume: savedVolume,
                muted: isMuted,
                captionsOnly,
                showBilingual,
                captionSizeRem
            }));
        } catch {}
    }

    function formatCode(code) {
        if (window.AudioUtils && typeof window.AudioUtils.formatSessionCode === 'function') {
            return window.AudioUtils.formatSessionCode(code);
        }
        const digits = String(code || '').replace(/\D/g, '').slice(0, 6);
        return digits.length === 6 ? `${digits.slice(0, 3)} ${digits.slice(3)}` : digits;
    }

    function extractSessionCode() {
        const parts = window.location.pathname.split('/').filter(Boolean);
        let raw = '';
        if (parts[0] === 'listen' && parts[1]) {
            try { raw = decodeURIComponent(parts[1]); } catch { raw = parts[1]; }
        } else {
            const params = new URLSearchParams(window.location.search);
            raw = params.get('code') || '';
        }
        const cleaned = window.AudioUtils
            ? window.AudioUtils.sanitizeSessionCode(raw)
            : raw.replace(/\D/g, '').slice(0, 6);
        return { raw: raw.trim(), code: /^\d{6}$/.test(cleaned) ? cleaned : '' };
    }

    function init() {
        loadPrefs();

        el.joinPanel = document.getElementById('joinPanel');
        el.joinForm = document.getElementById('joinForm');
        el.joinCodeInput = document.getElementById('joinCodeInput');
        el.joinError = document.getElementById('joinError');
        el.sessionPanel = document.getElementById('sessionPanel');
        el.listenerDock = document.getElementById('listenerDock');

        el.audioUnlockBanner = document.getElementById('audioUnlockBanner');
        el.audioUnlockBtn = document.getElementById('audioUnlockBtn');
        el.useCaptionsOnlyBtn = document.getElementById('useCaptionsOnlyBtn');

        el.status = document.getElementById('connectionStatus');
        el.statusText = document.getElementById('statusText');
        el.sessionNameDisplay = document.getElementById('sessionNameDisplay');
        el.sessionCodeDisplay = document.getElementById('sessionCodeDisplay');
        el.languagePairDisplay = document.getElementById('languagePairDisplay');
        el.audioPlayingChip = document.getElementById('audioPlayingChip');

        el.teleprompterSpeaker = document.getElementById('teleprompterSpeaker');
        el.teleprompterText = document.getElementById('teleprompterText');
        el.teleprompterSource = document.getElementById('teleprompterSource');

        el.muteBtn = document.getElementById('muteBtn');
        el.muteIcon = document.getElementById('muteIcon');
        el.volumeSlider = document.getElementById('volumeSlider');
        el.volumeValue = document.getElementById('volumeValue');
        el.captionsOnlyBtn = document.getElementById('captionsOnlyBtn');
        el.bilingualBtn = document.getElementById('bilingualBtn');
        el.jumpLiveBtn = document.getElementById('jumpLiveBtn');
        el.queueCount = document.getElementById('queueCount');

        el.transcriptFeed = document.getElementById('transcriptFeed');
        el.transcriptEmpty = document.getElementById('transcriptEmpty');
        el.scrollLatestBtn = document.getElementById('scrollLatestBtn');
        el.fontSmallerBtn = document.getElementById('fontSmallerBtn');
        el.fontLargerBtn = document.getElementById('fontLargerBtn');

        el.serviceNotice = document.getElementById('serviceNotice');
        el.infoMessage = document.getElementById('infoMessage');
        el.errorMessage = document.getElementById('errorMessage');
        el.errorText = document.getElementById('errorText');
        el.retryBtn = document.getElementById('retryBtn');
        el.changeCodeBtn = document.getElementById('changeCodeBtn');
        el.srNotice = document.getElementById('srNotice');
        el.srInfo = document.getElementById('srInfo');
        el.srError = document.getElementById('srError');
        el.audio = document.getElementById('audioPlayer');

        // The catch-up rates and the queue's limits are the player's defaults: the named constants in
        // audio-utils.js (AudioUtils.PLAYBACK_LIMITS), tuned there.
        player = new window.AudioUtils.AdaptiveAudioPlayer({
            primaryAudioEl: el.audio,
            minChunksBeforeStart: 2,
            initialBufferSec: 10.5,
            maxStartupHoldMs: 12000,
            targetDelaySec: window.AudioUtils.computeTargetDelaySec(),
            maxExtraSentenceBreathMs: 500,
            onItemStart: (item) => {
                if (activeTranscriptEntry) {
                    activeTranscriptEntry.classList.remove('is-playing');
                    activeTranscriptEntry = null;
                }
                if (item.text) {
                    updateTeleprompter(item.text, item.original, item.speaker);
                    activeTranscriptEntry = appendTranscriptEntry(item.text, item.original, item.speaker, true);
                }
                // A captions-only item (its voice failed) holds its slot in silence: no "Speaking" chip.
                el.audioPlayingChip.classList.toggle('hidden', Boolean(item.silent));
            },
            onItemEnd: (item, { dropped }) => {
                if (dropped) {
                    // Over the queue's limit (minutes of audio behind): the oldest clip is skipped, its
                    // caption kept. Counted in the lag report; logged here once.
                    if (!queueDropLogged) {
                        queueDropLogged = true;
                        console.info('Listener: the audio queue is full, so the oldest clips are skipped (their captions stay in the transcript).');
                    }
                    if (item && item.text) appendTranscriptEntry(item.text, item.original, item.speaker, false);
                    return;
                }
                if (activeTranscriptEntry) {
                    activeTranscriptEntry.classList.remove('is-playing');
                    activeTranscriptEntry = null;
                }
                if (player.getQueueCount() === 0) {
                    el.audioPlayingChip.classList.add('hidden');
                }
            },
            onQueueChange: () => {
                updateQueueBadge();
            },
            onAutoplayBlocked: () => {
                audioUnlocked = false;
                el.audioPlayingChip.classList.add('hidden');
                el.audioUnlockBanner.classList.remove('hidden');
            },
        });

        bindEvents();
        applyVolumeUI();
        applyCaptionSize();
        applyCaptionsOnlyUI();
        applyBilingualUI();
        el.listenerDock.classList.toggle('hw-volume', usesHardwareVolume);

        const extracted = extractSessionCode();
        sessionCode = extracted.code;
        if (!sessionCode) {
            showJoinPanel(extracted.raw ? 'Room codes are 6 digits (e.g. 482 917). Enter the code shared by your speaker.' : '');
        } else {
            startSessionView(sessionCode);
        }
    }

    function bindEvents() {
        el.joinForm.addEventListener('submit', (e) => {
            e.preventDefault();
            const code = window.AudioUtils
                ? window.AudioUtils.sanitizeSessionCode(el.joinCodeInput.value)
                : el.joinCodeInput.value.replace(/\D/g, '').slice(0, 6);
            if (!/^\d{6}$/.test(code)) {
                showJoinError('Enter the 6-digit room code shared by your speaker (e.g. 482 917).');
                el.joinCodeInput.focus();
                return;
            }
            showJoinError('');
            window.location.href = `/listen/${encodeURIComponent(code)}`;
        });

        el.audioUnlockBtn.addEventListener('click', () => {
            captionsOnly = false;
            savePrefs();
            applyCaptionsOnlyUI();
            unlockAudio();
        });

        el.useCaptionsOnlyBtn.addEventListener('click', () => {
            captionsOnly = true;
            savePrefs();
            applyCaptionsOnlyUI();
            el.audioUnlockBanner.classList.add('hidden');
            flushQueueAsCaptions();
        });

        el.muteBtn.addEventListener('click', () => {
            isMuted = !isMuted;
            if (!isMuted && savedVolume === 0) savedVolume = 80;
            applyVolumeUI();
            savePrefs();
        });

        el.volumeSlider.addEventListener('input', (e) => {
            const val = Number(e.target.value);
            savedVolume = val;
            isMuted = val === 0;
            applyVolumeUI();
            savePrefs();
        });

        el.captionsOnlyBtn.addEventListener('click', () => {
            captionsOnly = !captionsOnly;
            savePrefs();
            applyCaptionsOnlyUI();
            if (captionsOnly) {
                // The queued captions first (stopping the player empties its queue), then the stop.
                flushQueueAsCaptions();
                stopCurrentPlayback();
                el.audioUnlockBanner.classList.add('hidden');
            } else if (!audioUnlocked) {
                unlockAudio();
            }
        });

        el.bilingualBtn.addEventListener('click', () => {
            showBilingual = !showBilingual;
            savePrefs();
            applyBilingualUI();
        });

        el.jumpLiveBtn.addEventListener('click', () => {
            if (!player) return;
            const dropped = player.jumpToLive();
            dropped.forEach((item) => {
                if (item && item.text) appendTranscriptEntry(item.text, item.original, item.speaker, false);
            });
            updateQueueBadge();
        });

        el.fontSmallerBtn.addEventListener('click', () => {
            captionSizeRem = Math.max(0.85, Number((captionSizeRem - 0.1).toFixed(2)));
            applyCaptionSize();
            savePrefs();
        });

        el.fontLargerBtn.addEventListener('click', () => {
            captionSizeRem = Math.min(1.75, Number((captionSizeRem + 0.1).toFixed(2)));
            applyCaptionSize();
            savePrefs();
        });

        el.transcriptFeed.addEventListener('scroll', () => {
            const distanceFromBottom = el.transcriptFeed.scrollHeight - el.transcriptFeed.scrollTop - el.transcriptFeed.clientHeight;
            autoScroll = distanceFromBottom < 44;
            el.scrollLatestBtn.classList.toggle('hidden', autoScroll);
        });

        el.scrollLatestBtn.addEventListener('click', () => {
            autoScroll = true;
            el.transcriptFeed.scrollTop = el.transcriptFeed.scrollHeight;
            el.scrollLatestBtn.classList.add('hidden');
        });

        el.retryBtn.addEventListener('click', () => {
            if (!sessionCode) return;
            clearTimeout(reconnectTimeout);
            reconnectAttempt = 0;
            shouldReconnect = true;
            hideBanners();
            connectWebSocket(sessionCode);
        });

        el.changeCodeBtn.addEventListener('click', () => {
            disconnectWebSocket();
            showJoinPanel();
        });

        window.addEventListener('online', () => {
            if (sessionCode && shouldReconnect && !isConnected && !waitingOutBusyRetry()) {
                clearTimeout(reconnectTimeout);
                reconnectAttempt = 0;
                connectWebSocket(sessionCode);
            }
        });

        // The event says nothing about the socket, which often survives a short outage: an open
        // one keeps its status (if it dies, its close or the watchdog shows it). Without one, the
        // page shows it is offline until `online` reconnects (which sets the status again).
        window.addEventListener('offline', () => {
            if (sessionCode && shouldReconnect && !isConnected) {
                setStatus('offline', 'Offline — waiting for network');
            }
        });

        document.addEventListener('visibilitychange', () => {
            if (document.visibilityState === 'visible') {
                if (isConnected) requestWakeLock();
                if (sessionCode && shouldReconnect && !waitingOutBusyRetry()
                    && (!websocket || websocket.readyState === WebSocket.CLOSED)) {
                    clearTimeout(reconnectTimeout);
                    reconnectAttempt = 0;
                    connectWebSocket(sessionCode);
                }
            }
        });
    }

    function applyVolumeUI() {
        const playbackVolume = usesHardwareVolume ? 100 : savedVolume;
        el.volumeSlider.value = String(isMuted ? 0 : savedVolume);
        el.volumeValue.textContent = isMuted ? 'Muted' : `${savedVolume}%`;
        el.muteBtn.setAttribute('aria-pressed', String(isMuted));
        el.muteBtn.setAttribute('aria-label', isMuted ? 'Unmute audio' : 'Mute audio');
        if (window.RTTheme) {
            el.muteIcon.innerHTML = window.RTTheme.svg(isMuted || savedVolume === 0 ? 'volume-x' : 'volume', 16);
        }
        if (player) {
            player.setVolume(playbackVolume / 100, isMuted);
        } else if (el.audio) {
            el.audio.muted = isMuted;
            try {
                el.audio.volume = Math.max(0, Math.min(1, playbackVolume / 100));
            } catch {}
        }
    }

    function applyCaptionSize() {
        el.transcriptFeed.style.setProperty('--caption-size', `${captionSizeRem}rem`);
    }

    function applyCaptionsOnlyUI() {
        el.captionsOnlyBtn.setAttribute('aria-pressed', String(captionsOnly));
        el.captionsOnlyBtn.classList.toggle('btn-primary', captionsOnly);
        el.captionsOnlyBtn.classList.toggle('btn-secondary', !captionsOnly);
    }

    function applyBilingualUI() {
        el.bilingualBtn.setAttribute('aria-pressed', String(showBilingual));
        el.bilingualBtn.classList.toggle('btn-primary', showBilingual);
        el.bilingualBtn.classList.toggle('btn-secondary', !showBilingual);
        el.transcriptFeed.querySelectorAll('.transcript-source-text').forEach((node) => {
            node.classList.toggle('hidden', !showBilingual);
        });
        if (el.teleprompterSource) {
            el.teleprompterSource.classList.toggle('hidden', !showBilingual || !el.teleprompterSource.textContent);
        }
    }

    function showJoinPanel(initialError) {
        el.sessionPanel.classList.add('hidden');
        el.listenerDock.classList.add('hidden');
        el.joinPanel.classList.remove('hidden');
        hideBanners(); // the session's banners are out of sight now: their announcements go too
        showJoinError(initialError || '');
        el.joinCodeInput.focus();
    }

    function showJoinError(msg) {
        if (msg) el.joinError.textContent = msg;
        el.joinError.classList.toggle('show', Boolean(msg));
        announce(el.srError, msg);
    }

    function startSessionView(code) {
        el.joinPanel.classList.add('hidden');
        el.sessionPanel.classList.remove('hidden');
        el.listenerDock.classList.remove('hidden');
        el.sessionCodeDisplay.textContent = formatCode(code);
        if (el.sessionNameDisplay) {
            el.sessionNameDisplay.textContent = '';
            el.sessionNameDisplay.classList.add('hidden');
        }

        if (captionsOnly) {
            el.audioUnlockBanner.classList.add('hidden');
        }

        setupMediaSession(code);
        busyRetryAttempt = 0;
        connectWebSocket(code);
    }

    async function unlockAudio() {
        el.audioUnlockBtn.disabled = true;
        const ok = player
            ? await player.unlock()
            : (window.AudioUtils ? await window.AudioUtils.unlockAudioElement(el.audio) : true);
        el.audioUnlockBtn.disabled = false;

        audioUnlocked = ok || true;
        el.audioUnlockBanner.classList.add('hidden');
        applyVolumeUI();
    }

    function setStatus(kind, text) {
        el.status.className = `status-pill ${kind}`;
        // The pill is a live region and every clip sets "Live" again: only a change is written,
        // so a screen reader doesn't hear "Live" once per sentence.
        if (el.statusText.textContent !== text) el.statusText.textContent = text;
    }

    // Screen readers: the banners are display:none until shown, and a live region that appears
    // together with its text often isn't announced. So each banner's text also goes to an
    // always-rendered, visually hidden live region in listener.html (srNotice and srInfo polite,
    // srError assertive), cleared when the banner hides so the next message is read again.
    function announce(region, text) {
        if (region && region.textContent !== text) region.textContent = text;
    }

    function hideBanners() {
        el.infoMessage.classList.remove('show');
        el.errorMessage.classList.remove('show');
        announce(el.srInfo, '');
        announce(el.srError, '');
    }

    function showInfo(msg) {
        el.errorMessage.classList.remove('show');
        announce(el.srError, '');
        el.infoMessage.textContent = msg;
        el.infoMessage.classList.add('show');
        announce(el.srInfo, msg);
    }

    function showError(msg) {
        el.infoMessage.classList.remove('show');
        announce(el.srInfo, '');
        el.errorText.textContent = msg;
        el.errorMessage.classList.add('show');
        announce(el.srError, msg);
    }

    // The server's fixed texts (server.py LISTENER_FAULT_MESSAGES). Translation stops for reasons
    // only the host can fix (no credit, a key or a model the account can't use); the host gets the
    // details, listeners a neutral notice. The defaults here are for a message without text.
    function handleServiceStatus(data) {
        if (data.stage !== 'translation' && data.stage !== 'voice') return;
        if (data.ok) {
            serviceNotices.delete(data.stage);
        } else {
            serviceNotices.set(data.stage, data.message || (data.stage === 'voice'
                ? 'Voice unavailable — captions continue'
                : 'Translation has stopped — the speaker has been told'));
        }
        renderServiceNotices();
    }

    function clearServiceNotices() {
        serviceNotices.clear();
        renderServiceNotices();
    }

    function renderServiceNotices() {
        const text = [...serviceNotices.values()].join(' · ');
        el.serviceNotice.textContent = text;
        el.serviceNotice.classList.toggle('show', serviceNotices.size > 0);
        announce(el.srNotice, text);
    }

    function disconnectWebSocket() {
        shouldReconnect = false;
        clearTimeout(reconnectTimeout);
        stopHeartbeat();
        releaseWakeLock();
        if (websocket) {
            try { websocket.close(); } catch {}
            websocket = null;
        }
        stopCurrentPlayback();
        updateQueueBadge();
    }

    // A busy (4029) retry is pending and not yet due (see busyRetryAt).
    function waitingOutBusyRetry() {
        return busyRetryAt > Date.now();
    }

    function connectWebSocket(code) {
        clearTimeout(reconnectTimeout);
        stopHeartbeat();
        busyRetryAt = 0;

        if (websocket) {
            try { websocket.close(); } catch {}
        }

        const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
        const wsUrl = `${protocol}//${window.location.host}/ws/listener/${encodeURIComponent(code)}`;

        setStatus('connecting', reconnectAttempt > 0 ? `Reconnecting (${reconnectAttempt})...` : 'Connecting...');

        const ws = new WebSocket(wsUrl);
        ws.binaryType = 'arraybuffer';
        websocket = ws;
        broadcastEnded = false; // the server says so again if it still is
        startHeartbeat(ws);
        // The player is kept across a reconnect (its audio plays on), but what this socket brings never
        // continues what the old one did: frames sent in between are lost, so no item skips its slot as
        // the continuation of one from before (a stale seq).
        if (player) player.breakContinuity();

        // Every handler ignores a socket that has since been replaced, so a late event from an old
        // socket can't stop playback or schedule a second reconnect.
        // The status stays "Connecting..." until session_info: the server accepts a socket before it
        // refuses one (e.g. 4004 "Room not found"), so an open socket isn't a joined room yet.
        ws.onopen = () => {
            if (ws !== websocket) return;
            lastMessageAt = Date.now();
            isConnected = true;
            hideBanners();
            clearServiceNotices();
            requestWakeLock();
        };

        ws.onmessage = (event) => {
            if (ws !== websocket) return;
            lastMessageAt = Date.now();
            const receiveTimeMs = window.AudioUtils.nowMs();

            if (event.data instanceof ArrayBuffer) {
                const frame = parseBinaryAudioFrame(event.data);
                if (frame && frame.meta && (frame.meta.type === 'audio' || frame.meta.type === 'audio_meta')) {
                    handleIncomingAudio(frame.blob, frame.meta.text, frame.meta.original || '', frame.meta.speaker_name, frame.meta.ends_sentence, frame.meta, receiveTimeMs);
                }
                return;
            }
            if (typeof Blob !== 'undefined' && event.data instanceof Blob) {
                event.data.arrayBuffer().then((buf) => {
                    const frame = parseBinaryAudioFrame(buf);
                    if (frame && frame.meta && (frame.meta.type === 'audio' || frame.meta.type === 'audio_meta')) {
                        handleIncomingAudio(frame.blob, frame.meta.text, frame.meta.original || '', frame.meta.speaker_name, frame.meta.ends_sentence, frame.meta, receiveTimeMs);
                    }
                }).catch(() => {});
                return;
            }

            if (event.data === 'pong') return;

            let data;
            try {
                data = JSON.parse(event.data);
            } catch {
                return;
            }

            if (data.type === 'ping' || data.type === 'pong') return;

            if (data.type === 'session_info' && data.session) {
                // The server accepted this listener: the backoffs start over.
                reconnectAttempt = 0;
                busyRetryAttempt = 0;
                updateSessionInfo(data.session);
            } else if (data.type === 'audio' || data.type === 'audio_meta') {
                handleIncomingAudio(data.data, data.text, data.original || '', data.speaker_name, data.ends_sentence, data, receiveTimeMs);
            } else if (data.type === 'service_status') {
                handleServiceStatus(data);
            } else if (data.type === 'status') {
                isSessionLive = Boolean(data.is_live);
                clearServiceNotices();
                if (data.ended) {
                    // The broadcast reached its time limit. The socket stays open: audio already here
                    // plays out, and a new broadcast in this room goes live on this page (a live status).
                    // The screen may sleep now (the wake lock comes back with the next live broadcast).
                    broadcastEnded = true;
                    setStatus('offline', 'Broadcast ended');
                    showInfo(data.message || 'The broadcast has ended.');
                    el.audioPlayingChip.classList.add('hidden');
                    releaseWakeLock();
                } else if (!isSessionLive) {
                    setStatus('connecting', data.message || 'Host paused — waiting');
                    el.audioPlayingChip.classList.add('hidden');
                } else {
                    hideBanners();
                    setStatus('live', 'Live');
                    if (broadcastEnded) {
                        broadcastEnded = false;
                        requestWakeLock();
                    }
                }
            }
        };

        ws.onclose = (event) => {
            if (ws !== websocket) return;
            handleSocketClosed(event.code);
        };

        ws.onerror = () => {};
    }

    function handleSocketClosed(code) {
        isConnected = false;
        stopHeartbeat();

        // A final close (or leaving) stops playback and releases the wake lock. A close that is
        // retried keeps both: audio already received plays out on its timeline, with its captions,
        // while the page reconnects.
        const terminal = TERMINAL_CLOSE_CODES.has(code);
        if (!shouldReconnect || terminal) {
            releaseWakeLock();
            stopCurrentPlayback();
            updateQueueBadge();
        }

        if (!shouldReconnect) return;

        if (terminal) {
            shouldReconnect = false; // only the user reopens it now (Retry, another code, a reload)
            if (code === BROADCAST_ENDED_CLOSE_CODE) {
                setStatus('offline', 'Broadcast ended');
                showInfo('The broadcast has ended.');
            } else if (code === 4000) {
                setStatus('offline', 'Invalid code');
                showError('This room link is not valid. Enter the 6-digit code shared by your speaker.');
            } else if (code === 4004) {
                setStatus('offline', 'Room not found');
                showError(`No active session found for code ${formatCode(sessionCode)}. Check the 6-digit code or ask the speaker for a new one.`);
            } else {
                setStatus('offline', 'Connection refused');
                showError('The server does not accept connections from this page\'s address. Open the listener link or QR code your speaker shared.');
            }
            return;
        }

        if (code === 4029) {
            const busyDelay = BUSY_RETRY_DELAYS_MS[Math.min(busyRetryAttempt, BUSY_RETRY_DELAYS_MS.length - 1)];
            busyRetryAttempt++;
            busyRetryAt = Date.now() + busyDelay;
            setStatus('connecting', 'Busy — retrying');
            showInfo(`Busy — retrying in ${Math.round(busyDelay / 1000)} s...`);
            scheduleReconnect(busyDelay);
            return;
        }

        if (!navigator.onLine) {
            setStatus('offline', 'Offline — waiting for network');
            showError('You appear to be offline. Waiting for your network connection.');
            return;
        }
        setStatus('offline', 'Disconnected');
        const delay = Math.min(15000, 2000 * Math.pow(2, Math.min(reconnectAttempt, 3)));
        reconnectAttempt++;
        showInfo(`Connection dropped. Reconnecting in ${Math.round(delay / 1000)}s...`);
        scheduleReconnect(delay);
    }

    // Pings the server and watches for silence. Started for each new socket, so a connect that
    // hangs is caught as well; the server sends session_info as soon as a join succeeds.
    function startHeartbeat(ws) {
        stopHeartbeat();
        lastMessageAt = Date.now();
        heartbeatInterval = setInterval(() => {
            if (ws === websocket && ws.readyState === WebSocket.OPEN) {
                ws.send('ping');
            }
        }, HEARTBEAT_INTERVAL_MS);
        watchdogInterval = setInterval(() => {
            if (ws !== websocket || Date.now() - lastMessageAt < SILENCE_LIMIT_MS) return;
            // Retire the silent socket first, so its close (which may come much later, or never)
            // is ignored, then reconnect as if the network had dropped it.
            websocket = null;
            try { ws.close(); } catch {}
            handleSocketClosed(1006);
        }, WATCHDOG_TICK_MS);
        lagReportInterval = setInterval(() => {
            if (ws === websocket && ws.readyState === WebSocket.OPEN) sendLagReport(ws);
        }, LAG_REPORT_INTERVAL_MS);
    }

    function stopHeartbeat() {
        clearInterval(heartbeatInterval);
        clearInterval(watchdogInterval);
        clearInterval(lagReportInterval);
        heartbeatInterval = null;
        watchdogInterval = null;
        lagReportInterval = null;
    }

    // Only while the player is in use (audio unlocked, not captions only). Seconds to 0.1 s.
    function sendLagReport(ws) {
        if (!player || !audioUnlocked || captionsOnly) return;
        const report = player.getLagReport();
        const tenths = (sec) => Math.round(Math.max(0, sec) * 10) / 10;
        try {
            ws.send(JSON.stringify({
                type: 'lag',
                behind_s: tenths(report.behindSec),
                queued_s: tenths(report.queuedSec),
                dropped: report.dropped,
            }));
        } catch {}
    }

    function scheduleReconnect(delayMs) {
        clearTimeout(reconnectTimeout);
        reconnectTimeout = setTimeout(() => {
            if (!isConnected && shouldReconnect && sessionCode) {
                connectWebSocket(sessionCode);
            }
        }, delayMs);
    }

    function updateSessionInfo(session) {
        if (session.id) el.sessionCodeDisplay.textContent = formatCode(session.id);
        if (el.sessionNameDisplay) {
            const name = typeof session.name === 'string' ? session.name.trim() : '';
            el.sessionNameDisplay.textContent = name;
            el.sessionNameDisplay.classList.toggle('hidden', !name);
            if (name) {
                document.title = `${name} — Listen`;
                setupMediaSession(session.id || sessionCode, name);
            }
        }
        const src = session.source_lang_name || '';
        const tgt = session.target_lang_name || '';
        if (src && tgt) {
            el.languagePairDisplay.textContent = `${src} to ${tgt}`;
        } else if (tgt) {
            el.languagePairDisplay.textContent = `Listening in ${tgt}`;
        }
        isSessionLive = Boolean(session.is_live);
        if (
            player
            && typeof session.target_delay_s === 'number'
            && Number.isFinite(session.target_delay_s)
            && session.target_delay_s > 0
        ) {
            player.setTargetDelaySec(session.target_delay_s);
        }
        if (isSessionLive) {
            hideBanners();
            setStatus('live', 'Live');
        } else {
            setStatus('connecting', 'Connected — waiting for speaker');
        }
    }

    function updateTeleprompter(text, original, speakerName) {
        if (!text) return;
        el.teleprompterSpeaker.textContent = speakerName && speakerName !== 'Speaker' ? speakerName : 'Live stage caption';
        el.teleprompterText.textContent = text;
        el.teleprompterSource.textContent = original || '';
        el.teleprompterSource.classList.toggle('hidden', !showBilingual || !original);
    }

    function parseBinaryAudioFrame(buffer) {
        if (!(buffer instanceof ArrayBuffer) || buffer.byteLength < 4) return null;
        const view = new DataView(buffer);
        const headerLen = view.getUint32(0, false);
        if (4 + headerLen > buffer.byteLength) return null;
        try {
            const headerBytes = new Uint8Array(buffer, 4, headerLen);
            const meta = JSON.parse(new TextDecoder().decode(headerBytes));
            const audioBytes = new Uint8Array(buffer, 4 + headerLen);
            const blob = audioBytes.byteLength > 0
                ? new Blob([audioBytes], { type: (meta && meta.mime) || 'audio/mpeg' })
                : null;
            return { meta, blob };
        } catch {
            return null;
        }
    }

    function handleIncomingAudio(audioPayload, text, original, speakerName, endsSentence, timingMeta = null, receiveTimeMs = null) {
        if (isSessionLive) setStatus('live', 'Live');

        // Captions only (the listener's choice) and before audio is unlocked, every caption shows as it
        // arrives, in arrival order (the server's order), ahead of any audio.
        if (captionsOnly || !player || (!audioPayload && !audioUnlocked)) {
            updateTeleprompter(text, original, speakerName);
            if (text) appendTranscriptEntry(text, original, speakerName, false);
            return;
        }

        const isSentenceEnd = endsSentence !== undefined ? Boolean(endsSentence) : true;
        const srcStartSec = timingMeta ? timingMeta.src_start_s : undefined;
        const srcEndSec = timingMeta ? timingMeta.src_end_s : undefined;
        const speakerGapSec = timingMeta ? timingMeta.speaker_gap_s : undefined;
        const seq = timingMeta && Number.isInteger(timingMeta.seq) ? timingMeta.seq : undefined;
        const rxMs = typeof receiveTimeMs === 'number' && Number.isFinite(receiveTimeMs)
            ? receiveTimeMs
            : window.AudioUtils.nowMs();
        const localSpokenAtMs = (
            timingMeta
            && typeof timingMeta.spoken_age_ms === 'number'
            && Number.isFinite(timingMeta.spoken_age_ms)
        ) ? (rxMs - timingMeta.spoken_age_ms) : null;

        if (!audioPayload) {
            // A captions-only item (its voice failed or timed out) takes its place in the player's
            // queue as a silent item: its caption shows at its slot, after the audio queued before
            // it, and the timeline continues after it.
            if (!text) return;
            player.enqueue(null, {
                text,
                original,
                speaker: speakerName,
                endsSentence: isSentenceEnd,
                seq,
                srcStartSec,
                srcEndSec,
                speakerGapSec,
                localSpokenAtMs,
                silent: true,
            });
            return;
        }

        if (!audioUnlocked) {
            // Keep up to 3 most recent segments ready so unlocking plays right away without duplicating
            // captions. An item queued with its caption (from before audio was blocked: a captions-only
            // one, or a clip whose caption shows when it plays) shows it now, ahead of this one's; the
            // clips kept are queued again without it, like every clip that arrives while audio is locked.
            if (player.getQueueCount() >= 3) {
                const drained = player.drainQueue();
                drained.forEach((it) => {
                    if (it.text) {
                        updateTeleprompter(it.text, it.original, it.speaker);
                        appendTranscriptEntry(it.text, it.original, it.speaker, false);
                    }
                });
                drained.filter((it) => !it.silent).slice(-2).forEach((it) => player.enqueue(it.audioPayload, {
                    text: '',
                    original: '',
                    speaker: it.speaker,
                    endsSentence: it.endsSentence,
                    seq: it.seq,
                    srcStartSec: it.srcStartSec,
                    srcEndSec: it.srcEndSec,
                    speakerGapSec: it.speakerGapSec,
                    localSpokenAtMs: it.localSpokenAtMs,
                }));
            }
            updateTeleprompter(text, original, speakerName);
            if (text) appendTranscriptEntry(text, original, speakerName, false);
            player.enqueue(audioPayload, {
                text: '',
                original: '',
                speaker: speakerName,
                endsSentence: isSentenceEnd,
                seq,
                srcStartSec,
                srcEndSec,
                speakerGapSec,
                localSpokenAtMs,
            });
            el.audioUnlockBanner.classList.remove('hidden');
            return;
        }

        player.enqueue(audioPayload, {
            text,
            original,
            speaker: speakerName,
            endsSentence: isSentenceEnd,
            seq,
            srcStartSec,
            srcEndSec,
            speakerGapSec,
            localSpokenAtMs,
        });
    }

    function flushQueueAsCaptions() {
        if (!player) return;
        const items = player.drainQueue();
        items.forEach((item) => {
            if (item && item.text) {
                updateTeleprompter(item.text, item.original, item.speaker);
                appendTranscriptEntry(item.text, item.original, item.speaker, false);
            }
        });
        updateQueueBadge();
    }

    function updateQueueBadge() {
        const count = player ? player.getQueueCount() : 0;
        el.queueCount.textContent = String(count);
        el.jumpLiveBtn.classList.toggle('hidden', count < 2 || captionsOnly);
    }

    function stopCurrentPlayback() {
        if (player) {
            player.stop({ resetCushion: true });
        }
        el.audioPlayingChip.classList.add('hidden');
        if (activeTranscriptEntry) {
            activeTranscriptEntry.classList.remove('is-playing');
            activeTranscriptEntry = null;
        }
    }

    function appendTranscriptEntry(text, original, speakerName, highlightPlaying) {
        if (!text) return null;
        if (el.transcriptEmpty) {
            el.transcriptEmpty.remove();
            el.transcriptEmpty = null;
        }

        const entry = document.createElement('div');
        entry.className = highlightPlaying ? 'transcript-entry is-playing' : 'transcript-entry';

        if (speakerName && speakerName !== 'Speaker') {
            const meta = document.createElement('div');
            meta.className = 'transcript-meta';
            meta.textContent = speakerName;
            entry.appendChild(meta);
        }

        const body = document.createElement('div');
        body.className = 'transcript-translated-text';
        body.textContent = text;
        entry.appendChild(body);

        const src = document.createElement('div');
        src.className = 'transcript-source-text';
        src.textContent = original || '';
        src.classList.toggle('hidden', !showBilingual || !original);
        entry.appendChild(src);

        el.transcriptFeed.appendChild(entry);

        while (el.transcriptFeed.children.length > MAX_HISTORY_ITEMS) {
            el.transcriptFeed.removeChild(el.transcriptFeed.firstElementChild);
        }

        if (autoScroll) {
            el.transcriptFeed.scrollTop = el.transcriptFeed.scrollHeight;
        } else {
            el.scrollLatestBtn.classList.remove('hidden');
        }

        return entry;
    }

    // Asked for at each open. The server accepts a socket before it refuses one (4004, 4000, 4403),
    // so the visit may have ended while the request was pending: the lock is then let go at once.
    // A retried close keeps it, like the buffered audio.
    async function requestWakeLock() {
        if (!('wakeLock' in navigator) || wakeLockSentinel || wakeLockPending || broadcastEnded) return;
        wakeLockPending = true;
        try {
            const sentinel = await navigator.wakeLock.request('screen');
            if (!shouldReconnect || broadcastEnded) {
                sentinel.release().catch(() => {});
                return;
            }
            wakeLockSentinel = sentinel;
            sentinel.addEventListener('release', () => {
                if (wakeLockSentinel === sentinel) wakeLockSentinel = null;
            });
        } catch {
            // Unsupported, denied (e.g. Low Power Mode) or the page is hidden: fail quietly.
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

    function setupMediaSession(code, sessionName) {
        if (!('mediaSession' in navigator)) return;
        try {
            const label = sessionName ? `${sessionName} (${formatCode(code)})` : `Live Translation (${formatCode(code)})`;
            navigator.mediaSession.metadata = new MediaMetadata({
                title: label,
                artist: 'Realtime Translator'
            });
            navigator.mediaSession.setActionHandler('pause', () => {
                isMuted = true;
                applyVolumeUI();
                savePrefs();
            });
            navigator.mediaSession.setActionHandler('play', () => {
                isMuted = false;
                applyVolumeUI();
                savePrefs();
            });
        } catch {}
    }

    document.addEventListener('DOMContentLoaded', init);
})();
