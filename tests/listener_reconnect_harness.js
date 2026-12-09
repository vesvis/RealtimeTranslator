'use strict';
// Drives static/js/listener.js in a Node vm with a fake DOM, WebSocket, audio player, wake lock
// and clock (no network, no audio). Run by tests/test_listener_reconnect.py.
// The fake server can accept a socket and close it at once (as server.py refuses a listener), the
// wake lock can answer late, and the page gets visibility and online/offline events. Console
// errors and warnings from the page, and unhandled rejections, are failures.
//
// With createPage({ realPlayer: true }) the page gets the real player (audio-utils.js next to
// listener.js) on the fake clock, with fake audio from tests/player_env.js: the player timeline
// scenarios (review round 7 T1-T3) and the `replay` mode of tests/timeline_benchmark.py use it.
//
// Usage: node listener_reconnect_harness.js <path to listener.js> <scenario> [JSON of server.py's
// LISTENER_FAULT_MESSAGES, for the service_status scenario]
//        node listener_reconnect_harness.js <path to listener.js> replay <runs.json>
// Prints {"failures": [...]} as JSON (plus "result" for replay); an empty list means the scenario passed.

const fs = require('node:fs');
const nodePath = require('node:path');
const vm = require('node:vm');
const { installAudio } = require('./player_env.js');

const [listenerPath, scenarioName, scenarioArg] = process.argv.slice(2);
const serverTextsJson = scenarioArg;
const ROOM = '123456';
const START_MS = 1700000000000;
const pages = []; // every page a scenario made, checked for console problems at the end
let result = null; // what the replay mode prints

async function flush() {
    for (let i = 0; i < 5; i++) await new Promise((resolve) => setImmediate(resolve));
}

function createClock() {
    let now = START_MS;
    let nextId = 1;
    const timers = new Map(); // id -> { at, fn, every }
    const add = (fn, ms, repeat) => {
        const delay = Math.max(0, Number(ms) || 0);
        const id = nextId++;
        timers.set(id, { at: now + delay, fn, every: repeat ? Math.max(1, delay) : 0 });
        return id;
    };
    return {
        now: () => now,
        setTimeout: (fn, ms) => add(fn, ms, false),
        setInterval: (fn, ms) => add(fn, ms, true),
        clear: (id) => { timers.delete(id); },
        pending: () => timers.size,
        // Runs every timer due within `ms`, in time order, moving the clock to each one.
        async advance(ms) {
            const end = now + ms;
            for (;;) {
                let dueId = null;
                let due = null;
                for (const [id, t] of timers) {
                    if (t.at <= end && (!due || t.at < due.at)) { due = t; dueId = id; }
                }
                if (!due) break;
                now = due.at;
                if (due.every) due.at += due.every; else timers.delete(dueId);
                due.fn();
                await flush();
            }
            now = end;
            await flush();
        },
    };
}

class FakeClassList {
    constructor() { this.set = new Set(); }
    add(...names) { names.forEach((n) => this.set.add(n)); }
    remove(...names) { names.forEach((n) => this.set.delete(n)); }
    toggle(name, force) {
        const on = force === undefined ? !this.set.has(name) : Boolean(force);
        if (on) this.set.add(name); else this.set.delete(name);
        return on;
    }
    contains(name) { return this.set.has(name); }
}

class FakeElement {
    constructor(tag, id = '') {
        this.tagName = tag;
        this.id = id;
        this.classList = new FakeClassList();
        this.attributes = {};
        this.listeners = {};
        this.children = [];
        this.parentNode = null;
        this._text = '';
        this.textWrites = 0; // a live region may announce each write, so scenarios count them
        this.innerHTML = '';
        this.value = '';
        this.disabled = false;
        this.style = { setProperty() {} };
        this.scrollTop = 0;
        this.scrollHeight = 0;
        this.clientHeight = 0;
    }
    get className() { return [...this.classList.set].join(' '); }
    set className(value) { this.classList.set = new Set(String(value).split(/\s+/).filter(Boolean)); }
    get textContent() { return this._text; }
    set textContent(value) { this._text = String(value); this.textWrites += 1; }
    get firstElementChild() { return this.children[0] || null; }
    setAttribute(name, value) { this.attributes[name] = String(value); }
    getAttribute(name) { return name in this.attributes ? this.attributes[name] : null; }
    removeAttribute(name) { delete this.attributes[name]; }
    addEventListener(type, fn) { (this.listeners[type] ||= []).push(fn); }
    dispatch(type, extra = {}) {
        (this.listeners[type] || []).forEach((fn) => fn({ preventDefault() {}, target: this, ...extra }));
    }
    focus() {}
    appendChild(child) { child.parentNode = this; this.children.push(child); return child; }
    removeChild(child) {
        const idx = this.children.indexOf(child);
        if (idx >= 0) this.children.splice(idx, 1);
        child.parentNode = null;
        return child;
    }
    remove() { if (this.parentNode) this.parentNode.removeChild(this); }
    querySelectorAll() { return []; }
}

// options: path (the page's URL path; default the room's listener link); realPlayer (the real
// AdaptiveAudioPlayer instead of FakePlayer); prefs (the listener's saved preferences).
function createPage(options = {}) {
    const { path = `/listen/${ROOM}`, realPlayer = false, prefs = null } = options;
    const clock = createClock();
    const sockets = [];
    const players = [];
    const elements = new Map();
    const windowListeners = {};
    const documentListeners = {};

    class FakeWebSocket {
        constructor(url) {
            this.url = url;
            this.readyState = FakeWebSocket.CONNECTING;
            this.sent = [];
            this.closeCalls = [];
            this.answersPings = true;
            this.onopen = null;
            this.onmessage = null;
            this.onclose = null;
            this.onerror = null;
            sockets.push(this);
        }
        send(data) {
            if (this.readyState !== FakeWebSocket.OPEN) throw new Error('send() on a socket that is not open');
            this.sent.push(data);
            if (data === 'ping' && this.answersPings) clock.setTimeout(() => this.serverMessage('pong'), 50);
        }
        close(code) {
            this.closeCalls.push(code === undefined ? null : code);
            if (this.readyState < FakeWebSocket.CLOSING) this.readyState = FakeWebSocket.CLOSING;
        }
        // The server side of the socket.
        serverOpen() {
            this.readyState = FakeWebSocket.OPEN;
            if (this.onopen) this.onopen({});
        }
        serverMessage(data) {
            if (this.onmessage) this.onmessage({ data: typeof data === 'string' ? data : JSON.stringify(data) });
        }
        serverClose(code) {
            this.readyState = FakeWebSocket.CLOSED;
            if (this.onclose) this.onclose({ code, reason: '' });
        }
    }
    FakeWebSocket.CONNECTING = 0;
    FakeWebSocket.OPEN = 1;
    FakeWebSocket.CLOSING = 2;
    FakeWebSocket.CLOSED = 3;

    // Stands in for AudioUtils.AdaptiveAudioPlayer: keeps queued items in order; startNext() plays
    // the head the way the real player does (onItemStart), stop() empties everything.
    class FakePlayer {
        constructor(opts) {
            this.opts = opts;
            this.queue = [];
            this.playing = null;
            this.stopCalls = 0;
            this.breakCalls = 0;
            this.targetDelays = [];
            players.push(this);
        }
        breakContinuity() { this.breakCalls++; }
        enqueue(audioPayload, meta) {
            this.queue.push({ audioPayload, ...meta });
            if (this.opts.onQueueChange) this.opts.onQueueChange(this.queue.length);
        }
        getQueueCount() { return this.queue.length; }
        drainQueue() { return this.queue.splice(0); }
        stop() { this.stopCalls++; this.queue = []; this.playing = null; }
        setVolume() {}
        setTargetDelaySec(sec) { this.targetDelays.push(sec); }
        async unlock() { return true; }
        jumpToLive() { return []; }
        getLagReport() { return { behindSec: 0, queuedSec: 0, dropped: 0 }; }
        startNext() {
            this.playing = this.queue.shift();
            this.opts.onItemStart(this.playing);
            return this.playing;
        }
    }

    // With `defer` set, a request is answered only when the scenario calls answerPending(): a
    // phone's wake lock can take longer than the server's accept-then-close.
    const wakeLock = {
        sentinels: [],
        requests: 0,
        defer: false,
        pending: [],
        request() {
            wakeLock.requests += 1;
            const grant = () => {
                const sentinel = {
                    released: false,
                    listeners: [],
                    addEventListener(type, fn) { if (type === 'release') this.listeners.push(fn); },
                    release() {
                        if (!this.released) {
                            this.released = true;
                            this.listeners.forEach((fn) => fn());
                        }
                        return Promise.resolve();
                    },
                };
                wakeLock.sentinels.push(sentinel);
                return sentinel;
            };
            if (!wakeLock.defer) return Promise.resolve(grant());
            return new Promise((resolve) => wakeLock.pending.push(() => resolve(grant())));
        },
        answerPending() { wakeLock.pending.splice(0).forEach((answer) => answer()); },
        held() { return wakeLock.sentinels.filter((s) => !s.released).length; },
    };
    const problems = []; // console errors/warnings from the page
    const record = (level) => (...args) => problems.push(`console.${level}: ${args.map(String).join(' ')}`);
    const infos = []; // console.info lines (not problems; scenarios may check them)

    const storage = new Map();
    if (prefs) storage.set('rt_listener_prefs', JSON.stringify(prefs));
    const sandbox = {
        console: {
            log() {}, debug() {}, info: (...args) => infos.push(args.map(String).join(' ')),
            warn: record('warn'), error: record('error'),
        },
        URLSearchParams,
        TextDecoder,
        Blob,
        __now: clock.now,
        setTimeout: clock.setTimeout,
        clearTimeout: clock.clear,
        setInterval: clock.setInterval,
        clearInterval: clock.clear,
        WebSocket: FakeWebSocket,
        MediaMetadata: class { constructor(meta) { Object.assign(this, meta); } },
        location: { pathname: path, search: '', protocol: 'http:', host: '127.0.0.1:9', href: '' },
        matchMedia: () => ({ matches: false }),
        addEventListener(type, fn) { (windowListeners[type] ||= []).push(fn); },
        localStorage: {
            getItem: (k) => (storage.has(k) ? storage.get(k) : null),
            setItem: (k, v) => { storage.set(k, String(v)); },
        },
        navigator: {
            onLine: true,
            wakeLock,
            mediaSession: { metadata: null, setActionHandler() {} },
        },
        document: {
            visibilityState: 'visible',
            title: '',
            getElementById(id) {
                if (!elements.has(id)) elements.set(id, new FakeElement('div', id));
                return elements.get(id);
            },
            createElement: (tag) => new FakeElement(tag),
            addEventListener(type, fn) { (documentListeners[type] ||= []).push(fn); },
        },
        AudioUtils: {
            AdaptiveAudioPlayer: FakePlayer,
            computeTargetDelaySec: () => 18,
            nowMs: clock.now,
            sanitizeSessionCode: (raw) => String(raw || '').replace(/\D/g, '').slice(0, 6),
            formatSessionCode: (code) => `${String(code).slice(0, 3)} ${String(code).slice(3)}`,
        },
    };
    // The real player: its item starts and ends are logged by the item's `original` (the scenarios'
    // and the replay's item id).
    let audio = null;
    const itemLog = [];
    if (realPlayer) {
        audio = installAudio(sandbox, { now: clock.now, setTimeout: clock.setTimeout, clear: clock.clear });
        delete sandbox.AudioUtils;
        elements.set('audioPlayer', audio.createAudioElement());
        sandbox.document.createElement = (tag) => (tag === 'audio' ? audio.createAudioElement() : new FakeElement(tag));
    }
    sandbox.window = sandbox;
    vm.createContext(sandbox);
    vm.runInContext('Date.now = () => __now();', sandbox);
    if (realPlayer) {
        const audioUtilsPath = nodePath.join(nodePath.dirname(listenerPath), 'audio-utils.js');
        vm.runInContext(fs.readFileSync(audioUtilsPath, 'utf8'), sandbox, { filename: audioUtilsPath });
        const RealPlayer = sandbox.AudioUtils.AdaptiveAudioPlayer;
        const log = (event, item, extra) => itemLog.push({
            event, id: item ? item.original : null, at: clock.now(), silent: Boolean(item && item.silent),
            dropped: Boolean(extra && extra.dropped),
        });
        sandbox.AudioUtils.AdaptiveAudioPlayer = class extends RealPlayer {
            constructor(opts) {
                super({
                    ...opts,
                    onItemStart: (item) => { log('start', item); if (opts.onItemStart) opts.onItemStart(item); },
                    onItemEnd: (item, extra) => { log('end', item, extra); if (opts.onItemEnd) opts.onItemEnd(item, extra); },
                });
                players.push(this);
            }
        };
    }
    vm.runInContext(fs.readFileSync(listenerPath, 'utf8'), sandbox, { filename: listenerPath });
    (documentListeners.DOMContentLoaded || []).forEach((fn) => fn({}));

    const el = (id) => sandbox.document.getElementById(id);
    const page = {
        clock,
        sockets,
        wakeLock,
        problems,
        infos,
        audio,
        itemLog,
        // When each item started (ms on the page clock), by id
        startOf: (id) => { const e = itemLog.find((x) => x.event === 'start' && x.id === id); return e ? e.at : null; },
        endOf: (id) => { const e = itemLog.find((x) => x.event === 'end' && x.id === id && !x.dropped); return e ? e.at : null; },
        get sandbox() { return sandbox; },
        navigator: sandbox.navigator,
        location: sandbox.location,
        el,
        get player() { return players[0]; },
        get socket() { return sockets[sockets.length - 1] || null; },
        status: () => el('statusText').textContent,
        queueTexts: () => players[0].queue.map((item) => item.text),
        fireWindow: (type) => (windowListeners[type] || []).forEach((fn) => fn({})),
        // Like a browser, a hidden page loses its wake lock.
        async setVisibility(state) {
            sandbox.document.visibilityState = state;
            if (state === 'hidden') wakeLock.sentinels.forEach((s) => s.release());
            (documentListeners.visibilitychange || []).forEach((fn) => fn({}));
            await flush();
        },
        // What a sighted user sees in the banners, and what a screen reader is told (the
        // always-rendered live regions of listener.html).
        info: () => (el('infoMessage').classList.contains('show') ? el('infoMessage').textContent : ''),
        error: () => (el('errorMessage').classList.contains('show') ? el('errorText').textContent : ''),
        notice: () => (el('serviceNotice').classList.contains('show') ? el('serviceNotice').textContent : ''),
        joinError: () => (el('joinError').classList.contains('show') ? el('joinError').textContent : ''),
        sr: () => ({ notice: el('srNotice').textContent, info: el('srInfo').textContent, error: el('srError').textContent }),
    };
    pages.push(page);
    return page;
}

const failures = [];
function check(condition, message) {
    if (!condition) failures.push(message);
}
function same(actual, expected, message) {
    const a = JSON.stringify(actual);
    const e = JSON.stringify(expected);
    check(a === e, `${message}: expected ${e}, got ${a}`);
}

function sessionInfo() {
    return {
        type: 'session_info',
        session: {
            id: ROOM, name: 'Lecture', source_lang_name: 'Turkish', target_lang_name: 'English',
            is_live: true, target_delay_s: 18,
        },
    };
}

const PAUSED = 'The speaker has paused or ended the session.';
// server.py AUTO_PAUSED_LISTENER_STATUS and BROADCAST_ENDED_LISTENER_STATUS (fix 23)
const AUTO_PAUSED = 'Host paused — waiting';
const ENDED = 'The broadcast has ended.';
const RETRY_2S = 'Connection dropped. Reconnecting in 2s...';
const OFFLINE = 'Offline — waiting for network';

function audio(text) {
    return {
        type: 'audio', data: 'QUJD', text, original: `src ${text}`, speaker_name: 'Speaker',
        ends_sentence: true, spoken_age_ms: 1500,
    };
}

// Joins a live room, unlocks audio, receives three sentences and starts playing the first.
async function joinAndBuffer(page) {
    const ws = page.sockets[0];
    ws.serverOpen();
    ws.serverMessage(sessionInfo());
    await flush();
    page.el('audioUnlockBtn').dispatch('click');
    await flush();
    ['One.', 'Two.', 'Three.'].forEach((text) => ws.serverMessage(audio(text)));
    page.player.startNext();
    await flush();
    same(page.queueTexts(), ['Two.', 'Three.'], 'setup: queued sentences');
    same(page.status(), 'Live', 'setup: status');
    same(page.wakeLock.sentinels.length, 1, 'setup: wake lock requests');
    return ws;
}

// Buffered audio, its captions and the wake lock survive the close; nothing was stopped.
function expectPlaybackKept(page, label) {
    same(page.player.stopCalls, 0, `${label}: player.stop() calls`);
    same(page.queueTexts(), ['Two.', 'Three.'], `${label}: queued sentences`);
    same(page.el('teleprompterText').textContent, 'One.', `${label}: caption on stage`);
    const entries = page.el('transcriptFeed').children;
    same(entries.length, 1, `${label}: transcript entries`);
    check(entries[0] && entries[0].classList.contains('is-playing'), `${label}: playing entry lost its highlight`);
    check(!page.el('audioPlayingChip').classList.contains('hidden'), `${label}: playing chip hidden`);
    check(page.wakeLock.sentinels[0] && !page.wakeLock.sentinels[0].released, `${label}: wake lock released`);
}

// A reconnect's messages (open, session_info, live status, service notice) leave the player alone,
// and new audio queues behind what was already buffered.
async function expectCleanReconnect(page, ws, label) {
    ws.serverOpen();
    ws.serverMessage(sessionInfo());
    ws.serverMessage({ type: 'status', is_live: true });
    ws.serverMessage({ type: 'service_status', stage: 'voice', ok: false });
    await flush();
    expectPlaybackKept(page, `${label} after reconnect`);
    same(page.status(), 'Live', `${label}: status after reconnect`);
    same(page.wakeLock.sentinels.length, 1, `${label}: wake lock requests after reconnect`);
    ws.serverMessage(audio('Four.'));
    same(page.queueTexts(), ['Two.', 'Three.', 'Four.'], `${label}: queue after new audio`);
}

const scenarios = {
    async transient_1006() { await transientClose(1006, 2000); },
    async transient_1013() { await transientClose(1013, 2000); },
    async transient_4029() { await transientClose(4029, 15000); },

    async transient_offline() {
        const page = createPage();
        await joinAndBuffer(page);
        page.navigator.onLine = false;
        page.sockets[0].serverClose(1006);
        await flush();
        expectPlaybackKept(page, 'offline close');
        await page.clock.advance(120000);
        same(page.sockets.length, 1, 'offline: sockets before the network returns');
        page.navigator.onLine = true;
        page.fireWindow('online');
        same(page.sockets.length, 2, 'offline: sockets after the online event');
        await expectCleanReconnect(page, page.sockets[1], 'offline');
    },

    async terminal_4004() { await terminalClose(4004, 'Room not found'); },
    async terminal_4000() { await terminalClose(4000, 'Invalid code'); },
    async terminal_4403() { await terminalClose(4403, 'Connection refused'); },

    async paused_keeps_buffered_audio() {
        const page = createPage();
        const ws = await joinAndBuffer(page);
        ws.serverMessage({ type: 'status', is_live: false, message: PAUSED });
        await flush();
        same(page.player.stopCalls, 0, 'paused: player.stop() calls');
        same(page.queueTexts(), ['Two.', 'Three.'], 'paused: queued sentences');
        same(page.status(), PAUSED, 'paused: status');
    },

    async leave_stops_everything() {
        const page = createPage();
        const ws = await joinAndBuffer(page);
        page.el('changeCodeBtn').dispatch('click');
        await flush();
        same(page.player.stopCalls, 1, 'leave: player.stop() calls');
        same(ws.closeCalls.length, 1, 'leave: socket close() calls');
        check(page.wakeLock.sentinels[0].released, 'leave: wake lock not released');
        same(page.clock.pending(), 0, 'leave: timers left running (heartbeat/watchdog/reconnect)');
        ws.serverClose(1005);
        await page.clock.advance(180000);
        same(page.sockets.length, 1, 'leave: sockets after the late close');
    },

    // An old socket's late events after it was replaced change nothing.
    async stale_socket_ignored() {
        const page = createPage();
        await joinAndBuffer(page);
        page.sockets[0].serverClose(1006);
        await page.clock.advance(2000);
        same(page.sockets.length, 2, 'stale: sockets after the first reconnect');
        // The network comes back while the reconnect is still connecting: it is replaced.
        page.fireWindow('online');
        same(page.sockets.length, 3, 'stale: sockets after the online event');
        same(page.sockets[1].closeCalls.length, 1, 'stale: replaced socket close() calls');
        await expectCleanReconnect(page, page.sockets[2], 'stale');
        const before = page.queueTexts();
        page.sockets[1].serverOpen();
        page.sockets[1].serverMessage(audio('Stale.'));
        page.sockets[1].serverClose(4004);
        page.sockets[0].serverClose(1006);
        await flush();
        same(page.queueTexts(), before, 'stale: queue after old sockets spoke');
        same(page.player.stopCalls, 0, 'stale: player.stop() calls');
        same(page.status(), 'Live', 'stale: status');
        check(!page.wakeLock.sentinels[0].released, 'stale: wake lock released');
        await page.clock.advance(180000);
        same(page.sockets.length, 3, 'stale: sockets after waiting (no extra reconnect)');
        same(page.sockets[2].closeCalls.length, 0, 'stale: current socket close() calls');
    },

    async watchdog_fires_on_silence() {
        const page = createPage();
        const ws = await joinAndBuffer(page);
        ws.answersPings = false; // half-dead: pings go out, nothing comes back
        await page.clock.advance(55000);
        same(ws.closeCalls.length, 0, 'watchdog: closed before 60 s of silence');
        same(page.status(), 'Live', 'watchdog: status at 55 s');
        await page.clock.advance(5000);
        same(ws.closeCalls.length, 1, 'watchdog: socket close() calls at 60 s');
        same(page.status(), 'Disconnected', 'watchdog: status after firing');
        expectPlaybackKept(page, 'watchdog');
        // The dead socket's close arrives while the reconnect is pending: it must not count as a
        // second drop (which would push the retry out to 4 s).
        await page.clock.advance(500);
        ws.serverClose(1006);
        await page.clock.advance(1500);
        same(page.sockets.length, 2, 'watchdog: sockets after the reconnect delay');
        await expectCleanReconnect(page, page.sockets[1], 'watchdog');
        await page.clock.advance(180000);
        same(page.sockets.length, 2, 'watchdog: sockets after waiting');
        same(page.player.stopCalls, 0, 'watchdog: player.stop() calls after the late close');
    },

    async watchdog_quiet_with_pongs() {
        const page = createPage();
        const ws = await joinAndBuffer(page);
        await page.clock.advance(600000); // ten silent minutes; every ping gets its pong
        same(ws.closeCalls.length, 0, 'pongs: socket close() calls');
        same(page.sockets.length, 1, 'pongs: sockets');
        same(ws.sent.filter((m) => m === 'ping').length, 24, 'pongs: pings sent in 10 minutes');
        same(page.status(), 'Live', 'pongs: status');
    },

    async watchdog_catches_hung_connect() {
        const page = createPage();
        await page.clock.advance(59000);
        same(page.sockets[0].closeCalls.length, 0, 'hung connect: closed too early');
        await page.clock.advance(1000);
        same(page.sockets[0].closeCalls.length, 1, 'hung connect: close() calls at 60 s');
        await page.clock.advance(2000);
        same(page.sockets.length, 2, 'hung connect: sockets after the reconnect delay');
    },
    // Review round 7 L1 and L3: the server accepts the socket, then refuses the listener at once
    // (4004 room not found, 4000 invalid code, 4403 origin refused), here before the wake lock has
    // answered. The lock is let go as soon as it arrives. The close is final: no retry, and neither
    // the network coming back nor the page becoming visible opens a socket; only Retry does.
    async refused_4004_late_wake_lock() {
        await acceptThenRefuse(4004, 'Room not found', 'No active session found for code 123 456');
    },
    async refused_4000_late_wake_lock() {
        await acceptThenRefuse(4000, 'Invalid code', 'This room link is not valid');
    },
    async refused_4403_late_wake_lock() {
        await acceptThenRefuse(4403, 'Connection refused', 'does not accept connections from this page\'s address');
    },

    // Review round 7 L3: the server accepts every socket before refusing one, so only session_info
    // starts the backoff over. Accept-then-close used to be retried every 2 s forever.
    async accept_then_close_backs_off() {
        const page = createPage();
        const delays = [];
        for (let i = 0; i < 6; i++) {
            const ws = page.socket;
            ws.serverOpen();
            ws.serverClose(1011);
            await flush();
            const closedAt = page.clock.now();
            while (page.socket === ws && page.clock.now() - closedAt < 60000) await page.clock.advance(100);
            delays.push(page.clock.now() - closedAt);
        }
        same(delays, [2000, 4000, 8000, 15000, 15000, 15000], 'accept-then-close: wait before each retry');
        same(page.status(), 'Reconnecting (6)...', 'accept-then-close: status');
        // A join that succeeds starts the backoff over.
        const ws = page.socket;
        ws.serverOpen();
        ws.serverMessage(sessionInfo());
        await flush();
        same(page.status(), 'Live', 'joined: status');
        ws.serverClose(1006);
        await flush();
        same(page.info(), RETRY_2S, 'joined: the next drop is retried after 2 s');
        await page.clock.advance(2000);
        same(page.sockets.length, 8, 'joined: sockets after the 2 s retry');
    },

    // Review round 7 L1: one wake lock request at a time. An answer that comes late is kept while the
    // listener is still in the room (across a retried close, like the buffered audio), not after leaving.
    async late_wake_lock() {
        const page = createPage();
        page.wakeLock.defer = true;
        const ws = page.sockets[0];
        ws.serverOpen();
        ws.serverMessage(sessionInfo());
        await page.setVisibility('visible'); // back on the page while the request is pending
        same(page.wakeLock.requests, 1, 'one request while one is pending');
        ws.serverClose(1006); // a retried close before the answer
        await flush();
        page.wakeLock.answerPending();
        await flush();
        same(page.wakeLock.held(), 1, 'a late lock is kept across a retried close');
        await page.clock.advance(2000);
        page.socket.serverOpen();
        page.socket.serverMessage(sessionInfo());
        await flush();
        same(page.wakeLock.requests, 1, 'the held lock is not requested again on the reconnect');
        same(page.wakeLock.held(), 1, 'one lock held after the reconnect');

        await page.setVisibility('hidden'); // the browser drops it
        await page.setVisibility('visible'); // asked for again, still pending when the listener leaves
        same(page.wakeLock.requests, 2, 'asked for again when the page is visible');
        page.el('changeCodeBtn').dispatch('click');
        await flush();
        page.wakeLock.answerPending();
        await flush();
        same(page.wakeLock.held(), 0, 'a lock that arrives after leaving is let go');
        same(page.clock.pending(), 0, 'left: timers left running');
    },

    // Review round 7 L3: an offline event while the socket was still open put "Offline" on the pill,
    // and `online` never took it back. The socket often survives a short outage: nothing changes.
    async offline_event_with_a_healthy_socket() {
        const page = createPage();
        const ws = await joinAndBuffer(page);
        page.navigator.onLine = false;
        page.fireWindow('offline');
        await flush();
        same(page.status(), 'Live', 'offline event: status while the socket is open');
        page.navigator.onLine = true;
        page.fireWindow('online');
        await page.clock.advance(120000);
        same(page.status(), 'Live', 'online event: status');
        same(page.sockets.length, 1, 'online event: no new socket while one is open');
        same(ws.closeCalls.length, 0, 'online event: the open socket is kept');
        expectPlaybackKept(page, 'offline and online events');

        ws.serverMessage({ type: 'status', is_live: false, message: PAUSED });
        page.navigator.onLine = false;
        page.fireWindow('offline');
        page.navigator.onLine = true;
        page.fireWindow('online');
        await flush();
        same(page.status(), PAUSED, 'paused room: status after offline and online events');
        same(page.sockets.length, 1, 'paused room: sockets');
    },

    // The socket really closes while offline: the pill says so, nothing is retried until the network
    // is back, then `online` reconnects and the real status returns. Buffered audio stays.
    async offline_close_waits_for_online() {
        const page = createPage();
        const ws = await joinAndBuffer(page);
        page.navigator.onLine = false;
        page.fireWindow('offline');
        ws.serverClose(1006);
        await flush();
        same(page.status(), OFFLINE, 'offline close: status');
        check(page.error().includes('offline'), `offline close: error banner: ${page.error()}`);
        expectPlaybackKept(page, 'offline close');
        await page.clock.advance(120000);
        same(page.sockets.length, 1, 'offline close: no retry while offline');
        page.navigator.onLine = true;
        page.fireWindow('online');
        same(page.sockets.length, 2, 'online: reconnects at once');
        await expectCleanReconnect(page, page.sockets[1], 'online');
        same(page.error(), '', 'online: the offline error is gone');
    },

    // `offline` while a retry is waiting (the socket closed while the network still looked up): the
    // pill says so; the retry that then fails waits for `online`.
    async offline_event_while_reconnecting() {
        const page = createPage();
        const ws = await joinAndBuffer(page);
        ws.serverClose(1006);
        await flush();
        same(page.status(), 'Disconnected', 'closed: status');
        page.navigator.onLine = false;
        page.fireWindow('offline');
        same(page.status(), OFFLINE, 'offline event without a socket: status');
        await page.clock.advance(2000);
        same(page.sockets.length, 2, 'the waiting retry still runs');
        page.sockets[1].serverClose(1006); // no network
        await page.clock.advance(120000);
        same(page.sockets.length, 2, 'no more retries while offline');
        same(page.status(), OFFLINE, 'the failed retry: status');
        page.navigator.onLine = true;
        page.fireWindow('online');
        same(page.sockets.length, 3, 'online: reconnects at once');
        await expectCleanReconnect(page, page.sockets[2], 'online after a failed retry');
    },

    // visibilitychange: back on the page with an open socket, the wake lock the browser dropped is
    // taken again and no socket is opened; back while a retry waits, it reconnects at once.
    async visibility_change() {
        const page = createPage();
        const ws = await joinAndBuffer(page);
        await page.setVisibility('hidden');
        same(page.wakeLock.held(), 0, 'hidden: the browser dropped the wake lock');
        await page.setVisibility('visible');
        same(page.wakeLock.held(), 1, 'visible: the wake lock is taken again');
        same(page.sockets.length, 1, 'visible with an open socket: no new socket');
        same(ws.closeCalls.length, 0, 'visible with an open socket: it is kept');

        await page.setVisibility('hidden');
        ws.serverClose(1006);
        await flush();
        same(page.sockets.length, 1, 'closed while hidden: the retry waits');
        await page.setVisibility('visible');
        same(page.sockets.length, 2, 'visible again: reconnects at once');
        page.socket.serverOpen();
        page.socket.serverMessage(sessionInfo());
        await flush();
        same(page.status(), 'Live', 'visible again: status');
        same(page.queueTexts(), ['Two.', 'Three.'], 'visible again: buffered audio kept');
        same(page.wakeLock.held(), 1, 'visible again: wake lock held');
        await page.clock.advance(180000);
        same(page.sockets.length, 2, 'the earlier retry opened no second socket');
    },

    // Fix 24: a 4029 (room full, or a per-network limit) is retried on its own schedule (15, 30, 60 s).
    // `online` and `visibilitychange` used to reconnect at once, hammering a full room; they now leave
    // the wait alone. After a join, a normal drop is again reconnected at once by `online`.
    async busy_wait_is_respected() {
        const page = createPage();
        page.sockets[0].serverOpen();
        page.sockets[0].serverClose(4029);
        await flush();
        same(page.status(), 'Busy — retrying', 'busy: status');
        same(page.info(), 'Busy — retrying in 15 s...', 'busy: banner');
        await page.clock.advance(5000);
        page.fireWindow('online');
        await page.setVisibility('hidden');
        await page.setVisibility('visible');
        same(page.sockets.length, 1, 'busy: online and visibilitychange wait for the retry');
        await page.clock.advance(9999);
        same(page.sockets.length, 1, 'busy: no socket before 15 s');
        await page.clock.advance(1);
        same(page.sockets.length, 2, 'busy: retried at 15 s');

        page.sockets[1].serverOpen();
        page.sockets[1].serverClose(4029); // still full: the next wait is 30 s
        await flush();
        same(page.info(), 'Busy — retrying in 30 s...', 'busy again: banner');
        await page.clock.advance(20000);
        page.fireWindow('online');
        await page.setVisibility('visible');
        same(page.sockets.length, 2, 'busy again: the events wait');
        await page.clock.advance(10000);
        same(page.sockets.length, 3, 'busy again: retried at 30 s');

        page.socket.serverOpen();
        page.socket.serverMessage(sessionInfo());
        await flush();
        same(page.status(), 'Live', 'joined: status');
        page.socket.serverClose(1006);
        await flush();
        page.fireWindow('online');
        same(page.sockets.length, 4, 'joined, then dropped: online reconnects at once');

        // A connect of the listener's own (Retry) ends the wait: a drop after it is reconnected at once.
        page.socket.serverOpen();
        page.socket.serverClose(4029);
        await flush();
        page.el('retryBtn').dispatch('click');
        same(page.sockets.length, 5, 'busy, then Retry: a socket at once');
        page.socket.serverOpen();
        page.socket.serverClose(1006);
        await flush();
        page.fireWindow('online');
        same(page.sockets.length, 6, 'after Retry, dropped: online reconnects at once');
    },

    // Fix 24: the server accepts a socket before it refuses one, so "Connected — waiting for speaker"
    // flashed before "Room not found". The status says connecting until session_info.
    async status_waits_for_session_info() {
        const page = createPage();
        const written = [];
        const status = page.el('statusText');
        const setter = Object.getOwnPropertyDescriptor(Object.getPrototypeOf(status), 'textContent').set;
        Object.defineProperty(status, 'textContent', {
            get() { return this._text; },
            set(value) { written.push(String(value)); setter.call(this, value); },
        });
        page.sockets[0].serverOpen();
        await flush();
        same(page.status(), 'Connecting...', 'open: status');
        page.sockets[0].serverClose(4004);
        await flush();
        same(page.status(), 'Room not found', 'refused: status');
        same(written, ['Room not found'], 'refused: statuses shown after the page loaded');

        page.el('retryBtn').dispatch('click'); // a room that is there, but paused
        page.socket.serverOpen();
        await flush();
        same(page.status(), 'Connecting...', 'retry, open: status');
        page.socket.serverMessage({ ...sessionInfo(), session: { ...sessionInfo().session, is_live: false } });
        await flush();
        same(page.status(), 'Connected — waiting for speaker', 'joined a paused room: status');

        page.socket.serverClose(1006); // a reconnect keeps its own status until it joins
        await page.clock.advance(2000);
        page.socket.serverOpen();
        await flush();
        same(page.status(), 'Reconnecting (1)...', 'reconnect, open: status');
        page.socket.serverMessage(sessionInfo());
        await flush();
        same(page.status(), 'Live', 'reconnect, joined: status');
    },

    // Fix 24: audio blocked after clips were queued with their captions (shown when each plays): the
    // drain that keeps the last two clips used to drop those captions. They go to the transcript, in
    // order, ahead of the new clip's; nothing is shown twice.
    async locked_drain_keeps_captions() {
        const page = createPage();
        const ws = page.sockets[0];
        ws.serverOpen();
        ws.serverMessage(sessionInfo());
        page.el('audioUnlockBtn').dispatch('click');
        await flush();
        ['One.', 'Two.', 'Three.'].forEach((text) => ws.serverMessage(audio(text)));
        same(page.queueTexts(), ['One.', 'Two.', 'Three.'], 'unlocked: clips queued with their captions');
        page.player.opts.onAutoplayBlocked(); // the browser refused to play: audio is locked again
        ws.serverMessage(audio('Four.'));
        await flush();
        same(captionTexts(page), ['One.', 'Two.', 'Three.', 'Four.'], 'locked: every caption is in the transcript');
        same(page.el('teleprompterText').textContent, 'Four.', 'locked: the newest caption on stage');
        same(page.queueTexts(), ['', '', ''], 'locked: the last clips wait for unlock without captions');
        ['Five.', 'Six.'].forEach((text) => ws.serverMessage(audio(text)));
        await flush();
        same(captionTexts(page), ['One.', 'Two.', 'Three.', 'Four.', 'Five.', 'Six.'], 'locked: no caption twice');
        same(page.queueTexts(), ['', '', ''], 'locked: still the last three clips');
    },

    // Fix 16 drops a listener whose oldest frame waited too long, with 1013. As fix 7 intended, it
    // rejoins after 2 s with its buffered audio, captions and wake lock; and since the server
    // accepted it, a second drop is retried after 2 s again, not 4.
    async stale_listener_dropped_with_1013_twice() {
        const page = createPage();
        const ws = await joinAndBuffer(page);
        ws.serverClose(1013);
        await flush();
        expectPlaybackKept(page, 'first 1013 drop');
        same(page.info(), RETRY_2S, 'first 1013 drop: message');
        await page.clock.advance(2000);
        same(page.sockets.length, 2, 'first 1013 drop: rejoined after 2 s');
        await expectCleanReconnect(page, page.sockets[1], 'first 1013 drop');
        page.sockets[1].serverClose(1013);
        await flush();
        same(page.info(), RETRY_2S, 'second 1013 drop: message');
        await page.clock.advance(1999);
        same(page.sockets.length, 2, 'second 1013 drop: sockets before 2 s');
        await page.clock.advance(1);
        same(page.sockets.length, 3, 'second 1013 drop: rejoined after 2 s');
        page.sockets[2].serverOpen();
        page.sockets[2].serverMessage(sessionInfo());
        await flush();
        same(page.queueTexts(), ['Two.', 'Three.', 'Four.'], 'buffered audio kept across both drops');
        same(page.player.stopCalls, 0, 'player.stop() calls');
        same(page.wakeLock.held(), 1, 'wake lock held');
        same(page.status(), 'Live', 'status');
    },

    // Fix 14's "model" fault, like every other reason translation stops, reaches listeners as
    // server.py's one neutral notice: shown, told to screen readers politely, playback untouched.
    // It goes when the server reports translation works again, or with the room's next status.
    async translation_stopped_notice() {
        const texts = JSON.parse(serverTextsJson || '{}');
        check(texts.translation && texts.voice, 'the test passes server.py\'s LISTENER_FAULT_MESSAGES');
        const page = createPage();
        const ws = await joinAndBuffer(page);
        ws.serverMessage({ type: 'service_status', stage: 'translation', ok: false, message: texts.translation });
        await flush();
        same(page.notice(), texts.translation, 'translation stopped: notice');
        same(page.sr().notice, texts.translation, 'translation stopped: screen reader (polite region)');
        same(page.sr().error, '', 'translation stopped: not announced as an error');
        same(page.status(), 'Live', 'translation stopped: the room stays live');
        expectPlaybackKept(page, 'translation stopped');
        ws.serverMessage({ type: 'service_status', stage: 'voice', ok: false, message: texts.voice });
        same(page.notice(), `${texts.translation} · ${texts.voice}`, 'both stopped: notice');
        same(page.sr().notice, `${texts.translation} · ${texts.voice}`, 'both stopped: screen reader');
        ws.serverMessage({ type: 'service_status', stage: 'translation', ok: true });
        same(page.notice(), texts.voice, 'translation works again: notice');
        ws.serverMessage({ type: 'status', is_live: true });
        same(page.notice(), '', 'room status: notice cleared');
        same(page.sr().notice, '', 'room status: screen reader region cleared');
        // A notice without text gets the server's words.
        ws.serverMessage({ type: 'service_status', stage: 'translation', ok: false });
        same(page.notice(), texts.translation, 'listener.js default for translation matches server.py');
        ws.serverMessage({ type: 'service_status', stage: 'voice', ok: false });
        same(page.notice(), `${texts.translation} · ${texts.voice}`, 'listener.js default for voice matches server.py');
    },

    // Review round 7 L4: the banners are display:none until shown, so their text also goes to
    // always-rendered live regions: connection notices politely, errors assertively, each cleared
    // when its banner hides (so the next message is read again). The pill's "Live" is written once,
    // not again for every clip.
    async screen_reader_announcements() {
        const page = createPage();
        const ws = await joinAndBuffer(page);
        const writes = page.el('statusText').textWrites;
        ['Four.', 'Five.', 'Six.'].forEach((text) => ws.serverMessage(audio(text)));
        same(page.el('statusText').textWrites, writes, 'the pill is not written again for each clip');
        same(page.sr(), { notice: '', info: '', error: '' }, 'live: nothing to announce');
        ws.serverClose(1006);
        await flush();
        same(page.info(), RETRY_2S, 'drop: banner');
        same(page.sr(), { notice: '', info: RETRY_2S, error: '' }, 'drop: announced politely');
        await page.clock.advance(2000);
        page.socket.serverOpen();
        await flush();
        same(page.sr(), { notice: '', info: '', error: '' }, 'reconnected: cleared with the banner');
        page.socket.serverClose(4004);
        await flush();
        check(page.error() !== '', 'room gone: error banner shown');
        same(page.sr(), { notice: '', info: '', error: page.error() }, 'room gone: announced assertively');
        page.el('retryBtn').dispatch('click');
        await flush();
        same(page.sr(), { notice: '', info: '', error: '' }, 'Retry: cleared with the banner');
        page.socket.serverOpen();
        page.socket.serverClose(4004);
        await flush();
        same(page.sr().error, page.error(), 'refused again: announced again');
        page.el('changeCodeBtn').dispatch('click');
        await flush();
        same(page.sr(), { notice: '', info: '', error: '' }, 'left the room: cleared');
    },

    // The join form's errors reach screen readers too (it was a role="alert" hidden with display:none).
    async join_error_is_announced() {
        const page = createPage({ path: '/listen/12ab' });
        same(page.sockets.length, 0, 'an invalid code opens no socket');
        check(page.joinError().includes('6 digits'), `initial join error: ${page.joinError()}`);
        same(page.sr().error, page.joinError(), 'the initial join error is announced');
        page.el('joinCodeInput').value = '12';
        page.el('joinForm').dispatch('submit');
        check(page.joinError().startsWith('Enter the 6-digit room code'), `wrong code: ${page.joinError()}`);
        same(page.sr().error, page.joinError(), 'a wrong code is announced');
        page.el('joinCodeInput').value = '482 917';
        page.el('joinForm').dispatch('submit');
        same(page.joinError(), '', 'a valid code: no error');
        same(page.sr().error, '', 'a valid code: nothing announced');
        same(page.location.href, '/listen/482917', 'a valid code: joins the room');
    },

    // Each new socket tells the (kept) player that what it brings continues nothing from before.
    async new_socket_breaks_continuity() {
        const page = createPage();
        await joinAndBuffer(page);
        same(page.player.breakCalls, 1, 'first socket');
        page.sockets[0].serverClose(1006);
        await page.clock.advance(2000);
        same(page.player.breakCalls, 2, 'the reconnect\'s socket');
        same(page.player.stopCalls, 0, 'the player is kept');
    },

    // ---- The player timeline, with the real player (review round 7 T1-T3, round 5 #5) ----
    // Times are seconds after joining; D = 18 s, so an item spoken at s plays at s + 18 (its slot).

    // T1: a piece that ends mid-sentence, on time, with its continuation not here yet, starts late by
    // the part of its source span its audio doesn't fill (6 s of speech, 4 s of audio: 2 s), so it
    // ends where its continuation is due and that one follows without a mid-sentence pause.
    async end_align_mid_sentence_piece() {
        const page = createPage({ realPlayer: true });
        const ws = await joinLive(page);
        ws.serverMessage(clipFrame(page, { id: 'A', dur: 4, spokenAt: 0, ends: false, seq: 1, src: [0, 6] }));
        await at(page, 23);
        // The continuation arrives after A would have ended at its slot (18 + 4 = 22 s).
        ws.serverMessage(clipFrame(page, { id: 'B', dur: 3, spokenAt: 6, ends: true, seq: 2, src: [6, 9] }));
        await at(page, 40);
        near(startAt(page, 'A'), 20, 'A starts at its slot + the 2 s its audio is short');
        near(startAt(page, 'B'), 24, 'B starts as A ends (on its own slot): no mid-sentence pause');
        near(startAt(page, 'B'), endAt(page, 'A'), 'no gap between A and B');
    },

    // T1: no end-align when the continuation is already queued (the two play back to back anyway).
    async end_align_skipped_when_the_continuation_is_queued() {
        const page = createPage({ realPlayer: true });
        const ws = await joinLive(page);
        ws.serverMessage(clipFrame(page, { id: 'P', dur: 2, spokenAt: 0, ends: true, seq: 1 }));
        await at(page, 3);
        ws.serverMessage(clipFrame(page, { id: 'A', dur: 4, spokenAt: 3, ends: false, seq: 2, src: [3, 9] }));
        await at(page, 10);
        ws.serverMessage(clipFrame(page, { id: 'B', dur: 3, spokenAt: 9, ends: true, seq: 3, src: [9, 12] }));
        await at(page, 40);
        near(startAt(page, 'A'), 21, 'A (continuation queued when P ended) starts at its slot');
        near(startAt(page, 'B'), endAt(page, 'A'), 'B follows A');
    },

    // T1 must never delay a piece that is late: at or past its slot it plays at once. A clip whose
    // length couldn't be measured (decoding failed) is never end-aligned either.
    async end_align_never_delays_a_late_piece() {
        const page = createPage({ realPlayer: true });
        const ws = await joinLive(page);
        await at(page, 19);
        ws.serverMessage(clipFrame(page, { id: 'A', dur: 4, spokenAt: 0, ends: false, seq: 1, src: [0, 6] }));
        await at(page, 48.5); // A2's slot is 48 s: it arrives 0.5 s late, inside its 2 s shortfall
        ws.serverMessage(clipFrame(page, { id: 'A2', dur: 4, spokenAt: 30, ends: false, seq: 3, src: [30, 36] }));
        await at(page, 52);
        ws.serverMessage(clipFrame(page, { id: 'C', dur: 3, spokenAt: 50, ends: false, seq: 5, src: [50, 58], undecodable: true }));
        await at(page, 90);
        near(startAt(page, 'A'), 19, 'A, 1 s late, plays at once');
        near(startAt(page, 'A2'), 48.5, 'A2, 0.5 s late, plays at once');
        near(startAt(page, 'C'), 68, 'C (length unknown) plays at its slot');
    },

    // T2: a piece left its sentence open and its continuation never came (seq 2 is missing, e.g. a
    // dropped chunk): the next sentence waits for its slot. An older server (no seq) keeps the old
    // rule, and the real continuation (seq 2) still follows at once.
    async seq_missing_continuation_waits_for_its_slot() {
        const run = async (cSeq, withSeq) => {
            const page = createPage({ realPlayer: true });
            const ws = await joinLive(page);
            ws.serverMessage(clipFrame(page, { id: 'A', dur: 4, spokenAt: 0, ends: false, seq: withSeq ? 1 : undefined }));
            await at(page, 25); // A played 18-22 s
            ws.serverMessage(clipFrame(page, { id: 'C', dur: 3, spokenAt: 14, ends: true, seq: withSeq ? cSeq : undefined }));
            await at(page, 60);
            return startAt(page, 'C');
        };
        near(await run(3, true), 32, 'seq 3 after seq 1: C waits for its slot (14 + 18 s)');
        near(await run(2, true), 25, 'seq 2 after seq 1: the continuation plays at once');
        near(await run(null, false), 25, 'no seq (an older server): played at once, as before');
    },

    // T2: a reconnect (fix 7 keeps the player) clears the no-wait state: an item that comes on the
    // new socket waits for its slot even with the next seq. Without the reconnect it follows at once.
    async reconnect_clears_the_no_wait_state() {
        const run = async (reconnect) => {
            const page = createPage({ realPlayer: true });
            const ws = await joinLive(page);
            ws.serverMessage(clipFrame(page, { id: 'A', dur: 4, spokenAt: 0, ends: false, seq: 1 }));
            await at(page, 20); // A is playing (18-22 s)
            let socket = ws;
            if (reconnect) {
                ws.serverClose(1006);
                await at(page, 22.5); // retried after 2 s
                socket = page.socket;
                check(socket !== ws, 'reconnect: a new socket');
                socket.serverOpen();
                socket.serverMessage(sessionInfo());
                await flush();
            }
            await at(page, 23);
            socket.serverMessage(clipFrame(page, { id: 'B', dur: 3, spokenAt: 8, ends: true, seq: 2 }));
            await at(page, 60);
            near(endAt(page, 'A'), 22, `${reconnect ? 'reconnect' : 'same socket'}: A played to its end`);
            return startAt(page, 'B');
        };
        near(await run(false), 23, 'same socket: the continuation follows at once');
        near(await run(true), 26, 'after a reconnect: it waits for its slot (8 + 18 s)');
    },

    // T3: a captions-only item (voice failed: data null) takes its place in the queue as a silent
    // item: its caption shows at its slot, after the audio queued before it, never over a caption
    // still playing; it lasts about 2.5 words a second and the timeline continues after it.
    async captions_only_item_shows_at_its_slot() {
        const page = createPage({ realPlayer: true });
        const ws = await joinLive(page);
        ws.serverMessage(clipFrame(page, { id: 'A', dur: 4, spokenAt: 0, ends: true, seq: 1 }));
        ws.serverMessage(clipFrame(page, { id: 'B', dur: 4, spokenAt: 5, ends: true, seq: 2 }));
        await at(page, 12);
        ws.serverMessage(captionsOnlyFrame({ id: 'C', text: 'one two three four five six seven eight nine ten', spokenAt: 10, ends: true, seq: 3 }, page));
        ws.serverMessage(clipFrame(page, { id: 'D', dur: 2, spokenAt: 16, ends: true, seq: 4 }));
        await flush();
        same(captionTexts(page), [], 'nothing shown before A\'s slot (C used to show at once)');
        await at(page, 24);
        same(page.el('teleprompterText').textContent, 'B.', 'B on stage while it plays');
        await at(page, 27.9);
        same(page.el('teleprompterText').textContent, 'B.', 'still B just before C\'s slot');
        await at(page, 28);
        same(page.el('teleprompterText').textContent, 'one two three four five six seven eight nine ten', 'C at its slot');
        check(page.el('audioPlayingChip').classList.contains('hidden'), 'no "Speaking" chip during a captions-only item');
        await at(page, 40);
        near(startAt(page, 'C'), 28, 'C starts at its slot (10 + 18 s)');
        near(endAt(page, 'C'), 32, 'C lasts 10 words / 2.5 words a second');
        near(startAt(page, 'D'), 34, 'D at its own slot after C');
        same(captionTexts(page), ['A.', 'B.', 'one two three four five six seven eight nine ten', 'D.'], 'transcript order');
    },

    // T3: a captions-only continuation follows the open sentence like a clip would; the next sentence
    // then waits for its slot.
    async captions_only_continuation_follows_its_sentence() {
        const page = createPage({ realPlayer: true });
        const ws = await joinLive(page);
        ws.serverMessage(clipFrame(page, { id: 'A', dur: 4, spokenAt: 0, ends: false, seq: 1 }));
        ws.serverMessage(captionsOnlyFrame({ id: 'S', text: 'and then it ended', spokenAt: 5, ends: true, seq: 2 }, page));
        ws.serverMessage(clipFrame(page, { id: 'N', dur: 2, spokenAt: 9, ends: true, seq: 3 }));
        await at(page, 40);
        near(startAt(page, 'S'), endAt(page, 'A'), 'S follows A at once');
        near(endAt(page, 'S'), 22 + 1.6, 'S lasts 4 words / 2.5 a second');
        near(startAt(page, 'N'), 27, 'N waits for its slot');
    },

    // Captions only by choice: every caption shows as it arrives (unchanged), and turning it on shows
    // what was still queued, captions-only items included, before the player stops.
    async captions_only_mode_shows_captions_at_once() {
        const page = createPage({ realPlayer: true, prefs: { captionsOnly: true } });
        page.t0 = page.clock.now();
        const ws = page.sockets[0];
        ws.serverOpen();
        ws.serverMessage(sessionInfo());
        ws.serverMessage(clipFrame(page, { id: 'A', dur: 4, spokenAt: 0, ends: true, seq: 1 }));
        ws.serverMessage(captionsOnlyFrame({ id: 'B', text: 'bee', spokenAt: 1, ends: true, seq: 2 }, page));
        await flush();
        same(captionTexts(page), ['A.', 'bee'], 'captions only: shown at once, in order');

        const page2 = createPage({ realPlayer: true });
        const ws2 = await joinLive(page2);
        ws2.serverMessage(clipFrame(page2, { id: 'A', dur: 4, spokenAt: 0, ends: true, seq: 1 }));
        ws2.serverMessage(captionsOnlyFrame({ id: 'B', text: 'bee', spokenAt: 1, ends: true, seq: 2 }, page2));
        await at(page2, 19); // A playing, B queued
        page2.el('captionsOnlyBtn').dispatch('click');
        await flush();
        same(captionTexts(page2), ['A.', 'bee'], 'turned on: the queued captions-only item is shown');
        same(page2.player.getQueueCount(), 0, 'turned on: the player is stopped');
    },

    // A breath (250 ms) before a new sentence when running behind; none inside a sentence, and none
    // added when the next sentence's slot is later anyway.
    async breath_at_sentence_ends_only() {
        const page = createPage({ realPlayer: true });
        const ws = await joinLive(page);
        ws.serverMessage(clipFrame(page, { id: 'P1', dur: 6, spokenAt: 0, ends: true, seq: 1 }));
        ws.serverMessage(clipFrame(page, { id: 'P2', dur: 2, spokenAt: 1, ends: true, seq: 2 }));
        ws.serverMessage(clipFrame(page, { id: 'P3', dur: 2, spokenAt: 2, ends: false, seq: 3 }));
        ws.serverMessage(clipFrame(page, { id: 'P4', dur: 2, spokenAt: 3, ends: true, seq: 4 }));
        await at(page, 4);
        ws.serverMessage(clipFrame(page, { id: 'Q', dur: 2, spokenAt: 4, ends: true, seq: 5 }));
        await at(page, 60);
        ws.serverMessage(clipFrame(page, { id: 'R1', dur: 2, spokenAt: 42, ends: true, seq: 6 }));
        ws.serverMessage(clipFrame(page, { id: 'R2', dur: 2, spokenAt: 44.5, ends: true, seq: 7 }));
        ws.serverMessage(clipFrame(page, { id: 'R3', dur: 2, spokenAt: 46.6, ends: true, seq: 8 }));
        await at(page, 90);
        near(startAt(page, 'P2') - endAt(page, 'P1'), 0.25, 'behind: 250 ms between sentences');
        near(startAt(page, 'P3') - endAt(page, 'P2'), 0.25, 'behind: 250 ms before a sentence that continues in P4');
        near(startAt(page, 'P4') - endAt(page, 'P3'), 0, 'mid-sentence: no breath');
        near(startAt(page, 'Q') - endAt(page, 'P4'), 0.25, 'behind: 250 ms again after P4\'s sentence end');
        near(startAt(page, 'R1'), 60, 'on time: R1 at its slot');
        near(startAt(page, 'R2'), 62.5, 'on time: R2 at its slot, 0.5 s after R1 ended (nothing added)');
        near(startAt(page, 'R3'), 64.75, 'R3\'s slot (64.6 s) is 0.1 s after R2 ended: the breath makes it 0.25 s');
    },

    // ---- Catch-up, the queue's limits and the lag report (review round 7 T0, fix 21b) ----
    // The expected rates come from the player's named constants (AudioUtils.PLAYBACK_LIMITS), so the
    // owner can tune them without touching these checks.

    // A clip that arrives `behind` s past its slot, with nothing queued or playing, starts at once at the
    // catch-up rate: 1.0x on its slot, CATCHUP_MAX_RATE from CATCHUP_FULL_BEHIND_S, then the recovery ramp.
    // A captions-only item's timer runs at the same rate.
    async catch_up_rate_ramp() {
        const page = createPage({ realPlayer: true });
        const ws = await joinLive(page);
        const L = page.sandbox.AudioUtils.PLAYBACK_LIMITS;
        const behinds = [0, 1, 2, 5, L.RECOVERY_START_BEHIND_S,
            (L.RECOVERY_START_BEHIND_S + L.RECOVERY_FULL_BEHIND_S) / 2, L.RECOVERY_FULL_BEHIND_S, 120];
        let t = 30;
        for (const [i, behind] of behinds.entries()) {
            await at(page, t);
            ws.serverMessage(clipFrame(page, { id: `B${i}`, dur: 2, spokenAt: t - behind - 18, ends: true, seq: i + 1 }));
            await at(page, t + 10);
            t += 10;
        }
        behinds.forEach((behind, i) => {
            near(rateOf(page, `B${i}`), expectedRate(L, behind), `${behind} s behind`, 0.0005);
            near(endAt(page, `B${i}`) - startAt(page, `B${i}`), 2 / expectedRate(L, behind), `${behind} s behind: played 2 s of audio at that rate`, 0.002);
        });
        // The owner's choice, through the constants: 1.0 on time, halfway at half CATCHUP_FULL_BEHIND_S.
        near(rateOf(page, 'B0'), 1.0, 'on its slot: 1.0x');
        near(rateOf(page, 'B2'), L.CATCHUP_MAX_RATE, `${L.CATCHUP_FULL_BEHIND_S} s behind: the full catch-up rate`);
        near(rateOf(page, 'B7'), L.RECOVERY_MAX_RATE, 'far behind: the recovery maximum, never more');
        same(page.audio.plays.map((p) => p.rate).filter((r) => r < 1 || r > L.RECOVERY_MAX_RATE), [], 'rates outside 1.0..max');

        // Captions-only (silent) item 5 s behind: shown for its duration at the catch-up rate.
        await at(page, t);
        ws.serverMessage(captionsOnlyFrame({ id: 'S', text: 'one two three four five six seven eight nine ten', spokenAt: t - 5 - 18, ends: true, seq: 20 }, page));
        await at(page, t + 10);
        near(startAt(page, 'S'), t, 'the silent item starts at once');
        near(endAt(page, 'S') - startAt(page, 'S'), 4 / expectedRate(L, 5), 'its 4 s at the catch-up rate');

        // Directly, from far ahead of the slot to far behind it: never below 1.0, never above the
        // recovery maximum, never slower when further behind.
        const player = page.player;
        const now = page.clock.now();
        let prev = 0;
        for (let b = -60; b <= 600; b += 0.1) {
            const rate = player._computePlaybackRate({ localSpokenAtMs: now - (18 + b) * 1000, durationSec: 3, endsSentence: true });
            if (rate < 1 || rate > L.RECOVERY_MAX_RATE || rate < prev) {
                failures.push(`direct: ${b.toFixed(1)} s behind gives ${rate} (before: ${prev})`);
                break;
            }
            prev = rate;
        }
        check(L.CATCHUP_MAX_RATE >= 1 && L.RECOVERY_MAX_RATE >= L.CATCHUP_MAX_RATE, 'constants: 1 <= catch-up <= recovery');
        check(L.CATCHUP_FULL_BEHIND_S <= L.RECOVERY_START_BEHIND_S && L.RECOVERY_START_BEHIND_S < L.RECOVERY_FULL_BEHIND_S, 'constants: ramps in order');
    },

    // Fix 21's rules with the faster rate: an end-aligned piece starts after its slot on purpose, so it
    // plays at 1.0x and ends where its continuation is due (no mid-sentence gap); behind, the next
    // sentence still waits its 250 ms breath and then catches up.
    async end_align_and_breath_with_catch_up() {
        const page = createPage({ realPlayer: true });
        const ws = await joinLive(page);
        const L = page.sandbox.AudioUtils.PLAYBACK_LIMITS;
        ws.serverMessage(clipFrame(page, { id: 'A', dur: 4, spokenAt: 0, ends: false, seq: 1, src: [0, 6] }));
        await at(page, 23);
        // B's English (5 s) is longer than its speech (3 s): C, the next sentence, starts behind its slot.
        ws.serverMessage(clipFrame(page, { id: 'B', dur: 5, spokenAt: 6, ends: true, seq: 2, src: [6, 9] }));
        ws.serverMessage(clipFrame(page, { id: 'C', dur: 2, spokenAt: 9, ends: true, seq: 3, src: [9, 10.5] }));
        await at(page, 60);
        near(startAt(page, 'A'), 20, 'A end-aligned: its slot + the 2 s its audio is short');
        near(rateOf(page, 'A'), 1.0, 'A plays at 1.0x (its late start is deliberate)');
        near(startAt(page, 'B'), endAt(page, 'A'), 'B follows A with no gap');
        near(startAt(page, 'B'), 24, 'B on its slot');
        near(rateOf(page, 'B'), 1.0, 'B on its slot: 1.0x');
        near(startAt(page, 'C') - endAt(page, 'B'), 0.25, 'C, behind: the breath after B\'s sentence end');
        near(startAt(page, 'C'), 29.25, 'C after B (24 + 5 s) and the breath');
        near(rateOf(page, 'C'), expectedRate(L, 2.25), 'C, 2.25 s behind its slot (27 s): the catch-up rate', 0.0005);
        check(rateOf(page, 'C') > 1.0, 'C is sped up');

        // P is end-aligned (slot 68 s + 2 s) and its continuation Q arrives during that wait: P starts on its
        // planned start, so it is not behind and plays at 1.0x (not sped up for the deliberate 2 s); Q follows.
        ws.serverMessage(clipFrame(page, { id: 'P', dur: 4, spokenAt: 50, ends: false, seq: 4, src: [50, 56] }));
        await at(page, 69);
        ws.serverMessage(clipFrame(page, { id: 'Q', dur: 3, spokenAt: 56, ends: true, seq: 5, src: [56, 59] }));
        await at(page, 90);
        near(startAt(page, 'P'), 70, 'P end-aligned');
        near(rateOf(page, 'P'), 1.0, 'P, on its planned start with Q queued: 1.0x');
        near(startAt(page, 'Q'), endAt(page, 'P'), 'Q follows P with no gap');
        near(rateOf(page, 'Q'), 1.0, 'Q on its slot: 1.0x');
    },

    // No catch-up gap inside a sentence: a piece that leaves its sentence open is sped up only when its
    // continuation (the next seq, same connection) is already queued, so it plays right after it;
    // otherwise it plays at 1.0x even when behind. A piece that ends its sentence always catches up.
    // Each case: a 6 s clip on its slot plays first, so the pieces after it start 5.25 s behind
    // (its end, plus the 250 ms breath, is 5.25 s past their slots).
    async open_piece_catches_up_only_with_its_continuation_queued() {
        const page = createPage({ realPlayer: true });
        const ws = await joinLive(page);
        const L = page.sandbox.AudioUtils.PLAYBACK_LIMITS;
        const fast = expectedRate(L, 5.25);
        // The open piece, then its continuation (seq + 1 unless `skip`), sent 1 s after the 6 s clip starts.
        const pair = async (t, seq, { skip = false, reconnect = false, continuationLate = false } = {}) => {
            const s = t - 18; // speech time of the 6 s clip, on its slot at t
            await at(page, t);
            ws.serverMessage(clipFrame(page, { id: `X${seq}`, dur: 6, spokenAt: s, ends: true, seq }));
            await at(page, t + 1);
            ws.serverMessage(clipFrame(page, { id: `O${seq}`, dur: 2, spokenAt: s + 1, ends: false, seq: seq + 1 }));
            await flush();
            if (reconnect) page.player.breakContinuity();
            if (continuationLate) await at(page, t + 7);
            ws.serverMessage(clipFrame(page, { id: `E${seq}`, dur: 2, spokenAt: s + 3, ends: true, seq: seq + (skip ? 3 : 2) }));
            await at(page, t + 15);
        };
        await pair(30, 1);
        near(startAt(page, 'O1'), 36.25, 'open piece after the breath');
        near(rateOf(page, 'O1'), fast, 'its continuation is queued: the open piece catches up');
        near(startAt(page, 'E1'), endAt(page, 'O1'), 'the continuation follows with no gap');
        near(rateOf(page, 'E1'), expectedRate(L, endAt(page, 'O1') - 33), 'the sentence end catches up');

        await pair(50, 11, { continuationLate: true });
        near(rateOf(page, 'O11'), 1.0, 'continuation not here yet: the open piece plays at 1.0x');
        near(startAt(page, 'E11'), endAt(page, 'O11'), 'its continuation, arriving while it plays, follows with no gap');
        near(rateOf(page, 'E11'), fast, 'the sentence end, 5.25 s behind, catches up');

        await pair(70, 21, { skip: true });
        near(rateOf(page, 'O21'), 1.0, 'a skipped number: the queued piece is not its continuation, 1.0x');
        near(rateOf(page, 'E21'), fast, 'the sentence end catches up');

        await pair(90, 31, { reconnect: true });
        near(rateOf(page, 'O31'), 1.0, 'the next number from another connection is not its continuation, 1.0x');
        near(rateOf(page, 'E31'), fast, 'the sentence end catches up');

        same(page.audio.plays.map((p) => p.rate).filter((r) => r < 1 || r > L.RECOVERY_MAX_RATE), [], 'rates outside 1.0..max');
    },

    // The queue holds minutes of audio (MAX_QUEUED_AUDIO_S), not 24 clips: nothing is dropped under the
    // limit. Over it the oldest clip is dropped, its caption kept in the transcript, counted in the lag
    // report and logged once on the console.
    async queue_holds_minutes_of_audio() {
        const page = createPage({ realPlayer: true });
        const ws = await joinLive(page);
        const L = page.sandbox.AudioUtils.PLAYBACK_LIMITS;
        const dur = 2.9;
        const under = Math.floor(L.MAX_QUEUED_AUDIO_S / dur); // 62 clips: 179.8 s
        for (let i = 0; i < under; i++) {
            ws.serverMessage(clipFrame(page, { id: `C${i}`, dur, spokenAt: i * dur, ends: true, seq: i + 1 }));
        }
        await flush();
        same(page.player.getQueueCount(), under, `${under} clips (${(under * dur).toFixed(1)} s) all queued`);
        same(page.player.getLagReport().dropped, 0, 'none dropped under the limit');
        same(captionTexts(page), [], 'no caption shown yet');
        same(page.infos, [], 'nothing logged under the limit');

        for (let i = under; i < under + 2; i++) {
            ws.serverMessage(clipFrame(page, { id: `C${i}`, dur, spokenAt: i * dur, ends: true, seq: i + 1 }));
        }
        await flush();
        same(page.player.getQueueCount(), under, 'over the limit: the oldest dropped, one per new clip');
        same(page.player.getLagReport().dropped, 2, 'dropped count');
        same(captionTexts(page), ['C0.', 'C1.'], 'the dropped clips\' captions stay in the transcript');
        same(page.infos.length, 1, 'logged once on the console');
        check(/oldest clips are skipped/.test(page.infos[0] || ''), `console line: ${page.infos[0]}`);

        await at(page, 30); // the first lag report
        const lag = page.socket.sent.filter((m) => typeof m === 'string' && m.startsWith('{')).map((m) => JSON.parse(m));
        same(lag.map((m) => m.dropped), [2], 'the lag report counts them');
        same(page.startOf('C0'), null, 'C0 never played');
        near(startAt(page, 'C2'), 2 * dur + 18, 'playback goes on with the next clip, on its slot');

        // The memory bound: a player whose byte limit is far below its duration limit drops by bytes.
        const P = page.sandbox.AudioUtils.AdaptiveAudioPlayer;
        const ended = [];
        const small = new P({ primaryAudioEl: page.audio.createAudioElement(), maxQueuedBytes: 300,
            onItemEnd: (item, extra) => ended.push([item.original, extra.dropped]) });
        for (let i = 0; i < 12; i++) small.enqueue(page.audio.clipBase64({ id: `M${i}`, dur: 2 }), { original: `M${i}` });
        await flush();
        const bytes = small._queue.reduce((sum, it) => sum + it.bytes, 0);
        check(small._queue.every((it) => it.bytes > 0), 'every queued clip has a size');
        check(bytes <= 300, `bytes queued ${bytes} <= 300`);
        check(ended.length > 0 && ended.every(([, dropped]) => dropped), `dropped by the memory bound: ${JSON.stringify(ended)}`);
        same(small._queue.length + ended.length, 12, 'every clip queued or dropped');
        same(small.getLagReport().dropped, ended.length, 'counted');
    },

    // Every 30 s while audio plays the page reports {type: 'lag', behind_s, queued_s, dropped}: how far
    // past its slot the clip now playing started, the audio still queued (0.1 s), the clips dropped.
    // Not while audio is locked or in captions-only mode.
    async lag_report_every_30_s() {
        const page = createPage({ realPlayer: true });
        const ws = await joinLive(page);
        const lagSent = () => ws.sent.filter((m) => typeof m === 'string' && m.startsWith('{'))
            .map((m) => JSON.parse(m)).filter((m) => m.type === 'lag');
        await at(page, 28);
        // A starts at once, 3 s past its slot (catch-up 1.15x); B is queued behind it.
        ws.serverMessage(clipFrame(page, { id: 'A', dur: 6.3, spokenAt: 7, ends: true, seq: 1 }));
        ws.serverMessage(clipFrame(page, { id: 'B', dur: 4, spokenAt: 8, ends: true, seq: 2 }));
        await at(page, 29.9);
        same(lagSent(), [], 'nothing before 30 s');
        await at(page, 30);
        const L = page.sandbox.AudioUtils.PLAYBACK_LIMITS;
        const played = 2 * expectedRate(L, 3); // A's audio played by 30 s
        same(lagSent(), [{ type: 'lag', behind_s: 3, queued_s: Math.round((6.3 - played + 4) * 10) / 10, dropped: 0 }], 'the report at 30 s');
        await at(page, 59.9);
        same(lagSent().length, 1, 'one report until 60 s');
        await at(page, 60);
        same(lagSent().length, 2, 'the next at 60 s');
        same(lagSent()[1], { type: 'lag', behind_s: 0, queued_s: 0, dropped: 0 }, 'idle: nothing behind, nothing queued');

        page.el('captionsOnlyBtn').dispatch('click'); // captions only: no audio, no report
        await at(page, 125);
        same(lagSent().length, 2, 'none in captions-only mode');
        page.el('captionsOnlyBtn').dispatch('click');
        await flush();
        await at(page, 150);
        same(lagSent().length, 3, 'reports again with audio on');

        const locked = createPage({ realPlayer: true }); // audio never unlocked
        locked.sockets[0].serverOpen();
        locked.sockets[0].serverMessage(sessionInfo());
        await locked.clock.advance(65000);
        same(locked.sockets[0].sent.filter((m) => m !== 'ping'), [], 'no report before audio is unlocked');
    },

    // ---- Auto-pause and the broadcast's end (review fix 23) ----

    // The server's auto-pause: the existing waiting state, audio already here plays on, the socket and
    // the wake lock stay (pongs keep the watchdog quiet), and the live status brings "Live" back.
    async auto_paused_waits_then_goes_live() {
        const page = createPage();
        const ws = await joinAndBuffer(page);
        ws.serverMessage({ type: 'status', is_live: false, message: AUTO_PAUSED });
        await flush();
        same(page.status(), AUTO_PAUSED, 'paused: status');
        same(page.player.stopCalls, 0, 'paused: player.stop() calls');
        same(page.queueTexts(), ['Two.', 'Three.'], 'paused: queued sentences');
        check(page.el('audioPlayingChip').classList.contains('hidden'), 'paused: playing chip hidden');
        await page.clock.advance(20 * 60000);
        same(page.sockets.length, 1, 'paused: no reconnect in 20 minutes');
        same(page.wakeLock.held(), 1, 'paused: wake lock kept');
        ws.serverMessage({ type: 'status', is_live: true });
        await flush();
        same(page.status(), 'Live', 'resumed: status');
        same(page.info(), '', 'resumed: no banner');
    },

    // The broadcast reached its time limit: "Broadcast ended" (status and banner), the socket stays
    // open and nothing reconnects, audio already here plays out, the screen may sleep. A new broadcast
    // in the room goes live on the same socket and takes the wake lock again.
    async broadcast_ended_status() {
        const page = createPage();
        const ws = await joinAndBuffer(page);
        ws.serverMessage({ type: 'status', is_live: false, ended: true, message: ENDED });
        await flush();
        same(page.status(), 'Broadcast ended', 'ended: status');
        same(page.info(), ENDED, 'ended: banner');
        same(page.sr().info, ENDED, 'ended: told to screen readers');
        same(page.error(), '', 'ended: not an error');
        same(page.player.stopCalls, 0, 'ended: player.stop() calls');
        same(page.queueTexts(), ['Two.', 'Three.'], 'ended: queued audio plays out');
        same(page.wakeLock.held(), 0, 'ended: wake lock released');
        ws.serverMessage(audio('Late.')); // a translation still in flight at the end
        await flush();
        same(page.queueTexts(), ['Two.', 'Three.', 'Late.'], 'ended: a late clip still plays');
        same(page.status(), 'Broadcast ended', 'ended: a clip does not say "Live"');
        await page.setVisibility('hidden');
        await page.setVisibility('visible');
        same(page.wakeLock.held(), 0, 'ended: no wake lock on return to the page');
        await page.clock.advance(10 * 60000);
        same(page.sockets.length, 1, 'ended: no reconnect');
        same(page.status(), 'Broadcast ended', 'ended: status after 10 minutes');

        ws.serverMessage(sessionInfo());
        ws.serverMessage({ type: 'status', is_live: true });
        await flush();
        same(page.status(), 'Live', 'a new broadcast: status');
        same(page.info(), '', 'a new broadcast: no banner');
        same(page.wakeLock.held(), 1, 'a new broadcast: wake lock taken again');
    },

    // The room ended because its host has been gone for an hour: close 4410, final, no retry loop.
    async terminal_4410() {
        const page = await terminalClose(4410, 'Broadcast ended');
        same(page.info(), ENDED, 'close 4410: banner');
        same(page.sr().info, ENDED, 'close 4410: told to screen readers');
        same(page.error(), '', 'close 4410: not an error');
    },

    // Fixes 21/21b after a pause: the first item after Resume (the server skipped a seq) waits for its
    // own slot instead of playing as the paused sentence's continuation; lag reports go on while the
    // ended broadcast's socket is open and stop at its close, with no error.
    async resume_and_end_keep_the_player_and_lag_reports_clean() {
        const run = async (seqAfterResume) => {
            const page = createPage({ realPlayer: true });
            const ws = await joinLive(page);
            ws.serverMessage(clipFrame(page, { id: 'A', dur: 4, spokenAt: 0, ends: false, seq: 1 }));
            await at(page, 5);
            ws.serverMessage({ type: 'status', is_live: false, message: AUTO_PAUSED });
            await at(page, 30);
            ws.serverMessage({ type: 'status', is_live: true });
            await at(page, 45);
            ws.serverMessage(clipFrame(page, { id: 'B', dur: 3, spokenAt: 40, ends: true, seq: seqAfterResume }));
            await at(page, 70);
            near(startAt(page, 'A'), 18, 'A plays at its slot through the pause');
            return { page, ws, b: startAt(page, 'B') };
        };
        near((await run(2)).b, 45, 'without the skipped seq, B would play at once as A\'s continuation');
        const { page, ws } = await run(3);
        near(startAt(page, 'B'), 58, 'after Resume (seq skipped): B waits for its slot (40 + 18 s)');
        same(page.status(), 'Live', 'live after Resume');

        const lagSent = () => ws.sent.filter((m) => typeof m === 'string' && m.startsWith('{'))
            .map((m) => JSON.parse(m)).filter((m) => m.type === 'lag');
        ws.serverMessage({ type: 'status', is_live: false, ended: true, message: ENDED });
        const atEnd = lagSent().length;
        await at(page, 130);
        same(lagSent().length, atEnd + 2, 'lag reports go on while the socket is open');
        ws.serverClose(4410);
        await at(page, 300);
        same(lagSent().length, atEnd + 2, 'none after the close');
        same(page.status(), 'Broadcast ended', 'ended');
    },

    // The benchmark (tests/timeline_benchmark.py): plays each run's frames on the real page and
    // reports when each item started and ended, and the page's lag reports.
    async replay() {
        const runs = JSON.parse(fs.readFileSync(scenarioArg, 'utf8'));
        result = { target_delay_s: null, runs: [], lag_reports: [] };
        for (const run of runs) {
            const page = createPage({ realPlayer: true });
            const ws = page.sockets[0];
            ws.serverOpen();
            ws.serverMessage({ ...sessionInfo(), session: { ...sessionInfo().session, target_delay_s: run.target_delay_s } });
            await flush();
            page.el('audioUnlockBtn').dispatch('click');
            await flush();
            page.t0 = page.clock.now();
            result.target_delay_s = page.sandbox.AudioUtils.computeTargetDelaySec();
            const items = [...run.items].sort((a, b) => a.recv_s - b.recv_s);
            for (const item of items) {
                await at(page, item.recv_s);
                const spec = { id: String(item.id), dur: item.dur_s, spokenAt: item.spoken_s, ends: item.ends, seq: item.seq,
                               src: item.src ? item.src : undefined, text: item.text };
                ws.serverMessage(item.captions_only ? captionsOnlyFrame(spec, page) : clipFrame(page, spec));
            }
            const lastRecv = items.length ? items[items.length - 1].recv_s : 0;
            // Until the queue has played out (a player far behind holds minutes of audio).
            let end = lastRecv + 120;
            await at(page, end);
            while ((page.player.getQueueCount() > 0 || page.player._isPlaying) && end < lastRecv + 3600) {
                end += 60;
                await at(page, end);
            }
            const sent = page.socket ? page.socket.sent : [];
            result.lag_reports.push(sent.filter((m) => typeof m === 'string' && m.startsWith('{'))
                .map((m) => JSON.parse(m)).filter((m) => m.type === 'lag'));
            const rate = new Map(page.audio.plays.map((p) => [String(p.id), p.rate]));
            result.runs.push(items.map((item) => {
                const id = String(item.id);
                return { id: item.id, start_s: startAt(page, id), end_s: endAt(page, id), rate: rate.has(id) ? rate.get(id) : null };
            }));
            pages.splice(pages.indexOf(page), 1);
            page.problems.forEach((p) => failures.push(`page ${p}`));
        }
    },
};

// ---- helpers for the real-player scenarios ----

// Joins a live room and unlocks audio; the page's time 0 (`at`) is now.
async function joinLive(page) {
    const ws = page.sockets[0];
    ws.serverOpen();
    ws.serverMessage(sessionInfo());
    await flush();
    page.el('audioUnlockBtn').dispatch('click');
    await flush();
    page.t0 = page.clock.now();
    return ws;
}

// Moves the page's clock to `sec` seconds after joining. Frames sent before it are decoded first
// (a fake decode takes no time on the clock).
async function at(page, sec) {
    await flush();
    const target = page.t0 + Math.round(sec * 1000);
    if (target > page.clock.now()) await page.clock.advance(target - page.clock.now());
}

const secondsOf = (page, ms) => (ms === null ? null : (ms - page.t0) / 1000);
const startAt = (page, id) => secondsOf(page, page.startOf(id));
const endAt = (page, id) => secondsOf(page, page.endOf(id));
const rateOf = (page, id) => { const p = page.audio.plays.find((x) => String(x.id) === id); return p ? p.rate : null; };

// The catch-up rate the player should pick `behind` s past an item's slot (see audio-utils.js), rounded
// like the player's.
function expectedRate(L, behind) {
    let rate = 1.0;
    if (behind > 0) rate = 1 + (L.CATCHUP_MAX_RATE - 1) * Math.min(1, behind / L.CATCHUP_FULL_BEHIND_S);
    if (behind > L.RECOVERY_START_BEHIND_S) {
        rate = L.CATCHUP_MAX_RATE + (L.RECOVERY_MAX_RATE - L.CATCHUP_MAX_RATE)
            * Math.min(1, (behind - L.RECOVERY_START_BEHIND_S) / (L.RECOVERY_FULL_BEHIND_S - L.RECOVERY_START_BEHIND_S));
    }
    return Math.round(rate * 1000) / 1000;
}

function near(actual, expected, message, tolerance = 0.002) {
    check(typeof actual === 'number' && Math.abs(actual - expected) <= tolerance, `${message}: expected ${expected}, got ${actual}`);
}

function captionTexts(page) {
    return page.el('transcriptFeed').children.map((entry) => {
        const body = entry.children.find((c) => c.className.includes('transcript-translated-text'));
        return body ? body.textContent : '';
    });
}

// A server audio frame (JSON, base64 audio) for the real player: a clip of `dur` s whose speech began
// at `spokenAt` s (sent as its age now, like the server's spoken_age_ms), so its slot is spokenAt + 18 s.
function timing(page, { id, spokenAt, ends, seq, src }) {
    const frame = {
        original: id, speaker_name: 'Speaker', ends_sentence: ends,
        spoken_age_ms: Math.round(page.clock.now() - (page.t0 + spokenAt * 1000)),
    };
    if (seq !== undefined && seq !== null) frame.seq = seq;
    if (src) { frame.src_start_s = src[0]; frame.src_end_s = src[1]; }
    return frame;
}

function clipFrame(page, spec) {
    const clip = { id: spec.id, dur: spec.dur };
    if (spec.undecodable) clip.undecodable = true;
    return { type: 'audio', data: page.audio.clipBase64(clip), text: spec.text || `${spec.id}.`, ...timing(page, spec) };
}

function captionsOnlyFrame(spec, page) {
    return { type: 'audio', data: null, text: spec.text, ...timing(page, spec) };
}

async function acceptThenRefuse(code, statusText, errorPart) {
    const label = `refused ${code}`;
    const page = createPage();
    page.wakeLock.defer = true;
    const ws = page.sockets[0];
    ws.serverOpen(); // accepted...
    same(page.wakeLock.requests, 1, `${label}: wake lock asked for at open`);
    ws.serverClose(code); // ...and refused at once
    await flush();
    page.wakeLock.answerPending(); // the lock arrives after the close
    await flush();
    same(page.wakeLock.sentinels.length, 1, `${label}: wake locks granted`);
    same(page.wakeLock.held(), 0, `${label}: wake locks held`);
    same(page.status(), statusText, `${label}: status`);
    check(page.error().includes(errorPart), `${label}: error banner: ${page.error()}`);
    same(page.sr(), { notice: '', info: '', error: page.error() }, `${label}: screen reader`);
    same(page.clock.pending(), 0, `${label}: timers left running`);

    // Nothing reopens it by itself: time, the network going and coming back, the page hidden and shown.
    await page.clock.advance(180000);
    page.navigator.onLine = false;
    page.fireWindow('offline');
    page.navigator.onLine = true;
    page.fireWindow('online');
    await page.setVisibility('hidden');
    await page.setVisibility('visible');
    await page.clock.advance(180000);
    same(page.sockets.length, 1, `${label}: sockets after waiting and the events`);
    same(page.status(), statusText, `${label}: status after the events`);
    same(page.wakeLock.requests, 1, `${label}: wake lock requests after the events`);

    // The user can: Retry opens one socket, and a join that succeeds holds the lock again.
    page.el('retryBtn').dispatch('click');
    await flush();
    same(page.sockets.length, 2, `${label}: sockets after Retry`);
    same(page.error(), '', `${label}: error banner after Retry`);
    page.socket.serverOpen();
    page.socket.serverMessage(sessionInfo());
    page.wakeLock.answerPending();
    await flush();
    same(page.status(), 'Live', `${label}: status after Retry`);
    same(page.wakeLock.held(), 1, `${label}: wake lock held in the room`);
}

async function transientClose(code, delayMs) {
    const page = createPage();
    const ws = await joinAndBuffer(page);
    ws.serverClose(code);
    await flush();
    expectPlaybackKept(page, `close ${code}`);
    same(page.clock.pending(), 1, `close ${code}: timers pending (only the reconnect)`);
    await page.clock.advance(delayMs - 1);
    same(page.sockets.length, 1, `close ${code}: sockets before the retry delay`);
    expectPlaybackKept(page, `close ${code} while waiting`);
    await page.clock.advance(1);
    same(page.sockets.length, 2, `close ${code}: sockets after the retry delay`);
    same(page.sockets[1].url, page.sockets[0].url, `close ${code}: reconnect URL`);
    await expectCleanReconnect(page, page.sockets[1], `close ${code}`);
}

async function terminalClose(code, statusText) {
    const page = createPage();
    const ws = await joinAndBuffer(page);
    ws.serverClose(code);
    await flush();
    same(page.player.stopCalls, 1, `close ${code}: player.stop() calls`);
    same(page.queueTexts(), [], `close ${code}: queue`);
    check(page.wakeLock.sentinels[0].released, `close ${code}: wake lock not released`);
    check(page.el('audioPlayingChip').classList.contains('hidden'), `close ${code}: playing chip still shown`);
    same(page.status(), statusText, `close ${code}: status`);
    same(page.sr().error, page.error(), `close ${code}: error told to screen readers`);
    same(page.clock.pending(), 0, `close ${code}: timers left running (heartbeat/watchdog/reconnect)`);
    await page.clock.advance(180000);
    page.fireWindow('online');
    await page.setVisibility('visible');
    same(page.sockets.length, 1, `close ${code}: sockets after waiting, online and visibilitychange`);
    return page;
}

process.on('unhandledRejection', (err) => failures.push(`unhandled rejection: ${err && err.stack ? err.stack : err}`));
(async () => {
    const scenario = scenarios[scenarioName];
    if (!scenario) {
        failures.push(`unknown scenario ${scenarioName}`);
    } else {
        try {
            await scenario();
        } catch (err) {
            failures.push(`threw: ${err && err.stack ? err.stack : err}`);
        }
    }
    pages.forEach((page) => page.problems.forEach((p) => failures.push(`page ${p}`)));
    process.stdout.write(JSON.stringify(result === null ? { failures } : { failures, result }));
})();
