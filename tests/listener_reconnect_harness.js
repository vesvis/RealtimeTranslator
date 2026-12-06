'use strict';
// Drives static/js/listener.js in a Node vm with a fake DOM, WebSocket, audio player, wake lock
// and clock (no network, no audio). Run by tests/test_listener_reconnect.py.
//
// Usage: node listener_reconnect_harness.js <path to listener.js> <scenario>
// Prints {"failures": [...]} as JSON; an empty list means the scenario passed.

const fs = require('node:fs');
const vm = require('node:vm');

const [listenerPath, scenarioName] = process.argv.slice(2);
const ROOM = '123456';
const START_MS = 1700000000000;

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
        this.textContent = '';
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

function createPage() {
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
            this.targetDelays = [];
            players.push(this);
        }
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
        startNext() {
            this.playing = this.queue.shift();
            this.opts.onItemStart(this.playing);
            return this.playing;
        }
    }

    const wakeLock = {
        sentinels: [],
        async request() {
            const sentinel = {
                released: false,
                listeners: [],
                addEventListener(type, fn) { if (type === 'release') this.listeners.push(fn); },
                release() {
                    this.released = true;
                    this.listeners.forEach((fn) => fn());
                    return Promise.resolve();
                },
            };
            this.sentinels.push(sentinel);
            return sentinel;
        },
    };

    const storage = new Map();
    const sandbox = {
        console,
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
        location: { pathname: `/listen/${ROOM}`, search: '', protocol: 'http:', host: '127.0.0.1:9' },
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
    sandbox.window = sandbox;
    vm.createContext(sandbox);
    vm.runInContext('Date.now = () => __now();', sandbox);
    vm.runInContext(fs.readFileSync(listenerPath, 'utf8'), sandbox, { filename: listenerPath });
    (documentListeners.DOMContentLoaded || []).forEach((fn) => fn({}));

    const el = (id) => sandbox.document.getElementById(id);
    return {
        clock,
        sockets,
        wakeLock,
        navigator: sandbox.navigator,
        el,
        get player() { return players[0]; },
        status: () => el('statusText').textContent,
        queueTexts: () => players[0].queue.map((item) => item.text),
        fireWindow: (type) => (windowListeners[type] || []).forEach((fn) => fn({})),
    };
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

    async paused_keeps_buffered_audio() {
        const page = createPage();
        const ws = await joinAndBuffer(page);
        ws.serverMessage({ type: 'status', is_live: false, message: 'The speaker has paused or ended the session.' });
        await flush();
        same(page.player.stopCalls, 0, 'paused: player.stop() calls');
        same(page.queueTexts(), ['Two.', 'Three.'], 'paused: queued sentences');
        same(page.status(), 'The speaker has paused or ended the session.', 'paused: status');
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
};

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
    same(page.clock.pending(), 0, `close ${code}: timers left running (heartbeat/watchdog/reconnect)`);
    await page.clock.advance(180000);
    same(page.sockets.length, 1, `close ${code}: sockets after waiting`);
}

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
    process.stdout.write(JSON.stringify({ failures }));
})();
