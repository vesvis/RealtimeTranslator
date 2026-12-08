'use strict';
// A fake browser for static/js/host-page.js, the host page's module: a fake DOM, WebSocket,
// MediaRecorder, microphone, wake lock, fetch, storage, sign-in and clock (no network, no audio).
// The page's module runs unchanged, as an ES module in a Node vm (node --experimental-vm-modules);
// its one import, /static/js/auth.js, is a fake sign-in. static/js/audio-utils.js is the real file.
// Used by tests/host_transcript_harness.js and tests/host_lifecycle_harness.js.

const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

const ROOM = '123456';
const HOST_SECRET = 'host-secret-placeholder';
const START_MS = 1700000000000;
const MINUTE_MS = 60000;
// Placeholder keys: the page only checks that they are set (the fake server never uses them).
const PLACEHOLDER_KEYS = { deepgram: 'placeholder-deepgram', openai: 'placeholder-openai' };

async function flush() {
    for (let i = 0; i < 10; i++) await new Promise((resolve) => setImmediate(resolve));
}

// A fake clock. JS timers can be throttled like Chrome's hidden tabs (intensive throttling: they
// run only on whole minutes); "network" events (a socket message, a recorder's data) never are.
function createClock() {
    let now = START_MS;
    let nextId = 1;
    let throttled = false;
    const timers = new Map(); // id -> { at, fn, every, network }
    const add = (fn, ms, repeat, network) => {
        const delay = Math.max(0, Number(ms) || 0);
        const id = nextId++;
        timers.set(id, { at: now + delay, fn, every: repeat ? Math.max(1, delay) : 0, network });
        return id;
    };
    const runAt = (t) => (throttled && !t.network ? Math.ceil(t.at / MINUTE_MS) * MINUTE_MS : t.at);
    return {
        now: () => now,
        setTimeout: (fn, ms) => add(fn, ms, false, false),
        setInterval: (fn, ms) => add(fn, ms, true, false),
        clear: (id) => { timers.delete(id); },
        network: (fn, ms) => add(fn, ms, false, true),
        networkInterval: (fn, ms) => add(fn, ms, true, true),
        setThrottled: (on) => { throttled = Boolean(on); },
        // Runs every timer due within `ms`, in time order, moving the clock to each one.
        async advance(ms) {
            const end = now + ms;
            for (;;) {
                let due = null;
                let dueId = null;
                let dueAt = Infinity;
                for (const [id, t] of timers) {
                    const at = runAt(t);
                    if (at <= end && at < dueAt) { due = t; dueId = id; dueAt = at; }
                }
                if (!due) break;
                now = Math.max(now, dueAt);
                if (due.every) due.at = now + due.every; else timers.delete(dueId);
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

// Simple selectors only: ".class", "tag", 'tag[attr="value"]', and comma lists of them.
function parseSelector(selector) {
    return selector.split(',').map((part) => {
        const m = part.trim().match(/^([a-z]*)(?:\.([\w-]+))?(?:\[([\w-]+)="([^"]*)"\])?$/i);
        if (!m || !(m[1] || m[2] || m[3])) throw new Error(`fake DOM: unsupported selector ${selector}`);
        return { tag: m[1].toLowerCase(), cls: m[2], attr: m[3], value: m[4] };
    });
}

class FakeElement {
    constructor(tag, id = '') {
        this.tagName = String(tag).toLowerCase();
        this.id = id;
        this.classList = new FakeClassList();
        this.attributes = {};
        this.dataset = {};
        this.listeners = {};
        this.children = [];
        this.parentNode = null;
        this.style = { setProperty() {} };
        this.disabled = false;
        this.selected = false;
        this.htmlFor = '';
        this.type = '';
        this.scrollTop = 0;
        this.scrollHeight = 0;
        this.clientHeight = 0;
        this._text = '';
        this._value = '';
    }
    get className() { return [...this.classList.set].join(' '); }
    set className(value) { this.classList.set = new Set(String(value).split(/\s+/).filter(Boolean)); }
    get textContent() { return this.children.length ? this.children.map((c) => c.textContent).join('') : this._text; }
    set textContent(value) {
        this.children.forEach((c) => { c.parentNode = null; });
        this.children = [];
        this._text = String(value);
    }
    get innerHTML() { return this._text; }
    set innerHTML(value) { this.textContent = String(value).replace(/<[^>]*>/g, ''); }
    get options() { return this.children.filter((c) => c.tagName === 'option'); }
    get selectedIndex() {
        const options = this.options;
        const idx = options.findIndex((o) => o.selected);
        return idx >= 0 ? idx : (options.length ? 0 : -1);
    }
    get value() {
        if (this.tagName !== 'select') return this._value;
        const option = this.options[this.selectedIndex];
        return option ? option.value : '';
    }
    set value(value) {
        if (this.tagName !== 'select') { this._value = String(value); return; }
        this.options.forEach((o) => { o.selected = o.value === String(value); });
    }
    get firstElementChild() { return this.children[0] || null; }
    setAttribute(name, value) { this.attributes[name] = String(value); }
    getAttribute(name) { return name in this.attributes ? this.attributes[name] : null; }
    removeAttribute(name) { delete this.attributes[name]; }
    addEventListener(type, fn) { (this.listeners[type] ||= []).push(fn); }
    dispatch(type, extra = {}) {
        (this.listeners[type] || []).forEach((fn) => fn({ preventDefault() {}, target: this, ...extra }));
    }
    focus() {}
    select() {}
    appendChild(child) {
        if (child.parentNode) child.parentNode.removeChild(child);
        child.parentNode = this;
        this.children.push(child);
        return child;
    }
    insertBefore(child, ref) {
        const idx = this.children.indexOf(ref);
        if (idx < 0) throw new Error('insertBefore: the reference node is not a child');
        if (child.parentNode) child.parentNode.removeChild(child);
        child.parentNode = this;
        this.children.splice(idx, 0, child);
        return child;
    }
    removeChild(child) {
        const idx = this.children.indexOf(child);
        if (idx < 0) throw new Error('removeChild: not a child');
        this.children.splice(idx, 1);
        child.parentNode = null;
        return child;
    }
    remove() { if (this.parentNode) this.parentNode.removeChild(this); }
    matches(selector) {
        return parseSelector(selector).some((s) => (!s.tag || s.tag === this.tagName)
            && (!s.cls || this.classList.contains(s.cls))
            && (!s.attr || String(s.attr === 'value' ? this.value : this.getAttribute(s.attr)) === s.value));
    }
    querySelectorAll(selector) {
        const found = [];
        const walk = (node) => node.children.forEach((child) => {
            if (child.matches(selector)) found.push(child);
            walk(child);
        });
        walk(this);
        return found;
    }
    querySelector(selector) { return this.querySelectorAll(selector)[0] || null; }
}

function option(value, text, selected = false) {
    const o = new FakeElement('option');
    o.value = value;
    o.textContent = text;
    o.selected = selected;
    return o;
}

// The parts of static/host.html the page reads before it adds anything itself.
function buildDocument() {
    const elements = new Map();
    const make = (id, tag = 'div') => {
        const e = new FakeElement(tag, id);
        elements.set(id, e);
        return e;
    };
    ['sourceLang', 'targetLang'].forEach((id) => make(id, 'select'));
    const tts = make('ttsService', 'select');
    [['openai', 'OpenAI TTS', true], ['elevenlabs', 'ElevenLabs'], ['deepgram', 'Deepgram'], ['inworld', 'Inworld (Budget)']]
        .forEach(([v, t, s]) => tts.appendChild(option(v, t, s)));
    const source = make('audioSource', 'select');
    source.appendChild(option('mic', 'Microphone', true));
    source.appendChild(option('system', 'Tab / System audio (YouTube, Zoom, etc.)'));
    make('micSelect', 'select').appendChild(option('', 'Default microphone', true));
    ['sessionId', 'sessionName', 'shareUrl'].forEach((id) => make(id, 'input'));
    const feed = make('transcriptFeed');
    const empty = make('transcriptEmpty', 'p');
    empty.className = 'transcript-empty';
    feed.appendChild(empty);
    ['reconnectBtn', 'errorSetupLink', 'errorSettingsLink', 'muteMicBtn', 'scrollLatestBtn', 'keepAwakeNote',
        'systemAudioHint', 'configLockHint', 'contextBadge', 'qrSessionName', 'qrModal', 'stopModal']
        .forEach((id) => make(id).classList.add('hidden'));
    return elements;
}

const AUTH_EXPORTS = [
    'getApiKeys', 'getContextProfiles', 'getUiTheme', 'requireAuth', 'waitForAuthReady', 'auth',
    'syncActiveContextToLocalStorage', 'getActiveContextConfig',
];

// options: login (sign-in required, with a fake signed-in user), keys (stored API keys),
// createRoom(body) -> { status, body } for POST /api/sessions.
async function loadHostPage(pagePath, options = {}) {
    const { login = false, keys = PLACEHOLDER_KEYS, createRoom = null } = options;
    const clock = createClock();
    const sockets = [];
    const recorders = [];
    const requests = [];
    const problems = []; // console errors/warnings from the page
    const elements = buildDocument();
    const documentListeners = {};
    const windowListeners = {};

    // ---- Sign-in (stands in for /static/js/auth.js) ----
    const authState = {
        issued: 0,
        deferNext: false, // the next getIdToken() waits until the scenario resolves it
        failNext: false, // the next getIdToken() rejects (e.g. offline)
        pending: [],
        user: null,
        getIdToken() {
            authState.issued += 1;
            const token = `fake-id-token-${authState.issued}`;
            if (authState.failNext) {
                authState.failNext = false;
                return Promise.reject(new Error('auth/network-request-failed'));
            }
            if (authState.deferNext) {
                authState.deferNext = false;
                return new Promise((resolve) => authState.pending.push(() => resolve(token)));
            }
            return Promise.resolve(token);
        },
    };
    if (login) authState.user = { uid: 'uid-host', getIdToken: () => authState.getIdToken() };
    const authExports = {
        getApiKeys: async () => null,
        getContextProfiles: async () => null,
        getUiTheme: async () => null,
        requireAuth: async () => authState.user,
        waitForAuthReady: async () => authState.user,
        auth: { get currentUser() { return authState.user; } },
        syncActiveContextToLocalStorage() {},
        getActiveContextConfig: () => ({ activeName: '', context: '', keywords: [] }),
    };

    // ---- WebSocket: the test plays the server ----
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
            if (typeof data === 'string' && JSON.parse(data).type === 'ping' && this.answersPings) {
                clock.network(() => this.serverMessage({ type: 'pong', listener_count: 0 }), 50);
            }
        }
        close(code) {
            this.closeCalls.push(code === undefined ? null : code);
            if (this.readyState < FakeWebSocket.CLOSING) this.readyState = FakeWebSocket.CLOSING;
        }
        serverOpen() {
            this.readyState = FakeWebSocket.OPEN;
            if (this.onopen) this.onopen({});
        }
        // Like a browser, a socket the page closed delivers no more messages.
        serverMessage(data) {
            if (this.readyState !== FakeWebSocket.OPEN) return;
            if (this.onmessage) this.onmessage({ data: typeof data === 'string' ? data : JSON.stringify(data) });
        }
        serverClose(code) {
            this.readyState = FakeWebSocket.CLOSED;
            if (this.onclose) this.onclose({ code, reason: '' });
        }
        messages() { return this.sent.filter((d) => typeof d === 'string').map((d) => JSON.parse(d)); }
        config() { return this.messages().find((m) => m.type === 'config') || null; }
        pings() { return this.messages().filter((m) => m.type === 'ping').length; }
        audio() { return this.sent.filter((d) => typeof d !== 'string'); }
        closedByPage() { return this.closeCalls.length > 0; }
    }
    FakeWebSocket.CONNECTING = 0;
    FakeWebSocket.OPEN = 1;
    FakeWebSocket.CLOSING = 2;
    FakeWebSocket.CLOSED = 3;

    // ---- Microphone and MediaRecorder: a blob every timeslice while recording; the first one
    // a recorder makes carries the WebM header ----
    const tracks = []; // one microphone track per getUserMedia() call
    const openMicrophone = async () => {
        const track = { kind: 'audio', label: 'Fake microphone', readyState: 'live', enabled: true, onended: null,
            stop() { this.readyState = 'ended'; } };
        tracks.push(track);
        return { getTracks: () => [track], getAudioTracks: () => [track] };
    };
    class FakeMediaRecorder {
        constructor(stream, opts) {
            this.stream = stream;
            this.mimeType = (opts && opts.mimeType) || '';
            this.state = 'inactive';
            this.ondataavailable = null;
            this.made = 0;
            this.id = recorders.length + 1;
            this.timer = null;
            recorders.push(this);
        }
        static isTypeSupported(mime) { return mime === 'audio/webm;codecs=opus'; }
        nextBlob() {
            const blob = { size: 120, recorder: this.id, seq: this.made, header: this.made === 0 };
            this.made += 1;
            return blob;
        }
        deliver(blob) { if (this.ondataavailable) this.ondataavailable({ data: blob }); }
        start(timeslice) {
            if (this.state !== 'inactive' || this.made > 0) throw new Error('InvalidStateError: start()');
            this.state = 'recording';
            this.timer = clock.networkInterval(() => { if (this.state === 'recording') this.deliver(this.nextBlob()); }, timeslice);
        }
        pause() {
            if (this.state === 'inactive') throw new Error('InvalidStateError: pause()');
            this.state = 'paused';
        }
        resume() {
            if (this.state === 'inactive') throw new Error('InvalidStateError: resume()');
            this.state = 'recording';
        }
        stop() {
            if (this.state === 'inactive') throw new Error('InvalidStateError: stop()');
            this.state = 'inactive';
            clock.clear(this.timer);
            const last = this.nextBlob();
            clock.network(() => this.deliver(last), 0);
        }
    }
    class FakeAudioContext {
        constructor() { this.state = 'running'; }
        createAnalyser() { return { fftSize: 512, getFloatTimeDomainData() {} }; }
        createMediaStreamSource() { return { connect() {} }; }
        resume() { return Promise.resolve(); }
        close() { return Promise.resolve(); }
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
            wakeLock.sentinels.push(sentinel);
            return sentinel;
        },
    };

    // ---- The server's HTTP API ----
    const config = { host_login_required: login, tier: 'premium', tts_provider: 'openai', stt_provider: 'deepgram' };
    function route(method, url, body) {
        if (method === 'GET' && url === '/api/config') return { status: 200, body: config };
        if (method === 'GET' && url === '/api/languages') {
            return { status: 200, body: { languages: [{ code: 'tr', name: 'Turkish' }, { code: 'en', name: 'English' }] } };
        }
        if (method === 'POST' && url === '/api/sessions') {
            if (createRoom) return createRoom(body);
            return { status: 200, body: { session_id: ROOM, host_secret: HOST_SECRET, listener_count: 0, name: '' } };
        }
        if (url === `/api/sessions/${ROOM}`) return { status: 200, body: { listener_count: 0 } };
        if (method === 'GET' && url.startsWith('/api/voices')) {
            return { status: 200, body: { voices: [{ id: 'alloy', name: 'Alloy' }] } };
        }
        return { status: 404, body: { detail: 'Not Found' } };
    }
    async function fakeFetch(url, opts = {}) {
        const method = (opts.method || 'GET').toUpperCase();
        const body = opts.body ? JSON.parse(opts.body) : null;
        requests.push({ method, url, headers: { ...(opts.headers || {}) }, body });
        const res = route(method, url, body);
        return { ok: res.status >= 200 && res.status < 300, status: res.status, json: async () => res.body };
    }

    const storage = () => {
        const map = new Map();
        return {
            getItem: (k) => (map.has(k) ? map.get(k) : null),
            setItem: (k, v) => { map.set(k, String(v)); },
            removeItem: (k) => { map.delete(k); },
        };
    };
    const localStorage = storage();
    localStorage.setItem('rt_api_keys', JSON.stringify(keys));

    const document = {
        visibilityState: 'visible',
        documentElement: { dataset: {} },
        body: new FakeElement('body'),
        activeElement: null,
        getElementById(id) {
            if (!elements.has(id)) elements.set(id, new FakeElement('div', id));
            return elements.get(id);
        },
        createElement: (tag) => new FakeElement(tag),
        addEventListener(type, fn) { (documentListeners[type] ||= []).push(fn); },
        execCommand: () => true,
    };
    const record = (level) => (...args) => problems.push(`console.${level}: ${args.map(String).join(' ')}`);

    const sandbox = {
        console: { log() {}, info() {}, debug() {}, warn: record('warn'), error: record('error') },
        __now: clock.now,
        setTimeout: clock.setTimeout,
        clearTimeout: clock.clear,
        setInterval: clock.setInterval,
        clearInterval: clock.clear,
        requestAnimationFrame: () => 0, // the level meter never needs to run here
        cancelAnimationFrame() {},
        fetch: fakeFetch,
        WebSocket: FakeWebSocket,
        MediaRecorder: FakeMediaRecorder,
        AudioContext: FakeAudioContext,
        MediaStream: class { constructor(tracks) { this.tracks = tracks; } getTracks() { return this.tracks; } getAudioTracks() { return this.tracks; } },
        location: { protocol: 'http:', host: '127.0.0.1:8000', origin: 'http://127.0.0.1:8000', pathname: '/host' },
        matchMedia: () => ({ matches: false }),
        addEventListener(type, fn) { (windowListeners[type] ||= []).push(fn); },
        confirm: () => true,
        localStorage,
        sessionStorage: storage(),
        navigator: {
            wakeLock,
            mediaDevices: {
                getUserMedia: openMicrophone,
                enumerateDevices: async () => [{ kind: 'audioinput', deviceId: 'default', label: 'Default' }],
            },
        },
        document,
        RTTheme: { svg: (name) => `<svg data-icon="${name}"></svg>`, set() {} },
        QRLite: { renderSvg: () => new FakeElement('svg') },
    };
    sandbox.window = sandbox;
    vm.createContext(sandbox);
    vm.runInContext('Date.now = () => __now();', sandbox);
    const audioUtilsPath = path.join(path.dirname(pagePath), 'audio-utils.js');
    vm.runInContext(fs.readFileSync(audioUtilsPath, 'utf8'), sandbox, { filename: audioUtilsPath });

    const authModule = new vm.SyntheticModule(AUTH_EXPORTS, function setExports() {
        AUTH_EXPORTS.forEach((name) => this.setExport(name, authExports[name]));
    }, { context: sandbox, identifier: '/static/js/auth.js' });
    const pageModule = new vm.SourceTextModule(fs.readFileSync(pagePath, 'utf8'), { context: sandbox, identifier: pagePath });
    await pageModule.link(async (specifier) => {
        if (specifier === '/static/js/auth.js') return authModule;
        throw new Error(`host page imports ${specifier}; the fake browser only has /static/js/auth.js`);
    });
    await pageModule.evaluate();
    await flush(); // init(): config, languages, the room, voices

    const el = (id) => document.getElementById(id);
    const click = async (id) => { el(id).dispatch('click'); await flush(); };
    const page = {
        clock,
        sockets,
        recorders,
        requests,
        problems,
        wakeLock,
        get track() { return tracks[tracks.length - 1] || null; },
        auth: authState,
        el,
        click,
        get socket() { return sockets[sockets.length - 1] || null; },
        startClick: () => click('startBtn'), // Start, or Stop while broadcasting (no listeners: no dialog)
        toggleMute: () => click('muteMicBtn'),
        // Start, and the server accepts the newest socket (ready).
        async goLive({ listeners = 0 } = {}) {
            await click('startBtn');
            const socket = sockets[sockets.length - 1];
            socket.serverOpen();
            socket.serverMessage({ type: 'ready', session_id: ROOM, listener_count: listeners });
            await flush();
            return socket;
        },
        // The newest socket opens and gets "ready" (a reconnect's new connection).
        async accept(socket = sockets[sockets.length - 1]) {
            socket.serverOpen();
            socket.serverMessage({ type: 'ready', session_id: ROOM, listener_count: 0 });
            await flush();
            return socket;
        },
        // A hidden tab: the browser drops the wake lock, and its timers run once a minute.
        async setVisibility(state, { throttle = state === 'hidden' } = {}) {
            document.visibilityState = state;
            clock.setThrottled(throttle);
            if (state === 'hidden') wakeLock.sentinels.filter((s) => !s.released).forEach((s) => s.release());
            (documentListeners.visibilitychange || []).forEach((fn) => fn({}));
            await flush();
        },
        status: () => el('statusText').textContent,
        errorShown: () => el('errorBanner').classList.contains('show'),
        errorText: () => el('errorText').textContent,
        reconnectButtonShown: () => !el('reconnectBtn').classList.contains('hidden'),
        reconnectBannerShown: () => el('reconnectBanner').classList.contains('show'),
        pauseBannerShown: () => el('pauseBanner').classList.contains('show'),
        serviceText: () => (el('serviceBanner').classList.contains('show') ? el('serviceText').textContent : ''),
        toast: () => (el('toast').classList.contains('show') ? el('toast').textContent : ''),
        // What the host sees in the transcript, top to bottom.
        rows: () => el('transcriptFeed').children.filter((row) => row.classList.contains('transcript-entry')).map((row) => ({
            draft: row.classList.contains('is-draft'),
            speaker: row.querySelector('.host-meta-speaker').textContent,
            source: row.querySelector('.host-entry-source').textContent,
            target: row.querySelector('.host-entry-target').textContent,
        })),
    };
    return page;
}

// A scenario runner: prints {"failures": [...]} (empty: passed). Console errors from the page and
// unhandled rejections are failures too.
function runScenario(scenarios, name) {
    const failures = [];
    const pages = [];
    const ctx = {
        check(cond, message) { if (!cond) failures.push(message); },
        same(actual, expected, label) {
            const a = JSON.stringify(actual);
            const e = JSON.stringify(expected);
            if (a !== e) failures.push(`${label}:\n  expected ${e}\n  actual   ${a}`);
        },
        async load(pagePath, options) {
            const page = await loadHostPage(pagePath, options);
            pages.push(page);
            return page;
        },
    };
    process.on('unhandledRejection', (err) => failures.push(`unhandled rejection: ${err && err.stack ? err.stack : err}`));
    (async () => {
        const run = scenarios[name];
        if (!run) {
            failures.push(`unknown scenario ${name}`);
        } else {
            try {
                await run(ctx);
            } catch (err) {
                failures.push(`threw: ${err && err.stack ? err.stack : err}`);
            }
        }
        pages.forEach((page) => page.problems.forEach((p) => failures.push(`page ${p}`)));
        process.stdout.write(JSON.stringify({ failures }));
    })();
}

module.exports = { loadHostPage, runScenario, flush, ROOM, HOST_SECRET, PLACEHOLDER_KEYS };
