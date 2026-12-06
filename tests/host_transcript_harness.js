'use strict';
// Drives the host page's live-transcript code in a Node vm with a small fake DOM (no network, no
// audio). The transcript functions and the message handler are taken out of static/host.html's
// inline script by name, so the test runs the page's own code. Run by tests/test_host_transcript.py.
//
// Usage: node host_transcript_harness.js <path to host.html> <scenario>
// Prints {"failures": [...]} as JSON; an empty list means the scenario passed.

const fs = require('node:fs');
const vm = require('node:vm');

const [hostPath, scenarioName] = process.argv.slice(2);

// The functions the transcript needs. A name missing from the page is skipped, so an older
// host.html still loads and its scenarios fail on behaviour instead of on loading.
const FUNCTION_NAMES = [
    'handleHostMessage',
    'clearEmptyPlaceholder',
    'currentTimestamp',
    'updateDraftTranscript',
    'finalizeTranscriptEntry',
    'dropTranslatedTextFromDraft',
    'scrollTranscriptIfPinned',
];

// Returns the source of `function name(...) { ... }`, matching braces outside strings and comments.
function extractFunction(source, name) {
    const start = source.indexOf(`function ${name}(`);
    if (start < 0) return null;
    let depth = 0;
    let quote = null;
    for (let i = source.indexOf('{', start); i < source.length; i++) {
        const ch = source[i];
        if (quote) {
            if (ch === '\\') { i++; continue; }
            if (ch === quote) quote = null;
            continue;
        }
        if (ch === "'" || ch === '"' || ch === '`') { quote = ch; continue; }
        if (ch === '/' && source[i + 1] === '/') { i = source.indexOf('\n', i); continue; }
        if (ch === '{') depth++;
        if (ch === '}' && --depth === 0) return source.slice(start, i + 1);
    }
    throw new Error(`unbalanced braces in ${name}`);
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
    constructor(tag) {
        this.tagName = tag;
        this.classList = new FakeClassList();
        this.children = [];
        this.parentNode = null;
        this.style = {};
        this._text = '';
        this.scrollTop = 0;
        this.scrollHeight = 0;
    }
    get className() { return [...this.classList.set].join(' '); }
    set className(value) { this.classList.set = new Set(String(value).split(/\s+/).filter(Boolean)); }
    get textContent() { return this.children.length ? this.children.map((c) => c.textContent).join('') : this._text; }
    set textContent(value) {
        this.children.forEach((c) => { c.parentNode = null; });
        this.children = [];
        this._text = String(value);
    }
    get firstElementChild() { return this.children[0] || null; }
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
    querySelector(selector) {
        if (!/^\.[\w-]+$/.test(selector)) throw new Error(`fake DOM supports only ".class" selectors, got ${selector}`);
        const cls = selector.slice(1);
        for (const child of this.children) {
            if (child.classList.contains(cls)) return child;
            const found = child.querySelector(selector);
            if (found) return found;
        }
        return null;
    }
}

function createPage() {
    const html = fs.readFileSync(hostPath, 'utf8');
    const functions = FUNCTION_NAMES.map((name) => extractFunction(html, name)).filter(Boolean);

    const feed = new FakeElement('div');
    const empty = new FakeElement('p');
    empty.className = 'transcript-empty';
    feed.appendChild(empty);
    const el = {
        transcriptFeed: feed,
        transcriptEmpty: empty,
        scrollLatestBtn: new FakeElement('button'),
        listenerCount: new FakeElement('span'),
    };

    const context = vm.createContext({
        el,
        document: { createElement: (tag) => new FakeElement(tag) },
        Date,
        JSON,
        console,
    });
    // Page state the extracted functions read or assign, declared in the same script scope.
    const script = [
        "let broadcastState = 'live';",
        'let currentListeners = 0;',
        'let draftEntryEl = null;',
        'let autoScroll = true;',
        ...functions,
        'globalThis.page = { handleHostMessage, draft: () => draftEntryEl };',
    ].join('\n');
    vm.runInContext(script, context, { filename: 'host.html (transcript functions)' });

    const send = (data) => context.page.handleHostMessage({}, data);
    return {
        feed,
        draft: () => context.page.draft(),
        interim: (text, speaker = 'Speaker 1') => send({ type: 'transcript', text, speaker, interim: true }),
        final: (text, speaker = 'Speaker 1') => send({ type: 'transcript', text, speaker }),
        translation: (text, original, speaker = 'Speaker 1') => {
            const msg = { type: 'translation', text, speaker, spoken_age_ms: 4200 };
            if (original !== undefined) msg.original = original;
            send(msg);
        },
        // What the host sees, top to bottom.
        rows: () => feed.children.map((row) => ({
            draft: row.classList.contains('is-draft'),
            speaker: row.querySelector('.host-entry-margin').firstElementChild.textContent,
            source: row.querySelector('.host-entry-source').textContent,
            target: row.querySelector('.host-entry-target').textContent,
        })),
    };
}

const failures = [];
function check(cond, message) { if (!cond) failures.push(message); }
function same(actual, expected, label) {
    const a = JSON.stringify(actual);
    const e = JSON.stringify(expected);
    check(a === e, `${label}:\n  expected ${e}\n  actual   ${a}`);
}
const done = (source, target, speaker = 'Speaker 1') => ({ draft: false, speaker, source, target });
const live = (source, speaker = 'Speaker 1') => ({ draft: true, speaker, source, target: 'Translating...' });

const C1 = 'Bugün size bir şey anlatacağım.';
const T1 = 'Today I am going to tell you something.';
const C2 = 'Sonra da şunu söyleyeceğim.';
const T2 = 'Then I will say this.';

const scenarios = {
    // The review's replay pattern: chunk 2 is already being spoken when chunk 1's translation lands.
    pairs_translation_with_its_own_source() {
        const p = createPage();
        p.interim('Bugün size');
        same(p.rows(), [live('Bugün size')], 'first interim shows in the draft');
        p.interim('Bugün size bir şey');
        p.final(C1);
        same(p.rows(), [live(C1)], 'chunk 1 final shows in the draft');
        p.interim('Sonra');
        p.interim('Sonra da şunu');
        same(p.rows(), [live('Sonra da şunu')], 'chunk 2 interim replaces the flushed chunk 1');
        const draftBefore = p.draft();
        p.translation(T1, C1);
        same(p.rows(), [done(C1, T1), live('Sonra da şunu')], 'chunk 1 translation next to chunk 1, draft keeps chunk 2');
        check(p.draft() === draftBefore, 'the draft row is still the live row');
        p.interim('Sonra da şunu söyleyeceğim');
        same(p.rows(), [done(C1, T1), live('Sonra da şunu söyleyeceğim')], 'the draft keeps updating in place');
        p.final(C2);
        p.translation(T2, C2);
        same(p.rows(), [done(C1, T1), done(C2, T2)], 'chunk 2 translation next to chunk 2; its text is not repeated in a draft');
        check(p.draft() === null, 'no draft left once everything is translated');
        p.interim('Üçüncü');
        same(p.rows(), [done(C1, T1), done(C2, T2), live('Üçüncü')], 'the next interim opens a new draft at the bottom');
    },

    // A partial flush: the draft held two sentences, only the first was translated so far.
    draft_keeps_untranslated_remainder() {
        const p = createPage();
        p.final('Birinci cümle burada. İkinci cümle');
        p.translation('The first sentence is here.', 'Birinci cümle burada.');
        same(p.rows(), [done('Birinci cümle burada.', 'The first sentence is here.'), live('İkinci cümle')],
            'translated words are dropped from the draft, the rest stays');
        p.interim('İkinci cümle devam ediyor');
        same(p.rows(), [done('Birinci cümle burada.', 'The first sentence is here.'), live('İkinci cümle devam ediyor')],
            'the remaining draft keeps updating');
    },

    // Whitespace doesn't matter; only whole words are dropped from the draft.
    word_boundaries_and_whitespace() {
        const p = createPage();
        p.final('Bu evler  çok güzel');
        p.translation('This house', 'Bu ev');
        same(p.rows(), [done('Bu ev', 'This house'), live('Bu evler  çok güzel')], 'a partial word never matches');
        p.translation('These houses', '  Bu\nevler ');
        same(p.rows(), [done('Bu ev', 'This house'), done('Bu\nevler', 'These houses'), live('çok güzel')],
            'whitespace differences still match');
    },

    // adae15e: a transiently failed chunk is merged into the next one, so `original` is longer.
    merged_chunk_original() {
        const p = createPage();
        p.final('Kayıp parça.');
        p.interim('Sonraki parça');
        p.final('Sonraki parça.');
        p.interim('Yeni konu');
        p.translation('Lost part. Next part.', 'Kayıp parça. Sonraki parça.');
        same(p.rows(), [done('Kayıp parça. Sonraki parça.', 'Lost part. Next part.'), live('Yeni konu')],
            'the merged source is shown whole and the draft is untouched');
    },

    // An older server without `original`: today's behaviour (the draft row becomes the finished row).
    missing_original_falls_back() {
        const p = createPage();
        p.final('Eski sunucu metni.');
        p.translation('Old server text.');
        same(p.rows(), [done('Eski sunucu metni.', 'Old server text.')], 'the draft is finished in place');
        check(p.draft() === null, 'the draft is consumed');
        p.translation('Another one.', '   ');
        same(p.rows(), [done('Eski sunucu metni.', 'Old server text.'), done('', 'Another one.')],
            'blank original and no draft: a row with an empty source, as before');
    },

    // 2f401ae: the old connection's last translation can arrive after the reconnect.
    late_translation_after_reconnect() {
        const p = createPage();
        p.translation('From the old connection.', 'Eski bağlantıdan.');
        same(p.rows(), [done('Eski bağlantıdan.', 'From the old connection.')], 'no draft: the row is appended');
        p.interim('Yeni bağlantı metni');
        const newDraft = p.draft();
        p.translation('The old connection\'s last sentence.', 'Eski bağlantının son cümlesi.');
        same(p.rows(), [
            done('Eski bağlantıdan.', 'From the old connection.'),
            done('Eski bağlantının son cümlesi.', 'The old connection\'s last sentence.'),
            live('Yeni bağlantı metni'),
        ], 'the new connection\'s draft is not consumed and stays at the bottom');
        check(p.draft() === newDraft, 'the new draft is still the live row');
        p.interim('Yeni bağlantı metni devam');
        check(p.feed.children[p.feed.children.length - 1] === newDraft, 'the same draft row keeps updating');
    },

    // A confirmed speaker change: the old speaker's translation lands while the new speaker talks.
    speaker_change() {
        const p = createPage();
        p.final('Birinci konuşmacının sözü.', 'Speaker 1');
        p.final('İkinci konuşmacı konuşuyor', 'Speaker 2');
        p.translation('The first speaker\'s words.', 'Birinci konuşmacının sözü.', 'Speaker 1');
        same(p.rows(), [
            done('Birinci konuşmacının sözü.', 'The first speaker\'s words.', 'Speaker 1'),
            live('İkinci konuşmacı konuşuyor', 'Speaker 2'),
        ], 'each row keeps its own speaker');
    },

    // The 100-row cap trims the oldest rows, never the live draft.
    row_cap_keeps_the_draft() {
        const p = createPage();
        p.interim('Canlı metin');
        for (let i = 0; i < 120; i++) p.translation(`Line ${i}.`, `Satır ${i}.`);
        check(p.feed.children.length === 100, `100 rows kept, got ${p.feed.children.length}`);
        const rows = p.rows();
        same(rows[rows.length - 1], live('Canlı metin'), 'the draft is still the last row');
        same(rows[rows.length - 2], done('Satır 119.', 'Line 119.'), 'the newest finished row is just above it');
    },
};

(async () => {
    const run = scenarios[scenarioName];
    if (!run) {
        failures.push(`unknown scenario ${scenarioName}`);
    } else {
        try {
            await run();
        } catch (err) {
            failures.push(`threw: ${err && err.stack ? err.stack : err}`);
        }
    }
    process.stdout.write(JSON.stringify({ failures }));
})();
