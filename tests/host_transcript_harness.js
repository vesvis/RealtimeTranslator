'use strict';
// The host page's live transcript: static/js/host-page.js runs unchanged in a fake browser
// (tests/host_page_env.js), goes live, and the test sends the server's transcript and translation
// messages over the page's socket. Run by tests/test_host_transcript.py.
//
// Usage: node --experimental-vm-modules host_transcript_harness.js <path to host-page.js> <scenario>
// Prints {"failures": [...]} as JSON; an empty list means the scenario passed.

const { runScenario } = require('./host_page_env');

const [pagePath, scenarioName] = process.argv.slice(2);

async function livePage(t) {
    const page = await t.load(pagePath);
    const socket = await page.goLive();
    const send = (data) => socket.serverMessage(data);
    return {
        page,
        rows: () => page.rows(),
        draft: () => page.rows().find((row) => row.draft) || null,
        feedSize: () => page.el('transcriptFeed').children.length,
        interim: (text, speaker = 'Speaker 1') => send({ type: 'transcript', text, speaker, interim: true }),
        final: (text, speaker = 'Speaker 1') => send({ type: 'transcript', text, speaker }),
        translation: (text, original, speaker = 'Speaker 1') => {
            const msg = { type: 'translation', text, speaker, spoken_age_ms: 4200 };
            if (original !== undefined) msg.original = original;
            send(msg);
        },
    };
}

const done = (source, target, speaker = 'Speaker 1') => ({ draft: false, speaker, source, target });
const live = (source, speaker = 'Speaker 1') => ({ draft: true, speaker, source, target: 'Translating...' });

const C1 = 'Bugün size bir şey anlatacağım.';
const T1 = 'Today I am going to tell you something.';
const C2 = 'Sonra da şunu söyleyeceğim.';
const T2 = 'Then I will say this.';

const scenarios = {
    // The review's replay pattern: chunk 2 is already being spoken when chunk 1's translation lands.
    async pairs_translation_with_its_own_source(t) {
        const p = await livePage(t);
        p.interim('Bugün size');
        t.same(p.rows(), [live('Bugün size')], 'first interim shows in the draft');
        p.interim('Bugün size bir şey');
        p.final(C1);
        t.same(p.rows(), [live(C1)], 'chunk 1 final shows in the draft');
        p.interim('Sonra');
        p.interim('Sonra da şunu');
        t.same(p.rows(), [live('Sonra da şunu')], 'chunk 2 interim replaces the flushed chunk 1');
        p.translation(T1, C1);
        t.same(p.rows(), [done(C1, T1), live('Sonra da şunu')], 'chunk 1 translation next to chunk 1, draft keeps chunk 2');
        p.interim('Sonra da şunu söyleyeceğim');
        t.same(p.rows(), [done(C1, T1), live('Sonra da şunu söyleyeceğim')], 'the draft keeps updating in place');
        p.final(C2);
        p.translation(T2, C2);
        t.same(p.rows(), [done(C1, T1), done(C2, T2)], 'chunk 2 translation next to chunk 2; its text is not repeated in a draft');
        t.check(p.draft() === null, 'no draft left once everything is translated');
        p.interim('Üçüncü');
        t.same(p.rows(), [done(C1, T1), done(C2, T2), live('Üçüncü')], 'the next interim opens a new draft at the bottom');
    },

    // A partial flush: the draft held two sentences, only the first was translated so far.
    async draft_keeps_untranslated_remainder(t) {
        const p = await livePage(t);
        p.final('Birinci cümle burada. İkinci cümle');
        p.translation('The first sentence is here.', 'Birinci cümle burada.');
        t.same(p.rows(), [done('Birinci cümle burada.', 'The first sentence is here.'), live('İkinci cümle')],
            'translated words are dropped from the draft, the rest stays');
        p.interim('İkinci cümle devam ediyor');
        t.same(p.rows(), [done('Birinci cümle burada.', 'The first sentence is here.'), live('İkinci cümle devam ediyor')],
            'the remaining draft keeps updating');
    },

    // Whitespace doesn't matter; only whole words are dropped from the draft.
    async word_boundaries_and_whitespace(t) {
        const p = await livePage(t);
        p.final('Bu evler  çok güzel');
        p.translation('This house', 'Bu ev');
        t.same(p.rows(), [done('Bu ev', 'This house'), live('Bu evler  çok güzel')], 'a partial word never matches');
        p.translation('These houses', '  Bu\nevler ');
        t.same(p.rows(), [done('Bu ev', 'This house'), done('Bu\nevler', 'These houses'), live('çok güzel')],
            'whitespace differences still match');
    },

    // adae15e: a transiently failed chunk is merged into the next one, so `original` is longer.
    async merged_chunk_original(t) {
        const p = await livePage(t);
        p.final('Kayıp parça.');
        p.interim('Sonraki parça');
        p.final('Sonraki parça.');
        p.interim('Yeni konu');
        p.translation('Lost part. Next part.', 'Kayıp parça. Sonraki parça.');
        t.same(p.rows(), [done('Kayıp parça. Sonraki parça.', 'Lost part. Next part.'), live('Yeni konu')],
            'the merged source is shown whole and the draft is untouched');
    },

    // Review round 7 H3: a merged chunk's translation lands while the draft still shows only the newer
    // chunk (the end of the merged source). That draft was translated: no "Translating..." row stays.
    async merged_chunk_draft_is_dropped(t) {
        const p = await livePage(t);
        p.final('Kayıp parça.');
        p.final('Sonraki parça.');
        t.same(p.rows(), [live('Sonraki parça.')], 'the draft holds only the newer chunk');
        p.translation('Lost part. Next part.', 'Kayıp parça. Sonraki parça.');
        t.same(p.rows(), [done('Kayıp parça. Sonraki parça.', 'Lost part. Next part.')],
            'the draft that ends the merged source is gone');
        p.interim('Yeni konu');
        t.same(p.rows(), [done('Kayıp parça. Sonraki parça.', 'Lost part. Next part.'), live('Yeni konu')],
            'the next interim opens a new draft');
        // Text that only matches inside the source, or a part of a word, is not the end of it.
        p.translation('A B C.', 'Yeni konu başlıyor.');
        t.same(p.rows()[2], live('Yeni konu'), 'a draft that starts the source but is shorter stays');
        p.final('ki');
        p.translation('that', 'dedi ki bunu');
        t.same(p.rows()[p.rows().length - 1], live('ki'), 'a draft found in the middle of the source stays');
    },

    // An older server without `original`: the draft row becomes the finished row, as before.
    async missing_original_falls_back(t) {
        const p = await livePage(t);
        p.final('Eski sunucu metni.');
        p.translation('Old server text.');
        t.same(p.rows(), [done('Eski sunucu metni.', 'Old server text.')], 'the draft is finished in place');
        t.check(p.draft() === null, 'the draft is consumed');
        p.translation('Another one.', '   ');
        t.same(p.rows(), [done('Eski sunucu metni.', 'Old server text.'), done('', 'Another one.')],
            'blank original and no draft: a row with an empty source, as before');
    },

    // 2f401ae: the old connection's last translation can arrive after the reconnect.
    async late_translation_after_reconnect(t) {
        const p = await livePage(t);
        p.translation('From the old connection.', 'Eski bağlantıdan.');
        t.same(p.rows(), [done('Eski bağlantıdan.', 'From the old connection.')], 'no draft: the row is appended');
        p.interim('Yeni bağlantı metni');
        p.translation('The old connection\'s last sentence.', 'Eski bağlantının son cümlesi.');
        t.same(p.rows(), [
            done('Eski bağlantıdan.', 'From the old connection.'),
            done('Eski bağlantının son cümlesi.', 'The old connection\'s last sentence.'),
            live('Yeni bağlantı metni'),
        ], 'the new connection\'s draft is not consumed and stays at the bottom');
        p.interim('Yeni bağlantı metni devam');
        t.same(p.rows()[2], live('Yeni bağlantı metni devam'), 'the same draft row keeps updating at the bottom');
        t.same(p.feedSize(), 3, 'no extra rows');
    },

    // A confirmed speaker change: the old speaker's translation lands while the new speaker talks.
    async speaker_change(t) {
        const p = await livePage(t);
        p.final('Birinci konuşmacının sözü.', 'Speaker 1');
        p.final('İkinci konuşmacı konuşuyor', 'Speaker 2');
        p.translation('The first speaker\'s words.', 'Birinci konuşmacının sözü.', 'Speaker 1');
        t.same(p.rows(), [
            done('Birinci konuşmacının sözü.', 'The first speaker\'s words.', 'Speaker 1'),
            live('İkinci konuşmacı konuşuyor', 'Speaker 2'),
        ], 'each row keeps its own speaker');
    },

    // The 100-row cap trims the oldest rows, never the live draft.
    async row_cap_keeps_the_draft(t) {
        const p = await livePage(t);
        p.interim('Canlı metin');
        for (let i = 0; i < 120; i++) p.translation(`Line ${i}.`, `Satır ${i}.`);
        t.check(p.feedSize() === 100, `100 rows kept, got ${p.feedSize()}`);
        const rows = p.rows();
        t.same(rows[rows.length - 1], live('Canlı metin'), 'the draft is still the last row');
        t.same(rows[rows.length - 2], done('Satır 119.', 'Line 119.'), 'the newest finished row is just above it');
    },
};

runScenario(scenarios, scenarioName);
