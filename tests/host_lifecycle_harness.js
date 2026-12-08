'use strict';
// The host page's broadcast lifecycle: static/js/host-page.js runs unchanged in a fake browser
// (tests/host_page_env.js) with a fake clock, fake sockets the test answers as the server (also
// accept-then-close), a fake recorder whose first blob carries the WebM header, and visibility
// changes with background-tab timer throttling; also the server's auto-pause and broadcast cap
// (fix 23). Run by tests/test_host_lifecycle.py.
//
// Usage: node --experimental-vm-modules host_lifecycle_harness.js <path to host-page.js> <scenario>
// Prints {"failures": [...]} as JSON; an empty list means the scenario passed.

const { runScenario, flush } = require('./host_page_env');

const [pagePath, scenarioName] = process.argv.slice(2);

const RECONNECTED = 'Reconnected — listeners can hear you again.';
// The server's texts (server.py): the fatal "model" fault, the voice warnings, the room cap and a
// sign-in check that couldn't run.
const MODEL_FAULT = 'Translation has stopped: this OpenAI account can\'t use the translation model gpt-6.1-terra. '
    + 'Use an OpenAI API key from an account that has access to it, then start the broadcast again.';
const VOICE_MODEL_FALLBACK = 'This OpenAI account can\'t use the voice model gpt-4o-mini-tts; the voice continues with tts-1.';
const VOICE_FALLBACK = 'No ElevenLabs key in Settings, so this broadcast uses OpenAI voices (paid by your OpenAI key).';
const SEGMENT_WARNING = 'A segment could not be translated; translation continues with the next one.';
const ROOM_CAP = 'You already have 5 rooms in use (a broadcast or listeners in each), the most one account can hold. '
    + 'Keep using one of them, or wait until its listeners leave, then try again.';
const LOGIN_UNAVAILABLE = 'The sign-in check is unavailable right now. Try again in a moment.';
// Fix 23: the pause banner, server.py's cap message (broadcast_ended_message) and a Resume refused by the
// speech-recognition service.
const PAUSE_TEXT = 'Paused after 15 minutes without speech, to save your speech-recognition minutes. Press Resume to go on.';
const RESUMED = 'Resumed — listeners can hear you again.';
const CAP_TEXT = 'The broadcast ended after 6 hours, the longest one broadcast can run. Press Start broadcast to begin a new one.';
const STT_KEY_ERROR = 'Speech recognition (Deepgram) rejected the API key. Check the key in Settings.';

// The socket's audio starts with one WebM header, from one recorder, and has no other header.
function headerFirst(t, socket, label) {
    const audio = socket.audio();
    t.check(audio.length > 0, `${label}: no audio was sent`);
    if (!audio.length) return;
    t.check(audio[0].header, `${label}: the first audio is not a WebM header (recorder ${audio[0].recorder}, blob ${audio[0].seq})`);
    t.same(audio.filter((blob) => blob.header).length, 1, `${label}: WebM headers on this socket`);
    t.same(new Set(audio.map((blob) => blob.recorder)).size, 1, `${label}: recorders feeding this socket`);
}

const scenarios = {
    // Review round 7 H1: muted during a reconnect, the new recorder's header blob was dropped, so the
    // new speech stream started mid-cluster. Mute now pauses the recorder, and a socket's recorder starts
    // at its first unmuted moment.
    async mute_reconnect_unmute_sends_header_first(t) {
        const page = await t.load(pagePath);
        const s1 = await page.goLive();
        await page.clock.advance(1000);
        headerFirst(t, s1, 'first socket');

        await page.toggleMute();
        t.same(page.status(), 'Mic muted', 'muted');
        t.same(page.recorders.map((r) => r.state), ['paused'], 'mute pauses the recorder');
        const sentBeforeMute = s1.audio().length;
        await page.clock.advance(3000);
        t.same(s1.audio().length, sentBeforeMute, 'nothing is sent while muted');
        await page.toggleMute();
        await page.clock.advance(1000);
        t.check(s1.audio().length > sentBeforeMute, 'audio flows again after unmute');
        headerFirst(t, s1, 'first socket after mute and unmute');

        await page.toggleMute(); // muted when the connection drops
        s1.serverClose(1006);
        await page.clock.advance(1000);
        const s2 = page.socket;
        t.check(s2 !== s1, 'a new socket after the drop');
        await page.accept(s2);
        t.same(page.status(), 'Mic muted', 'still muted after the reconnect');
        await page.clock.advance(5000);
        t.same(s2.audio().length, 0, 'nothing is sent on the new socket while muted');

        await page.toggleMute();
        await page.clock.advance(1000);
        headerFirst(t, s2, 'new socket after unmute');
        await page.toggleMute();
        await page.clock.advance(1000);
        await page.toggleMute();
        await page.clock.advance(1000);
        headerFirst(t, s2, 'new socket after another mute and unmute');
        t.same(page.recorders.length, 2, 'one recorder per socket');
    },

    // Unmuted, a reconnect's recorder starts at "ready", header first (fix 6, unchanged).
    async unmuted_reconnect_starts_recording_at_ready(t) {
        const page = await t.load(pagePath);
        const s1 = await page.goLive();
        await page.clock.advance(500);
        s1.serverClose(1006);
        await page.clock.advance(1000);
        const s2 = await page.accept();
        t.check(s2 !== s1, 'a new socket after the drop');
        await page.clock.advance(1000);
        headerFirst(t, s1, 'first socket');
        headerFirst(t, s2, 'new socket');
        t.same(page.status(), 'On air', 'live again');
    },

    // Review round 7 H2: after stt_failed the live socket stays open until the new one takes over;
    // its translations, stage status and warnings still reach the page, its connection messages don't.
    async retired_socket_translations_kept(t) {
        const page = await t.load(pagePath);
        const s1 = await page.goLive();
        s1.serverMessage({ type: 'transcript', text: 'Birinci cümle burada.', speaker: 'Speaker 1' });
        s1.serverMessage({ type: 'error', code: 'stt_failed', message: 'Speech recognition disconnected (deepgram).' });
        await flush();
        t.same(page.status(), 'Reconnecting...', 'reconnecting after stt_failed');
        t.check(!s1.closedByPage(), 'the live socket is kept open until the new one takes over');

        s1.serverMessage({ type: 'translation', text: 'The first sentence is here.', original: 'Birinci cümle burada.', speaker: 'Speaker 1' });
        t.same(page.rows(), [{ draft: false, speaker: 'Speaker 1', source: 'Birinci cümle burada.', target: 'The first sentence is here.' }],
            'the kept socket\'s translation sits next to its source, no "Translating..." row');
        s1.serverMessage({ type: 'service_status', stage: 'voice', ok: false, message: 'Voice has stopped.' });
        t.same(page.serviceText(), 'Voice has stopped.', 'stage status from the kept socket is shown');
        s1.serverMessage({ type: 'warning', message: SEGMENT_WARNING });
        t.same(page.toast(), SEGMENT_WARNING, 'a warning from the kept socket is shown');

        // Anything about the connection is left to the new socket.
        s1.serverMessage({ type: 'ready', listener_count: 7 });
        s1.serverMessage({ type: 'status', listener_count: 7 });
        s1.serverMessage({ type: 'error', code: 'server_error', message: 'Something went wrong on the server.' });
        s1.serverMessage({ type: 'transcript', text: 'eski metin', speaker: 'Speaker 1' });
        await flush();
        t.same(page.status(), 'Reconnecting...', 'ready, status and errors from the kept socket change nothing');
        t.same(page.el('listenerCount').textContent, '0', 'listener count unchanged');
        t.check(!page.errorShown(), 'no error banner');
        t.same(page.rows().length, 1, 'no draft from the kept socket');

        await page.clock.advance(1000);
        const s2 = await page.accept();
        t.check(s2 !== s1, 'a new socket');
        t.same(page.status(), 'On air', 'live on the new socket');
        t.check(s1.closedByPage(), 'the kept socket is closed once the new one is ready');
        s1.serverMessage({ type: 'translation', text: 'Late.', original: 'Geç.', speaker: 'Speaker 1' });
        t.same(page.rows().length, 1, 'nothing more from the closed socket');
        await page.clock.advance(1000);
        headerFirst(t, s2, 'new socket');
    },

    // Review round 7 H3: Stop leaves no "Translating..." row.
    async stop_clears_the_draft(t) {
        const page = await t.load(pagePath);
        const s1 = await page.goLive();
        s1.serverMessage({ type: 'transcript', text: 'Birinci.', speaker: 'Speaker 1' });
        s1.serverMessage({ type: 'translation', text: 'First.', original: 'Birinci.', speaker: 'Speaker 1' });
        s1.serverMessage({ type: 'transcript', text: 'Yarım kalan cümle', speaker: 'Speaker 1', interim: true });
        await flush();
        t.same(page.rows().length, 2, 'a finished row and the draft');
        await page.startClick(); // Stop (no listeners: no confirmation)
        t.same(page.status(), 'Standby', 'stopped');
        t.same(page.rows(), [{ draft: false, speaker: 'Speaker 1', source: 'Birinci.', target: 'First.' }],
            'the finished row stays, the draft is gone');
        const s2 = await page.goLive();
        s2.serverMessage({ type: 'transcript', text: 'Yeni yayın', speaker: 'Speaker 1', interim: true });
        t.same(page.rows().map((row) => [row.draft, row.source]), [[false, 'Birinci.'], [true, 'Yeni yayın']],
            'the next broadcast opens a new draft');
    },

    // Review round 7 H4: Stop then Start while a reconnect waits for its sign-in token; the stale
    // token must not open a second socket.
    async stale_token_never_opens_a_second_socket(t) {
        const page = await t.load(pagePath, { login: true });
        const s1 = await page.goLive();
        t.check(Boolean(s1.config() && s1.config().id_token), 'the first connect sends a sign-in token');
        page.auth.deferNext = true;
        s1.serverClose(1006);
        await page.clock.advance(1000);
        t.same(page.sockets.length, 1, 'no socket while the token is pending');
        t.same(page.auth.pending.length, 1, 'one token request pending');

        await page.startClick(); // Stop
        t.same(page.status(), 'Standby', 'stopped');
        const s2 = await page.goLive(); // Start again: a fresh token
        t.same(page.sockets.length, 2, 'the new broadcast has its socket');

        page.auth.pending.shift()(); // the stale token arrives now
        await page.clock.advance(60000);
        t.same(page.sockets.length, 2, 'the stale token opened no socket');
        t.same(page.status(), 'On air', 'still live');
        t.check(!s2.closedByPage(), 'the live socket is untouched');
        t.check(s2.pings() >= 2, 'the live socket keeps pinging');
    },

    // Review round 7 H4: the watchdog only fires on a missing reply, never on silence: a hidden tab's
    // timers run once a minute and the server sends nothing while nobody speaks.
    async watchdog_quiet_while_pongs_arrive(t) {
        const page = await t.load(pagePath);
        const s1 = await page.goLive();
        await page.clock.advance(30000);
        t.same(s1.pings(), 1, 'a ping after 20 s');

        await page.setVisibility('hidden');
        await page.clock.advance(10 * 60000);
        t.same(page.sockets.length, 1, 'no reconnect in a throttled background tab while pongs arrive');
        t.same(page.status(), 'On air', 'still on air');
        t.check(!page.reconnectBannerShown(), 'no reconnect banner');
        t.check(s1.pings() >= 10, `pings went on, once a minute (${s1.pings()})`);
        t.check(s1.audio().length > 2000, 'audio went on in the background');

        const locks = page.wakeLock.sentinels.length;
        await page.setVisibility('visible');
        t.same(page.wakeLock.sentinels.length, locks + 1, 'the wake lock is taken again on return');
        await page.clock.advance(10 * 60000);
        t.same(page.sockets.length, 1, 'no reconnect in ten silent minutes in front');
        t.same(page.status(), 'On air', 'still on air');
    },

    async watchdog_fires_on_a_missing_pong(t) {
        const page = await t.load(pagePath);
        const s1 = await page.goLive();
        s1.answersPings = false;
        await page.clock.advance(44000);
        t.check(!page.reconnectBannerShown(), 'not yet: the 20 s ping has waited 24 s');
        await page.clock.advance(6000);
        t.check(page.reconnectBannerShown(), 'a ping unanswered for 25 s starts a reconnect');
        t.check(s1.closedByPage(), 'the dead socket is closed');
        await page.clock.advance(1000);
        const s2 = await page.accept();
        t.check(s2 !== s1, 'a new socket');
        t.same(page.status(), 'On air', 'live again');

        await page.setVisibility('hidden');
        s2.answersPings = false;
        await page.clock.advance(4 * 60000);
        t.same(page.sockets.length, 3, 'a dead socket is noticed in a background tab too');
    },

    // Review round 7 H4: a sign-in check that couldn't run (login_unavailable, close 1013) or a token
    // refresh that fails in the browser is retried; only a real login_required / 4001 ends the broadcast.
    async transient_sign_in_check_failure_retries(t) {
        const page = await t.load(pagePath, { login: true });
        const s1 = await page.goLive();
        s1.serverClose(1006);
        await page.clock.advance(1000);
        const s2 = page.socket;
        s2.serverOpen();
        t.check(Boolean(s2.config() && s2.config().id_token), 'the reconnect sends a fresh token');
        s2.serverMessage({ type: 'error', code: 'login_unavailable', message: LOGIN_UNAVAILABLE });
        s2.serverClose(1013);
        await flush();
        t.same(page.status(), 'Reconnecting...', 'a sign-in check that couldn\'t run is retried');
        t.check(!page.errorShown(), 'no error banner');
        t.check(page.el('reconnectText').textContent.includes(LOGIN_UNAVAILABLE), 'the reason is shown while reconnecting');

        page.auth.failNext = true; // the browser's token refresh fails once (offline)
        await page.clock.advance(2000);
        t.same(page.sockets.length, 2, 'no socket without a token');
        t.same(page.status(), 'Reconnecting...', 'still reconnecting');
        await page.clock.advance(4000);
        t.same(page.sockets.length, 3, 'tried again after the backoff');
        await page.accept();
        t.same(page.status(), 'On air', 'live again');
        t.same(page.toast(), RECONNECTED, 'reconnected');

        // A real refusal ends the broadcast.
        page.socket.serverClose(1006);
        await page.clock.advance(1000);
        const s4 = page.socket;
        s4.serverOpen();
        s4.serverMessage({ type: 'error', code: 'login_required',
            message: 'Please sign in to host a session. If you are signed in, sign out and back in, then try again.' });
        s4.serverClose(4001);
        await flush();
        t.same(page.status(), 'Standby', 'login_required ends the broadcast');
        t.check(page.errorShown() && page.errorText().includes('sign in'), 'the sign-in error is shown');
        t.check(!page.reconnectButtonShown(), 'no Reconnect button for a refused sign-in');
        await page.clock.advance(60000);
        t.same(page.sockets.length, 4, 'no further attempts');
    },

    // Fix 14's fatal "model" fault and the one-time voice warnings: shown clearly, no reconnect. A
    // warning right after "Reconnected" waits for it instead of replacing it.
    async model_fault_and_voice_warnings_without_reconnecting(t) {
        const page = await t.load(pagePath);
        const s1 = await page.goLive();
        s1.serverMessage({ type: 'service_status', stage: 'translation', ok: false, message: MODEL_FAULT });
        s1.serverMessage({ type: 'warning', message: VOICE_MODEL_FALLBACK });
        await flush();
        t.same(page.serviceText(), MODEL_FAULT, 'the model fault stays on screen');
        t.same(page.toast(), VOICE_MODEL_FALLBACK, 'the voice model warning is shown');
        await page.clock.advance(5000);
        t.same(page.toast(), VOICE_MODEL_FALLBACK, 'a server warning stays up longer than a plain toast');
        await page.clock.advance(4000);
        t.same(page.toast(), '', 'then it goes');
        t.same(page.serviceText(), MODEL_FAULT, 'the fault banner stays');
        t.same(page.sockets.length, 1, 'no reconnect');
        t.check(!s1.closedByPage(), 'the socket stays open');
        t.same(page.status(), 'On air', 'still on air');

        s1.serverClose(1006);
        await page.clock.advance(1000);
        const s2 = page.socket;
        s2.serverOpen();
        s2.serverMessage({ type: 'ready', listener_count: 0 });
        s2.serverMessage({ type: 'warning', message: VOICE_FALLBACK }); // sent right after "ready"
        await flush();
        t.same(page.toast(), RECONNECTED, '"Reconnected" is not replaced at once');
        await page.clock.advance(4300);
        t.same(page.toast(), VOICE_FALLBACK, 'the voice warning follows');
        await page.clock.advance(8000);
        t.same(page.toast(), '', 'and goes');
        t.same(page.sockets.length, 2, 'the warning caused no reconnect');
    },

    // Fix 18 loose end: with no keys stored, the keys banner used to replace the room-cap refusal.
    async room_cap_and_missing_keys_both_shown(t) {
        const page = await t.load(pagePath, { keys: {}, createRoom: () => ({ status: 429, body: { detail: ROOM_CAP } }) });
        t.check(page.errorShown(), 'the error banner is shown');
        t.check(page.errorText().includes(ROOM_CAP), `the room cap is still shown: ${page.errorText()}`);
        t.check(page.errorText().includes('API keys are not set up'), 'the missing keys are shown too');
        t.check(!page.el('errorSettingsLink').classList.contains('hidden'), 'with the Settings link');
    },

    // Accept-then-close on every new connection: 1, 2, 4, then every 8 s, and Reconnect after 2 minutes.
    // A 4004 accept-then-close is final.
    async accept_then_close_backs_off_then_gives_up(t) {
        const page = await t.load(pagePath);
        const s1 = await page.goLive();
        const droppedAt = page.clock.now();
        s1.serverClose(1006);
        const opened = [];
        for (let waited = 0; waited < 130000; waited += 100) {
            await page.clock.advance(100);
            const s = page.socket;
            if (s !== s1 && s.readyState === 0) {
                opened.push(page.clock.now() - droppedAt);
                s.serverOpen();
                s.serverClose(1011);
                await flush();
            }
        }
        const gaps = opened.map((at, i) => at - (i ? opened[i - 1] : 0));
        t.same(gaps.slice(0, 6), [1000, 2000, 4000, 8000, 8000, 8000], 'backoff between attempts');
        t.check(opened[opened.length - 1] <= 120000, `no attempt after 2 minutes (last at ${opened[opened.length - 1]} ms)`);
        t.same(page.status(), 'Standby', 'given up');
        t.check(page.errorText().includes('could not reconnect') && page.reconnectButtonShown(), 'Reconnect is offered');
        t.check(page.wakeLock.sentinels.every((s) => s.released), 'the wake lock is released');

        const again = await t.load(pagePath);
        const a1 = await again.goLive();
        a1.serverClose(1006);
        await again.clock.advance(1000);
        const a2 = again.socket;
        a2.serverOpen();
        a2.serverClose(4004);
        await again.clock.advance(60000);
        t.same(again.status(), 'Standby', '4004 is final');
        t.same(again.sockets.length, 2, 'no attempt after 4004');
        t.check(again.errorText().includes('Room code expired'), 'the room message is shown');
    },

    // Review round 7 L4: the banners are display:none until shown, so their text also goes to
    // always-rendered live regions (host.html): the reconnect notice politely, a stopped service and
    // errors assertively, each cleared when its banner hides (so the next message is read again).
    async screen_reader_announcements(t) {
        const page = await t.load(pagePath);
        const sr = () => ({
            reconnect: page.el('srReconnect').textContent,
            service: page.el('srService').textContent,
            error: page.el('srError').textContent,
        });
        const s1 = await page.goLive();
        t.same(sr(), { reconnect: '', service: '', error: '' }, 'on air: nothing to announce');

        s1.serverMessage({ type: 'service_status', stage: 'translation', ok: false, message: MODEL_FAULT });
        await flush();
        t.same(sr().service, MODEL_FAULT, 'a stopped service is announced');
        s1.serverMessage({ type: 'service_status', stage: 'translation', ok: true });
        await flush();
        t.same(sr().service, '', 'cleared when the service works again');

        s1.serverClose(1006);
        await flush();
        t.check(page.reconnectBannerShown(), 'the reconnect banner is shown');
        t.same(sr().reconnect, page.el('reconnectText').textContent, 'the reconnect notice is announced');
        await page.clock.advance(1000);
        await page.accept();
        t.check(!page.reconnectBannerShown(), 'the reconnect banner is gone');
        t.same(sr().reconnect, '', 'cleared when the banner hides');

        page.socket.serverClose(4010); // taken over in another tab: final, with an error
        await flush();
        t.check(page.errorShown(), 'the error banner is shown');
        t.same(sr(), { reconnect: '', service: '', error: page.errorText() }, 'the error is announced');
        await page.startClick(); // Start again hides the error
        t.check(!page.errorShown(), 'the error banner is gone');
        t.same(sr().error, '', 'cleared when the banner hides');
    },

    // ---- Auto-pause and the broadcast cap (review fix 23) ----

    // The server pauses the room after 15 minutes without speech: the banner with Resume, no recorder
    // and no audio (pings still answered: no reconnect); Resume sends `resume`, and "resumed" starts a
    // new recorder whose first blob is the WebM header the new speech-recognition stream needs.
    async auto_pause_banner_and_resume_restart_the_recorder_header_first(t) {
        const page = await t.load(pagePath);
        const s1 = await page.goLive();
        await page.clock.advance(1000);
        headerFirst(t, s1, 'before the pause');
        t.check(!page.pauseBannerShown(), 'no pause banner while on air');
        t.same(s1.config().reconnect, false, 'Start sends reconnect: false');

        s1.serverMessage({ type: 'auto_paused', reason: 'no_speech', after_s: 900 });
        await flush();
        t.check(page.pauseBannerShown(), 'the pause banner is shown');
        t.same(page.el('pauseText').textContent, PAUSE_TEXT, 'the pause text');
        t.same(page.el('srPause').textContent, PAUSE_TEXT, 'told to screen readers (polite)');
        t.same(page.status(), 'Paused', 'status');
        t.check(!page.el('resumeBtn').disabled, 'Resume is enabled');
        t.same(page.recorders.map((r) => r.state), ['inactive'], 'the recorder is stopped');
        const sentAtPause = s1.audio().length;
        await page.clock.advance(15 * 60000);
        t.same(s1.audio().length, sentAtPause, 'no audio while paused (not even the stopped recorder\'s last blob)');
        t.same(page.sockets.length, 1, 'pings answered: no reconnect while paused');
        t.check(s1.pings() >= 40, `pings went on (${s1.pings()})`);
        t.check(!s1.closedByPage(), 'the socket stays open');

        await page.click('resumeBtn');
        await page.click('resumeBtn'); // a second press while the first is pending sends nothing
        t.same(s1.messages().filter((m) => m.type === 'resume'), [{ type: 'resume' }], 'one resume sent');
        t.check(page.el('resumeBtn').disabled, 'Resume is disabled while pending');
        t.same(page.el('resumeBtn').textContent, 'Resuming...', 'pending label');
        t.same(page.recorders.length, 1, 'no recorder before the server answers');

        s1.serverMessage({ type: 'resumed' });
        await flush();
        t.check(!page.pauseBannerShown(), 'the banner is gone');
        t.same(page.el('srPause').textContent, '', 'the live region is cleared');
        t.same(page.status(), 'On air', 'on air again');
        t.same(page.toast(), RESUMED, 'resumed toast');
        await page.clock.advance(1000);
        const afterResume = s1.audio().slice(sentAtPause);
        t.check(afterResume.length > 0, 'audio flows after Resume');
        t.check(afterResume.length > 0 && afterResume[0].header && afterResume[0].recorder === 2,
            'the new stream starts with the new recorder\'s WebM header');
        t.same(afterResume.filter((b) => b.header).length, 1, 'one header after Resume');
        t.same(new Set(afterResume.map((b) => b.recorder)).size, 1, 'one recorder after Resume');
        t.same(page.recorders.length, 2, 'one recorder per speech-recognition stream');
    },

    // A reconnect while paused stays paused: config says reconnect: true, the server's "ready" says
    // paused (then auto_paused), no recorder starts. Muted at Resume, the recorder waits for unmute.
    async reconnect_while_paused_stays_paused(t) {
        const page = await t.load(pagePath);
        const s1 = await page.goLive();
        await page.clock.advance(500);
        s1.serverMessage({ type: 'auto_paused', reason: 'no_speech', after_s: 900 });
        await flush();
        s1.serverClose(1006);
        await flush();
        t.same(page.status(), 'Reconnecting...', 'reconnecting');
        t.check(page.pauseBannerShown(), 'the pause banner stays while reconnecting');
        t.check(page.el('resumeBtn').disabled, 'Resume waits for the socket');
        await page.clock.advance(1000);
        const s2 = page.socket;
        t.check(s2 !== s1, 'a new socket');
        s2.serverOpen();
        t.same(s2.config().reconnect, true, 'an automatic reconnect sends reconnect: true');
        s2.serverMessage({ type: 'ready', session_id: '123456', listener_count: 3, paused: true });
        s2.serverMessage({ type: 'auto_paused', reason: 'no_speech', after_s: 900 });
        await flush();
        t.same(page.status(), 'Paused', 'still paused after the reconnect');
        t.check(page.pauseBannerShown(), 'the banner is shown');
        t.check(!page.el('resumeBtn').disabled, 'Resume is enabled on the new socket');
        t.same(page.toast(), 'Reconnected. The broadcast is still paused.', 'the reconnect toast says so');
        t.same(page.recorders.length, 1, 'no recorder for a paused room');
        await page.clock.advance(60000);
        t.same(s2.audio().length, 0, 'no audio on the new socket while paused');
        t.same(page.sockets.length, 2, 'no further reconnect');

        await page.toggleMute();
        await page.toggleMute(); // mute and unmute while paused: nothing starts
        await page.clock.advance(2000);
        t.same(page.recorders.length, 1, 'unmute while paused starts no recorder');
        t.same(s2.audio().length, 0, 'and sends nothing');
        t.same(page.status(), 'Paused', 'still paused');
        await page.toggleMute(); // muted when Resume is pressed
        await page.click('resumeBtn');
        t.same(s2.messages().filter((m) => m.type === 'resume').length, 1, 'resume sent on the new socket');
        s2.serverMessage({ type: 'resumed' });
        await flush();
        t.same(page.status(), 'Mic muted', 'resumed, muted');
        await page.clock.advance(2000);
        t.same(s2.audio().length, 0, 'muted: nothing sent');
        t.same(page.recorders.length, 1, 'the recorder waits for unmute');
        await page.toggleMute();
        await page.clock.advance(1000);
        headerFirst(t, s2, 'after Resume and unmute');
        t.same(page.status(), 'On air', 'on air');
    },

    // Fix 24: the screen may sleep while the room is auto-paused (a phone forgotten on the lectern drained
    // its battery). The wake lock goes at the pause, isn't taken again on return to the page or on a
    // reconnect while paused, and comes back with "resumed".
    async wake_lock_released_while_paused(t) {
        const page = await t.load(pagePath);
        const held = () => page.wakeLock.sentinels.filter((s) => !s.released).length;
        const s1 = await page.goLive();
        t.same(held(), 1, 'on air: the wake lock is held');

        s1.serverMessage({ type: 'auto_paused', reason: 'no_speech', after_s: 900 });
        await flush();
        t.same(held(), 0, 'paused: the wake lock is released');
        const requested = page.wakeLock.sentinels.length;
        await page.setVisibility('hidden');
        await page.setVisibility('visible');
        t.same(page.wakeLock.sentinels.length, requested, 'paused: not taken again on return to the page');

        s1.serverClose(1006); // a reconnect while paused
        await page.clock.advance(1000);
        const s2 = page.socket;
        s2.serverOpen();
        s2.serverMessage({ type: 'ready', session_id: '123456', listener_count: 0, paused: true });
        s2.serverMessage({ type: 'auto_paused', reason: 'no_speech', after_s: 900 });
        await flush();
        t.same(page.status(), 'Paused', 'reconnected, still paused');
        t.same(page.wakeLock.sentinels.length, requested, 'paused: not taken again by the reconnect');
        t.same(held(), 0, 'paused: none held');

        await page.click('resumeBtn');
        t.same(held(), 0, 'Resume pressed: not before the server answers');
        s2.serverMessage({ type: 'resumed' });
        await flush();
        t.same(page.status(), 'On air', 'resumed: on air');
        t.same(held(), 1, 'resumed: the wake lock is taken again');

        await page.setVisibility('hidden');
        await page.setVisibility('visible');
        t.same(held(), 1, 'on air: taken again on return to the page');
    },

    // Resume can't reopen speech recognition (key, credit): the error is shown, the room stays paused,
    // nothing reconnects, and Resume can be pressed again.
    async resume_failure_stays_paused(t) {
        const page = await t.load(pagePath);
        const s1 = await page.goLive();
        s1.serverMessage({ type: 'auto_paused', reason: 'no_speech', after_s: 20 });
        await flush();
        t.check(page.el('pauseText').textContent.startsWith('Paused after 20 seconds without speech'), 'the server\'s limit is shown');
        await page.click('resumeBtn');
        s1.serverMessage({ type: 'error', code: 'stt_unavailable', message: STT_KEY_ERROR });
        await flush();
        t.check(page.errorShown() && page.errorText() === STT_KEY_ERROR, 'the error is shown');
        t.check(!page.el('errorSettingsLink').classList.contains('hidden'), 'with the Settings link');
        t.same(page.status(), 'Paused', 'still paused');
        t.check(page.pauseBannerShown(), 'the banner stays');
        t.check(!page.el('resumeBtn').disabled, 'Resume can be pressed again');
        await page.clock.advance(120000);
        t.same(page.sockets.length, 1, 'no reconnect');
        t.check(!s1.closedByPage(), 'the socket stays open');
        t.same(page.recorders.length, 1, 'no recorder');

        await page.click('resumeBtn');
        t.check(!page.errorShown(), 'the error goes with the next Resume');
        t.same(s1.messages().filter((m) => m.type === 'resume').length, 2, 'a second resume');
        s1.serverMessage({ type: 'resumed' });
        await flush();
        await page.clock.advance(1000);
        t.same(page.status(), 'On air', 'on air');
        t.same(page.recorders.length, 2, 'a new recorder');
    },

    // The 6 h cap: a final message, no reconnect, the wake lock released; Start begins a new broadcast
    // (reconnect: false). A 4410 close alone (the message was missed) is final too.
    async broadcast_cap_is_final_and_start_begins_a_new_one(t) {
        const page = await t.load(pagePath);
        const s1 = await page.goLive();
        s1.serverMessage({ type: 'broadcast_ended', reason: 'max_duration', after_s: 21600, message: CAP_TEXT });
        s1.serverClose(4410);
        await flush();
        t.same(page.status(), 'Standby', 'stopped');
        t.check(page.errorShown() && page.errorText() === CAP_TEXT, `the server's message is shown: ${page.errorText()}`);
        t.check(!page.reconnectButtonShown(), 'no Reconnect button');
        t.check(page.wakeLock.sentinels.every((s) => s.released), 'the wake lock is released');
        await page.clock.advance(5 * 60000);
        t.same(page.sockets.length, 1, 'no reconnect');

        const s2 = await page.goLive();
        t.same(s2.config().reconnect, false, 'Start: a new broadcast');
        t.same(page.status(), 'On air', 'live again');
        t.check(!page.errorShown(), 'the message is gone');

        s2.serverClose(1006); // dropped, and the reconnect is refused at the cap
        await page.clock.advance(1000);
        const s3 = page.socket;
        s3.serverOpen();
        t.same(s3.config().reconnect, true, 'the reconnect continues the broadcast');
        s3.serverClose(4410);
        await flush();
        t.same(page.status(), 'Standby', '4410 is final');
        t.check(page.errorText().includes('The broadcast ended'), `the end is shown: ${page.errorText()}`);
        await page.clock.advance(5 * 60000);
        t.same(page.sockets.length, 3, 'no attempt after 4410');
    },
};

runScenario(scenarios, scenarioName);
