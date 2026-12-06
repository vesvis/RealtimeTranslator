# Round 6 Review Fixes (2026-12-06)

Source: `app-review-round6.md`. One fix agent per item, sequentially, each committed on its own.

- [x] **Fix 1 — Test safety net (F1, F2)**:
  - `tests/test_buffer_sync.py`:
    - Always runs the static JS checks next to the live Node run, and the static checks now include the filler-word list.
    - Compares `FlushResult.history` between Python and JS.
    - Takes `--js-engine PATH`.
    - Supports `known_drift` fixture entries: reported, not failing, and failing once the drift is gone.
  - `tests/shared_buffer_cases.json`:
    - 6 new buffer cases: an 8-flush history cap, `lakin`/`therefore` clause splits, shared abbreviations, a 45-word run-on at the 42-word limit, and a sentence-silence flush.
    - 6 lone-filler cases. `Iı` is marked known drift: Python keeps it, JS drops it (F3).
  - New `tests/test_pipeline_delivery.py` covers FIFO order, the per-item voice deadline with cancel, dead-listener pruning with the host count, and the voice-failure warning.
  - New `tests/test_providers_fallback.py` covers the 404 fallback with sticky skip, the 400 `max_tokens` retry, and a 429 being raised.
  - `tests/_pinned_env.py` pins the tier settings so a local `.env` can't change results. The test command is in `AGENTS.md`.
  - **Verified:**
    - `python -m unittest discover -s tests -v`: 8 tests OK. Parity: 16 cases and 14 minimum-content checks, 1 known drift.
    - All 14 of the reviewer's JS mutations now fail the parity run (the live run used to catch 5). A temporary copy with `hardMaxWords = 48` fails it.
    - 7 in-memory regressions of `server.py`/`providers.py` each fail a new test.
    - The new tests pass with a conflicting tier environment.
    - `/health` returns 200 and `verify_security.py` passes.
- [x] **Fix 2 — Remove the unauthenticated `/ws/personal` endpoint (D1)**:
  - `server.py`:
    - Deleted the `/ws/personal` handler (no page used it; it never called `verify_host_token` and could spend the server's Soniox/Inworld keys).
    - Removed what only it used: `Session.is_personal` and its branches (`_notify_warning`, `_process_task`, the base64 JSON path in `_deliver_audio`, `discard_session_if_idle`), `_active_personal_sessions` / `_personal_sessions_by_id` and their shutdown cleanup, `validate_session_id(allow_reserved=...)` (the reserved `PERSONAL` id), and `TranslationBuffer.get_word_count`.
    - The startup banner no longer claims strict BYOK unconditionally. New `server_key_fallback_providers()` names the providers (soniox and/or inworld) whose server key from the environment would be used, never the key itself. The fallback behaviour is unchanged.
  - `verify_security.py`: the `/ws/personal` BYOK check now asserts the handshake is refused (HTTP 4xx); `/ws/personal` left the Origin check list; the `PERSONAL` room-code check stays (relabelled as formerly reserved).
  - New `tests/test_security_surface.py`: only `/ws/host` and `/ws/listener` exist, `PERSONAL` is not a room code, the fallback-provider list for each stack, and the banner (names providers, never prints key values, claims strict BYOK only when no server key would be used).
  - **Verified:**
    - `python -m unittest discover -s tests -v`: 16 tests OK, parity passes (16 cases, 14 minimum-content, 1 known drift).
    - `/health` 200 and `verify_security.py` all pass (`/ws/personal` handshake refused with HTTP 403).
    - The new `verify_security.py` check fails against the pre-change `server.py`.
- [x] **Fix 3 — Trusted client IP and per-IP limits that fit shared Wi-Fi (A1, A2)**:
  - `server.py`:
    - `_client_ip` no longer trusts uvicorn's rewrite. It uses `CLIENT_IP_HEADER` when set and valid, else the `TRUSTED_PROXY_HOPS`-th `X-Forwarded-For` entry from the right, else the socket peer. Values are validated and normalized with `ipaddress` (IPv6, `[v6]:port`, `v4:port`, IPv4-mapped); garbage falls back. Defaults: no header, 0 hops (socket peer). IPs are never logged.
    - Listener sockets have their own per-IP cap, `MAX_LISTENER_WS_PER_IP` (default `MAX_LISTENERS_PER_SESSION`, 200); host sockets keep `MAX_WS_PER_IP` (20).
    - The invalid-code limiter is still checked before the room lookup, but `RecentRoomJoins` remembers, per IP, the codes joined in the last 2 hours (at most 5000 IPs × 20 codes, swept every minute). A limited IP may still join those. Other codes it tries while limited use a budget of 30 per minute; once that runs out the exemption stops too, so the remembered codes can't be found by guessing at full speed. Misses no longer grow the limiter's list once an IP is limited.
  - `render.yaml`: `--no-proxy-headers` instead of `--proxy-headers --forwarded-allow-ips "*"` (nothing reads the forwarded scheme), `CLIENT_IP_HEADER=CF-Connecting-IP` and `TRUSTED_PROXY_HOPS=1`, with the reasoning and the production check in comments. Render doesn't document its proxy headers, so the owner must run that check after deploying.
  - `static/js/listener.js`: close code 4029 now shows "Busy — retrying in N s..." and retries after 15 s, 30 s, then every 60 s; the count resets once a join succeeds. Other close codes are unchanged.
  - `verify_security.py`: new last check sends 11 unknown codes with one faked client IP (`X-Forwarded-For` leftmost, `CF-Connecting-IP`, `True-Client-IP`) and one with another; the last must be 429. `VERIFY_TRUSTED_PROXY_HOPS` (default 1) sets how many fixed proxy entries go on the right.
  - New `tests/test_client_ip_limits.py` (20 tests): `_client_ip` sources, spoofed leftmost entries, 1 and 2 hops, split header lines, missing/short header, garbage, IPv6; separate listener/host caps; join memory expiry, pruning and bounds; limited IP rejoins a known room, is refused a new code, loses the exemption after 30 more guesses, and misses stay bounded (fake WebSockets through `listener_websocket`).
  - **Verified:**
    - `python -m unittest discover -s tests -v`: 36 tests OK. Each of 8 in-memory mutations of the new server code fails at least one new test.
    - Server on 127.0.0.1:8791 (`TRUSTED_PROXY_HOPS=1`, `--no-proxy-headers`): `/health` 200, `verify_security.py` all pass; listener WS with rotating leftmost XFF gives ten 4004 then 4029. The new check also passes with default uvicorn settings and fails against the old `--proxy-headers` + `FORWARDED_ALLOW_IPS=*` setup.
    - Browser: `/listen` with `listener.js` force-refreshed contains the retry; with the loopback IP miss-limited, `/listen/482917` shows "Busy — retrying in 15 s...", then "30 s" after the first retry; 0 console errors.
- [x] **Fix 4 — Close listeners dropped from the broadcast, and stop one slow phone delaying the room (A4)**:
  - `server.py`:
    - Each listener gets a `ListenerOutbox`: a bounded queue (`LISTENER_QUEUE_MAX_FRAMES` = 32, above the 20-item delivery burst) drained in order by its own sender task, created on the listener's first broadcast. `_broadcast_raw_to_listeners` only queues, so the delivery worker never waits for a slow phone.
    - A send that fails or takes longer than `LISTENER_SEND_TIMEOUT_S` (5 s), or a full queue, calls `_drop_listener`: the listener leaves `listener_ws_set`, its sender stops, the host gets the new count, and the socket is closed with 1013 in a tracked background task (`_listener_tasks`), bounded by `LISTENER_CLOSE_TIMEOUT_S` (3 s), that never raises. `listener.js` treats 1013 like any transient drop ("Connection dropped. Reconnecting in 2s..."), so no static files changed.
    - `listener_websocket`: the `finally` uses `_detach_listener` (also stops the sender); a `pong` that fails because the server already closed the socket ends the loop quietly instead of logging a warning. The IP slot is still released once.
  - New `tests/test_listener_broadcast.py` (9 tests): failed and hung sends drop and close with 1013 and notify the host; healthy listeners get a 24-frame burst in order; a slow listener doesn't delay a healthy one; a full queue drops and closes; a close that hangs or raises stays quiet; `listener_websocket` cleans up once after the server closes the socket (also when the close hangs).
  - **Verified:**
    - `python -m unittest discover -s tests -v`: 45 tests OK, parity passes. Each of 10 in-memory mutations of the new code fails at least one new test.
    - Server on 127.0.0.1:8794: `/health` 200, `verify_security.py` all pass.
    - Real uvicorn + websockets, one healthy listener and one raw-socket listener that stops reading (send timeout set to 1 s): the stalled one is dropped after 1.5 s and reads close code 1013 once it resumes; the endpoint cleans up once (host counts 1, 2, 1, 1); the healthy one gets 58/58 frames in order with a 0.23 s max gap; no warnings. The same script on the previous commit: the stalled socket is never closed, and the healthy listener stalls 5.2 s and gets 33 frames.
- [x] **Fix 5 — Show translation and voice failures to the host and listeners, and recover lost text (A6)**:
  - `providers.py`: `classify_failure` / `classify_exception` name failures retrying can't fix: `quota` (402, or 401/403/429 naming quota, billing or credit, incl. `insufficient_quota`, `credit_balance_exhausted`, ElevenLabs 401 `quota_exceeded`) and `auth` (other 401/403). Timeouts, network errors, 5xx and plain 429 rate limits (even ones linking to a billing page) stay transient. `ProviderFailure(provider, kind)` carries only those labels. `elevenlabs_tts` / `inworld_tts` raise it for fatal statuses and still return None (after retries) for transient ones. `is_retryable_tts_exception` shares the status/body helper (unchanged behaviour).
  - `server.py`:
    - `translate_text`, `generate_openai_audio` and `generate_deepgram_audio` raise `ProviderFailure` (`from None`, so the SDK error isn't chained) for fatal failures; `generate_speech` passes it on, and a Deepgram failure still falls back to OpenAI for non-English targets.
    - `TranslationProcessor`: a fatal translation or voice failure sends the host one sticky `service_status` (fixed text: "the OpenAI account has run out of credit…", "ElevenLabs did not accept the API key…") and listeners one (`Translation temporarily unavailable` / `Voice unavailable — captions continue`), once per condition; the stage's next success sends `ok: true` to both. Voice failures still deliver captions; transient failures keep today's host `warning`.
    - A transient translation failure keeps the chunk (≤ 40 words and ≤ 15 s of speech) and puts it in front of the next task if that starts within 15 s of the failure and is the same speaker: the earlier `spoken_at`, `src_start_s` and `speaker_gap_s` are kept, and the chunk is removed from the task's `[PREVIOUS_SOURCE]` history so it is translated once. Otherwise (or after a fatal failure) it is dropped with an info log (word count and span, no text).
    - A joining listener gets the current notices after `session_info`; a host connect forgets old failures (new keys) and re-sends any reported during the connect after the "live" status.
  - `static/host.html`: `warning` → toast, one per distinct message per 30 s; `service_status` → a sticky `banner-warning` (with a Settings link) listing the stopped stages, removed with a "… is working again." toast; cleared on Start.
  - `static/listener.html` / `static/js/listener.js`: a `#serviceNotice` banner shows the stopped stages while the pill stays "Live"; cleared on `ok: true`, on every room `status` message and on reconnect. Old clients ignore the new `service_status` type.
  - Not done (owner decision): a pre-flight key test on Start (one paid request and extra start-up delay). `static/js/personal-engine.js` has the same lost-chunk gap (a failed segment stays in source history and is never translated); unchanged here.
  - New `tests/test_failure_reporting.py` (22 tests): classification table incl. real `openai` exception classes; the provider helpers raise only for fatal failures; one host error and one listener notice across 3 failing segments, cleared by success; fatal voice keeps captions; transient voice/translation still warn; carry once with the earlier `spoken_at`/timing and no duplicate context; drops for > 40 words, > 15 s of speech, too late, another speaker, fatal; no provider response text reaches host or listeners; late-joining listener and host-reconnect resend.
  - **Verified:**
    - `python -m unittest discover -s tests -v`: 67 tests OK, parity passes. Each of 17 in-memory mutations of the new code (incl. both delivery-lane branches) fails at least one new test.
    - Server on 127.0.0.1:8797: `/health` 200, `verify_security.py` all pass.
    - Browser (test instance on 8798 with `HOST_LOGIN_REQUIRED=false`, assets force-refreshed, 0 console errors): `/host` with a stubbed WebSocket/audio capture shows one toast for repeated warnings (not re-shown inside 30 s), the banner for one and two stopped stages, clears per stage with toasts, and clears on a new Start; `/listen/<code>` connects to the real server, then through a stubbed socket shows the notice under a "Live" pill, keeps captions, and clears on `ok`, room status and reconnect.
- [x] **Fix 6 — The host reconnects by itself, and the owner's newest connection takes the room over (A3)**:
  - `server.py` (`host_broadcast_ws`):
    - Same owner (verified `host_uid`, or the host secret when login is off; the ownership check is unchanged) and `host_ws` still set: once the new connection's speech stream is up, it becomes `host_ws` and the old socket is closed with `HOST_TAKEOVER_CLOSE_CODE` 4010 ("Taken over by a new connection") in a tracked task bounded by `HOST_CLOSE_TIMEOUT_S` (3 s) that never raises. The 4009 refusal is gone; a failed ownership check is still refused with `session_not_found` / 4004.
    - Each host connection gets an arrival number; `Session.host_conn_id` holds the newest owner's. An older connection reaching the lock after a newer one took the room (e.g. a slow sign-in check) is closed with 4010 before opening a speech stream.
    - The old handler's `finally` clears `host_ws`/`is_live` only if it still owns the room, still flushes its own pending text (translated as before), cancels only its own watchdog/keepalive and finishes only its own stream, and sends listeners "paused" (and checks for an idle room) only if `session.host_ws is None` at that point. A takeover during its start-up logs at info, and sends nothing to the closed socket.
    - Host errors carry codes for the page: `stt_failed` (speech recognition stopped mid-session), `stt_unavailable` (it couldn't start) and `server_error`.
  - `static/host.html`:
    - Once a broadcast has gone live, a non-terminal close, a retryable server error or 45 s without any message (pongs every 20 s; checked every 5 s) starts an automatic reconnect: 1, 2, 4, then every 8 s, giving up after 2 minutes with today's Reconnect button. The mic stream, the wake lock, the transcript, the timer and the listener count stay; each new socket gets a fresh MediaRecorder (new WebM header) and the same config message, with a fresh `getIdToken()`. Events from older sockets are ignored.
    - After a server error the still-open socket is kept until the new one is ready (the server's takeover closes it), so listeners don't see "paused" in between and its last sentence still reaches the page.
    - Close codes: terminal (no automatic reconnect) 4000, 4001, 4003, 4004, 4008, 4009, 4010, 4403, 4429, and the user's Stop; retried 1000/1001/1005/1006/1011/1012/1013, 4029 and any other code. 4010 shows "This broadcast continued in another tab or device. Press Start broadcast to take it back here." The first connect (before "ready") keeps today's behaviour.
    - New `#reconnectBanner` (`banner-warning`, full width) "Reconnecting — listeners can't hear you." plus the reason, an amber "Reconnecting..." pill and the Stop button; cleared with a "Reconnected" toast on `ready`.
  - New `tests/test_host_takeover.py` (11 tests, fake sockets and a fake speech stream through `host_broadcast_ws`): takeover closes the old socket with 4010 and keeps the room live without "paused"; the old connection's pending text is still translated and reaches the new host; a late older connection is refused before opening a stream; a reconnect that lands while the old handler is still finishing isn't undone; a takeover during start-up ends without an error log; a half-open socket's close is bounded and quiet; a different owner gets 4004 and the owner is untouched; a normal disconnect still sends "paused"; `stt_failed` reaches the host; login off uses the host secret (wrong, missing, or only a sign-in token → 4004).
  - **Verified:**
    - `python -m unittest discover -s tests -v`: 78 tests OK, parity passes. Each of 12 in-memory mutations of the new server code fails at least one new test; against the previous `server.py` the 8 new-behaviour tests fail and the 3 unchanged-behaviour tests pass.
    - Server on 127.0.0.1:8811: `/health` 200, `verify_security.py` all pass.
    - Real uvicorn + websockets with a fake speech stream (scratch server on 8812, `HOST_LOGIN_REQUIRED=false`, placeholder keys, no provider calls): A gets 4010 when B connects; a wrong secret gets 4004 and B stays; a half-open raw-socket owner is replaced at once (its handler ends 13 s later: the 3 s bound plus websockets' 10 s close timeout); the listener's `is_live` sequence has "paused" only on normal ends.
    - Browser (`/host` force-refreshed from the 8812 server, 0 console messages): with a stubbed WebSocket, 1006 shows the banner and opens a second socket after ~1 s with the same config and a second MediaRecorder on the same stream, the wake lock never released; 4001 and 4010 don't reconnect; shifting `Date.now` by 50 s fires the watchdog within one tick; `stt_failed` keeps the old socket until the new one is ready; give-up after 2 minutes shows Reconnect. With the real WebSocket: a server STT close made the page reconnect in ~1 s with a fresh recorder (audio reached the new stream), the old socket got 4010, and a listener saw no "paused"; a second socket with the room's secret took over and the page showed the 4010 message without reconnecting.
    - Not verified: a real Deepgram stream, the signed-in (Firebase token) reconnect path in a browser (covered by the server tests only), real mobile network handovers, iOS Safari.
- [x] **Fix 7 — A listener reconnect keeps buffered speech, and dead sockets are detected (A5)**:
  - `static/js/listener.js`:
    - The close handling moved into `handleSocketClosed(code)`. Only a terminal close (`TERMINAL_CLOSE_CODES`: 4000 invalid code, 4004 room not found) or leaving stops the player and releases the wake lock. Every retried close (1006, 1013, 4029, offline, anything else) keeps the player's queue, the caption on stage, the playing entry and the wake lock, so audio already received plays out on its fixed timeline while the page reconnects. The playing chip is no longer hidden on a retried close. Retry delays, the 4029 schedule and all messages are unchanged.
    - `onopen`/`onmessage`/`onclose` return early for a socket that is no longer the current one, so a late close from a replaced socket can't stop playback or schedule a second reconnect.
    - Dead-socket watchdog (`startHeartbeat`/`stopHeartbeat`): ping every 25 s as before; any message (audio, JSON, "pong") refreshes `lastMessageAt`; checked every 5 s, and after 60 s of silence the socket is retired (`websocket = null`, `close()`) and reconnected through the normal path (as a 1006). It starts with each socket, so a hung connect is caught too, and it stops on every close and on leaving.
    - Checked, unchanged: a reconnect's `session_info` (same `target_delay_s` is a no-op), `status` live and `service_status` don't touch the player; `status` "paused" doesn't stop playback (buffered audio plays out), it only hides the playing chip until the next clip starts.
  - New `tests/test_listener_reconnect.py` + `tests/listener_reconnect_harness.js` (8 tests, 12 Node scenarios): listener.js in a Node vm with a fake DOM, WebSocket, player, wake lock and clock. Covers retried closes (1006, 1013, 4029 at 15 s, offline then `online`), terminal 4004/4000, host pause, leaving (no timers left), replaced sockets' late open/message/close, the watchdog firing at 60 s (and the dead socket's close arriving during the 2 s wait not doubling the backoff), staying quiet for 10 minutes of pongs, and a hung connect. Skipped without Node.
  - **Verified:**
    - `python -m unittest discover -s tests -v`: 86 tests OK, parity passes. Against the previous `listener.js` the 7 new-behaviour scenarios fail and the 5 unchanged-behaviour ones (4004, 4000, pause, leave, pongs) pass; each of 8 mutations (each stale guard, the message timestamp, the watchdog's `websocket = null`, 4004 in the terminal set, stopping the heartbeat on leave/close) fails at least one scenario.
    - Server on 127.0.0.1:8821: `/health` 200, `verify_security.py` all pass.
    - Browser (`/listen/<code>` from a scratch server on 8822 with `HOST_LOGIN_REQUIRED=false`, no `.env`, placeholder keys; `listener.js` force-refreshed and the served file checked; 0 console messages on a fresh load): audio unlocked with a real click, then 2.5 s tone clips fed through the page's own message handler. A client close of the current socket kept the queue (2) and the caption on stage, released no wake lock, reconnected in 2 s, and the queued clips played exactly on their timeline slots after the reconnect; late open/message/close events from two replaced sockets changed nothing; shifting `Date.now` by 61 s made the watchdog close the socket at the next tick and reconnect in 2 s with the queue and wake lock kept, and the clips still played on time; ~27 minutes on one socket with only pongs/server pings (longest gap 30 s, including a hidden, throttled stretch) never fired it; a real 4004 on a reconnect emptied the queue, released the wake lock and showed "Room not found" with no further sockets. A real browser network outage during the check (sockets closed 1006, connects failed, then `offline`/`online` events) was retried on the 2/4 s backoff with one socket at a time, and the `online` event reconnected.
    - Not verified: real phones (iOS Safari, Android Chrome), a real Wi-Fi to cellular handover, a server-side 1013 drop in the browser (covered by the Node scenario).

---

# Task Plan: Mobile UX Fixes for iPhone (2026-12-05)

Source: screen recording of the live app on an iPhone 16 (393×852pt, Safari, ~660pt usable with Safari's bars).
Each fix is done by one subagent, sequentially; each is reviewed, verified at 393×852 and committed on its own before the next starts.

## Constraints
- Desktop layouts (≥768px, and the Studio left rail ≥960px) must look and behave exactly as before.
- All three design directions (`precision`, `editorial`, `studio`) and both surfaces (light/dark) must keep working.
- Shared `.app-nav` stays identical across every `static/*.html` page (see `tasks/lessons.md`, 2026-12-03).
- No server, auth or BYOK changes.

## Plan
- [x] **Fix 1 — Single-row mobile nav** (`static/css/styles.css`): below 768px the five links wrap into a 3+2 grid under a brand row with the Dark button, making a ~150pt sticky header (~23% of the screen). Replace it with one row of five equal tabs (icon above label), hide the brand row and the surface toggle on phones (the toggle already lives in Settings → Appearance). Target: header ≤ ~64pt + safe-area.
- [x] **Fix 2 — Personal transcript space** (`static/personal.html`): on first load the transcript gets ~70pt (one line). Persist the headphones-notice dismissal, make the transcript fill the remaining viewport height instead of a fixed `clamp()` box inside a scrolling page (no nested scroll at rest), and keep the voice summary from taking its own line. Target: transcript ≥ ~40% of the viewport at 393×660.
- [x] **Fix 3 — Host keeps the screen awake** (`static/host.html`): Personal and Listener request a Screen Wake Lock; Host doesn't, so iPhone auto-lock suspends the mic and silently ends the broadcast. Request the wake lock while live, release on stop, re-acquire on `visibilitychange`, and show a short "keep this screen open" note while live on touch devices.
- [x] **Fix 4 — Host native Share button** (`static/host.html`, `static/js/theme.js` icon): on phones the share-link field shows only `https://ula-`. Below 768px replace the field + copy button with one Share button (`navigator.share`, falling back to copy) and enlarge the room-code chip; desktop keeps the field + copy button.
- [x] **Verify** each fix in the browser at 393×852 and at desktop width (served from a local `uvicorn` with `HOST_LOGIN_REQUIRED=false`), with no console errors.

## Review / Verification
- Commits: `d8b5441` (nav), `df2ca2a` (Personal), `cffc758` (Host wake lock), `95dcf03` (Host Share).
- Phone nav header: ~151px → 57px + safe-area, one row at 320–430px in all directions/surfaces.
- Personal transcript at 393×660: ~200px with scroll-in-scroll → 352px (53%), page doesn't scroll at rest; 246px (44%) at 375×553.
- Host: wake lock acquired on go-live, released on every stop path and `pagehide`, re-acquired on return; lost mic while hidden → error banner with Reconnect. Exercised with in-page stubs (no keys).
- Host share: `navigator.share` payload, AbortError, copy fallback and the no-share/no-clipboard → QR modal path checked with stubs.
- All pages return 200 and load with no new console errors at 393×852; Host and Personal at 1280×800 match the pre-change layout.
- Not verified: real iOS Safari / Android Chrome (safe-area insets, `100dvh` with collapsing toolbars, real wake lock grant, real share sheet).
- Known leftovers: Host muted state wraps the listener chip at 360px (fits at 393px); Compare (6 links) ellipsizes labels at 320px.

---

# Task Plan: Improve Realtime Translation & TTS Pipeline (Eliminate Unnatural Pauses While Preserving/Improving Translation Quality)

## Hard Constraints
- **Never reduce translation quality** (faithfulness, Risale-i Nur/domain accuracy, cross-chunk continuity, idiomatic clarity).
- **Generalize across diverse recordings**: test every candidate improvement across 5 diverse 60s clips + 2 unseen 120s held-out clips across 2 different speakers (9 minutes total).
- **Preserve Host Auth, Strict BYOK, and non-secret logging guardrails**.

## Plan
- [x] Audit full pipeline (`server.py`, `providers.py`, `static/js/personal-engine.js`, `static/js/listener.js`, `static/personal.html`, `static/host.html`) and inspect sample recordings.
- [x] Run baseline live pipeline benchmark across 5 diverse 60s clips (real Deepgram Nova-3 STT traces, `gpt-6.1-terra`, OpenAI `tts-1` & Deepgram `aura-2`, rendered listener audio waveforms).
- [x] Experiment Phase 1 — STT & Smart Segmentation (`endpointing=500`, interim-aware activity tracking, sentence-preserving `TranslationBuffer`, clause-boundary splitting, diarization flicker guard).
- [x] Experiment Phase 2 — Translation Continuity & Models (`gpt-6.1-terra` vs `gpt-4.1` blind quality check; kept `gpt-6.1-terra`; added `[PREVIOUS_TRANSLATION]` continuity anchor, removed `||` / trailing `...`, `temperature=0.2`).
- [x] Experiment Phase 3 — Pipelined Concurrent Translation+TTS, Closed-Loop Speaking Rate (`gpt-4o-mini-tts` + interpreter instructions + actual MP3 duration feedback), and Client Adaptive Playout Engine (silence trimming, double-buffered preloading, startup cushion, pitch-preserved rate smoothing).
- [x] Validate on 2 unseen 120-second held-out recordings across both speakers (generalization check).
- [x] Implement verified upgrades across `providers.py`, `server.py`, `static/js/audio-utils.js`, `static/js/listener.js`, `static/js/personal-engine.js`, and `static/personal.html`.
- [x] Bring `/compare` (`static/compare.html`) to full parity with Host & Personal (`AdaptiveAudioPlayer` live + replay, `openaiTtsModel`, `endsSentence`, matching buffer ceiling default).
- [x] Eliminate voice noise/metallic artifacts & remaining mid-lecture pauses diagnosed from user audio sample:
  - Always send `speed=1.0` to `gpt-4o-mini-tts` (OpenAI's post-hoc DSP time-stretcher adds buzz whenever `speed != 1.0`) with verified studio-clean structured `OPENAI_TTS_INSTRUCTIONS`.
  - Remove client-side WSOLA slowdown (`minPlaybackRate=1.0`, catch-up only `1.05x` above `13s` lag) for bit-clean `1.0x` playback.
  - Add playback-time **Elastic Natural Inter-Sentence Breaths** (`150ms -> 580ms` at periods when buffer drops below `8.5s`, `0ms` extra on mid-sentence clauses) + deeper startup cushion (`10.5s` / `11.5s` hold) + tighter `TranslationBuffer` sentence flushing (`timeout=8.5s`, `sentence_age=2.0s`, `sentence_clean=3.2s`).
- [x] Implement Batch 1 + Batch 2 from Opus + Gemini review across 4 parallel subagents:
  - Default TTS aligned to OpenAI (`gpt-4o-mini-tts`) across `providers.py`, `server.py`, `static/js/personal-engine.js`, `static/host.html`, `static/personal.html`, `static/compare.html`.
  - Quality-first 16–17s budget `TranslationBuffer` (`timeout=13.0s`, `clause_split=10.5s/26w` on true clause conjunctions only, ordinal/abbreviation-safe sentence splitter, short 1–2 word Turkish final verbs merged/preserved instead of dropped, stronger Host diarization `>=8w` or 2 consecutive finals, softened Rule 2 + 5/4 context).
  - Resilience: P2 transient TTS retries (`429`/`5xx`, never `401`/`403`/quota), P4 session-sticky OpenAI `403`/`404` fallback + mid-sentence prosody continuation cue, P5 `_buffer_watchdog_loop` `try` moved inside `while True`.
  - Timeline & pacing: Deepgram/Soniox word timestamps (`src_start_s`/`src_end_s`/`speaker_gap_s`), per-sentence concurrent TTS for multi-sentence chunks, and unified `AdaptiveAudioPlayer` timeline scheduler (`max(src_start + D, prev_end + breath)`, `D=16s`, pure `1.0x` audio, `1.07x` catch-up above `15s`, `maxQueueSize=24`, mid-sentence zero-pause guard).
  - Cross-language parity suite: `tests/shared_buffer_cases.json` + `tests/test_buffer_sync.py`.
- [x] Run full verification loop (`py_compile`, imports, unit tests, `tests/test_buffer_sync.py`, `/health`, `/api/config`, `verify_security.py`, live browser check on `/compare`, `/personal`, `/listen`, `/`, diff/secret audit).
- [x] **Round 3 / Round 4 Sequential Pipeline Fixes** (commits `8d41bf4`, `1c02b0e`, `d8c4c9d`, plus Step 4 live JS parity):
  - [x] **Step 1 — Buffer age clock, short-sentence merge, `FlushResult`, splitter parity** (`8d41bf4`): Stamped `spoken_at` per final (`arrival - (final_end_s - word_start_s) - STT_LATENCY_S`, `0.6s`) in both `server.py` and `static/js/personal-engine.js`, carried remainder `spoken_at` across partial flushes without resetting age, merged held `<3`-word short sentences with following text (inheriting the short sentence's `spoken_at`/`src_start_s` and the merged block's `ends_sentence`), replaced `last_emit_meta` side channel with 5-tuple-compatible `FlushResult`, summed active `speech_dur_s` excluding pauses, aligned `split_next_sentence` / `splitNextSentence` on `COVID-19. Next sentence.` vs numeric ordinals/abbreviations, and added Round 3 repro cases to `tests/shared_buffer_cases.json` (both ≤ `13.0s`).
  - [x] **Step 2 — Fixed-delay playback timeline via `spoken_age_ms`** (`1c02b0e`): Emitted `spoken_age_ms = now - spoken_at` on server audio/caption frames (no clock sync needed), derived `D = DEFAULT_BUFFER_CEILING_S (13.0s) + PROCESSING_ALLOWANCE_S (5.0s) = 18.0s` (`compute_target_delay_s` / `AudioUtils.computeTargetDelaySec`), scheduled clips at `max(local_spoken_at + D, prev_end + breath)` with no `1.2s` cap, `D + 10s` (`28s`) sanity cap, zero mid-sentence wait guard, late-item play-immediately without shifting later slots, and `1.0x` playback rate when on-time (ramping up to `1.07x` only when `>2s` behind slot).
  - [x] **Step 3 — Per-item creation-time TTS deadline & client retry isolation** (`d8c4c9d`): Kept shared OpenAI translation client at `max_retries=1, timeout=12.0s` while isolating OpenAI TTS calls with `client.with_options(max_retries=0, timeout=10.0)`, enforced a `10.0s` overall per-item TTS deadline measured from task creation time (`TTS_ITEM_DEADLINE_S = 10.0` / `TTS_ITEM_DEADLINE_MS = 10000`) with per-item cancellation / `AbortController` and caption-only fallback, and preserved single transient retry (excluding quota `429`) on translation (`chatOnce` / `translateSegment`).
  - [x] **Step 4 — Live Node.js JS parity execution & pacing/ratio record**: Installed SHA-256-verified Node.js LTS `v26.14.0` user-locally (`%LOCALAPPDATA%\Programs\nodejs\node.exe`), updated `tests/test_buffer_sync.py` Node discovery + version logging + fixed `JS_HARNESS` `process.argv.slice(1)` indexing for `node -e`, verified **LIVE** Python == JS parity (`0.0` float diff across all 10 cases / 26 flushes + 8 `minimum_content` cases), verified `audio-utils.js` (Step 2) and `personal-engine.js` (Step 3) in Node, and recorded measured TTS-to-source duration ratios below.

## Review / Verification
- **Experimental Results (5 diverse 60s dev clips across 2 speakers)**:
  - **Translation quality (blind randomized A/B judge)**: Improved from **8.20 (Baseline) -> 8.90 (V3)**, winning 4/5 clips (zero dropped phrases, zero cross-chunk repetitions, zero dangling `...`, preserved `gpt-6.1-terra` accuracy).
  - **Playback stalls (>0.3s)**: Dropped from **20 stalls -> 5–8 stalls (-60% to -75%)**; average dead-air stall time fell from **12.22 s/min -> 2.11–3.09 s/min (-75% to -83%)**; worst acoustic pause fell from **5.70s -> 1.88–2.29s** (reaching **0.00s stalls** on `gwt_000`, `gwt_240`, and `2e8_240`).
- **Held-Out Generalization (2 unseen 120s clips across both speakers)**:
  - `heldout_2e8_120s`: Dead air dropped **32.41s -> 6.75s (-79%)**, stalls >2s dropped **6 -> 1**, blind quality jumped **7.0 -> 9.0**.
  - `heldout_gwt_120s` (contains an 18s real lecturer page-turn pause): Stalls dropped **10 -> 4 (-60%)**, dead air dropped **39.91s -> 20.87s (-48%)**; tightened clause-split guard (`min_left_words=10`, `min_right_words=4`, `clause_split_age_s=7.5s`) to avoid splitting paired nouns right before a sentence end.
- **Automated & Live Checks**:
  - `python -m py_compile server.py providers.py verify_security.py` — passed.
  - `providers.describe()` — `{'tier': 'premium', 'stt_provider': 'deepgram', 'translation_model': 'gpt-6.1-terra', 'tts_provider': 'elevenlabs', 'openai_tts_model': 'gpt-4o-mini-tts'}`.
  - Unit tests (`test_pipeline_upgrades.py`) — all 6 suites passed (quirks pre-init, pure-Python MP3 duration estimator within 0.25s of `pydub`, closed-loop rate convergence, interim-aware sentence-preserving buffer, continuity payload/prompt, concurrent pipelined Translate+TTS with strict FIFO delivery).
  - Live Uvicorn + `verify_security.py` — `ALL SECURITY CHECKS PASSED`; `/health` and `/api/config` and all static assets returned HTTP 200.
  - Live Browser Check (`/personal`, `/listen`, `/`) — all pages and JS modules loaded cleanly with `0` console errors and `0` failed local asset requests.
  - Diff & secret audit — no `.env`, keys, tokens, or temporary scratch files tracked in repo.
- **Round 3 / Round 4 Pacing Measurement & Delay Decision**:
  - **Owner delay decision**: Keep quality-first `13.0s` buffer ceiling and derive fixed target delay **`D = ceiling (13.0s) + processing allowance (5.0s) = 18.0s`** (`compute_target_delay_s` / `AudioUtils.computeTargetDelaySec`), leaving ~`5.0s` margin for p95 translation + TTS / single retry.
  - **Measured TTS-to-source duration ratios (`gpt-6.1-terra` + `gpt-4o-mini-tts` at `speed=1.0`)** from `exp2_terra_4omini_tts.json` paired with `traces/*_ep500_utt1000.json` (active Turkish speech = merged non-overlapping Deepgram `is_final` `[start, start+duration]` intervals; trimmed TTS retains `150ms`/chunk matching `AdaptiveAudioPlayer`'s `~20ms` lead + `~130ms` sentence trail via `max(0.2, dur_s - (lead_ms + trail_ms)/1000 + 0.15)`):

    | Clip | Segs | TR / EN words (EN/TR) | Wall span (s) | Active TR speech (s) | Source silence (s) | Raw TTS@1.0x (s) | Raw / speech | Trimmed TTS@1.0x (s) | Trimmed / speech | Trimmed / wall |
    |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
    | `gwt_000` | 14 | 81 / 125 (1.54) | 60.00 | 60.00 | 0.00 | 52.44 | 0.87 | 46.90 | 0.78 | 0.78 |
    | `gwt_240` | 13 | 80 / 119 (1.49) | 59.07 | 59.07 | 0.00 | 51.74 | 0.88 | 41.67 | 0.71 | 0.71 |
    | `2e8_000` | 13 | 73 / 122 (1.67) | 59.83 | 58.64 | 1.19 | 54.69 | 0.93 | 47.16 | 0.80 | 0.79 |
    | `2e8_240` | 15 | 113 / 152 (1.35) | 60.00 | 60.00 | 0.00 | 63.56 | 1.06 | 54.95 | 0.92 | 0.92 |
    | `2e8_480` | 11 | 70 / 115 (1.64) | 60.00 | 51.97 | 8.03 | 53.82 | 1.04 | 49.75 | 0.96 | 0.83 |
    | **Total / Weighted** | **66** | **417 / 633 (1.52)** | **298.90** | **289.68** | **9.22** | **276.25** | **0.95** (`0.954`) | **240.43** | **0.83** (`0.830`) | **0.80** (`0.804`) |
    | **Unweighted Mean** | — | — | 59.78 | 57.94 | 1.84 | 55.25 | **0.96** (`0.956`) | 48.09 | **0.83** (`0.833`) | **0.80** (`0.804`) |

    *(Full strip with `0ms` padding back gives `230.53s / 289.68s = 0.80`. For the 2 held-out 120s traces — `heldout_2e8_120s`: 35 finals, 171 TR words, `120.00s` active speech / `0.00s` silence; `heldout_gwt_120s`: 30 finals, 133 TR words, `109.06s` active speech / `10.94s` silence — `heldout_validation.json` stores only aggregate stall/latency metrics from closed-loop V3.1 runs at `avg_speed=0.85`/`0.87`, not per-segment `speed=1.0` durations.)*
  - **Implication of `0.83` trimmed ratio**: After trimming, English TTS is ~17% shorter than active Turkish speech (~`1.7s` of natural silence per `10s` of speech, or ~`0.5–1.0s` per sentence boundary). The fixed-slot timeline places these gaps at sentence boundaries while the mid-sentence zero-pause guard prevents mid-sentence pauses (absorbing skipped waits into the next sentence slot).
  - **`onyx` instruction-pacing empirical finding**: On `gpt-4o-mini-tts` (`onyx`, `speed=1.0`, 39-word test utterance in `tts_audit/*.wav`), removing instructions gave `193.1 WPM`, whereas varying instruction wording across slow/steady/structured/flowing/brisk prompts stayed tightly clustered at **`156–172 WPM`** (`156.6–172.1 WPM`; `onyx_steady=156.6`, `onyx_struct_2=159.0`, `onyx_flowing=160.5`, `onyx_1.0_measured=160.7`, `onyx_1.0_brisk=160.9`, `onyx_struct_1=164.1`, `onyx_slow_A=164.8`, `mini_onyx_1.00_cur=170.8`, `mini_onyx_1.00_clean=171.3`, `onyx_slow_B=172.1`, with `onyx_1.0_deliberate` non-monotonically reaching `180.0 WPM`). Because instruction wording barely and non-monotonically moves WPM on `onyx`, per-chunk instruction profiles were dropped in favor of the single clean structured `OPENAI_TTS_INSTRUCTIONS` at `speed=1.0`.
  - **Step 4 Live JS Verification (`node v26.14.0`)**:
    - `python tests/test_buffer_sync.py` — **LIVE** Node ESM parity PASSED across all 10 shared buffer cases (26 flushes, `0.0` float diff on `t`, `source_span_s`, `src_start_s`, `src_end_s`, `speaker_gap_s`, `speech_dur_s`, `spoken_at`) + 8 `minimum_content` cases (`round3_repro_a_slow_runon` max wait `12.61s <= 13.0s`; `round3_repro_b_evet_short_sentence_merge` merged `Evet. ...` with max wait `12.50s <= 13.0s`; `COVID-19. Next sentence.` split cleanly while preserving `19. Mektup`, `20. yüzyılda`, `Hz.`, `Prof.`, `Dr.`).
    - `audio-utils.js` (Node live check) — `computeTargetDelaySec(13.0) === 18.0`, mid-sentence wait `0ms`, no `1.2s` cap (`4500ms` honored), sanity cap `D + 10s = 28000ms`, late item `0ms` without shifting later slots, `5s` mute keeps delay anchored at `D=18s`, `_computePlaybackRate === 1.0` when on-time with `14s` queued ahead (ramping `1.0 -> 1.035 -> 1.07` only when `>2s` behind), `spokenAgeMs -> localSpokenAtMs` exact.
    - `personal-engine.js` (Node live check) — `TTS_ITEM_DEADLINE_MS === 10000`, `TRANSLATION_TIMEOUT_MS === 12000`; `chatOnce` retries once on HTTP `500 -> 200` and transient `429 -> 200` (`attempts=2`), never retries quota `429` (`attempts=1`); `PersonalTranslatorSession` per-item creation-time TTS deadline aborts hanging item 1 (`303ms` at `D=300ms`) and staggered hanging item 2 (`414ms` at `stagger=80ms`, `< 2×D=600ms`) delivering captions-only while preserving fast item 3 audio in FIFO order (`414ms`).


---

## Backlog / To-Do Later (STT & Compare Lab)
- [ ] **Graceful Stop Drain in `/compare`**: When clicking **Stop comparison** in **Live mic** or **Tab / System** mode, send trailing silence, call `finalizeStt()` + `flushBuffer()`, and drain the final buffered segment cleanly instead of aborting the last ~8 seconds of speech (with a second click to force-stop immediately).
- [ ] **Re-test Deepgram Nova-3 on Clean Turkish Audio**: Re-run a clean Turkish lecture clip (no TTS echo overlap, with Entire Screen auto-mute active) and also test `keyterm` boosts ON vs. OFF to check start-of-stream hallucinations (`Sêr-ü'l-mêr...`).
- [ ] **Compare STT Engines in `/compare` (Soniox vs. Deepgram Nova-3 vs. ElevenLabs Scribe)**: Add an optional STT provider switcher to `/compare` (reusing `SonioxConnection` already in `providers.py`, ~$0.12/hr) to benchmark Turkish morphological accuracy & Arabic phrase recognition on the same 16 kHz WAV recording.
- [ ] **Trim Silence in Downloaded Pipeline MP3**: Optionally trim inter-segment silence when exporting `my-pipeline-*.mp3` in `/compare` to match the tighter pacing of live `AdaptiveAudioPlayer` playback.
