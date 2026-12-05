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


---

## Backlog / To-Do Later (STT & Compare Lab)
- [ ] **Graceful Stop Drain in `/compare`**: When clicking **Stop comparison** in **Live mic** or **Tab / System** mode, send trailing silence, call `finalizeStt()` + `flushBuffer()`, and drain the final buffered segment cleanly instead of aborting the last ~8 seconds of speech (with a second click to force-stop immediately).
- [ ] **Re-test Deepgram Nova-3 on Clean Turkish Audio**: Re-run a clean Turkish lecture clip (no TTS echo overlap, with Entire Screen auto-mute active) and also test `keyterm` boosts ON vs. OFF to check start-of-stream hallucinations (`Sêr-ü'l-mêr...`).
- [ ] **Compare STT Engines in `/compare` (Soniox vs. Deepgram Nova-3 vs. ElevenLabs Scribe)**: Add an optional STT provider switcher to `/compare` (reusing `SonioxConnection` already in `providers.py`, ~$0.12/hr) to benchmark Turkish morphological accuracy & Arabic phrase recognition on the same 16 kHz WAV recording.
- [ ] **Trim Silence in Downloaded Pipeline MP3**: Optionally trim inter-segment silence when exporting `my-pipeline-*.mp3` in `/compare` to match the tighter pacing of live `AdaptiveAudioPlayer` playback.
