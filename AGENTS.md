# Realtime Translator — Agent Rules

> Keep this file lean, concrete, and checked into Git. Whenever an agent makes a mistake or receives a correction, distill the prevention rule into `tasks/lessons.md` (and promote recurring project-wide rules here).

---

## Workflow Orchestration

### 1. Plan Mode Default
- Enter plan mode for ANY non-trivial task (3+ steps or architectural decisions).
- If something goes sideways, STOP and re-plan immediately — don't keep pushing.
- Use plan mode for verification steps, not just building.
- Write detailed specs upfront to reduce ambiguity.

### 2. Subagent Strategy
- Use subagents liberally to keep the main context window clean.
- Offload research, exploration, and parallel analysis to subagents.
- For complex problems, throw more compute at it via subagents.
- One task per subagent for focused execution.

### 3. Self-Improvement Loop
- After ANY correction from the user: update `tasks/lessons.md` with the pattern.
- Write concrete rules for yourself that prevent the same mistake.
- Ruthlessly iterate on these lessons until the mistake rate drops.
- Review `tasks/lessons.md` at session start for relevant project context.

### 4. Verification Before Done
- Never mark a task complete without proving it works.
- Diff behavior between `main` and your changes when relevant.
- Ask yourself: *"Would a staff engineer approve this?"*
- Run checks (`py_compile`, import check, `verify_security.py`, `/health`, UI check), inspect logs, and demonstrate correctness.

### 5. Demand Elegance (Balanced)
- For non-trivial changes: pause and ask *"is there a more elegant way?"*
- If a fix feels hacky: *"Knowing everything I know now, implement the elegant solution."*
- Skip this for simple, obvious fixes — don't over-engineer.
- Challenge your own work before presenting it.

### 6. Autonomous Bug Fixing
- When given a bug report: just fix it. Don't ask for hand-holding.
- Point at logs, errors, failing tests — then resolve them.
- Zero context switching required from the user.
- Fix failing checks/tests without being told how.

---

## Task Management

1. **Plan First**: Write the plan to `tasks/todo.md` with checkable items before coding.
2. **Verify Plan**: Check in before starting implementation on non-trivial changes.
3. **Track Progress**: Mark items complete in `tasks/todo.md` as you go.
4. **Explain Changes**: Provide a concise high-level summary at each step.
5. **Document Results**: Add a short Review / Verification section to `tasks/todo.md` upon completion.
6. **Capture Lessons**: Update `tasks/lessons.md` immediately after any user correction.

---

## Core Principles

- **Simplicity First**: Make every change as simple as possible. Impact minimal code.
- **No Laziness**: Find root causes. No temporary fixes or band-aids. Senior developer standards.
- **Minimal Impact**: Changes should only touch what's necessary. Avoid introducing regressions.
- **Single-Task Sessions**: Keep each conversation focused on one cohesive task or bug fix.

---

## Project Context: Realtime Translator

FastAPI + WebSocket real-time speech-to-speech translation app (`Speak -> Transcribe -> Translate -> TTS -> Broadcast`).

### Key Files
- `server.py` — FastAPI app, WebSocket host/listener pipelines, Firebase host auth, audio/session orchestration.
- `providers.py` — Provider tier config (`TRANSLATOR_TIER=premium|budget`), STT (Deepgram/Soniox), OpenAI translation, TTS (ElevenLabs/Inworld/OpenAI/Deepgram).
- `static/` — Web UI (`index.html`, `host.html`, `listener.html`, `personal.html`, `compare.html` (internal Compare Lab), `login.html`, `settings.html`, `setup.html`, `css/styles.css`, `js/auth.js`, `js/host-page.js` (the host page's module), `js/listener.js`, `js/audio-utils.js`).
- `static/js/personal-engine.js` — Browser-only pipeline for Personal and Compare (user's own keys, no server). Its buffer, prompt, payload, batch flags and cache key must stay byte-identical to `server.py`; `tests/test_buffer_sync.py`, `tests/test_prompt_parity.py` and `tests/test_token_usage.py` enforce it. Its `classifyFailure` must give the same answers as `providers.classify_failure` (the one classifier for every failed provider request); `tests/test_failure_cases.py` checks both against `tests/failure_cases.json`.
- `tests/` — Standard-library `unittest` suite, fakes only (no keys, no network); the JS checks run the real `static/` files in Node.
- `verify_security.py` — Smoke checks against a running server: room-code validation, removed routes (`/api/context/*`, `/ws/personal`), security headers, host sign-in on `/api/sessions` and `/ws/host` (with login off: empty BYOK keys and an OpenAI-only host refused with 4003), duplicate room titles and the host-status oracle, static files (`.env`, `custom_voices.json`, `prompts.json`, `server.py` at the root and under `/static/`, plain/encoded/double-encoded/backslash `../` sent byte for byte: not served, no secret telltale in any body), `/api/voices` with no key returning no voices for every service, the WebSocket Origin check, no permessage-deflate, listener 4004 for a missing room, session_info in a room and 4029 once it is full (`VERIFY_MAX_LISTENERS_PER_SESSION`, at most 25), another owner's host refused with 4004 and a same-owner takeover closing the old socket with 4010 (needs `VERIFY_DEEPGRAM_KEY`/`VERIFY_OPENAI_KEY`, since a host takes a room only with a live speech stream), then it ends every room it made (`DELETE /api/sessions/{code}`), and last faked client-IP headers vs the invalid-code limiter (limits your IP for ~1 min). Room checks need login off or `VERIFY_HOST_TOKEN` (`VERIFY_OTHER_HOST_TOKEN` for the other-owner checks); `VERIFY_PRODUCTION=1` keeps only the read-only checks. Each check it can't run is printed as SKIP with the reason.
- `render.yaml` — Production deployment config (`uvicorn server:app` with one worker, no proxy-header rewrite and no WebSocket deflate; client-IP env vars; health check `/health`).

### Commands & Verification
```powershell
# Syntax check
python -m py_compile server.py providers.py verify_security.py

# Import & active provider stack check
python -c "import providers, server; print(providers.describe())"

# Run all tests (fakes only, no keys or network); detailed parity report: python tests/test_buffer_sync.py
# The JS checks need Node (on PATH, NODE=<path to node>, or in C:\Program Files\nodejs or %LOCALAPPDATA%\Programs\nodejs);
# without it they are skipped, so check the summary for skips. REQUIRE_NODE=1 makes a missing Node fail them.
python -m unittest discover -s tests -v

# Run local server (render.yaml's security flags; without them verify_security.py's deflate check fails)
uvicorn server:app --host 127.0.0.1 --port 8000 --workers 1 --ws-per-message-deflate false --no-proxy-headers

# Run security checks against a running server (default port 8000; for another server set
# VERIFY_BASE_URL=http://127.0.0.1:PORT and VERIFY_WS_URL=ws://127.0.0.1:PORT)
python verify_security.py
```

### Non-Negotiable Project Guardrails
- **Never commit or log secrets**: Never print or commit API keys, Firebase ID tokens, `.env`, `custom_voices.json`, or `prompts.json`.
- **Preserve Host Auth & Strict BYOK**: Do not bypass `verify_host_token` or weaken `HOST_LOGIN_REQUIRED` defaults. The server never uses its own provider keys, on any tier or path, and has no fallback or switch for it: every key comes from the user's session (`providers.session_key`), and provider `*_API_KEY` variables in the environment are ignored. Refuse before building a client without the user's key; never pass `None` or `""` to an SDK (`AsyncOpenAI` and `DeepgramClient` then read `OPENAI_API_KEY` / `DEEPGRAM_API_KEY`). `tests/test_strict_byok.py` enforces it.
- **Keep `load_dotenv()` before `import providers`**: `providers.py` reads tier env vars at import time.
- **One uvicorn worker in production**: rooms live in process memory; keep `--workers 1` in `render.yaml` and `workers=1` in `server.py`'s `__main__`.
- **No unverified frontend edits**: When modifying `static/`, verify both served pages and browser console/network behavior before declaring done.
