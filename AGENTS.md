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
- `static/` — Web UI (`index.html`, `host.html`, `listener.html`, `personal.html`, `login.html`, `settings.html`, `setup.html`, `css/styles.css`, `js/auth.js`, `js/listener.js`, `js/audio-utils.js`).
- `verify_security.py` — API isolation, path traversal, and strict BYOK WebSocket verification script.
- `render.yaml` — Production deployment config (`uvicorn server:app --host 0.0.0.0 --port $PORT`, health check `/health`).

### Commands & Verification
```powershell
# Syntax check
python -m py_compile server.py providers.py verify_security.py

# Import & active provider stack check
python -c "import providers, server; print(providers.describe())"

# Run all tests (fakes only, no keys or network); detailed parity report: python tests/test_buffer_sync.py
python -m unittest discover -s tests -v

# Run local server
uvicorn server:app --host 127.0.0.1 --port 8000

# Run security & BYOK checks (while server is running on port 8000)
python verify_security.py
```

### Non-Negotiable Project Guardrails
- **Never commit or log secrets**: Never print or commit API keys, Firebase ID tokens, `.env`, `custom_voices.json`, or `prompts.json`.
- **Preserve Host Auth & Strict BYOK**: Do not bypass `verify_host_token`, weaken `HOST_LOGIN_REQUIRED` defaults, or silently fall back to server keys when strict BYOK is required.
- **Keep `load_dotenv()` before `import providers`**: `providers.py` reads tier env vars at import time.
- **No unverified frontend edits**: When modifying `static/`, verify both served pages and browser console/network behavior before declaring done.
