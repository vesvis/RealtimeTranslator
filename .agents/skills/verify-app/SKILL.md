---
name: verify-app
description: >-
  Runs the Realtime Translator verification loop (Python syntax, imports,
  provider stack sanity, /health probe, security/BYOK checks, and secret-leak
  diff audit). Use before marking any code change complete or when diagnosing
  regressions in server.py, providers.py, or static/.
---

# Verify Realtime Translator

Follow this checklist to prove changes work before finishing a task.

## Steps

1. **Syntax & Import Check**
   ```powershell
   python -m py_compile server.py providers.py verify_security.py
   python -c "import providers, server; print(providers.describe())"
   ```
   Confirm zero syntax errors and expected provider tier output.

2. **Server Health & Security / BYOK Verification**
   Start `uvicorn server:app --host 127.0.0.1 --port 8000`, verify `GET /health` returns HTTP 200, and run `python verify_security.py`. Stop the server afterward.
   - All checks in `verify_security.py` must print `PASS`.
   - On Windows in a sandboxed shell, start the server, probe `/health` and run `verify_security.py`, and stop the server within the same command session.

3. **Frontend Check (when `static/` was modified)**
   - Verify changed pages load with HTTP 200 and no JS console errors or broken static asset requests.

4. **Diff & Secret Audit**
   ```powershell
   git status -s
   git diff --stat
   ```
   - Confirm no `.env`, `custom_voices.json`, `prompts.json`, API keys, or Firebase tokens are staged or logged.
   - Confirm changes are minimal, root-cause, and match the plan in `tasks/todo.md`.
