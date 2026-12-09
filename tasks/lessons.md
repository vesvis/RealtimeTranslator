# Agent Lessons Learned

> Review this file at the start of every session. After ANY user correction or avoided pitfall, append a concise entry below with the failure mode and a concrete prevention rule. Promote high-signal, recurring rules into `AGENTS.md`.

## Entry Format
```markdown
### YYYY-MM-DD — Short Title
- **What went wrong**: Concrete description of the mistake or correction.
- **Detection signal**: How to notice this situation early next time.
- **Prevention rule**: Deterministic rule to follow going forward.
```

---

## Lessons

### 2026-11-29 — Project Baseline Invariants
- **What went wrong**: Baseline guardrails captured at setup to avoid common regressions in this codebase.
- **Detection signal**: Editing `server.py`, `providers.py`, auth logic, or environment loading.
- **Prevention rule**: Keep `load_dotenv(override=True)` before `import providers` in `server.py`; never weaken `verify_host_token` / `HOST_LOGIN_REQUIRED` or log API keys/Firebase tokens.

### 2026-11-30 — Auth Redirects Must Replace History & Guard bfcache
- **What went wrong**: Unauthenticated navigation to `/host` used `window.location.href = '/login'`, stacking `/host` behind `/login` in browser history so pressing Back bounced back to `/host` (or restored `/host` from bfcache while logged out).
- **Detection signal**: Any client-side auth guard or post-login redirect assigning `window.location.href` instead of `window.location.replace()`, or rendering protected controls before auth state resolves.
- **Prevention rule**: Always use `window.location.replace()` in auth gates and post-login redirects, hide protected content (`auth-checking`) until auth resolves (with a CDN-failure timeout fallback), and re-check auth in `pageshow` when `event.persisted` is true.

### 2026-12-03 — Keep Internal Testing Tools Off Shared Navigation & Main Page
- **What went wrong**: Removed the Compare Lab link from `static/index.html` but left it in the top navigation bar on `static/personal.html` and `static/settings.html`.
- **Detection signal**: Editing shared navigation links on any HTML page without grepping all `static/*.html` files for parity.
- **Prevention rule**: Keep `static/index.html` and shared `.app-nav` bars across all production pages strictly focused on core user flows (`Home`, `Host`, `Listener`, `Personal`, `Settings`), and always grep `static/*.html` to keep shared navigation consistent across every page.

### 2026-12-05 — Static Files Can Be Served Stale During Browser Verification
- **What went wrong**: After editing `static/js/theme.js`, a plain reload in the browser pane kept running the old file, because static assets are served without `Cache-Control`, so a check could pass or fail against stale code.
- **Detection signal**: A change to a `static/js/*.js` or `static/css/*.css` file doesn't show up after reloading, or behaviour contradicts the diff.
- **Prevention rule**: Before verifying a static-asset edit, force-refresh it (`await fetch(url, {cache: 'reload'})` for each changed asset, then reload the page), or check the served file contains the change.

### 2026-12-06 — Test Helpers Must Keep Single-Test Runs Working
- **What went wrong**: A first version of `BoundedAsyncTestCase` replaced each test method with a plain function on the instance. The full suite passed, but `unittest`'s loader treats a plain function on an instance as a static method, so `python -m unittest test_x.Class.test_name` broke.
- **Detection signal**: A test helper that wraps or replaces test methods, setUp/tearDown or the loader's view of a TestCase.
- **Prevention rule**: Replace a method on an instance only with a bound method (`types.MethodType`), and after changing test scaffolding, check a single test by name and a file run directly, not just `discover`.
