# Realtime Translator — Persistent Backlog & Pre-Launch Checklist

> Persistent follow-up items that should not be overwritten by per-task plans in `tasks/todo.md`.

---

## Security (Before Public Launch)

- [ ] **Stop storing plaintext BYOK API keys in Firestore**
  - **Current behavior**: `static/js/auth.js` (`saveApiKeys` / `getApiKeys` / `migrateLocalDataToCloud`) stores users' Deepgram, OpenAI, and ElevenLabs API keys in plaintext under `users/{uid}.apiKeys` in Firestore.
  - **Risk**: Anyone with Firebase Console / admin access (or a misconfigured Firestore rule) can read external users' paid API keys.
  - **Planned fix**: Keep BYOK API keys strictly in browser `localStorage` (never written to Firestore) — or encrypt client-side with Web Crypto AES-GCM + user passphrase if cross-device key sync is desired. Continue syncing non-secret user data (`contextProfiles`, `activeProfile`, `uiTheme`) to Firestore, and provide an explicit "Clear keys on this device" option instead of silently wiping local keys on sign-out.
  - **Files to update**: `static/js/auth.js`, `static/settings.html`, `static/setup.html`, `static/host.html`, `static/personal.html`, and delete legacy `apiKeys` field from Firestore user docs.

- [ ] **Review `/compare` testing route before public launch**
  - **Current behavior**: Hidden from all shared `.app-nav` bars, but `/compare` (`static/compare.html`, `static/js/gemini-live-translate.js`) is still directly reachable by URL.
  - **Planned fix**: Remove or gate behind an admin/dev flag once pipeline evaluation is complete.

---

## Product / Monetization

- [ ] **Paid subscription tier using server `.env` API keys**
  - **Current behavior**: Strict BYOK (`settings.html` displays a `BYOK` stack badge); server `.env` keys are not used for Deepgram/OpenAI/ElevenLabs.
  - **Planned fix**: Add subscription billing & plan verification so paid subscribers can use server-managed API keys safely, while free users remain strict BYOK. Replace the placeholder `BYOK` badge in `static/settings.html` with live subscription status.
