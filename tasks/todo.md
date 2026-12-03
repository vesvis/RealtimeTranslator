# Task Plan: Reduce Audio Streaming Bandwidth (MP3 Bitrate + Binary WebSockets)

## Goal
Cut outbound listener audio bandwidth by ~63% by default (and up to ~80% with `ELEVENLABS_OUTPUT_FORMAT=mp3_22050_32`) with zero perceptible speech quality loss and zero race conditions:
1. Lower ElevenLabs default MP3 output format from `mp3_44100_128` to `mp3_44100_64` (configurable via `ELEVENLABS_OUTPUT_FORMAT` env var, e.g., `mp3_22050_32` for ultra-low bandwidth).
2. Replace base64-in-JSON audio broadcasts on `/ws/listener/{code}` with atomic length-prefixed binary WebSocket frames (`[4-byte big-endian header_len][UTF-8 JSON metadata][raw MP3 bytes]`), with JSON fallback when audio is absent.

## Plan
- [x] Configure `ELEVENLABS_OUTPUT_FORMAT` (default `mp3_44100_64`, allowlisted MP3 formats) in `providers.py`, update `static/js/personal-engine.js`, and document in `.env.example`.
- [x] Add `pack_audio_frame` and `broadcast_audio_to_listeners` in `server.py` (sharing disconnect cleanup with `broadcast_to_listeners`) and switch Host Mode listener audio delivery in `_process_task` to binary frames.
- [x] Update `static/js/listener.js` (`binaryType = 'arraybuffer'`, binary frame unpacking to `Blob`, direct `URL.createObjectURL(blob)` playback, clean null-audio captions-only handling, and backwards-compatible base64 fallback).
- [x] Verify: `py_compile`, imports, live binary WebSocket frame round-trip test, `/health`, `verify_security.py`, browser verification of `/listen` and `/personal`, and diff/secret audit.

## Review / Verification
- `python -m py_compile server.py providers.py verify_security.py` — passed with zero errors.
- `import providers, server` — confirmed `providers.ELEVENLABS_OUTPUT_FORMAT == 'mp3_44100_64'`, valid override (`mp3_22050_32`), and invalid value fallback (`mp3_44100_64`).
- `pack_audio_frame` & live `/ws/listener/123456` test — confirmed atomic binary frame delivery (`-24.1%` wire size vs base64 JSON on 3 KB sample, exact MP3 byte preservation with UTF-8 metadata) and JSON text captions fallback when `audio_data=None`.
- `verify_security.py` against live Uvicorn — `ALL SECURITY CHECKS PASSED`.
- Browser verification on `/listen` and `/personal` — all static assets (`listener.js`, `personal-engine.js`, `audio-utils.js`, `styles.css`, `theme.js`, `auth.js`) returned HTTP 200 with zero JS console errors.
- Diff & secret audit (`git status -s`) — only `.env.example`, `providers.py`, `server.py`, `static/js/listener.js`, `static/js/personal-engine.js`, and `tasks/todo.md` modified; no secrets tracked or exposed.
