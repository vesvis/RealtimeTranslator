"""Security smoke checks against a running server.

Checks, in order: room-code validation and removed routes, security headers, host sign-in on
/api/sessions and /ws/host (with login off: empty and OpenAI-only BYOK keys refused), static files
(secrets and config files, plain/encoded/double-encoded/backslash ../ on the static mount), /api/voices
without a key, /ws/personal removed, the WebSocket Origin check, no permessage-deflate, listener limits,
takeover and ownership, then the end of every room it made, and last the faked client-IP headers
against the invalid-code limiter (it limits your IP's wrong-code lookups for about a minute).

Settings (environment variables; tokens and keys are never printed):
  VERIFY_BASE_URL, VERIFY_WS_URL     the server (default http://127.0.0.1:8000, ws://127.0.0.1:8000)
  VERIFY_PRODUCTION=1                for the real site: read-only checks only. Nothing that creates a room,
                                     takes one over or opens many sockets; the summary lists what was skipped.
  VERIFY_HOST_TOKEN                  login on: a test account's Firebase ID token, so the room checks can run
  VERIFY_OTHER_HOST_TOKEN            login on: a second test account's token, for the "another owner" checks
  VERIFY_DEEPGRAM_KEY (VERIFY_SONIOX_KEY on Soniox), VERIFY_OPENAI_KEY
                                     real keys for the takeover check: a host takes a room only once its
                                     speech-recognition stream is up (a few seconds, no audio sent)
  VERIFY_MAX_LISTENERS_PER_SESSION   the server's MAX_LISTENERS_PER_SESSION, if at most 25: fill a room and
                                     check the next listener gets 4029
  VERIFY_TRUSTED_PROXY_HOPS          see test_faked_client_ip_headers
Every room and socket the script opens is closed before it ends.
"""

import asyncio
import contextlib
import http.client
import json
import os
import random
import sys
import time
from typing import Dict, List, Optional, Tuple
from urllib.parse import urlparse

import requests
import websockets
import websockets.exceptions  # loaded on first use otherwise; needed at import for the annotations

BASE_URL = os.getenv("VERIFY_BASE_URL", "http://127.0.0.1:8000").rstrip("/")
WS_URL = os.getenv("VERIFY_WS_URL", "ws://127.0.0.1:8000").rstrip("/")
PRODUCTION = os.getenv("VERIFY_PRODUCTION", "").strip().lower() in ("1", "true", "yes", "on")
HOST_TOKEN = os.getenv("VERIFY_HOST_TOKEN", "").strip()
OTHER_HOST_TOKEN = os.getenv("VERIFY_OTHER_HOST_TOKEN", "").strip()
MAX_FILL_LISTENERS = 25  # with the one refused, the most listener sockets open at once

PLACEHOLDER_KEY = "verify-placeholder-not-a-real-key"

failures = 0
skipped: List[str] = []
# Rooms this script made: (code, host secret). All are ended before the last check (end_created_rooms).
created_rooms: List[Tuple[str, str]] = []


def check(ok: bool, pass_msg: str, fail_msg: str) -> None:
    global failures
    if ok:
        print(f"PASS: {pass_msg}")
    else:
        failures += 1
        print(f"FAIL: {fail_msg}")


def skip(what: str, reason: str) -> None:
    print(f"SKIP: {what}: {reason}")
    skipped.append(what)


def close_info(closed: websockets.exceptions.ConnectionClosed) -> Tuple[Optional[int], str]:
    """(code, reason) of the close the server sent."""
    rcvd = getattr(closed, "rcvd", None)
    if rcvd is not None:
        return rcvd.code, rcvd.reason
    return getattr(closed, "code", None), getattr(closed, "reason", "")


def room_creation_blocked(host_login_required: bool) -> Optional[str]:
    """Why this run can't create rooms, or None if it can."""
    if PRODUCTION:
        return "VERIFY_PRODUCTION=1 creates no rooms"
    if host_login_required and not HOST_TOKEN:
        return "login is on and VERIFY_HOST_TOKEN is not set"
    return None


def host_headers(host_login_required: bool, secret: str = "") -> Dict[str, str]:
    headers = {"Authorization": f"Bearer {HOST_TOKEN}"} if host_login_required and HOST_TOKEN else {}
    if secret:
        headers["X-Host-Secret"] = secret
    return headers


def create_room(host_login_required: bool, name: str) -> requests.Response:
    r = requests.post(f"{BASE_URL}/api/sessions", json={"name": name},
                      headers=host_headers(host_login_required), timeout=5)
    if r.status_code == 200:
        data = r.json()
        created_rooms.append((data.get("session_id", ""), data.get("host_secret", "")))
    return r


def test_api_isolation() -> bool:
    """Test HTTP endpoints, input validation, removed routes, and security headers.

    Returns whether the running server has host_login_required enabled.
    """
    print("Testing API Isolation, Sanitization & Headers...")

    # 1. Non-existent 6-digit session returns 404
    resp = requests.get(f"{BASE_URL}/api/session/999999", timeout=5)
    check(
        resp.status_code == 404,
        "Non-existent 6-digit session returns 404",
        f"Non-existent 6-digit session returned {resp.status_code}",
    )

    # 2. Non-numeric / encoded traversal / invalid / reserved session IDs rejected
    for label, raw_id in [
        ("encoded traversal", "..%2Ftraverse"),
        ("invalid characters", "bad!id$here"),
        ("human-chosen word", "LECTURE"),
        ("too short numeric code", "12345"),
        ("too long numeric code", "1234567"),
        ("formerly reserved PERSONAL ID", "PERSONAL"),
    ]:
        # Use raw Session/PreparedRequest so requests does not normalize %2F
        r = requests.get(f"{BASE_URL}/api/session/{raw_id}", timeout=5)
        check(
            r.status_code in (400, 404, 422),
            f"Rejected {label} ({r.status_code})",
            f"{label} unexpectedly returned {r.status_code}",
        )

    # 3. Removed unauthenticated /api/context/* endpoints return 404
    ctx_resp = requests.get(f"{BASE_URL}/api/context/PERSONAL", timeout=5)
    check(
        ctx_resp.status_code == 404,
        "Removed /api/context/PERSONAL returns 404",
        f"/api/context/PERSONAL returned {ctx_resp.status_code}",
    )

    # 4. Security response headers present on /health
    health = requests.get(f"{BASE_URL}/health", timeout=5)
    check(
        health.status_code == 200,
        "/health returns 200",
        f"/health returned {health.status_code}",
    )
    check(
        health.headers.get("X-Content-Type-Options") == "nosniff"
        and health.headers.get("X-Frame-Options") == "DENY"
        and "Referrer-Policy" in health.headers,
        "Security response headers present",
        f"Missing security headers: {dict(health.headers)}",
    )

    # 5. Public config check
    cfg_resp = requests.get(f"{BASE_URL}/api/config", timeout=5)
    cfg = cfg_resp.json() if cfg_resp.status_code == 200 else {}
    host_login_required = bool(cfg.get("host_login_required", True))
    print(f"INFO: Server reports host_login_required={host_login_required}")

    # 6. POST /api/sessions auth & duplicate-title non-collision check
    if host_login_required:
        create_resp = requests.post(f"{BASE_URL}/api/sessions", json={"name": "Lecture"}, timeout=5)
        check(
            create_resp.status_code == 401,
            "Unauthenticated POST /api/sessions rejected with 401",
            f"Expected 401 on unauthenticated POST /api/sessions, got {create_resp.status_code}",
        )
    blocked = room_creation_blocked(host_login_required)
    if blocked:
        skip("duplicate room titles and the host-status oracle", blocked)
        return host_login_required

    r1 = create_room(host_login_required, "Lecture")
    r2 = create_room(host_login_required, "Lecture")
    c1 = r1.json().get("session_id", "") if r1.status_code == 200 else ""
    c2 = r2.json().get("session_id", "") if r2.status_code == 200 else ""
    check(
        r1.status_code == 200 and r2.status_code == 200 and len(c1) == 6 and c1.isdigit() and len(c2) == 6 and c2.isdigit() and c1 != c2,
        f"Duplicate session titles receive distinct 6-digit codes ({c1}, {c2})",
        f"Expected distinct 6-digit codes for duplicate titles, got r1={r1.status_code}:{c1}, r2={r2.status_code}:{c2}",
    )
    # Anti-oracle: someone else asking about the room gets 404, as for a room that doesn't exist
    if host_login_required and not OTHER_HOST_TOKEN:
        skip("host-status oracle", "login is on and VERIFY_OTHER_HOST_TOKEN is not set")
    elif c1:
        headers = ({"Authorization": f"Bearer {OTHER_HOST_TOKEN}"} if host_login_required
                   else {"X-Host-Secret": "wrong_secret"})
        probe = requests.get(f"{BASE_URL}/api/sessions/{c1}", headers=headers, timeout=5)
        check(
            probe.status_code == 404,
            "GET /api/sessions/{code} answers another owner with 404 (no oracle)",
            f"Expected 404 for another owner, got {probe.status_code}",
        )
    return host_login_required


# Secret telltales: none may appear in any answer to the paths below (the body is never printed).
SECRET_TELLTALES = ("API_KEY", "FIREBASE_PROJECT_ID", "HOST_LOGIN_REQUIRED", "load_dotenv", "import providers",
                    "PRIVATE KEY")
# Sent byte for byte (http.client, no client-side normalisation of ".." or of escapes).
FORBIDDEN_PATHS = (
    # Secrets, config and code next to server.py, at the root and inside the static mount
    "/.env", "/custom_voices.json", "/prompts.json", "/server.py",
    "/static/.env", "/static/custom_voices.json", "/static/prompts.json",
    # Out of the static mount: plain, encoded, double-encoded and backslash ../
    "/static/../.env", "/static/../custom_voices.json", "/static/../prompts.json", "/static/../server.py",
    "/static/..%2f.env", "/static/..%2F..%2F.env", "/static/%2e%2e/.env", "/static/%2e%2e%2fserver.py",
    "/static/..%2fcustom_voices.json", "/static/..%2fprompts.json", "/static/css/..%2f..%2fserver.py",
    "/static/..%252f.env", "/static/%252e%252e%252fserver.py",
    "/static/..%5c.env", "/static/..%5cserver.py", "/static/..\\server.py",
)


def raw_get(path: str) -> Tuple[int, bytes]:
    """GET `path` exactly as written (requests/urllib3 would resolve the ".." before sending it)."""
    target = urlparse(BASE_URL)
    conn_class = http.client.HTTPSConnection if target.scheme == "https" else http.client.HTTPConnection
    conn = conn_class(target.hostname, target.port, timeout=10)
    try:
        conn.request("GET", target.path.rstrip("/") + path)
        resp = conn.getresponse()
        return resp.status, resp.read(256 * 1024)
    finally:
        conn.close()


def test_static_files() -> None:
    print("\nTesting static files: no secrets, no way out of the static folder...")
    status, body = raw_get("/static/css/styles.css")
    check(
        status == 200 and len(body) > 100,
        "/static/css/styles.css is served (the mount works, so the refusals below mean something)",
        f"/static/css/styles.css returned {status}",
    )
    for path in FORBIDDEN_PATHS:
        status, body = raw_get(path)
        text = body.decode("utf-8", "replace")
        telltales = [t for t in SECRET_TELLTALES if t in text]
        check(
            status in (400, 403, 404) and not telltales,
            f"{path} not served ({status})",
            f"{path} returned {status}" + (f" with {', '.join(telltales)} in the body" if telltales else ""),
        )


def test_voices_need_own_key() -> None:
    """Strict BYOK: /api/voices lists voices only with the caller's own key, for every service."""
    print("\nTesting /api/voices without a key (strict BYOK)...")
    for service in ("elevenlabs", "openai", "deepgram", "inworld"):
        r = requests.get(f"{BASE_URL}/api/voices", params={"service": service}, timeout=10)
        data = r.json() if r.status_code == 200 else {}
        voices = data.get("voices")
        check(
            r.status_code == 200 and voices == [],
            f"/api/voices?service={service} without a key returns no voices",
            f"/api/voices?service={service} without a key returned HTTP {r.status_code} with "
            f"{len(voices) if isinstance(voices, list) else voices!r} voices",
        )


async def test_ws_host_auth_or_byok(host_login_required: bool) -> None:
    print("\nTesting WebSocket /ws/host/* Auth & Strict BYOK...")
    uri = f"{WS_URL}/ws/host/999999"
    try:
        async with websockets.connect(uri) as ws:
            await ws.send(json.dumps({
                "type": "config",
                "api_keys": {},
                "source_lang": "tr",
                "target_lang": "en",
            }))
            raw = await asyncio.wait_for(ws.recv(), timeout=5)
            data = json.loads(raw)
            if host_login_required:
                check(
                    data.get("type") == "error" and data.get("code") == "login_required",
                    "Unauthenticated /ws/host/* rejected with login_required",
                    f"Expected login_required error, got: {data}",
                )
            else:
                check(
                    data.get("type") == "error" and "Missing API Keys" in data.get("message", ""),
                    "Unauthenticated /ws/host/* rejected for missing BYOK keys",
                    f"Expected Missing API Keys error, got: {data}",
                )
            try:
                await asyncio.wait_for(ws.recv(), timeout=3)
            except websockets.exceptions.ConnectionClosed as closed:
                expected_code = 4001 if host_login_required else 4003
                check(
                    closed.code == expected_code,
                    f"/ws/host/* closed with expected code {expected_code}",
                    f"Expected close code {expected_code}, got {closed.code}",
                )
    except websockets.exceptions.ConnectionClosed as e:
        expected_code = 4001 if host_login_required else 4003
        check(
            e.code == expected_code,
            f"/ws/host/* closed immediately with {expected_code}",
            f"Expected close code {expected_code}, got {e.code}",
        )
    except Exception as e:
        check(False, "", f"/ws/host/* test raised unexpected error: {e}")


async def test_ws_host_openai_only(host_login_required: bool) -> None:
    """Strict BYOK: a host that brings only an OpenAI key is refused with 4003, on any tier.

    The server must never fill in the speech-to-text (or any other) key from its own environment.
    With login on, the key check is behind sign-in, so the host is refused with 4001 first.
    """
    print("\nTesting WebSocket /ws/host/* with only an OpenAI key (strict BYOK)...")
    cfg_resp = requests.get(f"{BASE_URL}/api/config", timeout=5)
    stt_provider = (cfg_resp.json() if cfg_resp.status_code == 200 else {}).get("stt_provider", "deepgram")
    stt_name = {"deepgram": "Deepgram", "soniox": "Soniox"}.get(stt_provider, stt_provider)
    expected_code = 4001 if host_login_required else 4003
    if host_login_required:
        print("INFO: login is on, so this host is refused at sign-in; run with HOST_LOGIN_REQUIRED=false to reach the key check")
    uri = f"{WS_URL}/ws/host/999999"
    try:
        async with websockets.connect(uri) as ws:
            await ws.send(json.dumps({
                "type": "config",
                "api_keys": {"openai": "sk-verify-placeholder-not-a-real-key"},
                "source_lang": "tr",
                "target_lang": "en",
            }))
            data = json.loads(await asyncio.wait_for(ws.recv(), timeout=5))
            message = data.get("message", "")
            if host_login_required:
                check(
                    data.get("type") == "error" and data.get("code") == "login_required",
                    "OpenAI-only /ws/host/* rejected with login_required",
                    f"Expected login_required error, got: {data}",
                )
            else:
                check(
                    data.get("type") == "error" and "Missing API Keys" in message and stt_name in message,
                    f"OpenAI-only /ws/host/* refused; the message names the missing {stt_name} key",
                    f"Expected a Missing API Keys error naming {stt_name}, got: {data}",
                )
            try:
                extra = await asyncio.wait_for(ws.recv(), timeout=3)
                check(False, "", f"OpenAI-only /ws/host/* stayed open and sent: {extra[:200]}")
            except websockets.exceptions.ConnectionClosed as closed:
                check(
                    closed.code == expected_code,
                    f"OpenAI-only /ws/host/* closed with {expected_code}",
                    f"Expected close code {expected_code} for an OpenAI-only host, got {closed.code}",
                )
    except websockets.exceptions.ConnectionClosed as e:
        check(
            e.code == expected_code,
            f"OpenAI-only /ws/host/* closed immediately with {expected_code}",
            f"Expected close code {expected_code} for an OpenAI-only host, got {e.code}",
        )
    except Exception as e:
        check(False, "", f"OpenAI-only /ws/host/* test raised unexpected error: {e}")


async def test_ws_personal_removed() -> None:
    """The unauthenticated /ws/personal endpoint was removed: the WebSocket handshake must be refused."""
    print("\nTesting removed WebSocket /ws/personal...")
    uri = f"{WS_URL}/ws/personal"
    try:
        async with websockets.connect(uri):
            check(False, "", "/ws/personal accepted a WebSocket connection (endpoint should be removed)")
    except websockets.exceptions.InvalidHandshake as e:
        # websockets<14 exposes .status_code; newer versions expose .response.status_code
        status = getattr(e, "status_code", None) or getattr(getattr(e, "response", None), "status_code", None)
        check(
            isinstance(status, int) and 400 <= status < 500,
            f"Removed /ws/personal refuses the WebSocket handshake (HTTP {status})",
            f"/ws/personal handshake failed with unexpected status {status}: {e}",
        )
    except Exception as e:
        check(False, "", f"/ws/personal test raised unexpected error: {e}")


async def test_ws_disallowed_origin() -> None:
    print("\nTesting WebSocket Origin Enforcement...")
    for path in ("/ws/host/999999", "/ws/listener/999999"):
        uri = f"{WS_URL}{path}"
        try:
            async with websockets.connect(uri, origin="https://evil.example.com") as ws:
                try:
                    await asyncio.wait_for(ws.recv(), timeout=3)
                    check(False, "", f"{path} accepted disallowed Origin")
                except websockets.exceptions.ConnectionClosed as closed:
                    check(
                        closed.code == 4403,
                        f"{path} rejected disallowed Origin with 4403",
                        f"{path} closed with {closed.code} instead of 4403",
                    )
        except websockets.exceptions.ConnectionClosed as e:
            check(
                e.code == 4403,
                f"{path} rejected disallowed Origin with 4403",
                f"{path} closed with {e.code} instead of 4403",
            )
        except Exception as e:
            check(False, "", f"Origin test for {path} failed with unexpected error: {e}")


def _handshake_header(ws, which: str) -> str:
    """The Sec-WebSocket-Extensions header the client sent ("request") or got back ("response")."""
    headers = getattr(ws, f"{which}_headers", None)  # websockets < 14
    if headers is None:
        headers = getattr(getattr(ws, which, None), "headers", None) or {}
    return headers.get("Sec-WebSocket-Extensions", "") or ""


async def test_no_deflate() -> None:
    """Per-message deflate stays off: each compressed socket costs memory and event-loop time per frame."""
    print("\nTesting WebSocket compression...")
    # Not a room code: the server accepts and closes with 4000 before any room lookup.
    try:
        async with websockets.connect(f"{WS_URL}/ws/listener/deflate-check", compression="deflate") as ws:
            offered, answered = _handshake_header(ws, "request"), _handshake_header(ws, "response")
        check(
            "permessage-deflate" in offered and "permessage-deflate" not in answered,
            "A handshake offering permessage-deflate doesn't get it",
            f"permessage-deflate negotiated (offered {offered!r}, answered {answered!r})",
        )
    except Exception as e:
        check(False, "", f"Deflate check raised unexpected error: {e}")


async def listener_outcome(code: str) -> Tuple[Optional[str], Optional[int], str]:
    """Join room `code` as a listener: (type of the first message, close code, close reason); closes it."""
    try:
        async with websockets.connect(f"{WS_URL}/ws/listener/{code}") as ws:
            first = json.loads(await asyncio.wait_for(ws.recv(), timeout=5))
            return first.get("type"), None, ""
    except websockets.exceptions.ConnectionClosed as closed:
        return (None, *close_info(closed))


async def test_listener_limits(host_login_required: bool) -> None:
    print("\nTesting listener limits...")
    first, code, reason = await listener_outcome("999999")  # counts as one wrong code
    check(code == 4004, "A listener for a room that doesn't exist gets 4004",
          f"A listener for a room that doesn't exist got {first or code} {reason}")

    if PRODUCTION:
        skip("listener in a room and a full room", "VERIFY_PRODUCTION=1 opens no rooms and few sockets")
        return
    if not created_rooms:
        skip("listener in a room and a full room", room_creation_blocked(host_login_required) or "no room was created")
        return
    room = created_rooms[0][0]
    first, code, reason = await listener_outcome(room)
    check(first == "session_info", "A listener in an existing room gets session_info",
          f"A listener in room {room} got {first or code} {reason}")

    raw_cap = os.getenv("VERIFY_MAX_LISTENERS_PER_SESSION", "").strip()
    cap = int(raw_cap) if raw_cap.isdigit() else 0
    if not 0 < cap <= MAX_FILL_LISTENERS:
        skip("a full room", f"set VERIFY_MAX_LISTENERS_PER_SESSION (1-{MAX_FILL_LISTENERS}) to the server's "
             "MAX_LISTENERS_PER_SESSION to fill a room (the default, 200, is too many sockets)")
        return
    async with contextlib.AsyncExitStack() as stack:
        joined = 0
        for _ in range(cap):
            ws = await stack.enter_async_context(websockets.connect(f"{WS_URL}/ws/listener/{room}"))
            if json.loads(await asyncio.wait_for(ws.recv(), timeout=5)).get("type") == "session_info":
                joined += 1
        first, code, reason = await listener_outcome(room)
    check(joined == cap and code == 4029,
          f"{cap} listeners fill the room; the next gets 4029 ({reason})",
          f"{joined} of {cap} listeners joined; the next got {first or code} {reason}")


async def host_attempt(room: str, config: dict, *, until_ready: bool = True):
    """Open /ws/host/{room} and send `config`: (socket, the first ready or error message, close code)."""
    ws = await websockets.connect(f"{WS_URL}/ws/host/{room}")
    await ws.send(json.dumps(config))
    try:
        while True:
            data = json.loads(await asyncio.wait_for(ws.recv(), timeout=15))
            if data.get("type") in ("ready", "error"):
                return ws, data, None
    except websockets.exceptions.ConnectionClosed as closed:
        return ws, None, close_info(closed)[0]


async def wait_closed(ws, timeout: float = 15.0) -> Optional[int]:
    try:
        while True:
            await asyncio.wait_for(ws.recv(), timeout=timeout)
    except websockets.exceptions.ConnectionClosed as closed:
        return close_info(closed)[0]
    except asyncio.TimeoutError:
        return None


async def test_takeover_and_ownership(host_login_required: bool) -> None:
    print("\nTesting host takeover and room ownership...")
    if PRODUCTION:
        skip("takeover and ownership", "VERIFY_PRODUCTION=1 takes no room over")
        return
    if not created_rooms:
        skip("takeover and ownership", room_creation_blocked(host_login_required) or "no room was created")
        return
    room, secret = created_rooms[0]
    cfg = requests.get(f"{BASE_URL}/api/config", timeout=5)
    stt = (cfg.json() if cfg.status_code == 200 else {}).get("stt_provider", "deepgram")

    def host_config(keys: Dict[str, str], *, token: str = "", host_secret: str = "") -> dict:
        config = {"type": "config", "api_keys": keys, "source_lang": "tr", "target_lang": "en",
                  "tts_service": "openai", "voice_id": "onyx"}
        if token:
            config["id_token"] = token
        if host_secret:
            config["host_secret"] = host_secret
        return config

    # Another owner: refused before any provider is called, so placeholder keys do.
    placeholder_keys = {stt: PLACEHOLDER_KEY, "openai": PLACEHOLDER_KEY}
    if host_login_required and not OTHER_HOST_TOKEN:
        skip("another owner's host connection", "login is on and VERIFY_OTHER_HOST_TOKEN is not set")
    else:
        other = (host_config(placeholder_keys, token=OTHER_HOST_TOKEN) if host_login_required
                 else host_config(placeholder_keys, host_secret="not-this-rooms-secret"))
        ws, data, code = await host_attempt(room, other)
        if code is None:
            code = await wait_closed(ws)
        await ws.close()
        check((data or {}).get("code") == "session_not_found" and code == 4004,
              "Another owner's host connection is refused (session_not_found, 4004)",
              f"Another owner's host connection got {data} and close code {code}")

    # The same owner again takes the room over; the old connection gets 4010.
    keys = {stt: os.getenv(f"VERIFY_{stt.upper()}_KEY", "").strip(), "openai": os.getenv("VERIFY_OPENAI_KEY", "").strip()}
    if not all(keys.values()):
        skip("same-owner takeover", f"a host takes a room only with a live speech stream: set VERIFY_{stt.upper()}_KEY "
             "and VERIFY_OPENAI_KEY (real keys, never printed)")
        return
    owner = host_config(keys, token=HOST_TOKEN if host_login_required else "", host_secret=secret)
    a, a_data, a_code = await host_attempt(room, owner)
    b = None
    try:
        if (a_data or {}).get("type") != "ready":
            check(False, "", f"The owner's host connection didn't go live: {a_data} (close code {a_code})")
            return
        b, b_data, b_code = await host_attempt(room, owner)
        a_closed = await wait_closed(a)
        check((b_data or {}).get("type") == "ready" and a_closed == 4010,
              "The owner's second host connection takes the room over; the first gets 4010",
              f"Second connection got {b_data} (close {b_code}); the first closed with {a_closed}")
    finally:
        for ws in (a, b):
            if ws is not None:
                await ws.close()


async def run_ws_tests(host_login_required: bool) -> None:
    await test_ws_host_auth_or_byok(host_login_required)
    await test_ws_host_openai_only(host_login_required)
    await test_ws_personal_removed()
    await test_ws_disallowed_origin()
    await test_no_deflate()
    for test in (test_listener_limits(host_login_required), test_takeover_and_ownership(host_login_required)):
        name = test.__name__
        try:
            await test
        except Exception as e:
            check(False, "", f"{name} raised an unexpected error: {type(e).__name__}: {e}")


def end_created_rooms(host_login_required: bool) -> None:
    """End every room this run made (DELETE /api/sessions/{code}); each must then be gone (404)."""
    if not created_rooms:
        return
    print("\nEnding the rooms this script created...")
    ended = []
    for code, secret in created_rooms:
        headers = host_headers(host_login_required, secret)
        deadline = time.monotonic() + 10  # listener and host sockets just closed may take a moment to leave
        while True:
            r = requests.delete(f"{BASE_URL}/api/sessions/{code}", headers=headers, timeout=5)
            if r.status_code != 409 or time.monotonic() > deadline:
                break
            time.sleep(0.25)
        gone = requests.get(f"{BASE_URL}/api/sessions/{code}", headers=headers, timeout=5).status_code
        if r.status_code == 200 and gone == 404:
            ended.append(code)
        else:
            check(False, "", f"Room {code} was not ended: DELETE {r.status_code}, then GET {gone}")
    if ended:
        check(True, f"Ended the {len(ended)} room(s) this script created ({', '.join(ended)}); each now 404", "")
    created_rooms.clear()


def test_faked_client_ip_headers() -> None:
    """Faked client-IP headers must not reset the per-IP invalid-code limiter.

    Sends 11 unknown room codes with one fake client IP, then one more with a different fake IP;
    the last must still be 429. The rightmost X-Forwarded-For entries stand in for what the
    server's own proxies append (VERIFY_TRUSTED_PROXY_HOPS, default 1, should match the server's
    TRUSTED_PROXY_HOPS), so they stay fixed; only the client-written values change. Runs last because
    it uses up the invalid-code allowance of whatever IP the server sees for about a minute.
    """
    print("\nTesting faked client-IP headers against the invalid-code limiter...")
    hops = max(1, int(os.getenv("VERIFY_TRUSTED_PROXY_HOPS", "1")))
    proxy_appended = [f"203.0.113.{random.randint(1, 254)}"] + [f"10.0.0.{i + 1}" for i in range(hops - 1)]

    def miss(fake_ip: str) -> int:
        headers = {
            "X-Forwarded-For": ", ".join([fake_ip] + proxy_appended),
            "CF-Connecting-IP": fake_ip,
            "True-Client-IP": fake_ip,
        }
        return requests.get(f"{BASE_URL}/api/session/999999", headers=headers, timeout=5).status_code

    first = [miss("198.51.100.1") for _ in range(11)]
    last = miss("198.51.100.2")
    check(
        first[-1] == 429 and last == 429,
        "Invalid-code limiter holds when the faked client IP changes (429)",
        f"Faked client-IP headers reset the invalid-code limiter: statuses {first} then {last}",
    )


if __name__ == "__main__":
    print(f"Target: {BASE_URL} ({'production mode: read-only checks' if PRODUCTION else 'local mode'})")
    host_login_req = True
    try:
        host_login_req = test_api_isolation()
        test_static_files()
        test_voices_need_own_key()
        asyncio.run(run_ws_tests(host_login_req))
    except KeyboardInterrupt:
        sys.exit(130)
    finally:
        end_created_rooms(host_login_req)
    test_faked_client_ip_headers()

    if skipped:
        print(f"\nSkipped ({len(skipped)}): " + "; ".join(skipped))
    if failures:
        print(f"\nFAILED: {failures} security check(s) failed.")
        sys.exit(1)
    print("\nALL SECURITY CHECKS PASSED.")
    sys.exit(0)
