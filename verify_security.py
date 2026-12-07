import asyncio
import json
import os
import random
import sys
import requests
import websockets

BASE_URL = os.getenv("VERIFY_BASE_URL", "http://127.0.0.1:8000")
WS_URL = os.getenv("VERIFY_WS_URL", "ws://127.0.0.1:8000")

failures = 0


def check(ok: bool, pass_msg: str, fail_msg: str) -> None:
    global failures
    if ok:
        print(f"PASS: {pass_msg}")
    else:
        failures += 1
        print(f"FAIL: {fail_msg}")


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
    else:
        r1 = requests.post(f"{BASE_URL}/api/sessions", json={"name": "Lecture"}, timeout=5)
        r2 = requests.post(f"{BASE_URL}/api/sessions", json={"name": "Lecture"}, timeout=5)
        d1 = r1.json() if r1.status_code == 200 else {}
        d2 = r2.json() if r2.status_code == 200 else {}
        c1 = d1.get("session_id", "")
        c2 = d2.get("session_id", "")
        check(
            r1.status_code == 200 and r2.status_code == 200 and len(c1) == 6 and c1.isdigit() and len(c2) == 6 and c2.isdigit() and c1 != c2,
            f"Duplicate session titles receive distinct 6-digit codes ({c1}, {c2})",
            f"Expected distinct 6-digit codes for duplicate titles, got r1={r1.status_code}:{c1}, r2={r2.status_code}:{c2}",
        )
        # Anti-oracle: wrong X-Host-Secret on GET /api/sessions/{c1} returns 404
        probe = requests.get(
            f"{BASE_URL}/api/sessions/{c1}",
            headers={"X-Host-Secret": "wrong_secret"},
            timeout=5,
        )
        check(
            probe.status_code == 404,
            "GET /api/sessions/{code} rejects wrong host_secret with 404 (no oracle)",
            f"Expected 404 for wrong host_secret, got {probe.status_code}",
        )
    return host_login_required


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


async def run_ws_tests(host_login_required: bool) -> None:
    await test_ws_host_auth_or_byok(host_login_required)
    await test_ws_host_openai_only(host_login_required)
    await test_ws_personal_removed()
    await test_ws_disallowed_origin()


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
    host_login_req = test_api_isolation()
    test_voices_need_own_key()
    try:
        asyncio.run(run_ws_tests(host_login_req))
    except KeyboardInterrupt:
        sys.exit(130)
    test_faked_client_ip_headers()

    if failures:
        print(f"\nFAILED: {failures} security check(s) failed.")
        sys.exit(1)
    print("\nALL SECURITY CHECKS PASSED.")
    sys.exit(0)
