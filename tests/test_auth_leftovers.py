"""Auth leftovers (review round 7, fix 18). No network, no API keys.

- S6: repr() and str() of a Session (and of a ProcessingTask) show no API key, no context or profile
  text, nothing that was said or translated, and not who owns the room.
- Open hosting: with no HOST_ALLOWED_EMAILS anyone signed in may host, verified email or not. With an
  allowlist the token must also say email_verified; a listed but unverified email is refused like a
  failing token (401 / login_required + 4001), with a message that says to verify the email.
- MAX_ROOMS_PER_HOST: one owner holds at most that many rooms, live or not. Its oldest idle rooms make
  way first; past that a new room is refused with a clear 429. Resuming a room, the host page's "new
  code" (replace_code) and reconnects never count as a new room.
- DELETE /api/sessions/{code}: the owner ends a room nobody is using (409 while in use, 404 otherwise).
- A sign-in check that couldn't run (Google's certificates unreachable) is not a failing token: never
  counted, 503 on HTTP, login_unavailable + close 1013 on /ws/host (host.html retries it; fix 19).
- The shared REST pool (providers.get_http_client) keeps no cookie, so one user's provider answer can't
  set a cookie that goes out with another user's request.

Run: python tests/test_auth_leftovers.py   (or python -m unittest discover -s tests)
"""

from __future__ import annotations

import base64
import json
import sys
import unittest
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional
from unittest import mock

TESTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TESTS_DIR.parent
for _p in (str(REPO_ROOT), str(TESTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import httpx  # noqa: E402
from fastapi import HTTPException  # noqa: E402
from starlette.datastructures import Headers  # noqa: E402

import providers  # noqa: E402
import server  # noqa: E402
import test_host_takeover as takeover  # noqa: E402  (module import: its tests aren't collected here)
from _bounded import BoundedAsyncTestCase  # noqa: E402
from _pinned_env import pin_server_settings  # noqa: E402

IP = "203.0.113.40"
OTHER_IP = "203.0.113.41"


def request_from(ip: str, body: Optional[dict] = None) -> SimpleNamespace:
    raw = json.dumps(body or {}).encode()

    async def read_body() -> bytes:
        return raw

    return SimpleNamespace(headers=Headers(raw=[]), client=SimpleNamespace(host=ip, port=1234), body=read_body)


# ---------------------------------------------------------------------------------------------
# S6: nothing sensitive in repr()/str()
# ---------------------------------------------------------------------------------------------


class NothingSensitiveInReprTest(BoundedAsyncTestCase):
    async def test_session_repr_and_str(self) -> None:
        sentinels = {
            "key": "sk-SENTINEL-KEY",
            "context": "SENTINEL-CONTEXT-TEXT",
            "profile": "SENTINEL-PROFILE-NAME",
            "said": "SENTINEL-SAID",
            "translated": "SENTINEL-TRANSLATED",
            "uid": "SENTINEL-UID",
            "ip": "198.51.100.199",
        }
        session = server.Session(id="135790", name="Lecture", owner_uid=sentinels["uid"], owner_ip=sentinels["ip"])
        self.addCleanup(session.processor.stop)
        session.api_keys = {p: f"{sentinels['key']}-{p}" for p in server.PROVIDER_NAMES}
        session.config = {"user_context": sentinels["context"], "profile_name": sentinels["profile"],
                          "voice_id": "onyx"}
        session.translation_context.append((sentinels["said"], sentinels["translated"]))
        session.openai_client = SimpleNamespace(api_key=sentinels["key"])  # whatever a client shows
        session._openai_client_key = sentinels["key"]
        task = server.ProcessingTask(text=sentinels["said"], session_id=session.id, speaker_id=0)

        for shown in (repr(session), str(session), f"{session!r}", repr([session]), repr({"room": session}),
                      repr(task), str(task)):
            for what, value in sentinels.items():
                self.assertNotIn(value, shown, f"the {what} is shown")
            self.assertNotIn(session.host_secret, shown)
        self.assertIn("135790", repr(session), "the room id is still shown")


# ---------------------------------------------------------------------------------------------
# Open hosting; email_verified only with an allowlist
# ---------------------------------------------------------------------------------------------


def jwt_shaped(kid: str = "test-kid") -> str:
    """Passes the cheap syntax check (RS256, a key id); the signature check itself is faked."""
    header = base64.urlsafe_b64encode(json.dumps({"alg": "RS256", "kid": kid}).encode()).decode().rstrip("=")
    return f"{header}.e30.c2ln"


class HostSignInTestBase(BoundedAsyncTestCase):
    LISTED = "host@example.org"

    async def asyncSetUp(self) -> None:
        pin_server_settings(self, server)
        self.claims: Dict[str, Any] = {}
        self.set_claims()
        patchers = [
            mock.patch("google.oauth2.id_token.verify_firebase_token", lambda *args, **kwargs: dict(self.claims)),
            mock.patch.multiple(
                server, HOST_LOGIN_REQUIRED=True, HOST_ALLOWED_EMAILS=set(), ALLOWED_ORIGINS=set(),
                TRUSTED_PROXY_HOPS=0, CLIENT_IP_HEADER="", sessions={},
                _host_auth_fail_limiter=server.RateLimiter(limit=10, window_seconds=60.0),
                _ws_connections_by_ip=defaultdict(int),
            ),
        ]
        for patcher in patchers:
            patcher.start()
            self.addCleanup(patcher.stop)

    def set_claims(self, **changes: Any) -> None:
        self.claims = {
            "iss": f"https://securetoken.google.com/{server.FIREBASE_PROJECT_ID}",
            "sub": "uid-host",
            "email": self.LISTED,
            "email_verified": True,
            "firebase": {"sign_in_provider": "password"},
        }
        for name, value in changes.items():
            if value is None:
                self.claims.pop(name, None)
            else:
                self.claims[name] = value

    def allowlist(self, *emails: str) -> None:
        patcher = mock.patch.object(server, "HOST_ALLOWED_EMAILS", set(emails))
        patcher.start()
        self.addCleanup(patcher.stop)

    async def sign_in_http(self) -> str:
        return await server._authenticate_host_http(request_from(IP), f"Bearer {jwt_shaped()}")

    async def host_ws(self) -> takeover.FakeHostSocket:
        ws = takeover.FakeHostSocket("host", {
            "type": "config", "id_token": jwt_shaped(), "api_keys": dict(takeover.KEYS),
            "source_lang": "tr", "target_lang": "en", "tts_service": "openai",
        })
        ws.client = SimpleNamespace(host=IP, port=1234)
        await server.host_broadcast_ws(ws, takeover.ROOM)
        return ws


class EmailVerifiedTest(HostSignInTestBase):
    async def test_no_allowlist_anyone_signed_in_may_host(self) -> None:
        for changes in ({"email_verified": False}, {"email_verified": None}, {"email": None, "email_verified": None}):
            self.set_claims(**changes)
            self.assertEqual(await self.sign_in_http(), "uid-host", changes)
        self.set_claims(firebase={"sign_in_provider": "anonymous"})
        with self.assertRaises(HTTPException):
            await self.sign_in_http()

    async def test_allowlist_needs_a_verified_listed_email(self) -> None:
        self.allowlist(self.LISTED)
        self.assertEqual(await self.sign_in_http(), "uid-host")
        self.set_claims(email="Host@Example.ORG")
        self.assertEqual(await self.sign_in_http(), "uid-host", "the list ignores case")

        self.set_claims(email="someone@example.org")
        with self.assertRaises(HTTPException) as refused:
            await self.sign_in_http()
        self.assertEqual((refused.exception.status_code, refused.exception.detail),
                         (401, "Sign in required to host a session."), "not listed: the usual refusal")

        for unverified in (False, None, "true"):
            self.set_claims(email_verified=unverified)
            with self.assertRaises(HTTPException) as refused:
                await self.sign_in_http()
            self.assertEqual((refused.exception.status_code, refused.exception.detail),
                             (401, server.HOST_EMAIL_NOT_VERIFIED_MESSAGE), f"email_verified={unverified!r}")
            self.assertIn("verif", refused.exception.detail.lower())
        self.assertEqual(server._host_auth_fail_limiter.count(IP), 4, "counted like any failing token")

    async def test_unverified_listed_email_on_the_host_socket(self) -> None:
        self.allowlist(self.LISTED)
        self.set_claims(email_verified=False)
        ws = await self.host_ws()
        self.assertEqual([(m.get("code"), m.get("message")) for m in ws.messages("error")],
                         [("login_required", server.HOST_EMAIL_NOT_VERIFIED_MESSAGE)])
        self.assertEqual(ws.close_codes, [4001])

        # Verified: sign-in passes (this room doesn't exist, so the next check refuses it).
        self.set_claims()
        ws = await self.host_ws()
        self.assertEqual([m.get("code") for m in ws.messages("error")], ["session_not_found"])
        self.assertEqual(ws.close_codes, [4004])

    async def test_a_forged_or_broken_token_is_still_a_plain_failure(self) -> None:
        self.allowlist(self.LISTED)
        with mock.patch("google.oauth2.id_token.verify_firebase_token", side_effect=ValueError("bad signature")):
            with self.assertLogs(server.logger, level="WARNING"):
                self.assertIsNone(await server.verify_host_token(jwt_shaped()))
        self.set_claims(email_verified=False)
        with self.assertRaises(server.HostEmailNotVerified):
            await server.verify_host_token(jwt_shaped())


class SignInCheckUnavailableTest(HostSignInTestBase):
    """Review round 7 H4 (fix 19): Google's certificates unreachable (a network error, or an HTTP error
    status) is not a failing token: never counted, and the host is asked to try again (login_unavailable
    + close 1013 on the socket, which host.html retries; 503 on HTTP). A forged token is still refused."""

    async def asyncSetUp(self) -> None:
        await super().asyncSetUp()
        from google.auth.exceptions import TransportError

        patcher = mock.patch("google.oauth2.id_token.verify_firebase_token",
                             side_effect=TransportError("Could not fetch certificates at https://example.invalid"))
        patcher.start()
        self.addCleanup(patcher.stop)

    async def test_the_check_is_unavailable_not_failed(self) -> None:
        with self.assertLogs(server.logger, level="WARNING") as logs:
            with self.assertRaises(server.HostLoginUnavailable):
                await server.verify_host_token(jwt_shaped())
        self.assertIn("unavailable", "\n".join(logs.output))

    async def test_http_sign_in_gets_503_and_is_not_counted(self) -> None:
        for _ in range(12):  # past the failure limit (10): still 503, never 429
            with self.assertRaises(HTTPException) as refused:
                await self.sign_in_http()
            self.assertEqual((refused.exception.status_code, refused.exception.detail),
                             (503, server.HOST_LOGIN_UNAVAILABLE_MESSAGE))
        self.assertEqual(server._host_auth_fail_limiter.count(IP), 0)

    async def test_host_socket_is_told_to_try_again(self) -> None:
        for _ in range(12):
            ws = await self.host_ws()
            self.assertEqual([(m.get("code"), m.get("message")) for m in ws.messages("error")],
                             [("login_unavailable", server.HOST_LOGIN_UNAVAILABLE_MESSAGE)])
            self.assertEqual(ws.close_codes, [1013])
        self.assertEqual(server._host_auth_fail_limiter.count(IP), 0)
        self.assertEqual(sum(server._ws_connections_by_ip.values()), 0, "the socket slots are released")

    async def test_a_forged_token_is_still_refused_once_google_answers(self) -> None:
        with mock.patch("google.oauth2.id_token.verify_firebase_token", side_effect=ValueError("bad signature")):
            with self.assertLogs(server.logger, level="WARNING"):
                ws = await self.host_ws()
        self.assertEqual([m.get("code") for m in ws.messages("error")], ["login_required"])
        self.assertEqual(ws.close_codes, [4001])
        self.assertEqual(server._host_auth_fail_limiter.count(IP), 1)


# ---------------------------------------------------------------------------------------------
# MAX_ROOMS_PER_HOST and ending a room
# ---------------------------------------------------------------------------------------------


class RoomTestBase(BoundedAsyncTestCase):
    LOGIN_REQUIRED = False
    MAX_ROOMS = 3

    async def asyncSetUp(self) -> None:
        pin_server_settings(self, server)
        patcher = mock.patch.multiple(
            server, HOST_LOGIN_REQUIRED=self.LOGIN_REQUIRED, TRUSTED_PROXY_HOPS=0, CLIENT_IP_HEADER="",
            MAX_ROOMS_PER_HOST=self.MAX_ROOMS, MAX_PENDING_SESSIONS_PER_HOST=5, MAX_SESSIONS=100,
            sessions={}, _recently_ended_codes={}, _connect_locks={},
            _session_create_limiter=server.RateLimiter(limit=100, window_seconds=60.0),
            _host_auth_fail_limiter=server.RateLimiter(limit=100, window_seconds=60.0),
            verify_host_token=self.fake_verify_host_token,
        )
        patcher.start()
        self.addCleanup(patcher.stop)
        self.rooms: List[server.Session] = []

    async def asyncTearDown(self) -> None:
        for room in self.rooms:
            room.processor.stop()

    @staticmethod
    async def fake_verify_host_token(token: Any) -> Optional[str]:
        return token.split(":", 1)[1] if isinstance(token, str) and token.startswith("token:") else None

    @staticmethod
    def auth(uid: Optional[str]) -> Optional[str]:
        return f"Bearer token:{uid}" if uid else None

    async def post(self, body: Optional[dict] = None, *, uid: Optional[str] = None, ip: str = IP) -> dict:
        reply = await server.create_or_resume_session(request_from(ip, body), authorization=self.auth(uid),
                                                      x_host_secret=None)
        room = server.sessions[reply["session_id"]]
        if room not in self.rooms:
            self.rooms.append(room)
        return reply

    async def refused(self, body: Optional[dict] = None, *, uid: Optional[str] = None, ip: str = IP) -> HTTPException:
        before = set(server.sessions)
        with self.assertRaises(HTTPException) as refused:
            await self.post(body, uid=uid, ip=ip)
        self.assertEqual(set(server.sessions), before, "a refusal changes no room")
        return refused.exception

    @staticmethod
    def in_use(reply: dict) -> server.Session:
        room = server.sessions[reply["session_id"]]
        room.listener_ws_set.add(object())  # one listener (a phone) keeps a room alive
        return room


class RoomsPerHostTest(RoomTestBase):
    async def test_rooms_in_use_are_capped_per_owner(self) -> None:
        mine = [self.in_use(await self.post()) for _ in range(self.MAX_ROOMS)]
        refusal = await self.refused()
        self.assertEqual((refusal.status_code, refusal.detail), (429, server.rooms_per_host_message()))
        self.assertIn(f"{self.MAX_ROOMS} rooms in use", refusal.detail)
        self.assertTrue(all(server.sessions.get(r.id) is r for r in mine), "none of them was evicted")

        other = await self.post(ip=OTHER_IP)  # another owner (login off: another IP) is not affected
        self.assertIn(other["session_id"], server.sessions)

    async def test_idle_rooms_make_way_first(self) -> None:
        idle = server.sessions[(await self.post())["session_id"]]
        busy = [self.in_use(await self.post()) for _ in range(self.MAX_ROOMS - 1)]
        new = await self.post()
        self.assertNotIn(idle.id, server.sessions, "the idle room was evicted")
        self.assertFalse(idle.processor.is_running)
        self.assertEqual({r.id for r in busy} | {new["session_id"]}, set(server.sessions))

        self.in_use(new)
        await self.refused()

    async def test_resuming_a_room_never_counts(self) -> None:
        rooms = [await self.post() for _ in range(self.MAX_ROOMS)]
        for reply in rooms:
            self.in_use(reply)
        for reply in rooms:  # e.g. the host page reloaded in every tab
            again = await self.post({"resume_code": reply["session_id"], "host_secret": reply["host_secret"]})
            self.assertEqual(again["session_id"], reply["session_id"])
        self.assertEqual(len(server.sessions), self.MAX_ROOMS)

    async def test_the_hosts_own_flow_never_hits_the_cap(self) -> None:
        patcher = mock.patch.object(server, "MAX_ROOMS_PER_HOST", 1)
        patcher.start()
        self.addCleanup(patcher.stop)
        first = await self.post({"name": "Lecture"})  # the page's first load
        secret = {"host_secret": first["host_secret"]}
        for _ in range(3):  # reloads and reconnects resume the same room
            self.assertEqual((await self.post({"resume_code": first["session_id"], **secret}))["session_id"],
                             first["session_id"])
        # "New code" while the room is idle: the old one is retired, the new one takes its place.
        second = await self.post({"replace_code": first["session_id"], **secret})
        self.assertEqual(set(server.sessions), {second["session_id"]})
        self.in_use(second)
        self.assertEqual(
            (await self.post({"resume_code": second["session_id"], "host_secret": second["host_secret"]}))["session_id"],
            second["session_id"], "a room with listeners is still resumed")


class RoomsPerSignedInHostTest(RoomTestBase):
    LOGIN_REQUIRED = True

    async def test_the_cap_follows_the_account_not_the_network(self) -> None:
        for ip in ("203.0.113.50", "203.0.113.51", "2001:db8:9::1"):
            self.in_use(await self.post(uid="uid-a", ip=ip))
        refusal = await self.refused(uid="uid-a", ip="198.51.100.9")
        self.assertEqual(refusal.status_code, 429)
        self.in_use(await self.post(uid="uid-b", ip="203.0.113.50"))  # another account on the same Wi-Fi


class EndRoomTest(RoomTestBase):
    async def end(self, code: str, *, secret: Optional[str] = None, uid: Optional[str] = None) -> dict:
        return await server.end_owned_session(request_from(IP), code, authorization=self.auth(uid),
                                              x_host_secret=secret)

    async def end_refused(self, code: str, **kwargs: Any) -> int:
        with self.assertRaises(HTTPException) as refused:
            await self.end(code, **kwargs)
        self.assertIn(code, server.sessions, "the room is still there")
        return refused.exception.status_code

    async def test_the_owner_ends_an_unused_room(self) -> None:
        reply = await self.post()
        room = server.sessions[reply["session_id"]]
        room.had_activity = True
        self.assertEqual(await self.end_refused(room.id, secret="not-the-secret"), 404)
        self.assertEqual(await self.end_refused(room.id), 404)

        room.listener_ws_set.add(object())  # a phone
        self.assertEqual(await self.end_refused(room.id, secret=reply["host_secret"]), 409)
        room.listener_ws_set.clear()
        room.host_ws = SimpleNamespace(name="host")
        self.assertEqual(await self.end_refused(room.id, secret=reply["host_secret"]), 409)
        room.host_ws = None

        with self.assertLogs(server.logger, level="INFO"):
            self.assertEqual(await self.end(room.id, secret=reply["host_secret"]), {"ended": True})
        self.assertNotIn(room.id, server.sessions)
        self.assertFalse(room.processor.is_running)
        self.assertIn(room.id, server._recently_ended_codes, "a used code rests before it is given out again")
        with self.assertRaises(HTTPException) as gone:
            await self.end(room.id, secret=reply["host_secret"])
        self.assertEqual(gone.exception.status_code, 404)


class EndSignedInRoomTest(EndRoomTest):
    LOGIN_REQUIRED = True

    async def test_the_owner_ends_an_unused_room(self) -> None:
        reply = await self.post(uid="uid-a")
        code = reply["session_id"]
        self.assertEqual(await self.end_refused(code), 401)
        self.assertEqual(await self.end_refused(code, uid="uid-b", secret=reply["host_secret"]), 404,
                         "with login on only the account counts, not the secret")
        with self.assertLogs(server.logger, level="INFO"):
            self.assertEqual(await self.end(code, uid="uid-a"), {"ended": True})
        self.assertNotIn(code, server.sessions)


# ---------------------------------------------------------------------------------------------
# The shared REST pool keeps no cookies
# ---------------------------------------------------------------------------------------------


class RestPoolCookiesTest(BoundedAsyncTestCase):
    async def asyncSetUp(self) -> None:
        self.requests: List[httpx.Request] = []

        def answer(request: httpx.Request) -> httpx.Response:
            self.requests.append(request)
            # A provider (or its CDN) setting a cookie, e.g. a load-balancer or bot-check cookie.
            return httpx.Response(200, json={"projects": []},
                                  headers={"set-cookie": "__cf_bm=set-for-one-user; path=/; HttpOnly"})

        self.pool = providers.new_http_client(transport=httpx.MockTransport(answer))
        self.addAsyncCleanup(self.pool.aclose)
        patcher = mock.patch.object(providers, "_http_client", self.pool)
        patcher.start()
        self.addCleanup(patcher.stop)

    async def test_one_users_cookie_never_goes_out_with_anothers_request(self) -> None:
        self.assertIs(providers.get_http_client(), self.pool)
        for key in ("dg-user-one", "dg-user-two", "dg-user-one"):
            self.assertTrue((await providers.test_key("deepgram", key))["ok"])
        self.assertEqual([r.headers.get("authorization") for r in self.requests],
                         ["Token dg-user-one", "Token dg-user-two", "Token dg-user-one"])
        self.assertEqual([r.headers.get("cookie") for r in self.requests], [None] * 3, "no cookie is sent")
        self.assertEqual(len(self.pool.cookies.jar), 0, "nor kept")

    async def test_the_shared_client_as_built(self) -> None:
        with mock.patch.object(providers, "_http_client", None):
            client = providers.get_http_client()
            self.addAsyncCleanup(client.aclose)
            answer = httpx.Response(200, headers={"set-cookie": "sid=abc; path=/"},
                                    request=httpx.Request("GET", "https://api.elevenlabs.io/v1/user"))
            client.cookies.extract_cookies(answer)
            self.assertEqual(len(client.cookies.jar), 0)


if __name__ == "__main__":
    unittest.main()
