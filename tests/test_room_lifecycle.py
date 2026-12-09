"""Server room and host lifecycle (review round 7, fix 15). No network, no API keys.

- R2: a room is never discarded while a host connection holds its connect lock (the sweeper, a listener
  leaving, POST /api/sessions evicting the owner's oldest idle room), and a host whose room ended during
  the speech-recognition handshake is refused (session_not_found, 4004) instead of going live on it.
- R3: the close of a refused or superseded host connection is not awaited under the connect lock, so
  the owner's next connection gets in at once while a half-open socket's close hangs.
- R5: the room sweeper survives a failed sweep; a cancel still ends it.
- R6: a host reconnect in the same languages keeps the translation context ([PREVIOUS_SOURCE],
  [PREVIOUS_TRANSLATION]), one in other languages drops it, and neither continues an earlier sentence,
  not even through a replaced connection's last chunk translated after the takeover.
- O2 and R6's key change: every room's OpenAI client runs on one shared connection pool; each request
  carries its own room's key, the pool keeps no cookies, a room's end leaves the pool open, and a key
  change doesn't cut a voice clip still in flight on the old client.
(O3, the usage line at every host disconnect and the failed-request count: test_token_usage.py and
test_translation_timeout.py.)

Run: python tests/test_room_lifecycle.py   (or python -m unittest discover -s tests)
"""

from __future__ import annotations

import asyncio
import functools
import json
import sys
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, List, Optional
from unittest import mock

TESTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TESTS_DIR.parent
for _p in (str(REPO_ROOT), str(TESTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import httpx  # noqa: E402
import openai  # noqa: E402
from starlette.datastructures import Headers  # noqa: E402

import providers  # noqa: E402
import server  # noqa: E402
import test_host_takeover as takeover  # noqa: E402  (module import: its tests aren't collected here)
from _bounded import BoundedAsyncTestCase, wait_until  # noqa: E402
from _fakes import FAKE_AUDIO  # noqa: E402
from _pinned_env import pin_server_settings  # noqa: E402
from test_providers_fallback import completion, no_retry_wait  # noqa: E402

ROOM = takeover.ROOM
SENTENCE = "Bugün size çok önemli bir konudan, imanın insan hayatındaki yerinden uzun uzun bahsedeceğim."


class GatedSTT(takeover.FakeSTT):
    """A speech-recognition stream whose handshake (start) waits for `gate`, like Deepgram's 1-2 s."""

    def __init__(self, gate: asyncio.Event) -> None:
        super().__init__()
        self.gate = gate

    async def start(self, options: Any, addons: Any = None) -> bool:
        await self.gate.wait()
        return True


class LifecycleTestBase(takeover.HostTakeoverTestBase):
    """The takeover tests' fakes, plus a gated handshake and a translation fake that records the
    context it was given and fills translation_context like the real translate_text."""

    async def asyncSetUp(self) -> None:
        await super().asyncSetUp()
        self.stt_gate = asyncio.Event()
        self.stt_gate.set()  # open unless a test closes it
        self.calls: List[tuple] = []  # (text, [PREVIOUS_SOURCE], continues, ends_sentence)

    def fake_make_stt(self, *args: Any, **kwargs: Any) -> GatedSTT:
        stt = GatedSTT(self.stt_gate)
        self.stts.append(stt)
        return stt

    async def fake_translate(self, text: str, session: Any, history: Optional[list] = None,
                             ends_sentence: Optional[bool] = None, continues: Optional[bool] = None) -> str:
        self.calls.append((text, list(history or []), continues, ends_sentence))
        self.translated.append(text)
        translation = f"EN: {text}"
        session.translation_context.append((text, translation))
        return translation

    async def say(self, text: str, ends_sentence: bool = True) -> None:
        """A chunk of the live connection's speech, as its transcript buffer would hand it over."""
        await self.session.processor.enqueue(text, 0, source_span_s=2.0, ends_sentence=ends_sentence,
                                             spoken_at=time.monotonic(), host_conn_id=self.session.host_conn_id)


# ---------------------------------------------------------------------------------------------
# R2: no discard while a host connects; the room is checked again after the handshake
# ---------------------------------------------------------------------------------------------


class DiscardWhileConnectingTest(LifecycleTestBase):
    async def test_a_sweep_during_the_handshake_leaves_the_room_alone(self) -> None:
        # The reviewer's case: an empty room whose reservation ran out (the host tab was hidden > 1 h).
        self.session.listener_ws_set.clear()
        self.session.reserved_until = time.monotonic() - 1
        self.stt_gate.clear()
        a = takeover.FakeHostSocket("A", self.config())
        a_task = self.connect(a)
        await wait_until(lambda: self.stts, what="the speech-recognition handshake")
        self.assertTrue(self.session.connect_lock.locked())

        self.assertEqual(await server._cleanup_expired_sessions(), 0, "the sweeper's tick lands now")
        self.assertFalse(await server.discard_session_if_idle(self.session, force=True))
        self.assertIs(server.sessions.get(ROOM), self.session)
        self.assertTrue(self.session.processor.is_running)

        self.stt_gate.set()
        await wait_until(lambda: "ready" in a.types(), what="A live")
        self.assert_owner(a)
        await self.stts[0].emit_final(SENTENCE)
        await wait_until(lambda: a.messages("translation"), what="the translation reached the host")
        self.assertEqual([m["original"] for m in a.messages("translation")], [SENTENCE])
        self.assertIs(server.get_session(ROOM), self.session, "listeners can still find the room")
        await self.end(a, a_task)

    async def test_a_room_that_ended_during_the_handshake_is_refused_not_joined(self) -> None:
        self.stt_gate.clear()
        a = takeover.FakeHostSocket("A", self.config())
        a_task = self.connect(a)
        await wait_until(lambda: self.stts, what="the speech-recognition handshake")
        server.sessions.pop(ROOM)  # e.g. shutdown clears every room
        self.stt_gate.set()
        await asyncio.wait_for(a_task, timeout=2.0)

        self.assertEqual([m.get("code") for m in a.messages("error")], ["session_not_found"])
        self.assertEqual(a.close_codes, [4004])
        self.assertNotIn("ready", a.types())
        self.assertIsNone(self.session.host_ws)
        self.assertFalse(self.session.is_live)
        self.assertTrue(self.stts[0].finished, "its speech stream is closed")
        await self.settle()
        self.assertEqual(self.listener.payloads, [], "nothing is broadcast into the ended room")
        self.assertEqual(dict(server._ws_connections_by_ip), {})


class EvictionWhileConnectingTest(BoundedAsyncTestCase):
    """POST /api/sessions evicts the owner's oldest idle room past the cap, never one whose host is connecting."""

    IP = "203.0.113.30"

    async def asyncSetUp(self) -> None:
        pin_server_settings(self, server)
        patcher = mock.patch.multiple(
            server, HOST_LOGIN_REQUIRED=False, TRUSTED_PROXY_HOPS=0, CLIENT_IP_HEADER="",
            MAX_PENDING_SESSIONS_PER_HOST=2, sessions={}, _recently_ended_codes={}, _connect_locks={},
            _session_create_limiter=server.RateLimiter(limit=100, window_seconds=60.0),
        )
        patcher.start()
        self.addCleanup(patcher.stop)
        self.rooms: List[server.Session] = []

    async def asyncTearDown(self) -> None:
        for room in self.rooms:
            if room.connect_lock.locked():
                room.connect_lock.release()
            room.processor.stop()

    async def post(self) -> server.Session:
        async def body() -> bytes:
            return b"{}"

        request = SimpleNamespace(headers=Headers(raw=[]), client=SimpleNamespace(host=self.IP, port=1234), body=body)
        reply = await server.create_or_resume_session(request, authorization=None, x_host_secret=None)
        room = server.sessions[reply["session_id"]]
        self.rooms.append(room)
        return room

    async def test_the_connecting_room_is_skipped(self) -> None:
        first, second = await self.post(), await self.post()
        await first.connect_lock.acquire()  # the host is starting speech recognition in `first`
        third = await self.post()
        self.assertEqual(set(server.sessions), {first.id, second.id, third.id},
                         "a connecting room is not idle: it isn't evicted, nor counted as pending")
        self.assertTrue(first.processor.is_running)

        fourth = await self.post()  # two idle rooms again: the oldest idle one goes
        self.assertEqual(set(server.sessions), {first.id, third.id, fourth.id})
        self.assertFalse(second.processor.is_running)


# ---------------------------------------------------------------------------------------------
# R3: a refused connection's close is never awaited under the room's connect lock
# ---------------------------------------------------------------------------------------------


class RefusedCloseOutsideTheLockTest(LifecycleTestBase):
    async def asyncSetUp(self) -> None:
        await super().asyncSetUp()
        # As on the real server, where a half-open socket's close takes about 13 s, not 3 s
        patcher = mock.patch.object(server, "HOST_CLOSE_TIMEOUT_S", 30.0)
        patcher.start()
        self.addCleanup(patcher.stop)

    async def next_connection_gets_in_at_once(self, name: str) -> takeover.FakeHostSocket:
        ws = takeover.FakeHostSocket(name, self.config())
        started = time.monotonic()
        await self.connect_live(ws)
        self.assertLess(time.monotonic() - started, 1.0)
        return ws

    async def test_a_superseded_connections_hanging_close(self) -> None:
        # A starts first but its sign-in check is slow and its socket is half-open; B takes the room.
        a = takeover.FakeHostSocket("A", self.config(token_kind="slow"), close="hang")
        a_task = self.connect(a)
        await asyncio.sleep(0.01)
        await self.connect_live(takeover.FakeHostSocket("B", self.config()))

        self.slow_sign_in.set()
        await wait_until(lambda: a.close_codes, what="A refused")
        self.assertEqual(a.close_codes, [server.HOST_TAKEOVER_CLOSE_CODE], "still told it was taken over")
        self.assertFalse(self.session.connect_lock.locked(), "A's close is not awaited under the lock")
        c = await self.next_connection_gets_in_at_once("C")
        self.assertFalse(a_task.done(), "A's own handler is still closing its half-open socket")
        self.assert_owner(c)
        self.assertEqual(len(self.stts), 2, "A never opened a speech stream")

    async def test_a_refused_non_owners_hanging_close(self) -> None:
        other = takeover.FakeHostSocket("other", self.config(uid="uid-someone-else"), close="hang")
        other_task = self.connect(other)
        await wait_until(lambda: other.close_codes, what="the non-owner refused")
        self.assertEqual(other.close_codes, [4004])
        self.assertEqual([m.get("code") for m in other.messages("error")], ["session_not_found"])
        self.assertFalse(self.session.connect_lock.locked())
        a = await self.next_connection_gets_in_at_once("A")
        self.assertFalse(other_task.done())
        self.assert_owner(a)


# ---------------------------------------------------------------------------------------------
# R5: the sweeper keeps sweeping after a failed sweep
# ---------------------------------------------------------------------------------------------


class SweeperLoopTest(BoundedAsyncTestCase):
    async def test_a_failed_sweep_is_logged_and_the_next_one_runs(self) -> None:
        sweeps: List[float] = []

        async def cleanup() -> int:
            sweeps.append(time.monotonic())
            if len(sweeps) == 1:
                raise RuntimeError("details that must not reach the log")
            return 1

        with mock.patch.object(server, "_cleanup_expired_sessions", cleanup), \
                self.assertLogs(server.logger, level="INFO") as logs:
            loop = asyncio.create_task(server._session_sweeper_loop(interval=0.01))
            await wait_until(lambda: len(sweeps) >= 3, what="three sweeps")
            loop.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await loop
        self.assertTrue(loop.cancelled(), "a cancel still ends the loop")
        errors = [r.getMessage() for r in logs.records if r.levelname == "ERROR"]
        self.assertEqual(len(errors), 1)
        self.assertIn("RuntimeError", errors[0])
        self.assertNotIn("details", errors[0])
        self.assertTrue(any("Reaped 1 expired idle room" in line for line in logs.output), "later sweeps work")

    async def test_a_cancel_during_a_sweep_ends_the_loop(self) -> None:
        inside = asyncio.Event()

        async def cleanup() -> int:
            inside.set()
            await asyncio.sleep(3600)
            return 0

        with mock.patch.object(server, "_cleanup_expired_sessions", cleanup):
            loop = asyncio.create_task(server._session_sweeper_loop(interval=0.0))
            await asyncio.wait_for(inside.wait(), timeout=2.0)
            loop.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await asyncio.wait_for(loop, timeout=2.0)
        self.assertTrue(loop.cancelled())


# ---------------------------------------------------------------------------------------------
# R6: what a host reconnect keeps of the translation context
# ---------------------------------------------------------------------------------------------


class ReconnectContextTest(LifecycleTestBase):
    def config_in(self, target_lang: str) -> dict:
        cfg = self.config()
        cfg["target_lang"] = target_lang
        return cfg

    async def test_same_languages_keep_the_context_other_languages_drop_it(self) -> None:
        a = takeover.FakeHostSocket("A", self.config())
        a_task = await self.connect_live(a)
        await self.say("Bu durum adaletli,", ends_sentence=False)
        await self.settle()
        self.assertEqual(self.session.processor._open_speaker, 0)
        await self.end(a, a_task)

        b = takeover.FakeHostSocket("B", self.config())  # the same tr -> en
        b_task = await self.connect_live(b)
        await self.say("münasip düşmüyor.")
        await self.settle()
        self.assertEqual(self.calls[-1][:3], ("münasip düşmüyor.", ["Bu durum adaletli,"], False),
                         "the context stays, but a new connection never continues a sentence")
        self.assertEqual([src for src, _ in self.session.translation_context],
                         ["Bu durum adaletli,", "münasip düşmüyor."])
        await self.end(b, b_task)

        c = takeover.FakeHostSocket("C", self.config_in("de"))  # tr -> de now
        c_task = await self.connect_live(c)
        self.assertEqual(self.session.translation_context, [])
        self.assertEqual(self.session.processor._sources, [])
        await self.say("Yeni bir konu.")
        await self.settle()
        self.assertEqual(self.calls[-1][:3], ("Yeni bir konu.", [], False))
        self.assertEqual(self.session.translation_context, [("Yeni bir konu.", "EN: Yeni bir konu.")])
        await self.end(c, c_task)

    async def test_a_replaced_connections_last_chunk_leaves_no_sentence_open(self) -> None:
        a = takeover.FakeHostSocket("A", self.config())
        a_task = await self.connect_live(a)
        pending = "Bu cümle henüz bitmedi ve konuşmacı devam ediyor"
        await self.stts[0].emit_final(pending)  # still in A's buffer when B takes over

        await self.connect_live(takeover.FakeHostSocket("B", self.config()))
        await asyncio.wait_for(a_task, timeout=2.0)  # A's cleanup sent its last words after B's reset
        await self.settle()
        self.assertEqual(self.calls[-1][0], pending)
        self.assertFalse(self.calls[-1][3], "an unfinished sentence")
        self.assertIsNone(self.session.processor._open_speaker)

        await self.say("ve sonra şöyle dedi.")
        await self.settle()
        self.assertEqual(self.calls[-1][:3], ("ve sonra şöyle dedi.", [pending], False),
                         "B's speech doesn't continue A's last sentence (part of it was lost in between)")


# ---------------------------------------------------------------------------------------------
# O2 and R6's key change: one shared OpenAI connection pool
# ---------------------------------------------------------------------------------------------


def speech_response() -> httpx.Response:
    return httpx.Response(200, content=FAKE_AUDIO, headers={"content-type": "audio/mpeg"})


class SharedOpenAIPoolTest(BoundedAsyncTestCase):
    async def asyncSetUp(self) -> None:
        pin_server_settings(self, server)
        no_retry_wait(self)
        self.requests: List[httpx.Request] = []
        self.handle: Callable[[httpx.Request], Any] = self.answer

        async def transport(request: httpx.Request) -> httpx.Response:
            self.requests.append(request)
            result = self.handle(request)
            return await result if asyncio.iscoroutine(result) else result

        # The shared pool as the server builds it, on a fake transport. The made-up base URL keeps any
        # request that bypassed the pool off the real API.
        self.pool = providers.new_openai_http_client(transport=httpx.MockTransport(transport))
        self.addAsyncCleanup(self.pool.aclose)
        for patcher in (mock.patch.object(providers, "_openai_http_client", self.pool),
                        mock.patch.object(server, "AsyncOpenAI",
                                          functools.partial(server.AsyncOpenAI, base_url="http://openai.test/v1")),
                        mock.patch.multiple(server, sessions={}, _recently_ended_codes={},
                                            _rejected_openai_tts_models={})):
            patcher.start()
            self.addCleanup(patcher.stop)
        self.rooms: List[server.Session] = []

    async def asyncTearDown(self) -> None:
        for room in self.rooms:
            room.processor.stop()

    @staticmethod
    def answer(request: httpx.Request) -> httpx.Response:
        # Like api.openai.com, every answer sets a (Cloudflare) cookie (here for the test's made-up host).
        cookie = {"set-cookie": "__cf_bm=room-specific-value; path=/; HttpOnly"}
        if request.url.path.endswith("/audio/speech"):
            return httpx.Response(200, content=FAKE_AUDIO, headers={"content-type": "audio/mpeg", **cookie})
        response = completion()
        response.headers.update(cookie)
        return response

    def room(self, room_id: str, key: str) -> server.Session:
        session = server.Session(id=room_id, api_keys={"openai": key})
        server.sessions[room_id] = session
        self.rooms.append(session)
        return session

    def keys_sent(self) -> List[tuple]:
        """(what the request says, its key) for each request: the source text or the voice's input."""
        sent = []
        for request in self.requests:
            body = json.loads(request.content)
            said = body["input"] if "input" in body else body["messages"][-1]["content"].split("\n")[-2]
            sent.append((said, request.headers["authorization"]))
        return sent

    async def test_rooms_share_the_pool_but_never_keys_or_cookies(self) -> None:
        one, two = self.room("100001", "sk-room-one"), self.room("100002", "sk-room-two")
        for _ in range(2):
            await asyncio.gather(
                server.translate_text("Bir.", one), server.translate_text("İki.", two),
                server.generate_openai_audio("Voice one.", "onyx", one.get_openai_client(), session=one),
                server.generate_openai_audio("Voice two.", "onyx", two.get_openai_client(), session=two),
            )
        self.assertEqual(len(self.requests), 8, "every request went through the one shared pool")
        expected = {"Bir.": "Bearer sk-room-one", "Voice one.": "Bearer sk-room-one",
                    "İki.": "Bearer sk-room-two", "Voice two.": "Bearer sk-room-two"}
        self.assertEqual([(said, expected[said]) for said, _ in self.keys_sent()], self.keys_sent())
        self.assertNotIn("authorization", self.pool.headers, "the pool has no key of its own")
        self.assertEqual([r.headers.get("cookie") for r in self.requests], [None] * 8, "no cookie is sent back")
        self.assertEqual(len(self.pool.cookies.jar), 0, "nor kept")

        # A room's end leaves the pool to the others.
        with self.assertLogs(server.logger, level="INFO"):
            self.assertTrue(await server.discard_session_if_idle(one, force=True))
        self.assertIsNone(one.openai_client)
        self.assertFalse(self.pool.is_closed)
        self.assertEqual(await server.translate_text("Üç.", two), "EN.")

        await providers.close_http_client()  # what shutdown does
        self.assertTrue(self.pool.is_closed)

    async def test_why_a_room_never_closes_its_client(self) -> None:
        # openai 2.x: AsyncOpenAI.close() closes the http_client it was given, shared or not.
        given = providers.new_openai_http_client(transport=httpx.MockTransport(lambda request: completion()))
        await openai.AsyncOpenAI(api_key="sk-test-not-a-key", http_client=given).close()
        self.assertTrue(given.is_closed)

        room = self.room("100003", "sk-room-three")
        client = room.get_openai_client()
        await room.close_openai_client()
        self.assertFalse(client.is_closed())
        self.assertFalse(self.pool.is_closed)

    async def test_a_key_change_lets_a_voice_clip_in_flight_finish(self) -> None:
        release = asyncio.Event()

        async def slow_voice(request: httpx.Request) -> httpx.Response:
            if request.url.path.endswith("/audio/speech"):
                await release.wait()
                return speech_response()
            return completion()

        self.handle = slow_voice
        room = self.room("100004", "sk-old-key")
        old = room.get_openai_client()
        clip = asyncio.create_task(server.generate_openai_audio("Hello there.", "onyx", old, session=room))
        await wait_until(lambda: self.requests, what="the clip's request in flight")

        tasks_before = asyncio.all_tasks()
        room.api_keys = {"openai": "sk-new-key"}  # the host reconnected with another key
        new = room.get_openai_client()
        self.assertIsNot(new, old)
        self.assertEqual(asyncio.all_tasks() - tasks_before, set(), "nothing is started to close the old client")
        release.set()
        self.assertEqual(await clip, FAKE_AUDIO, "the clip in flight finishes")
        self.assertFalse(old.is_closed())
        self.assertFalse(self.pool.is_closed)
        self.assertEqual(await server.translate_text("Merhaba.", room), "EN.")
        self.assertEqual([r.headers["authorization"] for r in self.requests], ["Bearer sk-old-key", "Bearer sk-new-key"])


if __name__ == "__main__":
    unittest.main()
