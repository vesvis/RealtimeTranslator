"""Host takeover: the newest connection from the room's owner gets the room (no network, no API keys).

Drives host_broadcast_ws with fake sockets and a fake speech-recognition stream.

- A second connection from the same owner (the same signed-in user, or the host secret when login
  is off) takes the room over; the old socket is closed with HOST_TAKEOVER_CLOSE_CODE (4010), in the
  background: the new connection is live while a half-open old socket's close still hangs.
- A connection that fails the ownership check is refused as before (session_not_found, 4004), and
  the owner's live connection is left alone.
- An older connection that reaches the room after a newer one took it is refused with 4010 and never
  opens a speech-recognition stream.
- The old connection's cleanup after a takeover keeps host_ws and is_live, doesn't send listeners
  "paused", and still translates its pending text. A normal disconnect still sends "paused".
- A reconnect that finishes while the old connection is still closing isn't undone by it.
- A speech-recognition failure is sent to the host with the code host.html reconnects on.

Run: python tests/test_host_takeover.py   (or python -m unittest discover -s tests)
"""

from __future__ import annotations

import asyncio
import json
import sys
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Optional
from unittest import mock

TESTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TESTS_DIR.parent
for _p in (str(REPO_ROOT), str(TESTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from starlette.datastructures import Headers  # noqa: E402

import server  # noqa: E402
from _bounded import BoundedAsyncTestCase, wait_until  # noqa: E402
from _fakes import FAKE_AUDIO, unpack_audio_frame  # noqa: E402
from _pinned_env import pin_server_settings  # noqa: E402

IP = "203.0.113.20"
ROOM = "135790"
OWNER = "uid-owner"
KEYS = {"deepgram": "dg-test-placeholder", "openai": "sk-test-placeholder"}
PAUSED = "The speaker has paused or ended the session."


class FakeHostSocket:
    """Stands in for the host's Starlette WebSocket.

    Like Starlette, a send after close() raises. close() also delivers the client's disconnect, as
    a browser that answers the close does; close="hang" is a half-open socket whose close never
    completes. send_gate, when set, holds every send until it is released.
    """

    def __init__(self, name: str, config: dict, *, close: str = "ok") -> None:
        self.name = name
        self.config = config
        self.headers = Headers(raw=[])
        self.client = SimpleNamespace(host=IP, port=1234)
        self.incoming: asyncio.Queue = asyncio.Queue()
        self.frames: List[dict] = []
        self.close_codes: List[int] = []
        self.closed = False
        self.close_mode = close
        self.send_gate: Optional[asyncio.Event] = None

    async def accept(self) -> None:
        pass

    async def receive_json(self) -> dict:
        return self.config

    async def receive(self) -> dict:
        return await self.incoming.get()

    async def send_json(self, data: dict) -> None:
        if self.send_gate is not None:
            await self.send_gate.wait()
        if self.closed:
            raise RuntimeError('Cannot call "send" once a close message has been sent.')
        self.frames.append(data)

    async def close(self, code: int = 1000, reason: str = "") -> None:
        self.closed = True
        self.close_codes.append(code)
        if self.close_mode == "hang":
            await asyncio.sleep(3600)
        self.incoming.put_nowait({"type": "websocket.disconnect", "code": code})

    def drop(self) -> None:
        """The browser went away (tab closed, network gone)."""
        self.incoming.put_nowait({"type": "websocket.disconnect", "code": 1006})

    def types(self) -> List[str]:
        return [f.get("type") for f in self.frames]

    def messages(self, msg_type: str) -> List[dict]:
        return [f for f in self.frames if f.get("type") == msg_type]


class FakeListener:
    def __init__(self) -> None:
        self.payloads: List[dict] = []
        self.close_codes: List[int] = []

    async def send_text(self, data: str) -> None:
        self.payloads.append(json.loads(data))

    async def send_bytes(self, data: bytes) -> None:
        self.payloads.append(unpack_audio_frame(data)[0])

    async def close(self, code: int = 1000, reason: str = "") -> None:
        self.close_codes.append(code)

    def live_flags(self) -> List[bool]:
        return [p["is_live"] for p in self.payloads if p.get("type") == "status"]


class FakeSTT:
    """A speech-recognition stream: records audio, lets a test emit a final transcript."""

    def __init__(self) -> None:
        self.handlers: Dict[Any, Callable] = {}
        self.audio: List[bytes] = []
        self.finished = False
        self.finish_gate: Optional[asyncio.Event] = None

    def on(self, event: Any, handler: Callable) -> None:
        self.handlers[event] = handler

    async def start(self, options: Any, addons: Any = None) -> bool:
        return True

    async def send(self, data: bytes) -> None:
        self.audio.append(data)

    async def keep_alive(self) -> bool:
        return True

    async def finish(self) -> None:
        if self.finish_gate is not None:
            await self.finish_gate.wait()
        self.finished = True

    async def emit_final(self, text: str) -> None:
        alt = SimpleNamespace(transcript=text, words=[])
        result = SimpleNamespace(channel=SimpleNamespace(alternatives=[alt]), is_final=True, start=0.0, duration=2.0)
        await self.handlers[server.LiveTranscriptionEvents.Transcript](self, result)


class HostTakeoverTestBase(BoundedAsyncTestCase):
    LOGIN_REQUIRED = True

    async def asyncSetUp(self) -> None:
        pin_server_settings(self, server)
        self.session = server.Session(id=ROOM, owner_uid=OWNER if self.LOGIN_REQUIRED else None)
        self.listener = FakeListener()
        self.session.listener_ws_set.add(self.listener)
        self.stts: List[FakeSTT] = []
        self.translated: List[str] = []
        self.handlers: List[asyncio.Task] = []
        self.slow_sign_in = asyncio.Event()
        patcher = mock.patch.multiple(
            server,
            HOST_LOGIN_REQUIRED=self.LOGIN_REQUIRED,
            ALLOWED_ORIGINS=set(),
            TRUSTED_PROXY_HOPS=0,
            CLIENT_IP_HEADER="",
            HOST_CLOSE_TIMEOUT_S=0.05,
            sessions={ROOM: self.session},
            _host_auth_fail_limiter=server.RateLimiter(limit=10, window_seconds=60.0),
            _ws_connections_by_ip=server.defaultdict(int),
            verify_host_token=self.fake_verify_host_token,
            make_stt=self.fake_make_stt,
            translate_text=self.fake_translate,
            generate_speech=mock.AsyncMock(return_value=FAKE_AUDIO),
        )
        patcher.start()
        self.addCleanup(patcher.stop)

    async def asyncTearDown(self) -> None:
        for task in self.handlers:
            if not task.done():
                task.cancel()
        await asyncio.gather(*self.handlers, return_exceptions=True)
        tasks = [t for t in server._background_tasks if not t.done()]
        for t in tasks:
            t.cancel()
        proc = self.session.processor
        tasks.extend(t for t in (proc._worker_task, proc._delivery_task) if t is not None)
        tasks.extend(proc._in_flight_tts)
        proc.stop()
        await asyncio.gather(*tasks, return_exceptions=True)

    # ---- fakes patched into server ----
    async def fake_verify_host_token(self, token: Any) -> Optional[str]:
        if not isinstance(token, str) or ":" not in token:
            return None
        kind, uid = token.split(":", 1)
        if kind == "slow":
            await self.slow_sign_in.wait()
        return uid

    def fake_make_stt(self, *args: Any, **kwargs: Any) -> FakeSTT:
        stt = FakeSTT()
        self.stts.append(stt)
        return stt

    async def fake_translate(self, text: str, session: Any, history: Optional[list] = None,
                             ends_sentence: Optional[bool] = None, continues: Optional[bool] = None) -> str:
        self.translated.append(text)
        return f"EN: {text}"

    # ---- helpers ----
    def config(self, *, uid: Optional[str] = OWNER, token_kind: str = "token", secret: Optional[str] = None) -> dict:
        cfg = {
            "type": "config",
            "api_keys": dict(KEYS),
            "source_lang": "tr",
            "target_lang": "en",
            "tts_service": "openai",
            "voice_id": "onyx",
        }
        if uid is not None:
            cfg["id_token"] = f"{token_kind}:{uid}"
        if secret is not None:
            cfg["host_secret"] = secret
        return cfg

    def connect(self, ws: FakeHostSocket) -> asyncio.Task:
        task = asyncio.create_task(server.host_broadcast_ws(ws, ROOM))
        self.handlers.append(task)
        return task

    async def connect_live(self, ws: FakeHostSocket) -> asyncio.Task:
        task = self.connect(ws)
        await wait_until(lambda: "ready" in ws.types() and self.session.host_ws is ws, what=f"{ws.name} live")
        return task

    async def settle(self) -> None:
        """Let the processor and the listener's sender finish what is queued."""
        await asyncio.wait_for(self.session.processor.queue.join(), timeout=3.0)
        await asyncio.wait_for(self.session.processor._delivery_queue.join(), timeout=3.0)
        for _ in range(5):
            await asyncio.sleep(0.01)

    async def end(self, ws: FakeHostSocket, task: asyncio.Task) -> None:
        ws.drop()
        await asyncio.wait_for(task, timeout=2.0)

    @staticmethod
    def host_close_tasks() -> List[asyncio.Task]:
        """Pending background closes of replaced host sockets (listener senders share the set)."""
        return [t for t in server._background_tasks
                if not t.done() and t.get_coro().__name__ == "_close_host_socket"]

    def assert_owner(self, ws: FakeHostSocket) -> None:
        self.assertIs(self.session.host_ws, ws)
        self.assertTrue(self.session.is_live)


class SameOwnerTakeoverTest(HostTakeoverTestBase):
    def test_takeover_close_code_is_the_one_host_html_does_not_reconnect_on(self) -> None:
        # host.html lists 4010 as terminal ("continued in another tab or device").
        self.assertEqual(server.HOST_TAKEOVER_CLOSE_CODE, 4010)

    async def test_second_connection_takes_over_and_old_socket_is_closed(self) -> None:
        a = FakeHostSocket("A", self.config())
        a_task = await self.connect_live(a)
        b = FakeHostSocket("B", self.config())
        b_task = await self.connect_live(b)

        await asyncio.wait_for(a_task, timeout=2.0)  # the old handler ends once its socket is closed
        self.assertEqual(a.close_codes, [server.HOST_TAKEOVER_CLOSE_CODE])
        self.assertEqual(b.close_codes, [])
        self.assert_owner(b)
        self.assertEqual(len(self.stts), 2)
        self.assertTrue(self.stts[0].finished, "the old connection's speech stream must be closed")
        self.assertFalse(self.stts[1].finished)
        self.assertEqual(server._ws_connections_by_ip[IP], 1, "the old connection's slot is released once")
        self.assertEqual(self.host_close_tasks(), [], "the close task finished")

        await self.settle()
        self.assertEqual(self.listener.live_flags(), [True, True], "listeners must never see 'paused'")
        self.assertNotIn(PAUSED, json.dumps(self.listener.payloads))

        # The new connection still works: audio reaches its stream, and it ends normally later.
        b.incoming.put_nowait({"type": "websocket.receive", "bytes": b"webm-header-and-audio"})
        await wait_until(lambda: self.stts[1].audio, what="audio on the new stream")
        await self.end(b, b_task)
        self.assertIsNone(self.session.host_ws)
        self.assertFalse(self.session.is_live)
        await self.settle()
        self.assertEqual(self.listener.live_flags(), [True, True, False])

    async def test_old_connections_pending_text_is_still_translated_after_takeover(self) -> None:
        a = FakeHostSocket("A", self.config())
        a_task = await self.connect_live(a)
        pending = "Bu cümle henüz bitmedi ve konuşmacı devam ediyor"
        await self.stts[0].emit_final(pending)

        b = FakeHostSocket("B", self.config())
        await self.connect_live(b)
        await asyncio.wait_for(a_task, timeout=2.0)
        await self.settle()

        self.assertEqual(self.translated, [pending])
        self.assertEqual([m["original"] for m in b.messages("translation")], [pending],
                         "the new host page gets the old connection's last sentence")
        self.assertEqual([p["text"] for p in self.listener.payloads if p.get("type") == "audio"], [f"EN: {pending}"])
        self.assertEqual(self.listener.live_flags(), [True, True])
        self.assert_owner(b)

    async def test_pending_text_is_translated_after_a_takeover_with_no_listener(self) -> None:
        # Fix 24: the trailing flush ran only with listeners connected, so with none the replaced
        # connection's last words were never translated (the new host page never got them).
        self.session.listener_ws_set.discard(self.listener)
        a = FakeHostSocket("A", self.config())
        a_task = await self.connect_live(a)
        pending = "Bu cümle henüz bitmedi ve konuşmacı devam ediyor"
        await self.stts[0].emit_final(pending)

        b = FakeHostSocket("B", self.config())
        await self.connect_live(b)
        await asyncio.wait_for(a_task, timeout=2.0)
        await self.settle()

        self.assertEqual(self.translated, [pending])
        self.assertEqual([m["original"] for m in b.messages("translation")], [pending])
        server.generate_speech.assert_not_called()  # nobody is listening: no voice is made
        self.assert_owner(b)

    async def test_older_connection_that_arrives_late_is_refused(self) -> None:
        # A starts first but its sign-in check is slow; B, started later, takes the room meanwhile.
        a = FakeHostSocket("A", self.config(token_kind="slow"))
        a_task = self.connect(a)
        await asyncio.sleep(0.01)
        b = FakeHostSocket("B", self.config())
        await self.connect_live(b)

        self.slow_sign_in.set()
        await asyncio.wait_for(a_task, timeout=2.0)
        self.assertEqual(a.close_codes, [server.HOST_TAKEOVER_CLOSE_CODE])
        self.assertEqual(len(self.stts), 1, "the stale connection must not open a speech stream")
        self.assertEqual(b.close_codes, [])
        self.assert_owner(b)
        await self.settle()
        self.assertEqual(self.listener.live_flags(), [True])

    async def test_reconnect_that_finishes_while_old_connection_is_closing(self) -> None:
        a = FakeHostSocket("A", self.config())
        a_task = await self.connect_live(a)
        self.stts[0].finish_gate = asyncio.Event()  # the old speech stream is slow to close

        a.drop()
        await wait_until(lambda: self.session.host_ws is None, what="A released the room")
        b = FakeHostSocket("B", self.config())
        await self.connect_live(b)

        self.stts[0].finish_gate.set()
        await asyncio.wait_for(a_task, timeout=2.0)
        self.assert_owner(b)
        await self.settle()
        self.assertEqual(self.listener.live_flags(), [True, True],
                         "the old connection's late cleanup must not send 'paused' over the new one")

    async def test_taken_over_while_still_starting_up_ends_quietly(self) -> None:
        a = FakeHostSocket("A", self.config())
        a.send_gate = asyncio.Event()  # A owns the room but its "ready" hasn't gone out yet
        a_task = self.connect(a)
        await wait_until(lambda: self.session.host_ws is a, what="A owns the room")

        with self.assertNoLogs(server.logger, level="ERROR"):
            b = FakeHostSocket("B", self.config())
            await self.connect_live(b)
            a.send_gate.set()
            await asyncio.wait_for(a_task, timeout=2.0)

        self.assertEqual(a.close_codes, [server.HOST_TAKEOVER_CLOSE_CODE])
        self.assertEqual(a.messages("error"), [], "no error is sent to a replaced socket")
        self.assert_owner(b)
        await self.settle()
        self.assertEqual(self.listener.live_flags(), [True])

    async def test_close_of_a_half_open_socket_is_bounded_and_quiet(self) -> None:
        a = FakeHostSocket("A", self.config(), close="hang")
        a_task = await self.connect_live(a)

        with self.assertNoLogs(server.logger, level="WARNING"):
            b = FakeHostSocket("B", self.config())
            await self.connect_live(b)
            await wait_until(lambda: a.close_codes, what="the takeover closed A")
            await wait_until(lambda: not self.host_close_tasks(), timeout=1.0, what="the bounded close gave up")
            self.assertFalse(a_task.done(), "the half-open socket hasn't noticed yet")
            a.drop()  # later, the server's ping timeout ends the dead connection
            await asyncio.wait_for(a_task, timeout=2.0)

        self.assertEqual(a.close_codes, [server.HOST_TAKEOVER_CLOSE_CODE])
        self.assert_owner(b)
        await self.settle()
        self.assertEqual(self.listener.live_flags(), [True, True])


class TakeoverDoesNotWaitOnTheOldCloseTest(HostTakeoverTestBase):
    """The new connection is live while the replaced socket's close still hangs (review round 7, Q4)."""

    async def asyncSetUp(self) -> None:
        await super().asyncSetUp()
        # As on the real server, where a half-open socket's close takes about 13 s, not 3 s
        patcher = mock.patch.object(server, "HOST_CLOSE_TIMEOUT_S", 30.0)
        patcher.start()
        self.addCleanup(patcher.stop)

    async def test_the_takeover_is_ready_while_the_old_close_hangs(self) -> None:
        a = FakeHostSocket("A", self.config(), close="hang")
        a_task = await self.connect_live(a)

        b = FakeHostSocket("B", self.config())
        started = time.monotonic()
        await self.connect_live(b)
        self.assertLess(time.monotonic() - started, 1.0, "the takeover waited on the old socket's close")
        self.assertEqual(a.close_codes, [server.HOST_TAKEOVER_CLOSE_CODE])
        self.assertEqual(len(self.host_close_tasks()), 1, "the close still runs, in the background")
        self.assertFalse(self.session.connect_lock.locked())
        self.assert_owner(b)

        a.drop()  # later, the server's ping timeout ends the dead connection
        await asyncio.wait_for(a_task, timeout=2.0)
        self.assert_owner(b)


class RefusedAndNormalDisconnectTest(HostTakeoverTestBase):
    async def test_different_owner_is_refused_and_live_owner_is_left_alone(self) -> None:
        a = FakeHostSocket("A", self.config())
        await self.connect_live(a)

        other = FakeHostSocket("other", self.config(uid="uid-someone-else"))
        await asyncio.wait_for(self.connect(other), timeout=2.0)
        # Unchanged from before the takeover change: the same answer as a room that doesn't exist.
        self.assertEqual([m.get("code") for m in other.messages("error")], ["session_not_found"])
        self.assertEqual(other.close_codes, [4004])
        self.assertEqual(a.close_codes, [])
        self.assertEqual(len(self.stts), 1)
        self.assert_owner(a)

        unsigned = FakeHostSocket("unsigned", self.config(uid=None))
        await asyncio.wait_for(self.connect(unsigned), timeout=2.0)
        self.assertEqual(unsigned.close_codes, [4001])
        self.assert_owner(a)
        await self.settle()
        self.assertEqual(self.listener.live_flags(), [True])

    async def test_normal_disconnect_still_tells_listeners_the_speaker_paused(self) -> None:
        a = FakeHostSocket("A", self.config())
        a_task = await self.connect_live(a)
        await self.end(a, a_task)

        self.assertIsNone(self.session.host_ws)
        self.assertFalse(self.session.is_live)
        self.assertTrue(self.stts[0].finished)
        await self.settle()
        self.assertEqual(self.listener.live_flags(), [True, False])
        self.assertEqual(self.listener.payloads[-1]["message"], PAUSED)
        self.assertEqual(dict(server._ws_connections_by_ip), {})

    async def test_speech_recognition_failure_tells_host_to_reconnect(self) -> None:
        a = FakeHostSocket("A", self.config())
        await self.connect_live(a)
        await self.stts[0].handlers[server.LiveTranscriptionEvents.Close]()
        self.assertEqual([m.get("code") for m in a.messages("error")], ["stt_failed"])
        # The socket stays open: host.html opens a new connection, which takes the room over.
        self.assertEqual(a.close_codes, [])
        self.assert_owner(a)


class LoginOffTakeoverTest(HostTakeoverTestBase):
    LOGIN_REQUIRED = False

    async def test_host_secret_decides_ownership(self) -> None:
        secret = self.session.host_secret
        a = FakeHostSocket("A", self.config(uid=None, secret=secret))
        a_task = await self.connect_live(a)

        b = FakeHostSocket("B", self.config(uid=None, secret=secret))
        await self.connect_live(b)
        await asyncio.wait_for(a_task, timeout=2.0)
        self.assertEqual(a.close_codes, [server.HOST_TAKEOVER_CLOSE_CODE])
        self.assert_owner(b)

        for name, cfg in (
            ("wrong secret", self.config(uid=None, secret="not-the-room-secret")),
            ("no secret", self.config(uid=None)),
            ("a sign-in token is not enough", self.config(uid="uid-someone")),
        ):
            with self.subTest(name):
                ws = FakeHostSocket(name, cfg)
                await asyncio.wait_for(self.connect(ws), timeout=2.0)
                self.assertEqual(ws.close_codes, [4004])
                self.assert_owner(b)
                self.assertEqual(b.close_codes, [])

        self.assertEqual(len(self.stts), 2)
        await self.settle()
        self.assertEqual(self.listener.live_flags(), [True, True])


if __name__ == "__main__":
    unittest.main()
