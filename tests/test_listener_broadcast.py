"""Listener broadcast: per-listener queues, and closing listeners that can't keep up (no network, no API keys).

- A listener whose send fails, hangs past LISTENER_SEND_TIMEOUT_S, whose queue fills or whose oldest
  frame waited past LISTENER_MAX_QUEUE_WAIT_S is removed from the room, its socket is closed with 1013
  so the phone reconnects, and the host gets the new count from a background task (never awaited by
  a broadcast; one update per burst of drops).
- Healthy listeners get every frame in order, and a slow one never delays them.
- A frame is packed once and shared, so its age is stamped when it is queued.
- A sender stops after its listener is detached, even if the cancel is lost (Python 3.11's wait_for).
- A close that hangs or raises stays quiet; an unexpected error is logged by type as a warning; none
  breaks later broadcasts.
- Shutdown cancels the background tasks and waits for them at most BACKGROUND_TASKS_SHUTDOWN_TIMEOUT_S.
- listener_websocket's own cleanup still runs once after the server closed the socket, and the close is
  sent while the handler still runs (uvicorn discards a close sent after it returned).

Run: python tests/test_listener_broadcast.py   (or python -m unittest discover -s tests)
"""

from __future__ import annotations

import asyncio
import contextlib
import io
import json
import logging
import sys
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional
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

IP = "203.0.113.7"


class FakeListener:
    """Stands in for a listener's Starlette WebSocket.

    send: "ok", "raise" (a dropped connection) or "hang" (a stalled phone); send_delay slows each send.
    close: "ok", "hang" or "raise". Like Starlette, any send after close() raises RuntimeError.
    """

    def __init__(self, name: str, *, send: str = "ok", send_delay: float = 0.0, close: str = "ok") -> None:
        self.name = name
        self.send_mode = send
        self.send_delay = send_delay
        self.close_mode = close
        self.frames: List[Dict[str, Any]] = []
        self.close_codes: List[int] = []
        self.close_cancelled = False
        self.closed = False

    async def _send(self, kind: str, payload: dict) -> None:
        if self.closed:
            raise RuntimeError('Cannot call "send" once a close message has been sent.')
        if self.send_mode == "raise":
            raise ConnectionError(f"{self.name}: connection lost")
        if self.send_mode == "hang":
            await asyncio.sleep(3600)
        if self.send_delay:
            await asyncio.sleep(self.send_delay)
        self.frames.append({"at": time.monotonic(), "kind": kind, "payload": payload})

    async def send_bytes(self, data: bytes) -> None:
        await self._send("bytes", unpack_audio_frame(data)[0])

    async def send_text(self, data: str) -> None:
        await self._send("text", json.loads(data) if data.startswith("{") else {"type": data})

    async def send_json(self, data: dict) -> None:
        await self._send("json", data)

    async def close(self, code: int = 1000, reason: str = "") -> None:
        self.closed = True
        self.close_codes.append(code)
        if self.close_mode == "raise":
            raise RuntimeError("close failed")
        if self.close_mode == "hang":
            try:
                await asyncio.sleep(3600)
            except asyncio.CancelledError:
                self.close_cancelled = True
                raise

    def seqs(self, msg_type: str = "") -> List[int]:
        return [f["payload"]["seq"] for f in self.frames
                if "seq" in f["payload"] and (not msg_type or f["payload"].get("type") == msg_type)]


class FakeHost:
    """The host's socket. Give it an unset `gate` and every send hangs until the gate is set."""

    def __init__(self) -> None:
        self.statuses: List[int] = []
        self.close_codes: List[int] = []
        self.gate: Optional[asyncio.Event] = None
        self.sends_started = 0

    async def send_json(self, data: dict) -> None:
        self.sends_started += 1
        if self.gate is not None:
            await self.gate.wait()
        if data.get("type") == "status":
            self.statuses.append(data["listener_count"])

    async def close(self, code: int = 1000, reason: str = "") -> None:
        self.close_codes.append(code)


class BroadcastTestBase(BoundedAsyncTestCase):
    async def asyncSetUp(self) -> None:
        pin_server_settings(self, server)
        self.session = server.Session(id="246810")  # __post_init__ starts its processor tasks
        self.host = FakeHost()
        self.session.host_ws = self.host

    async def asyncTearDown(self) -> None:
        tasks = [t for t in server._background_tasks if not t.done()]
        for t in tasks:
            t.cancel()
        proc = self.session.processor
        tasks.extend(t for t in (proc._worker_task, proc._delivery_task) if t is not None)
        proc.stop()
        await asyncio.gather(*tasks, return_exceptions=True)
        self.assertEqual(server._background_tasks, set(), "a listener task outlived its test")

    def patch_limits(self, **limits: Any) -> None:
        patcher = mock.patch.multiple(server, **limits)
        patcher.start()
        self.addCleanup(patcher.stop)

    def join(self, *listeners: FakeListener) -> None:
        for ws in listeners:
            self.session.listener_ws_set.add(ws)

    async def send_status(self, seq: int) -> None:
        await server.broadcast_to_listeners(self.session, {"type": "status", "is_live": True, "seq": seq})

    def assert_dropped(self, ws: FakeListener) -> None:
        self.assertNotIn(ws, self.session.listener_ws_set)
        self.assertNotIn(ws, self.session.listener_outboxes)
        self.assertEqual(ws.close_codes, [server.LISTENER_SLOW_CLOSE_CODE])


class ListenerBroadcastTest(BroadcastTestBase):
    def test_close_code_is_one_listener_js_reconnects_on(self) -> None:
        # listener.js stops for good on 4000/4004 and retries 4029 slowly; 1013 takes the normal path.
        self.assertEqual(server.LISTENER_SLOW_CLOSE_CODE, 1013)
        # A healthy listener must never overflow on a burst from the delivery queue.
        self.assertGreater(server.LISTENER_QUEUE_MAX_FRAMES, server.SESSION_QUEUE_MAXSIZE)

    async def test_failed_send_drops_and_closes_listener(self) -> None:
        healthy, broken = FakeListener("healthy"), FakeListener("broken", send="raise")
        self.join(healthy, broken)

        await self.send_status(0)
        await wait_until(lambda: broken.close_codes and self.host.statuses, what="close and host status")

        self.assert_dropped(broken)
        self.assertEqual(self.host.statuses, [1])
        self.assertEqual(healthy.seqs(), [0])
        self.assertIn(healthy, self.session.listener_ws_set)

    async def test_hung_send_times_out_then_listener_is_dropped_and_closed(self) -> None:
        self.patch_limits(LISTENER_SEND_TIMEOUT_S=0.05)
        healthy, stalled = FakeListener("healthy"), FakeListener("stalled", send="hang")
        self.join(healthy, stalled)

        started = time.monotonic()
        await self.send_status(0)
        self.assertLess(time.monotonic() - started, 0.05, "the broadcast waited for the stalled phone")
        await wait_until(lambda: stalled.close_codes, timeout=1.0, what="stalled listener closed")

        self.assert_dropped(stalled)
        await wait_until(lambda: self.host.statuses, what="host status")
        self.assertEqual(self.host.statuses, [1])
        self.assertEqual(healthy.seqs(), [0])

    async def test_healthy_listeners_get_every_frame_in_order(self) -> None:
        a, b = FakeListener("a"), FakeListener("b", send_delay=0.001)
        broken = FakeListener("broken", send="raise")
        self.join(a, b, broken)
        burst = server.SESSION_QUEUE_MAXSIZE + 4  # sent without yielding, like a delivery burst

        for seq in range(burst):
            if seq % 3 == 0:
                await server.broadcast_audio_to_listeners(self.session, {"text": f"t{seq}", "seq": seq}, FAKE_AUDIO)
            elif seq % 3 == 1:
                await server.broadcast_audio_to_listeners(self.session, {"text": f"t{seq}", "seq": seq}, None)
            else:
                await self.send_status(seq)
        await wait_until(lambda: len(a.frames) == burst and len(b.frames) == burst, what="all frames")

        for ws in (a, b):
            self.assertEqual(ws.seqs(), list(range(burst)))
            self.assertEqual([f["kind"] for f in ws.frames[:3]], ["bytes", "text", "text"])
        self.assertEqual(self.session.listener_ws_set, {a, b})
        self.assert_dropped(broken)

    async def test_slow_listener_does_not_delay_healthy_one(self) -> None:
        healthy, slow = FakeListener("healthy"), FakeListener("slow", send_delay=0.15)
        self.join(healthy, slow)

        started = time.monotonic()
        for seq in range(3):
            await self.send_status(seq)
        self.assertLess(time.monotonic() - started, 0.05, "broadcasts waited for the slow phone")
        await wait_until(lambda: len(healthy.frames) == 3, what="healthy frames")
        self.assertLess(healthy.frames[-1]["at"] - started, 0.1)
        self.assertLess(len(slow.frames), 3, "the slow phone should still be catching up")

        # Slow but within the send timeout: it keeps every frame, in order, and stays connected.
        await wait_until(lambda: len(slow.frames) == 3, what="slow frames")
        self.assertEqual(slow.seqs(), [0, 1, 2])
        self.assertEqual(slow.close_codes, [])
        self.assertEqual(self.session.listener_ws_set, {healthy, slow})

    async def test_full_queue_drops_and_closes_listener(self) -> None:
        self.patch_limits(LISTENER_QUEUE_MAX_FRAMES=3)
        healthy, stalled = FakeListener("healthy"), FakeListener("stalled", send="hang")
        self.join(healthy, stalled)

        # Frame 0 is stuck in the stalled sender, 1-3 fill its queue and 4 overflows it.
        for seq in range(6):
            await self.send_status(seq)
            await asyncio.sleep(0.01)
        await wait_until(lambda: len(healthy.frames) == 6, what="healthy frames")

        self.assert_dropped(stalled)
        self.assertEqual(self.host.statuses, [1])
        self.assertEqual(healthy.seqs(), list(range(6)))
        await asyncio.sleep(0)
        self.assertEqual({t for t in server._background_tasks if not t.done()},
                         {self.session.listener_outboxes[healthy].task}, "the stalled sender kept running")

    async def test_close_that_hangs_or_raises_does_not_break_broadcast(self) -> None:
        created: List[asyncio.Task] = []
        real_track = server._track_background_task

        def track(coro: Any) -> asyncio.Task:
            created.append(real_track(coro))
            return created[-1]

        self.patch_limits(LISTENER_CLOSE_TIMEOUT_S=0.05, _track_background_task=track)
        healthy = FakeListener("healthy")
        hangs = FakeListener("close-hangs", send="raise", close="hang")
        raises = FakeListener("close-raises", send="raise", close="raise")
        self.join(healthy, hangs, raises)

        with self.assertNoLogs(server.logger, level="WARNING"):
            await self.send_status(0)
            await wait_until(lambda: hangs.close_cancelled and raises.close_codes, what="both closes ended")
            for seq in (1, 2):
                await self.send_status(seq)
            await wait_until(lambda: len(healthy.frames) == 3, what="healthy frames")

        self.assert_dropped(hangs)
        self.assert_dropped(raises)
        self.assertEqual(healthy.seqs(), [0, 1, 2])
        self.assertEqual(self.host.statuses[-1], 1)
        await asyncio.sleep(0)
        self.assertEqual({t for t in server._background_tasks if not t.done()},
                         {self.session.listener_outboxes[healthy].task}, "a close task is still running")
        finished = [t for t in created if t.done()]
        self.assertEqual(sorted(t.get_coro().__name__ for t in finished),
                         ["_close_dropped_listener"] * 2 + ["_run"] * 2 + ["_send_host_status_while_due"],
                         "two senders, two closes and one host status update (for both drops) should have finished")
        for t in finished:  # an exception here would surface as "Task exception was never retrieved"
            self.assertFalse(t.cancelled())
            self.assertIsNone(t.exception())


class GatedListener(FakeListener):
    """Each send waits until `gate` is set; `sending` tells when the sender is inside a send."""

    def __init__(self, name: str) -> None:
        super().__init__(name)
        self.gate = asyncio.Event()
        self.sending = False

    async def _send(self, kind: str, payload: dict) -> None:
        self.sending = True
        await self.gate.wait()
        await super()._send(kind, payload)


class HalfOpenListener(FakeListener):
    """Its close() swallows the first cancel and goes on until `release` is set, like websockets 12 on a
    half-open socket: it ignores the cancel and finishes its closing handshake (about 13 s on the real
    server). A second cancel ends it, as one ends websockets' final wait."""

    def __init__(self, name: str, **kwargs: Any) -> None:
        super().__init__(name, **kwargs)
        self.release = asyncio.Event()

    async def close(self, code: int = 1000, reason: str = "") -> None:
        self.closed = True
        self.close_codes.append(code)
        try:
            await self.release.wait()
        except asyncio.CancelledError:
            self.close_cancelled = True  # swallowed
            await self.release.wait()


class OutboxBoundsTest(BroadcastTestBase):
    async def test_stale_frames_drop_a_slow_listener_while_a_fast_one_keeps_everything(self) -> None:
        # R1: the slow phone needs less than the send timeout per frame, so it is never timed out, and its
        # queue never fills; only the wait of its oldest frame shows it falling further behind.
        self.patch_limits(LISTENER_SEND_TIMEOUT_S=1.0, LISTENER_MAX_QUEUE_WAIT_S=0.25)
        fast, slow = FakeListener("fast", send_delay=0.01), FakeListener("slow", send_delay=0.1)
        self.join(fast, slow)
        frames = 12
        self.assertLess(frames, server.LISTENER_QUEUE_MAX_FRAMES)
        queued_at: Dict[int, float] = {}

        with self.assertLogs(server.logger, level="INFO") as logs:
            for seq in range(frames):  # one every 0.04 s: the slow phone falls 0.06 s further behind each time
                queued_at[seq] = time.monotonic()
                await server.broadcast_audio_to_listeners(self.session, {"text": f"t{seq}", "seq": seq}, FAKE_AUDIO)
                await asyncio.sleep(0.04)
            await wait_until(lambda: slow.close_codes and self.host.statuses, what="slow listener dropped")
            await wait_until(lambda: len(fast.frames) == frames, what="fast frames")

        self.assertEqual(fast.seqs(), list(range(frames)))
        self.assert_dropped(slow)
        self.assertEqual(self.host.statuses, [1])
        self.assertIn(fast, self.session.listener_ws_set)
        self.assertTrue(any("whose next frame had waited" in r.getMessage() for r in logs.records), "not a full queue")
        self.assertGreaterEqual(len(slow.frames), 1, "it was served until it fell behind")
        self.assertLess(len(slow.frames), frames)
        # What spoken_age_ms leaves out for a frame that was sent: its wait plus its send, both bounded.
        cap = server.LISTENER_MAX_QUEUE_WAIT_S + server.LISTENER_SEND_TIMEOUT_S
        for f in slow.frames:
            self.assertLess(f["at"] - queued_at[f["payload"]["seq"]], cap)

    async def test_audio_frame_is_packed_once_so_its_age_is_stamped_when_queued(self) -> None:
        # No copy of the clip per listener: every listener's sender sends the same bytes object, so a
        # phone whose send starts later gets the same spoken_age_ms (the error the bounds above cap).
        sent: Dict[str, Any] = {}

        class RawListener(FakeListener):
            async def send_bytes(self, data: bytes) -> None:
                sent[self.name] = data
                await super().send_bytes(data)

        fast, slow = RawListener("fast"), RawListener("slow", send_delay=0.05)
        self.join(fast, slow)
        await self.send_status(0)  # the slow phone's next send starts about 0.05 s later
        await server.broadcast_audio_to_listeners(self.session, {"text": "t", "seq": 1}, FAKE_AUDIO,
                                                  spoken_at=time.monotonic() - 15.0)
        await wait_until(lambda: len(fast.frames) == 2 and len(slow.frames) == 2, what="both frames")
        self.assertIs(sent["fast"], sent["slow"])
        age = fast.frames[1]["payload"]["spoken_age_ms"]
        self.assertGreaterEqual(age, 15000)
        self.assertEqual(slow.frames[1]["payload"]["spoken_age_ms"], age)

    async def test_sender_stops_after_detach_even_when_the_cancel_is_lost(self) -> None:
        # R4: on Python 3.11, wait_for drops a cancel that arrives just as the send finishes (3.13 never
        # does). Simulate it: detach the listener mid-send the way _detach_listener does, minus the cancel.
        ws = GatedListener("phone")
        self.join(ws)
        await self.send_status(0)
        await self.send_status(1)
        outbox = self.session.listener_outboxes[ws]
        await wait_until(lambda: ws.sending, what="the sender is inside its send")

        self.session.listener_ws_set.discard(ws)
        self.session.listener_outboxes.pop(ws)
        ws.gate.set()
        await wait_until(outbox.task.done, what="the sender stopped by itself")

        self.assertFalse(outbox.task.cancelled())
        self.assertEqual(ws.seqs(), [0], "nothing is sent after the detach")
        self.assertEqual(ws.close_codes, [], "it left on its own: no close")

    async def test_overflow_never_waits_on_a_hanging_host(self) -> None:
        # A full queue used to make the broadcast await notify_host_status, up to 5 s on a slow host.
        self.patch_limits(LISTENER_QUEUE_MAX_FRAMES=1)
        self.host.gate = asyncio.Event()  # the host's socket is stuck
        a, b = FakeListener("a"), FakeListener("b")
        stalled = [FakeListener(f"stalled{i}", send="hang") for i in range(3)]
        self.join(a, b, *stalled)

        # Frame 0 sticks in each stalled sender, 1 fills its queue and 2 overflows it: 3 drops at once.
        for seq in range(3):
            started = time.monotonic()
            await self.send_status(seq)
            self.assertLess(time.monotonic() - started, 0.05, "the broadcast waited on the host")
            await asyncio.sleep(0.01)
        await wait_until(lambda: len(a.frames) == 3 and len(b.frames) == 3, what="healthy frames")
        for ws in stalled:
            self.assert_dropped(ws)
        await wait_until(lambda: self.host.sends_started, what="the host update started")
        self.assertEqual(self.host.sends_started, 1, "one update for the whole burst")

        # A drop while that update is stuck on the host's socket: one more update follows it.
        b.send_mode = "raise"
        await self.send_status(3)
        await wait_until(lambda: b.close_codes, what="b dropped")
        self.assertEqual(self.host.sends_started, 1)
        self.host.gate.set()
        await wait_until(lambda: len(self.host.statuses) == 2, what="both updates")
        self.assertEqual(self.host.statuses, [2, 1])
        self.assertEqual(a.seqs(), [0, 1, 2, 3])

    async def test_unexpected_errors_are_logged_by_type_and_never_reach_the_broadcast(self) -> None:
        # A socket without close() (a broken fake once hid behind `except Exception: pass`) and a send
        # failing with an unexpected error: each logged as a warning naming the type only.
        class NoCloseListener(FakeListener):
            @property
            def close(self) -> Any:  # type: ignore[override]
                raise AttributeError(f"'{type(self).__name__}' object has no attribute 'close'")

        class OddSendListener(FakeListener):
            async def _send(self, kind: str, payload: dict) -> None:
                raise TypeError("frame body 12345")

        healthy, no_close, odd = FakeListener("healthy"), NoCloseListener("no-close", send="raise"), OddSendListener("odd")
        self.join(healthy, no_close, odd)
        with self.assertLogs(server.logger, level="DEBUG") as logs:
            for seq in range(3):
                await self.send_status(seq)
            await wait_until(lambda: len(healthy.frames) == 3, what="healthy frames")
            await wait_until(lambda: self.host.statuses, what="host status")
            await server._close_host_socket(NoCloseListener("host"))  # awaited directly: must not raise either
        self.assertEqual(healthy.seqs(), [0, 1, 2])
        self.assertEqual(self.session.listener_ws_set, {healthy})
        warnings = [r.getMessage() for r in logs.records if r.levelno >= logging.WARNING]
        self.assertEqual(sorted(warnings), [
            "Closing a socket with 1013: unexpected AttributeError",  # no-close, dropped (ConnectionError: info)
            "Closing a socket with 4010: unexpected AttributeError",  # the host socket
            "Dropped a slow or disconnected listener from 246810 (TypeError)",  # odd
        ])
        self.assertIn("Dropped a slow or disconnected listener from 246810 (ConnectionError)",
                      [r.getMessage() for r in logs.records if r.levelno == logging.INFO])
        self.assertTrue(all("12345" not in r.getMessage() for r in logs.records), "never a body")
        await asyncio.sleep(0)
        self.assertEqual({t for t in server._background_tasks if not t.done()},
                         {self.session.listener_outboxes[healthy].task})


class ShutdownTest(BroadcastTestBase):
    async def test_shutdown_cancels_background_tasks_and_waits_at_most_its_bound(self) -> None:
        self.patch_limits(BACKGROUND_TASKS_SHUTDOWN_TIMEOUT_S=0.2, sessions={self.session.id: self.session},
                          _recently_ended_codes={})
        idle = FakeListener("idle")                               # its sender waits on an empty queue
        half_open = HalfOpenListener("half-open", send="raise")   # its close ignores the cancel
        self.join(idle, half_open)
        self.host.gate = asyncio.Event()                          # the host status update hangs
        try:
            await self.send_status(0)
            await wait_until(lambda: half_open.close_codes and self.host.sends_started and idle.frames,
                             what="a close and a host update in progress")
            sender = self.session.listener_outboxes[idle].task
            status = self.session.host_status_task
            close = next(t for t in server._background_tasks if t.get_coro().__name__ == "_close_dropped_listener")

            with self.assertLogs(server.logger, level="INFO") as logs, contextlib.redirect_stdout(io.StringIO()):
                async with server.lifespan(server.app):
                    started = time.monotonic()  # the shutdown starts here
            self.assertLess(time.monotonic() - started, 1.0, "shutdown waited past its bound")
            self.assertTrue(sender.cancelled())
            self.assertTrue(status.cancelled())
            self.assertFalse(close.done(), "a close that ignores the cancel is left behind, not waited for")
            self.assertTrue(half_open.close_cancelled)
            self.assertIn("Shutdown: 1 background task(s) still closing sockets",
                          [r.getMessage() for r in logs.records])
        finally:
            half_open.release.set()  # the close finishes (also when an assertion failed)
        await asyncio.wait_for(close, timeout=1.0)


class EndpointSocket(FakeListener):
    """A listener socket driven through listener_websocket. After close(), the client's
    in-flight ping arrives and then the disconnect, as with a real browser."""

    def __init__(self, name: str, **kwargs: Any) -> None:
        super().__init__(name, **kwargs)
        self.headers = Headers(raw=[])
        self.client = SimpleNamespace(host=IP, port=1234)
        self.incoming: asyncio.Queue = asyncio.Queue()
        self.fail_broadcasts = False

    async def accept(self) -> None:
        pass

    async def _send(self, kind: str, payload: dict) -> None:
        if self.fail_broadcasts and not self.closed and payload.get("type") != "session_info":
            raise ConnectionError(f"{self.name}: connection lost")
        await super()._send(kind, payload)

    async def close(self, code: int = 1000, reason: str = "") -> None:
        self.incoming.put_nowait({"type": "websocket.receive", "text": "ping"})
        self.incoming.put_nowait({"type": "websocket.disconnect", "code": code})
        await super().close(code, reason)

    async def receive(self) -> dict:
        return await self.incoming.get()


class ListenerEndpointCleanupTest(BroadcastTestBase):
    async def asyncSetUp(self) -> None:
        await super().asyncSetUp()
        self.patch_limits(
            ALLOWED_ORIGINS=set(),
            TRUSTED_PROXY_HOPS=0,
            CLIENT_IP_HEADER="",
            LISTENER_CLOSE_TIMEOUT_S=0.05,
            sessions={self.session.id: self.session},
            _listener_miss_limiter=server.RateLimiter(limit=10, window_seconds=60.0),
            _recent_listener_joins=server.RecentRoomJoins(),
            _ws_connections_by_ip=server.defaultdict(int),
            _listener_ws_connections_by_ip=server.defaultdict(int),
        )

    async def connect(self, ws: EndpointSocket) -> asyncio.Task:
        task = asyncio.create_task(server.listener_websocket(ws, self.session.id))
        await wait_until(lambda: ws in self.session.listener_ws_set and ws.frames, what=f"{ws.name} joined")
        return task

    async def drop_through_endpoint(self, close: str) -> None:
        stays = EndpointSocket("stays")
        dropped = EndpointSocket("dropped", close=close)
        stays_task = await self.connect(stays)
        dropped_task = await self.connect(dropped)
        self.assertEqual(server._listener_ws_connections_by_ip[IP], 2)

        with self.assertNoLogs(server.logger, level="WARNING"):
            dropped.fail_broadcasts = True
            await self.send_status(0)
            await asyncio.wait_for(dropped_task, timeout=2.0)

        self.assert_dropped(dropped)
        self.assertEqual(self.session.listener_ws_set, {stays})
        self.assertEqual(server._listener_ws_connections_by_ip[IP], 1, "the slot must be released exactly once")
        # Joins (1, 2), the server's drop (1), then the endpoint's own cleanup (1): never double-counted.
        self.assertEqual(self.host.statuses, [1, 2, 1, 1])
        self.assertEqual(stays.seqs("status"), [0])

        stays.incoming.put_nowait({"type": "websocket.disconnect", "code": 1001})
        await asyncio.wait_for(stays_task, timeout=2.0)
        self.assertEqual(dict(server._listener_ws_connections_by_ip), {})
        self.assertEqual(self.session.listener_outboxes, {})
        self.assertEqual(self.host.statuses[-1], 0)

    async def test_endpoint_cleans_up_once_after_server_closes_socket(self) -> None:
        await self.drop_through_endpoint(close="ok")

    async def test_endpoint_cleans_up_when_the_close_hangs(self) -> None:
        await self.drop_through_endpoint(close="hang")

    async def test_dropped_listeners_close_is_sent_while_its_handler_still_runs(self) -> None:
        # uvicorn discards a close sent after the handler has returned (the phone would never get 1013).
        # So the background close must find listener_websocket still running, and the handler must stay in
        # receive() while a half-open socket's close drags on, until the socket reports the disconnect.
        handler_done_at_close: List[bool] = []

        class HalfOpenEndpoint(EndpointSocket):
            async def close(self, code: int = 1000, reason: str = "") -> None:  # no reply from the phone
                handler_done_at_close.append(task.done())
                await FakeListener.close(self, code, reason)

        ws = HalfOpenEndpoint("half-open", close="hang")
        task = await self.connect(ws)
        ws.fail_broadcasts = True
        await self.send_status(0)
        await wait_until(lambda: ws.close_codes, what="the server closed the socket")

        self.assertEqual(handler_done_at_close, [False])
        self.assert_dropped(ws)
        await asyncio.sleep(0.1)  # the close has timed out (LISTENER_CLOSE_TIMEOUT_S); the socket is still open
        self.assertFalse(task.done(), "the handler returned before its socket reported the disconnect")
        self.assertEqual(server._listener_ws_connections_by_ip[IP], 1, "its IP slot is held while the socket is open")

        ws.incoming.put_nowait({"type": "websocket.disconnect", "code": 1006})
        await asyncio.wait_for(task, timeout=2.0)
        self.assertEqual(dict(server._listener_ws_connections_by_ip), {})


if __name__ == "__main__":
    unittest.main()
