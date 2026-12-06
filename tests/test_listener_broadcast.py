"""Listener broadcast: per-listener queues, and closing listeners that can't keep up (no network, no API keys).

- A listener whose send fails, hangs past LISTENER_SEND_TIMEOUT_S or whose queue fills is removed
  from the room, its socket is closed with 1013 so the phone reconnects, and the host gets the new count.
- Healthy listeners get every frame in order, and a slow one never delays them.
- A close that hangs or raises stays quiet and doesn't break later broadcasts.
- listener_websocket's own cleanup still runs once after the server closed the socket.

Run: python tests/test_listener_broadcast.py   (or python -m unittest discover -s tests)
"""

from __future__ import annotations

import asyncio
import json
import struct
import sys
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Dict, List
from unittest import mock

TESTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TESTS_DIR.parent
for _p in (str(REPO_ROOT), str(TESTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from starlette.datastructures import Headers  # noqa: E402

import server  # noqa: E402
from _pinned_env import pin_server_settings  # noqa: E402

FAKE_AUDIO = b"ID3fake-mp3-bytes" + b"\x00" * 48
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
        header_len = struct.unpack(">I", data[:4])[0]
        await self._send("bytes", json.loads(data[4:4 + header_len].decode("utf-8")))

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
    def __init__(self) -> None:
        self.statuses: List[int] = []

    async def send_json(self, data: dict) -> None:
        if data.get("type") == "status":
            self.statuses.append(data["listener_count"])


async def wait_until(predicate: Callable[[], bool], timeout: float = 3.0, what: str = "condition") -> None:
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() > deadline:
            raise AssertionError(f"timed out after {timeout}s waiting for {what}")
        await asyncio.sleep(0.005)


class BroadcastTestBase(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        pin_server_settings(self, server)
        self.session = server.Session(id="246810")  # __post_init__ starts its processor tasks
        self.host = FakeHost()
        self.session.host_ws = self.host

    async def asyncTearDown(self) -> None:
        tasks = [t for t in server._listener_tasks if not t.done()]
        for t in tasks:
            t.cancel()
        proc = self.session.processor
        tasks.extend(t for t in (proc._worker_task, proc._delivery_task) if t is not None)
        proc.stop()
        await asyncio.gather(*tasks, return_exceptions=True)
        self.assertEqual(server._listener_tasks, set(), "a listener task outlived its test")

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
        self.assertEqual({t for t in server._listener_tasks if not t.done()},
                         {self.session.listener_outboxes[healthy].task}, "the stalled sender kept running")

    async def test_close_that_hangs_or_raises_does_not_break_broadcast(self) -> None:
        created: List[asyncio.Task] = []
        real_track = server._track_listener_task

        def track(coro: Any) -> asyncio.Task:
            created.append(real_track(coro))
            return created[-1]

        self.patch_limits(LISTENER_CLOSE_TIMEOUT_S=0.05, _track_listener_task=track)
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
        self.assertEqual({t for t in server._listener_tasks if not t.done()},
                         {self.session.listener_outboxes[healthy].task}, "a close task is still running")
        finished = [t for t in created if t.done()]
        self.assertEqual(len(finished), 4, "two senders and two closes should have finished")
        for t in finished:  # an exception here would surface as "Task exception was never retrieved"
            self.assertFalse(t.cancelled())
            self.assertIsNone(t.exception())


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


if __name__ == "__main__":
    unittest.main()
