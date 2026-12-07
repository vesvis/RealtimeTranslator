"""Client IP source and per-IP limits that fit shared Wi-Fi (no network, no API keys).

- _client_ip ignores client-written X-Forwarded-For entries, honours TRUSTED_PROXY_HOPS and
  CLIENT_IP_HEADER, normalizes IPv4/IPv6 and falls back to the socket peer on garbage.
- Listener and host sockets have separate per-IP caps.
- A miss-limited IP can still join rooms it joined recently, but not new codes; that memory is
  bounded and pruned.

Run: python tests/test_client_ip_limits.py   (or python -m unittest discover -s tests)
"""

from __future__ import annotations

import asyncio
import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import List, Optional, Tuple
from unittest import mock

TESTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TESTS_DIR.parent
for _p in (str(REPO_ROOT), str(TESTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from starlette.datastructures import Headers  # noqa: E402

import server  # noqa: E402
from _bounded import BoundedAsyncTestCase  # noqa: E402
from _pinned_env import pin_server_settings  # noqa: E402

PEER = "10.20.30.40"  # the proxy (or client) at the other end of the TCP connection


def conn(headers: Optional[List[Tuple[str, str]]] = None, peer: Optional[str] = PEER) -> SimpleNamespace:
    """A stand-in for a Request/WebSocket: just .headers and .client, like Starlette's."""
    return SimpleNamespace(
        headers=Headers(raw=[(k.lower().encode("latin-1"), v.encode("latin-1")) for k, v in (headers or [])]),
        client=SimpleNamespace(host=peer, port=1234) if peer is not None else None,
    )


def ip_config(testcase: unittest.TestCase, hops: int = 0, header: str = "") -> None:
    patcher = mock.patch.multiple(server, TRUSTED_PROXY_HOPS=hops, CLIENT_IP_HEADER=header)
    patcher.start()
    testcase.addCleanup(patcher.stop)


class ClientIpTest(unittest.TestCase):
    def test_default_uses_the_socket_peer_and_ignores_forwarded_headers(self) -> None:
        ip_config(self)
        c = conn([("X-Forwarded-For", "1.1.1.1"), ("CF-Connecting-IP", "2.2.2.2")])
        self.assertEqual(server._client_ip(c), PEER)

    def test_spoofed_leftmost_entries_are_ignored_with_one_hop(self) -> None:
        ip_config(self, hops=1)
        for spoofed in ("1.1.1.1", "9.9.9.9, 8.8.8.8", "garbage, 1.1.1.1"):
            c = conn([("X-Forwarded-For", f"{spoofed}, 203.0.113.7")])
            self.assertEqual(server._client_ip(c), "203.0.113.7")

    def test_two_hops_take_the_second_entry_from_the_right(self) -> None:
        ip_config(self, hops=2)
        c = conn([("X-Forwarded-For", "6.6.6.6, 203.0.113.7, 198.51.100.9")])
        self.assertEqual(server._client_ip(c), "203.0.113.7")

    def test_header_lines_are_joined_in_order(self) -> None:
        ip_config(self, hops=2)
        c = conn([("X-Forwarded-For", "6.6.6.6"), ("X-Forwarded-For", "203.0.113.7, 198.51.100.9")])
        self.assertEqual(server._client_ip(c), "203.0.113.7")

    def test_missing_or_short_header_falls_back_to_the_peer(self) -> None:
        ip_config(self, hops=2)
        self.assertEqual(server._client_ip(conn()), PEER)
        self.assertEqual(server._client_ip(conn([("X-Forwarded-For", "203.0.113.7")])), PEER)

    def test_garbage_falls_back_to_the_peer(self) -> None:
        ip_config(self, hops=1)
        for bad in ("not-an-ip", "", "999.1.1.1", "1.1.1.1 2.2.2.2", "unknown", "_hidden"):
            c = conn([("X-Forwarded-For", f"203.0.113.7, {bad}")])
            self.assertEqual(server._client_ip(c), PEER, bad)

    def test_client_ip_header_wins_when_valid(self) -> None:
        ip_config(self, hops=1, header="cf-connecting-ip")
        c = conn([("X-Forwarded-For", "6.6.6.6, 198.51.100.9"), ("CF-Connecting-IP", " 203.0.113.7 ")])
        self.assertEqual(server._client_ip(c), "203.0.113.7")

    def test_client_ip_header_garbage_or_missing_uses_hops_then_peer(self) -> None:
        ip_config(self, hops=1, header="true-client-ip")
        c = conn([("X-Forwarded-For", "6.6.6.6, 198.51.100.9"), ("True-Client-IP", "not-an-ip")])
        self.assertEqual(server._client_ip(c), "198.51.100.9")
        self.assertEqual(server._client_ip(conn([("X-Forwarded-For", "6.6.6.6, 198.51.100.9")])), "198.51.100.9")
        self.assertEqual(server._client_ip(conn([("True-Client-IP", "1.2.3")])), PEER)

    def test_ipv6_is_validated_and_normalized(self) -> None:
        ip_config(self, hops=1)
        cases = {
            "2001:DB8:0:0:0:0:0:1": "2001:db8::1",
            "[2001:db8::1]:443": "2001:db8::1",
            "::ffff:203.0.113.7": "203.0.113.7",
            "203.0.113.7:51234": "203.0.113.7",
        }
        for raw, expected in cases.items():
            self.assertEqual(server._client_ip(conn([("X-Forwarded-For", f"6.6.6.6, {raw}")])), expected, raw)
        self.assertEqual(server._client_ip(conn([("X-Forwarded-For", "2001:db8::zz")])), PEER)
        self.assertEqual(server._client_ip(conn(peer="2001:DB8::1")), "2001:db8::1")

    def test_missing_peer(self) -> None:
        ip_config(self)
        self.assertEqual(server._client_ip(conn(peer=None)), "unknown")


class ListenerCapDefaultTest(unittest.TestCase):
    @unittest.skipIf("MAX_LISTENER_WS_PER_IP" in os.environ, "MAX_LISTENER_WS_PER_IP is set in the environment")
    def test_listener_cap_defaults_to_a_full_room(self) -> None:
        self.assertGreaterEqual(server.MAX_LISTENER_WS_PER_IP, server.MAX_LISTENERS_PER_SESSION)
        self.assertGreater(server.MAX_LISTENER_WS_PER_IP, server.MAX_WS_PER_IP)


class SocketCapTest(unittest.TestCase):
    def setUp(self) -> None:
        patcher = mock.patch.multiple(
            server,
            MAX_WS_PER_IP=2,
            MAX_LISTENER_WS_PER_IP=3,
            _ws_connections_by_ip=server.defaultdict(int),
            _listener_ws_connections_by_ip=server.defaultdict(int),
        )
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_listener_and_host_caps_are_separate(self) -> None:
        ip = "203.0.113.7"
        self.assertTrue(all(server._acquire_ip_ws_slot(ip) for _ in range(2)))
        self.assertFalse(server._acquire_ip_ws_slot(ip))  # host cap reached
        self.assertTrue(all(server._acquire_ip_ws_slot(ip, listener=True) for _ in range(3)))
        self.assertFalse(server._acquire_ip_ws_slot(ip, listener=True))  # listener cap reached
        server._release_ip_ws_slot(ip, listener=True)
        self.assertTrue(server._acquire_ip_ws_slot(ip, listener=True))
        self.assertFalse(server._acquire_ip_ws_slot(ip))  # releasing a listener frees no host slot
        for _ in range(2):
            server._release_ip_ws_slot(ip)
        self.assertNotIn(ip, server._ws_connections_by_ip)
        self.assertEqual(server._listener_ws_connections_by_ip[ip], 3)


class FakeClock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


class RecentRoomJoinsTest(unittest.TestCase):
    def test_entries_expire_and_are_pruned(self) -> None:
        clock = FakeClock()
        joins = server.RecentRoomJoins(ttl_seconds=7200, clock=clock)
        joins.record("203.0.113.7", "111111")
        clock.now += 7199
        self.assertTrue(joins.contains("203.0.113.7", "111111"))
        clock.now += 2
        self.assertFalse(joins.contains("203.0.113.7", "111111"))
        joins.record("198.51.100.9", "222222")  # the next record sweeps expired IPs
        self.assertEqual(list(joins._joins), ["198.51.100.9"])

    def test_memory_is_bounded(self) -> None:
        joins = server.RecentRoomJoins(max_ips=3, max_codes_per_ip=2, clock=FakeClock())
        for code in ("111111", "222222", "333333"):
            joins.record("203.0.113.7", code)
        self.assertFalse(joins.contains("203.0.113.7", "111111"))  # oldest code dropped
        self.assertTrue(joins.contains("203.0.113.7", "333333"))
        for i in range(5):
            joins.record(f"198.51.100.{i}", "444444")
        self.assertEqual(len(joins._joins), 3)
        self.assertFalse(joins.contains("203.0.113.7", "333333"))  # least recently used IP dropped


class FakeWebSocket:
    """Just enough of Starlette's WebSocket for listener_websocket's join and refusal paths."""

    def __init__(self, ip: str) -> None:
        self.headers = Headers(raw=[])
        self.client = SimpleNamespace(host=ip, port=1234)
        self.accepted = False
        self.close_code: Optional[int] = None
        self.sent: List[dict] = []

    async def accept(self) -> None:
        self.accepted = True

    async def close(self, code: int = 1000, reason: str = "") -> None:
        self.close_code = code

    async def send_json(self, data: dict) -> None:
        self.sent.append(data)

    async def send_text(self, data: str) -> None:
        pass

    async def receive(self) -> dict:
        return {"type": "websocket.disconnect"}


class MissLimiterExemptionTest(BoundedAsyncTestCase):
    IP = "203.0.113.7"

    async def asyncSetUp(self) -> None:
        pin_server_settings(self, server, ALLOWED_ORIGINS=set())
        ip_config(self)
        self._sessions: List[server.Session] = []
        self.room = self.make_session("482917")
        patcher = mock.patch.multiple(
            server,
            sessions={self.room.id: self.room},
            _listener_miss_limiter=server.RateLimiter(limit=10, window_seconds=60.0),
            _listener_limited_probe_limiter=server.RateLimiter(limit=30, window_seconds=60.0),
            _recent_listener_joins=server.RecentRoomJoins(),
            _ws_connections_by_ip=server.defaultdict(int),
            _listener_ws_connections_by_ip=server.defaultdict(int),
            notify_host_status=mock.AsyncMock(),
            discard_session_if_idle=mock.AsyncMock(),
        )
        patcher.start()
        self.addCleanup(patcher.stop)

    async def asyncTearDown(self) -> None:
        tasks = [t for s in self._sessions for t in (s.processor._worker_task, s.processor._delivery_task) if t]
        for s in self._sessions:
            s.processor.stop()
        await asyncio.gather(*tasks, return_exceptions=True)

    def make_session(self, code: str) -> "server.Session":
        session = server.Session(id=code)  # __post_init__ starts its processor tasks
        self._sessions.append(session)
        return session

    async def join(self, code: str, ip: str = IP) -> FakeWebSocket:
        ws = FakeWebSocket(ip)
        await asyncio.wait_for(server.listener_websocket(ws, code), timeout=5)
        return ws

    def joined(self, ws: FakeWebSocket) -> bool:
        return ws.close_code is None and any(m.get("type") == "session_info" for m in ws.sent)

    async def limit_ip(self, ip: str = IP) -> None:
        for _ in range(10):
            ws = await self.join("000000", ip)
            self.assertEqual(ws.close_code, 4004)
        self.assertTrue(server._listener_miss_limiter.is_limited(ip))

    async def test_limited_ip_without_history_is_refused(self) -> None:
        await self.limit_ip()
        ws = await self.join(self.room.id)
        self.assertEqual(ws.close_code, 4029)
        self.assertNotIn(ws, self.room.listener_ws_set)

    async def test_limited_ip_can_rejoin_a_room_it_joined_before(self) -> None:
        self.assertTrue(self.joined(await self.join(self.room.id)))
        await self.limit_ip()
        for _ in range(3):  # classmates on the same Wi-Fi, or phones reconnecting
            self.assertTrue(self.joined(await self.join(self.room.id)))
        self.assertEqual(server._listener_ws_connections_by_ip, {})  # every slot released

    async def test_limited_ip_cannot_join_a_new_code(self) -> None:
        other = self.make_session("135790")
        server.sessions[other.id] = other
        self.assertTrue(self.joined(await self.join(self.room.id)))
        await self.limit_ip()
        self.assertEqual((await self.join(other.id)).close_code, 4029)
        self.assertEqual((await self.join("000001")).close_code, 4029)
        self.assertTrue(self.joined(await self.join(self.room.id, ip="198.51.100.9")))  # other IPs unaffected

    async def test_exemption_stops_when_a_limited_ip_keeps_guessing(self) -> None:
        self.assertTrue(self.joined(await self.join(self.room.id)))
        await self.limit_ip()
        for i in range(30):
            self.assertEqual((await self.join(f"{100000 + i}")).close_code, 4029)
        self.assertEqual((await self.join(self.room.id)).close_code, 4029)

    async def test_exemption_expires(self) -> None:
        clock = FakeClock()
        server._recent_listener_joins = server.RecentRoomJoins(ttl_seconds=7200, clock=clock)
        self.assertTrue(self.joined(await self.join(self.room.id)))
        await self.limit_ip()
        clock.now += 7201
        self.assertEqual((await self.join(self.room.id)).close_code, 4029)

    async def test_misses_while_exempt_stay_bounded(self) -> None:
        self.assertTrue(self.joined(await self.join(self.room.id)))
        await self.limit_ip()
        del server.sessions[self.room.id]  # the remembered room ended
        for _ in range(50):
            self.assertEqual((await self.join(self.room.id)).close_code, 4004)
        self.assertEqual(len(server._listener_miss_limiter._hits[self.IP]), 10)


if __name__ == "__main__":
    unittest.main()
