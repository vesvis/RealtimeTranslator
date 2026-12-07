"""Security limiters (review round 7, fix 17). No network, no API keys.

- S3, hosts: a host's sign-in token is checked first, and only a failing token is counted and refused,
  so failures from other devices on the same network never refuse the owner's valid token (/ws/host and
  the /api/sessions endpoints). POST /api/sessions counts its room budget only after the sign-in check.
- S2: every per-IP limit and count keys an IPv6 client on its /64 (IPv4 per address, IPv4-mapped IPv6 as
  IPv4). RateLimiter drops the key hit least recently, in O(1). While wrong codes from all clients
  together pass LISTENER_GLOBAL_MISSES_PER_MINUTE, an IP that already missed is held to that one, while
  valid codes from other IPs and a room's own phones keep working.
- S1: at most MAX_LISTENERS_TOTAL listener sockets in all rooms; a per-IP join rate where only growth past
  the IP's recent peak costs, so a 200-phone hall on one IP is in within 3 minutes (fake clock, with
  listener.js's own retry schedule), reconnects after a blip are free, and joining and leaving in a loop
  can't use them up.
- A listener's join and leave never wait on the host's socket: its count goes out in the coalesced
  background update, one per burst.
(The client-IP defaults and the "joined before" exemption: test_client_ip_limits.py. The takeover's
hanging close: test_host_takeover.py.)

Run: python tests/test_security_limiters.py   (or python -m unittest discover -s tests)
"""

from __future__ import annotations

import asyncio
import re
import sys
import time
import unittest
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Optional
from unittest import mock

TESTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TESTS_DIR.parent
for _p in (str(REPO_ROOT), str(TESTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from fastapi import HTTPException  # noqa: E402
from starlette.datastructures import Headers  # noqa: E402

import server  # noqa: E402
import test_host_takeover as takeover  # noqa: E402  (module import: its tests aren't collected here)
from _bounded import BoundedAsyncTestCase, wait_until  # noqa: E402
from _pinned_env import pin_server_settings  # noqa: E402
from test_listener_broadcast import FakeHost  # noqa: E402

VENUE = "198.51.100.200"  # one public IP for a whole hall
NET64 = "2001:db8:1:2::"  # one IPv6 /64 (a home, a phone or a VPS)
OTHER_NET64_ADDR = "2001:db8:1:3::1"
JOIN_RATE_REASON = "Too many new connections from this network"


def in_net64(i: int) -> str:
    return f"{NET64}{i:x}"


def busy_retry_delays_s() -> List[float]:
    """listener.js's retry schedule for a 4029 (the last delay repeats)."""
    js = (REPO_ROOT / "static" / "js" / "listener.js").read_text(encoding="utf-8")
    match = re.search(r"BUSY_RETRY_DELAYS_MS\s*=\s*\[([^\]]*)\]", js)
    assert match, "BUSY_RETRY_DELAYS_MS not found in listener.js"
    return [int(x) / 1000 for x in match.group(1).split(",")]


class FakeClock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def request_from(ip: str, body: bytes = b"{}") -> SimpleNamespace:
    async def read_body() -> bytes:
        return body

    return SimpleNamespace(headers=Headers(raw=[]), client=SimpleNamespace(host=ip, port=1234), body=read_body)


# ---------------------------------------------------------------------------------------------
# Keys and the limiter itself
# ---------------------------------------------------------------------------------------------


class NetworkKeyTest(unittest.TestCase):
    def test_ipv6_is_keyed_on_its_64_and_ipv4_on_its_address(self) -> None:
        self.assertEqual(server._network_key(in_net64(1)), "2001:db8:1:2::/64")
        self.assertEqual(server._network_key("2001:db8:1:2:ffff:ffff:ffff:ffff"), "2001:db8:1:2::/64")
        self.assertNotEqual(server._network_key(OTHER_NET64_ADDR), server._network_key(in_net64(1)))
        self.assertEqual(server._network_key("203.0.113.7"), "203.0.113.7")
        self.assertNotEqual(server._network_key("203.0.113.7"), server._network_key("203.0.113.8"))
        self.assertEqual(server._network_key("::ffff:203.0.113.7"), "203.0.113.7")
        self.assertEqual(server._network_key("unknown"), "unknown")

    def test_client_key_groups_every_source_of_the_client_ip(self) -> None:
        with mock.patch.multiple(server, CLIENT_IP_HEADER="cf-connecting-ip", TRUSTED_PROXY_HOPS=1):
            for raw in ([(b"cf-connecting-ip", in_net64(5).encode())],
                        [(b"x-forwarded-for", f"6.6.6.6, [{in_net64(6)}]:443".encode())]):
                conn = SimpleNamespace(headers=Headers(raw=raw), client=SimpleNamespace(host="10.0.0.5", port=1))
                self.assertEqual(server._client_key(conn), "2001:db8:1:2::/64")
        mapped = SimpleNamespace(headers=Headers(raw=[]), client=SimpleNamespace(host="::ffff:203.0.113.7", port=1))
        with mock.patch.multiple(server, CLIENT_IP_HEADER="", TRUSTED_PROXY_HOPS=0):
            self.assertEqual(server._client_key(mapped), "203.0.113.7")


class RateLimiterTest(unittest.TestCase):
    def test_sliding_window(self) -> None:
        clock = FakeClock()
        limiter = server.RateLimiter(limit=3, window_seconds=60.0, clock=clock)
        self.assertEqual([limiter.allow("a") for _ in range(4)], [True, True, True, False])
        self.assertEqual(limiter.count("a"), 3, "a refused hit isn't recorded")
        clock.now += 59.9
        self.assertTrue(limiter.is_limited("a"))
        clock.now += 0.2
        self.assertFalse(limiter.is_limited("a"))
        self.assertNotIn("a", limiter._hits, "an empty key is dropped")

    def test_the_key_hit_least_recently_is_dropped_first(self) -> None:
        limiter = server.RateLimiter(limit=5, max_keys=3, clock=FakeClock())
        for key in ("a", "b", "c", "a"):
            limiter.allow(key)
        limiter.allow("d")
        self.assertEqual(list(limiter._hits), ["c", "a", "d"], "b went: a was hit again after it")
        self.assertEqual(limiter.count("a"), 2)

    def test_eviction_does_not_scan_the_keys(self) -> None:
        # The reviewer's limiter_cost.py: a client rotating addresses past max_keys. The old eviction scanned
        # every key on each new one (about 0.2 ms each here, so over 4 s for these 20,000).
        limiter = server.RateLimiter(limit=60, max_keys=5000)
        for i in range(5000):
            limiter.allow(f"old-{i}")
        started = time.perf_counter()
        for i in range(20000):
            limiter.allow(f"new-{i}")
        self.assertLess(time.perf_counter() - started, 1.0)
        self.assertEqual(len(limiter._hits), 5000)


class ListenerJoinRateTest(unittest.TestCase):
    KEY = VENUE

    def setUp(self) -> None:
        self.clock = FakeClock()

    def test_growth_costs_a_token_and_the_bucket_refills(self) -> None:
        rate = server.ListenerJoinRate(per_minute=60, clock=self.clock)
        self.assertTrue(all(rate.admit(self.KEY) for _ in range(60)), "a one-minute burst")
        self.assertFalse(rate.admit(self.KEY))
        self.clock.now += 1.0
        self.assertTrue(rate.admit(self.KEY))
        self.assertFalse(rate.admit(self.KEY))
        self.assertTrue(rate.admit("203.0.113.9"), "every IP has its own bucket")

    def test_rejoining_up_to_the_peak_is_free_and_never_refused(self) -> None:
        rate = server.ListenerJoinRate(per_minute=60, clock=self.clock)
        for _ in range(60):
            rate.admit(self.KEY)
        for _ in range(60):  # a Wi-Fi blip: every phone drops...
            rate.leave(self.KEY)
        self.assertTrue(all(rate.admit(self.KEY) for _ in range(60)), "...and comes back with an empty bucket")
        for _ in range(500):  # a device joining and leaving in a loop
            rate.leave(self.KEY)
            self.assertTrue(rate.admit(self.KEY))
        self.assertFalse(rate.admit(self.KEY), "growth past the peak still needs a token")

    def test_a_blip_late_in_a_long_lecture_is_still_free(self) -> None:
        rate = server.ListenerJoinRate(per_minute=1, memory_s=7200, clock=self.clock)
        for _ in range(50):  # a slow trickle: one token a minute
            self.clock.now += 60
            self.assertTrue(rate.admit(self.KEY))
        self.clock.now += 3 * 3600  # three hours without a join or a leave
        for _ in range(50):
            rate.leave(self.KEY)
        self.assertTrue(all(rate.admit(self.KEY) for _ in range(50)))
        self.assertTrue(rate.admit(self.KEY), "the one token in the bucket")
        self.assertFalse(rate.admit(self.KEY))

    def test_the_peak_is_forgotten_after_its_memory(self) -> None:
        rate = server.ListenerJoinRate(per_minute=1, memory_s=7200, clock=self.clock)
        for _ in range(5):
            self.clock.now += 60
            rate.admit(self.KEY)
        for _ in range(5):
            rate.leave(self.KEY)
        self.clock.now += 7200
        self.assertTrue(rate.admit(self.KEY))
        self.assertFalse(rate.admit(self.KEY), "no peak left: the second join is growth again")

    def test_memory_is_bounded(self) -> None:
        rate = server.ListenerJoinRate(per_minute=60, max_keys=3, clock=self.clock)
        for key in ("a", "b", "c", "d"):
            rate.admit(key)
        self.assertEqual(list(rate._budgets), ["b", "c", "d"])
        self.assertEqual(rate._in_rooms, {"a": 1, "b": 1, "c": 1, "d": 1}, "counts in rooms stay exact")
        for key in ("a", "b", "c", "d"):
            rate.leave(key)
        self.assertEqual(rate._in_rooms, {})
        rate.leave("never-joined")  # a no-op
        self.assertEqual(rate._in_rooms, {})


# ---------------------------------------------------------------------------------------------
# Through /ws/listener and /api/session
# ---------------------------------------------------------------------------------------------


class Phone:
    """A listener socket driven through listener_websocket: it stays connected until leave()."""

    def __init__(self, ip: str) -> None:
        self.headers = Headers(raw=[])
        self.client = SimpleNamespace(host=ip, port=1234)
        self.sent: List[dict] = []
        self.close_code: Optional[int] = None
        self.close_reason = ""
        self.decided = asyncio.Event()  # joined (session_info) or refused (close)
        self._gone = asyncio.Event()

    async def accept(self) -> None:
        pass

    async def close(self, code: int = 1000, reason: str = "") -> None:
        self.close_code, self.close_reason = code, reason
        self.decided.set()
        self._gone.set()

    async def send_json(self, data: dict) -> None:
        self.sent.append(data)
        if data.get("type") == "session_info":
            self.decided.set()

    async def send_text(self, data: str) -> None:
        pass

    async def send_bytes(self, data: bytes) -> None:
        pass

    async def receive(self) -> dict:
        await self._gone.wait()
        return {"type": "websocket.disconnect", "code": 1001}

    def joined(self) -> bool:
        return self.close_code is None and any(m.get("type") == "session_info" for m in self.sent)

    def refusal(self) -> tuple:
        return self.close_code, self.close_reason


class ListenerEndpointBase(BoundedAsyncTestCase):
    JOINS_PER_MINUTE = 60
    GLOBAL_MISSES_PER_MINUTE = 300

    async def asyncSetUp(self) -> None:
        pin_server_settings(self, server, ALLOWED_ORIGINS=set())
        self.clock = FakeClock()
        self.rooms: List[server.Session] = []
        self.handlers: Dict[Phone, asyncio.Task] = {}
        self.room = self.make_room("482917")
        patcher = mock.patch.multiple(
            server,
            TRUSTED_PROXY_HOPS=0,
            CLIENT_IP_HEADER="",
            MAX_LISTENERS_PER_SESSION=200,
            MAX_LISTENER_WS_PER_IP=200,
            MAX_LISTENERS_TOTAL=1000,
            sessions={self.room.id: self.room},
            _listener_miss_limiter=server.RateLimiter(limit=10, clock=self.clock),
            _listener_global_misses=server.RateLimiter(limit=self.GLOBAL_MISSES_PER_MINUTE, max_keys=1, clock=self.clock),
            _session_info_limiter=server.RateLimiter(limit=1000, clock=self.clock),
            _recent_listener_joins=server.RecentRoomJoins(clock=self.clock),
            _listener_join_rate=server.ListenerJoinRate(per_minute=self.JOINS_PER_MINUTE, clock=self.clock),
            _ws_connections_by_ip=defaultdict(int),
            _listener_ws_connections_by_ip=defaultdict(int),
        )
        patcher.start()
        self.addCleanup(patcher.stop)

    async def asyncTearDown(self) -> None:
        for phone in self.handlers:
            phone._gone.set()
        await asyncio.gather(*self.handlers.values(), return_exceptions=True)
        background = list(server._background_tasks)
        for task in background:
            task.cancel()
        tasks = background + [t for r in self.rooms for t in (r.processor._worker_task, r.processor._delivery_task) if t]
        for room in self.rooms:
            room.processor.stop()
        await asyncio.gather(*tasks, return_exceptions=True)

    def make_room(self, code: str) -> server.Session:
        room = server.Session(id=code)  # __post_init__ starts its processor tasks
        self.rooms.append(room)
        return room

    def add_room(self, code: str) -> server.Session:
        room = self.make_room(code)
        server.sessions[code] = room
        return room

    async def connect(self, code: str, ip: str) -> Phone:
        phone = Phone(ip)
        self.handlers[phone] = asyncio.create_task(server.listener_websocket(phone, code))
        await asyncio.wait_for(phone.decided.wait(), timeout=2.0)
        if phone.close_code is not None:
            await asyncio.wait_for(self.handlers[phone], timeout=2.0)
        return phone

    async def leave(self, *phones: Phone) -> None:
        for phone in phones:
            phone._gone.set()
        await asyncio.wait_for(asyncio.gather(*(self.handlers[p] for p in phones)), timeout=2.0)

    async def probe(self, ip: str, code: str) -> int:
        try:
            await server.get_session_info(request_from(ip), code)
            return 200
        except HTTPException as e:
            return e.status_code


class PerNetworkKeyTest(ListenerEndpointBase):
    """Each address of one IPv6 /64 shares its limits and counts (the reviewer found 11 of 100 rooms with
    100,000 lookups from one /64, none refused)."""

    async def test_wrong_codes_count_per_64(self) -> None:
        for i in range(10):
            self.assertEqual((await self.connect(f"{100000 + i}", in_net64(i + 1))).close_code, 4004)
        refused = await self.connect(self.room.id, in_net64(0xBEEF))
        self.assertEqual(refused.close_code, 4029, "another address of the same /64 is limited too")
        self.assertTrue((await self.connect(self.room.id, OTHER_NET64_ADDR)).joined())
        self.assertEqual(await self.probe(in_net64(0xCAFE), self.room.id), 429, "and the HTTP lookup")

    async def test_http_lookups_count_per_64(self) -> None:
        self.assertEqual([await self.probe(in_net64(i + 1), f"{100000 + i}") for i in range(11)], [404] * 10 + [429])
        self.assertEqual(await self.probe(OTHER_NET64_ADDR, self.room.id), 200)

    async def test_listener_sockets_count_per_64(self) -> None:
        server.MAX_LISTENER_WS_PER_IP = 3
        phones = [await self.connect(self.room.id, in_net64(i)) for i in (1, 2, 3)]
        self.assertTrue(all(p.joined() for p in phones))
        self.assertEqual((await self.connect(self.room.id, in_net64(4))).refusal(), (4029, "Too many connections"))
        self.assertTrue((await self.connect(self.room.id, OTHER_NET64_ADDR)).joined())

    async def test_new_joins_count_per_64(self) -> None:
        server._listener_join_rate = server.ListenerJoinRate(per_minute=2, clock=self.clock)
        self.assertTrue((await self.connect(self.room.id, in_net64(1))).joined())
        self.assertTrue((await self.connect(self.room.id, in_net64(2))).joined())
        self.assertEqual((await self.connect(self.room.id, in_net64(3))).refusal(), (4029, JOIN_RATE_REASON))
        self.assertTrue((await self.connect(self.room.id, OTHER_NET64_ADDR)).joined())


class GlobalMissSlowDownTest(ListenerEndpointBase):
    GLOBAL_MISSES_PER_MINUTE = 5

    async def test_many_addresses_guessing_hold_each_to_one_wrong_code(self) -> None:
        regular = "198.51.100.7"  # a phone in the room before the guessing starts
        self.assertTrue((await self.connect(self.room.id, regular)).joined())
        # Below the global rate an IP keeps its own 10 a minute: a wrong code, then the right one.
        self.assertEqual((await self.connect("100000", "192.0.2.1")).close_code, 4004)
        self.assertTrue((await self.connect(self.room.id, "192.0.2.1")).joined())
        for i in range(2, 6):  # five wrong codes from five networks in one minute: the slow-down starts
            self.assertEqual((await self.connect(f"10000{i}", f"192.0.2.{i}")).close_code, 4004)

        # An IP that missed is held to that one wrong code, even with a valid code it never joined...
        self.assertEqual((await self.connect(self.room.id, "192.0.2.2")).refusal(),
                         (4029, "Too many invalid attempts. Please wait a minute."))
        self.assertEqual(await self.probe("192.0.2.3", self.room.id), 429)
        # ...but not from a room it joined: 192.0.2.1 and the room's phone (after a wrong code of its own).
        self.assertTrue((await self.connect(self.room.id, "192.0.2.1")).joined())
        self.assertEqual((await self.connect("200000", regular)).close_code, 4004)
        self.assertTrue((await self.connect(self.room.id, regular)).joined())
        # An IP without a wrong code: a valid code works; its first wrong code is answered, the next one isn't.
        self.assertTrue((await self.connect(self.room.id, "203.0.113.50")).joined())
        self.assertEqual((await self.connect("300000", "203.0.113.51")).close_code, 4004)
        self.assertEqual((await self.connect("300001", "203.0.113.51")).close_code, 4029)

        self.clock.now += 61  # a minute later the slow-down is over
        self.assertTrue((await self.connect(self.room.id, "192.0.2.2")).joined())
        self.assertEqual(await self.probe("192.0.2.3", self.room.id), 200)


class TotalListenerCapTest(ListenerEndpointBase):
    async def test_past_the_total_new_listeners_are_told_the_server_is_full(self) -> None:
        server.MAX_LISTENERS_TOTAL = 3
        other = self.add_room("135790")
        a = await self.connect(self.room.id, "198.51.100.1")
        await self.connect(self.room.id, "198.51.100.2")
        await self.connect(other.id, "198.51.100.3")
        refused = await self.connect(other.id, "198.51.100.4")
        self.assertEqual(refused.refusal(), (4029, "Server is full"))  # listener.js retries a 4029
        self.assertEqual(server._listener_join_rate._in_rooms.get("198.51.100.4"), None, "no join was counted")
        await self.leave(a)
        self.assertTrue((await self.connect(other.id, "198.51.100.4")).joined())
        self.assertEqual(server._listener_total(), 3)


class JoinRateEndpointTest(ListenerEndpointBase):
    async def join_one_ip(self, n: int) -> List[Phone]:
        phones = [await self.connect(self.room.id, VENUE) for _ in range(n)]
        self.assertTrue(all(p.joined() for p in phones))
        return phones

    async def test_growth_past_the_burst_waits_for_the_refill(self) -> None:
        await self.join_one_ip(60)
        self.assertEqual((await self.connect(self.room.id, VENUE)).refusal(), (4029, JOIN_RATE_REASON))
        self.clock.now += 1.0
        self.assertTrue((await self.connect(self.room.id, VENUE)).joined())
        self.assertEqual((await self.connect(self.room.id, VENUE)).close_code, 4029)

    async def test_a_200_phone_hall_arriving_at_once_is_in_within_three_minutes(self) -> None:
        # Every phone on the venue's one public IP opens the room at the same moment; each refused one
        # retries on listener.js's schedule for 4029.
        delays = busy_retry_delays_s()
        next_try = {phone: 0.0 for phone in range(200)}
        tries: Dict[int, int] = defaultdict(int)
        joined_at: Dict[int, float] = {}
        start = self.clock.now
        while next_try:
            t = min(next_try.values())
            self.clock.now = start + t
            for phone in sorted(p for p, at in next_try.items() if at == t):
                ws = await self.connect(self.room.id, VENUE)
                if ws.joined():
                    joined_at[phone] = t
                    del next_try[phone]
                else:
                    self.assertEqual(ws.refusal(), (4029, JOIN_RATE_REASON))
                    next_try[phone] = t + delays[min(tries[phone], len(delays) - 1)]
                    tries[phone] += 1
        self.assertEqual(len(self.room.listener_ws_set), 200)
        self.assertEqual(sum(1 for t in joined_at.values() if t == 0), 60, "a one-minute burst at once")
        self.assertLessEqual(max(joined_at.values()), 180.0)

    async def test_a_hall_trickling_in_is_never_refused(self) -> None:
        for _ in range(200):  # one phone a second
            self.assertTrue((await self.connect(self.room.id, VENUE)).joined())
            self.clock.now += 1.0

    async def test_reconnects_are_free_and_a_device_looping_joins_cannot_use_them_up(self) -> None:
        hall = await self.join_one_ip(50)  # 10 tokens left
        looper = await self.connect(self.room.id, VENUE)  # 9 left: the 51st socket is growth
        for _ in range(100):  # one device on the same Wi-Fi joins and leaves in a loop
            await self.leave(looper)
            looper = await self.connect(self.room.id, VENUE)
            self.assertTrue(looper.joined())
        await self.leave(*hall)  # a Wi-Fi blip drops every phone...
        hall = await self.join_one_ip(50)  # ...and every one is back at once, with the clock standing still
        for _ in range(9):  # growth still costs: 9 tokens left
            self.assertTrue((await self.connect(self.room.id, VENUE)).joined())
        self.assertEqual((await self.connect(self.room.id, VENUE)).refusal(), (4029, JOIN_RATE_REASON))


class HostCountUpdateTest(ListenerEndpointBase):
    """A listener's join and leave hand the host's count to the coalesced background update."""

    async def asyncSetUp(self) -> None:
        await super().asyncSetUp()
        self.host = FakeHost()
        self.host.gate = asyncio.Event()  # the host's socket is stuck
        self.room.host_ws = self.host

    async def test_a_join_gets_session_info_at_once_and_a_burst_sends_two_updates(self) -> None:
        started = time.monotonic()
        first = await self.connect(self.room.id, "198.51.100.1")
        self.assertTrue(first.joined())
        self.assertLess(time.monotonic() - started, 0.5, "the join waited on the host")
        await wait_until(lambda: self.host.sends_started == 1, what="the host update started")
        for i in range(2, 31):  # the rest of the class arrives while that update is stuck
            self.assertTrue((await self.connect(self.room.id, f"198.51.100.{i}")).joined())
        self.assertEqual(self.host.sends_started, 1)
        self.host.gate.set()
        await wait_until(lambda: len(self.host.statuses) == 2, what="both updates")
        await asyncio.sleep(0.01)
        self.assertEqual(self.host.statuses, [1, 30], "one update for the whole burst, with the count when sent")

    async def test_a_leave_does_not_wait_on_the_host(self) -> None:
        phone = await self.connect(self.room.id, "198.51.100.1")
        await wait_until(lambda: self.host.sends_started == 1, what="the join's update stuck on the host")
        started = time.monotonic()
        await self.leave(phone)
        self.assertLess(time.monotonic() - started, 0.5, "the leave waited on the host")
        self.assertEqual(dict(server._listener_ws_connections_by_ip), {}, "its IP slot is free at once")
        self.host.gate.set()
        await wait_until(lambda: self.host.statuses[-1:] == [0], what="the count after the leave")


# ---------------------------------------------------------------------------------------------
# S3, hosts: the token is checked first
# ---------------------------------------------------------------------------------------------


class HostLoginFailuresTest(takeover.HostTakeoverTestBase):
    """Another device on the venue's Wi-Fi (the same IP as the host) sends bad sign-in tokens."""

    def junk_socket(self, name: str) -> takeover.FakeHostSocket:
        return takeover.FakeHostSocket(name, {**self.config(), "id_token": "junk"})

    async def test_other_devices_failures_never_refuse_the_owners_reconnect(self) -> None:
        a = takeover.FakeHostSocket("A", self.config())
        await self.connect_live(a)
        for i in range(12):
            junk = self.junk_socket(f"junk{i}")
            await asyncio.wait_for(self.connect(junk), timeout=2.0)
            self.assertEqual(junk.close_codes, [4001] if i < 10 else [4429])
        # The owner's automatic reconnect from the same Wi-Fi: 4429 used to end the broadcast here.
        b = takeover.FakeHostSocket("B", self.config())
        await self.connect_live(b)
        self.assert_owner(b)
        self.assertEqual(server._host_auth_fail_limiter.count(takeover.IP), 10, "valid tokens aren't counted")

    async def test_http_sign_in_is_checked_first(self) -> None:
        request = request_from(takeover.IP)
        statuses = []
        for _ in range(12):
            with self.assertRaises(HTTPException) as refused:
                await server._authenticate_host_http(request, "Bearer junk")
            statuses.append(refused.exception.status_code)
        self.assertEqual(statuses, [401] * 10 + [429] * 2)
        self.assertEqual(await server._authenticate_host_http(request, f"Bearer token:{takeover.OWNER}"), takeover.OWNER)
        # One IPv6 /64 is one network for this count too.
        for i in range(10):
            with self.assertRaises(HTTPException):
                await server._authenticate_host_http(request_from(in_net64(i + 1)), "Bearer junk")
        with self.assertRaises(HTTPException) as refused:
            await server._authenticate_host_http(request_from(in_net64(0xBEEF)), "Bearer junk")
        self.assertEqual(refused.exception.status_code, 429)

    async def test_failing_requests_do_not_use_up_the_room_budget(self) -> None:
        patcher = mock.patch.multiple(server, _session_create_limiter=server.RateLimiter(limit=2),
                                      _recently_ended_codes={}, _connect_locks={})
        patcher.start()
        self.addCleanup(patcher.stop)
        request = request_from(takeover.IP)
        for _ in range(5):
            with self.assertRaises(HTTPException) as refused:
                await server.create_or_resume_session(request, authorization="Bearer junk", x_host_secret=None)
            self.assertEqual(refused.exception.status_code, 401)
        created = [await server.create_or_resume_session(request, authorization=f"Bearer token:{takeover.OWNER}",
                                                         x_host_secret=None) for _ in range(2)]
        try:
            self.assertEqual(len({c["session_id"] for c in created}), 2)
            with self.assertRaises(HTTPException) as refused:
                await server.create_or_resume_session(request, authorization=f"Bearer token:{takeover.OWNER}",
                                                      x_host_secret=None)
            self.assertEqual(refused.exception.status_code, 429, "the budget itself still holds")
        finally:
            for c in created:
                server.sessions[c["session_id"]].processor.stop()

    async def test_host_sockets_count_per_64(self) -> None:
        patcher = mock.patch.object(server, "MAX_WS_PER_IP", 1)
        patcher.start()
        self.addCleanup(patcher.stop)
        a = takeover.FakeHostSocket("A", self.config())
        a.client = SimpleNamespace(host=in_net64(1), port=1234)
        await self.connect_live(a)
        b = takeover.FakeHostSocket("B", self.config())
        b.client = SimpleNamespace(host=in_net64(2), port=1234)
        await asyncio.wait_for(self.connect(b), timeout=2.0)
        self.assertEqual(b.close_codes, [4029], "another address of the same /64 shares the cap")
        self.assert_owner(a)


if __name__ == "__main__":
    unittest.main()
