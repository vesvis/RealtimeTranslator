"""Listener lag: the player's catch-up and queue, the page's lag report, and the server's lag log
(review round 7 T0; review fix 21b).

CatchUpPlayerTest (Node) runs tests/listener_reconnect_harness.js scenarios with the real listener page and
AdaptiveAudioPlayer on a fake clock: the catch-up rate at 0, 1, 2 and 5 s behind and on the recovery ramp
(from the named constants in audio-utils.js), never below 1.0 or above the recovery maximum; an end-aligned
piece still plays at 1.0x and the breath still comes before a sped-up sentence; the queue holds minutes of
audio (no clip dropped under its duration limit; over it the oldest dropped, its caption kept, counted and
logged once; a memory bound); the lag report's content and its 30 s cadence.

LagReportParseTest, ListenerLagLogTest and LagEndpointTest check the server side: the message is validated
and capped, at most one is read per socket every LAG_REPORT_MIN_INTERVAL_S, and each room logs one line
about every LAG_LOG_INTERVAL_S with the median and maximum across its listeners (counts and seconds only).

Run: python tests/test_listener_lag.py   (or python -m unittest discover -s tests)
"""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
import unittest
from pathlib import Path
from typing import Any, List
from unittest import mock

TESTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TESTS_DIR.parent
for _p in (str(REPO_ROOT), str(TESTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import server  # noqa: E402
from _bounded import BoundedAsyncTestCase, wait_until  # noqa: E402
from _fakes import FakeSocket  # noqa: E402
from _node import NODE, needs_node  # noqa: E402
from _pinned_env import pin_server_settings  # noqa: E402

HARNESS = TESTS_DIR / "listener_reconnect_harness.js"
LISTENER_JS = REPO_ROOT / "static" / "js" / "listener.js"
ROOM = "246810"
LAG_LINE = "Listener lag for room"


@needs_node("catch-up and lag report checks")
class CatchUpPlayerTest(unittest.TestCase):
    def run_scenario(self, name: str) -> None:
        proc = subprocess.run(
            [NODE, str(HARNESS), str(LISTENER_JS), name],
            capture_output=True, text=True, encoding="utf-8", check=False, timeout=60,
        )
        self.assertEqual(proc.returncode, 0, f"harness exited {proc.returncode}: {proc.stderr}")
        result = json.loads(proc.stdout)
        self.assertEqual(result["failures"], [], f"scenario {name}:\n" + "\n".join(result["failures"]))

    def test_the_rate_ramp_and_its_limits(self) -> None:
        self.run_scenario("catch_up_rate_ramp")

    def test_end_align_and_the_breath_keep_working_with_the_faster_rate(self) -> None:
        self.run_scenario("end_align_and_breath_with_catch_up")

    def test_an_open_piece_catches_up_only_with_its_continuation_queued(self) -> None:
        self.run_scenario("open_piece_catches_up_only_with_its_continuation_queued")

    def test_the_queue_holds_minutes_of_audio_and_drops_over_it_visibly(self) -> None:
        self.run_scenario("queue_holds_minutes_of_audio")

    def test_the_lag_report_and_its_cadence(self) -> None:
        self.run_scenario("lag_report_every_30_s")


def lag(behind: Any = 2.5, queued: Any = 9.0, **extra: Any) -> str:
    return json.dumps({"type": "lag", "behind_s": behind, "queued_s": queued, **extra})


class LagReportParseTest(unittest.TestCase):
    def test_a_valid_report(self) -> None:
        self.assertEqual(server.parse_lag_report(lag(2.5, 9.0, dropped=3)), server.LagReport(2.5, 9.0, 3))
        self.assertEqual(server.parse_lag_report(lag(0, 0)), server.LagReport(0.0, 0.0, 0), "dropped defaults to 0")
        self.assertEqual(server.parse_lag_report(lag(server.LAG_REPORT_MAX_S, 1)).behind_s, server.LAG_REPORT_MAX_S)

    def test_malformed_values_are_ignored(self) -> None:
        bad = [
            "", "ping", "{", "[]", "null", '"lag"', json.dumps({"type": "lag"}),
            json.dumps({"type": "other", "behind_s": 1, "queued_s": 1}),
            lag(-0.1), lag(1, -1), lag(server.LAG_REPORT_MAX_S + 1), lag(1, 10 ** 400),
            lag("2"), lag(None), lag(True), lag([1]), lag({"s": 1}), lag(1, False),
            '{"type": "lag", "behind_s": NaN, "queued_s": 1}', '{"type": "lag", "behind_s": 1, "queued_s": Infinity}',
            lag(dropped=-1), lag(dropped=1.5), lag(dropped=True), lag(dropped="1"),
            lag(dropped=server.LAG_REPORT_MAX_DROPPED + 1),
            None, b'{"type": "lag", "behind_s": 1, "queued_s": 1}', 42,
        ]
        for text in bad:
            with self.subTest(text=text):
                self.assertIsNone(server.parse_lag_report(text))

    def test_the_size_is_capped(self) -> None:
        padded = lag(1, 1, pad="x" * server.LAG_REPORT_MAX_CHARS)
        self.assertGreater(len(padded), server.LAG_REPORT_MAX_CHARS)
        self.assertIsNone(server.parse_lag_report(padded), "too long: ignored unread, even if valid")
        exact = lag(1, 1, pad="x" * (server.LAG_REPORT_MAX_CHARS - len(lag(1, 1, pad=""))))
        self.assertEqual(len(exact), server.LAG_REPORT_MAX_CHARS)
        self.assertEqual(server.parse_lag_report(exact), server.LagReport(1.0, 1.0, 0))

    def test_what_listener_js_sends_fits(self) -> None:
        # The largest report the page can send (behind and queued up to an hour, a big drop count).
        biggest = json.dumps({"type": "lag", "behind_s": 3599.9, "queued_s": 3599.9, "dropped": 999999},
                             separators=(",", ":"))
        self.assertLess(len(biggest), server.LAG_REPORT_MAX_CHARS)


class RoomTestBase(BoundedAsyncTestCase):
    async def asyncSetUp(self) -> None:
        pin_server_settings(self, server)
        self.session = server.Session(id=ROOM)  # __post_init__ starts its processor tasks
        self.assertEqual(self.session.to_dict()["target_delay_s"], 18.0)

    async def asyncTearDown(self) -> None:
        proc = self.session.processor
        tasks = [t for t in (proc._worker_task, proc._delivery_task) if t is not None]
        tasks.extend(t for t in server._background_tasks if not t.done())
        proc.stop()
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    def lines(self, logs: Any) -> List[str]:
        return [r.getMessage() for r in logs.records if LAG_LINE in r.getMessage()]


class ListenerLagLogTest(RoomTestBase):
    def record(self, listener: int, at: float, behind: float, queued: float, dropped: int = 0) -> None:
        server.record_listener_lag(self.session, listener, server.LagReport(behind, queued, dropped), at)

    async def test_one_line_a_minute_with_the_median_and_maximum_across_listeners(self) -> None:
        with self.assertLogs(server.logger, level="INFO") as logs:
            server.logger.info("start")
            self.record(1, 0.0, behind=2.0, queued=10.0)    # the first report: the minute starts
            self.record(2, 10.0, behind=6.0, queued=14.0, dropped=1)
            self.record(3, 20.0, behind=1.0, queued=8.0)
            self.record(1, 30.0, behind=3.0, queued=12.0)   # listener 1's latest replaces its first
            self.assertEqual(self.lines(logs), [], "no line before a minute has passed")
            self.record(2, 60.0, behind=5.0, queued=13.0, dropped=1)
        # Latest per listener: behind 3, 5, 1 (median 3, max 5; lag = D 18 s + behind); queued 12, 13, 8.
        self.assertEqual(self.lines(logs), [
            f"{LAG_LINE} {ROOM}: listeners=3 lag_s median=21.0 max=23.0 behind_slot_s median=3.0 max=5.0 "
            "queued_s median=12.0 max=13.0 dropped=1",
        ])

        with self.assertLogs(server.logger, level="INFO") as logs:
            server.logger.info("start")
            self.record(1, 90.0, behind=4.0, queued=9.0)
            # A quiet spell: listener 1's report is from over a minute ago, so the next line leaves it out.
            self.record(2, 200.0, behind=0.5, queued=2.0, dropped=1)
            self.record(3, 210.0, behind=9.0, queued=2.0)  # less than a minute after that line: none
        self.assertEqual(self.lines(logs), [
            f"{LAG_LINE} {ROOM}: listeners=1 lag_s median=18.5 max=18.5 behind_slot_s median=0.5 max=0.5 "
            "queued_s median=2.0 max=2.0 dropped=1",
        ])
        self.assertEqual(self.session.listener_lag.max_behind_s, 9.0, "the room's largest, for its usage line")
        self.assertLessEqual(len(self.session.listener_lag.latest), 1, "reports are let go once logged")

    async def test_the_usage_lines_carry_the_largest_lag(self) -> None:
        self.record(1, 0.0, behind=4.0, queued=1.0)
        self.session.token_usage.failed = 1  # something to log
        with self.assertLogs(server.logger, level="INFO") as logs:
            server.log_usage_since_last_line(self.session)
            self.record(1, 20.0, behind=1.5, queued=1.0)
            server.log_usage_since_last_line(self.session)  # nothing used since: no line
            self.session.token_usage.failed = 2
            server.log_usage_since_last_line(self.session)
            server.log_session_usage(self.session)
        usage = [r.getMessage() for r in logs.records if "Translation usage" in r.getMessage()]
        self.assertEqual([u.rsplit(" ", 1)[1] for u in usage],
                         ["max_listener_lag_s=22.0", "max_listener_lag_s=19.5", "max_listener_lag_s=22.0"])


class LagSocket(FakeSocket):
    """A listener socket driven through listener_websocket; records the server's plain-text replies."""

    async def send_text(self, data: str) -> None:
        self._record("text", {"text": data})

    def pongs(self) -> int:
        return sum(1 for f in self.frames if f["payload"] == {"text": "pong"})


class LagEndpointTest(RoomTestBase):
    async def asyncSetUp(self) -> None:
        await super().asyncSetUp()
        patcher = mock.patch.multiple(
            server,
            ALLOWED_ORIGINS=set(), TRUSTED_PROXY_HOPS=0, CLIENT_IP_HEADER="",
            sessions={ROOM: self.session},
            _listener_miss_limiter=server.RateLimiter(limit=10, window_seconds=60.0),
            _recent_listener_joins=server.RecentRoomJoins(),
            _listener_join_rate=server.ListenerJoinRate(per_minute=60),
            _ws_connections_by_ip=server.defaultdict(int),
            _listener_ws_connections_by_ip=server.defaultdict(int),
            LAG_REPORT_MIN_INTERVAL_S=0.3,
            LAG_LOG_INTERVAL_S=600.0,  # no lag line (it lets the logged reports go) unless a test wants one
        )
        patcher.start()
        self.addCleanup(patcher.stop)
        self.ws = LagSocket("phone")
        self.task = asyncio.create_task(server.listener_websocket(self.ws, ROOM))
        await wait_until(lambda: self.ws in self.session.listener_ws_set and self.ws.frames, what="joined")

    async def asyncTearDown(self) -> None:
        self.ws.incoming.put_nowait({"type": "websocket.disconnect", "code": 1001})
        await asyncio.wait_for(self.task, timeout=2.0)
        await super().asyncTearDown()

    async def send(self, *messages: Any) -> None:
        """Sends the messages, then a ping, and waits for its pong: the handler has read them all."""
        pongs = self.ws.pongs()
        for message in messages:
            if isinstance(message, bytes):
                self.ws.incoming.put_nowait({"type": "websocket.receive", "bytes": message})
            else:
                self.ws.incoming.put_nowait({"type": "websocket.receive", "text": message})
        self.ws.incoming.put_nowait({"type": "websocket.receive", "text": "ping"})
        await wait_until(lambda: self.ws.pongs() > pongs, what="pong")

    def reports(self) -> List[server.LagReport]:
        return [report for _at, report in self.session.listener_lag.latest.values()]

    async def test_reports_are_validated_capped_and_rate_limited(self) -> None:
        await self.send(lag(2.0, 9.0))
        self.assertEqual(self.reports(), [server.LagReport(2.0, 9.0, 0)])

        await self.send(lag(7.0, 9.0), lag(8.0, 9.0))
        self.assertEqual(self.reports(), [server.LagReport(2.0, 9.0, 0)], "sooner than the limit: ignored")

        await asyncio.sleep(0.35)
        await self.send(lag("x", 9.0), lag(3.0, 9.0))
        self.assertEqual(self.reports(), [server.LagReport(2.0, 9.0, 0)],
                         "a malformed message is ignored and uses up this socket's read")

        await asyncio.sleep(0.35)
        await self.send(lag(1, 1, pad="x" * 500), b"\x00binary", lag(4.0, 5.0, dropped=2))
        self.assertEqual(self.reports(), [server.LagReport(4.0, 5.0, 2)],
                         "too long or binary: ignored unread, without using up the read")
        self.assertFalse(self.task.done(), "the listener stays connected")
        self.assertEqual(self.ws.close_codes, [])

    async def test_the_room_logs_a_lag_line(self) -> None:
        with mock.patch.object(server, "LAG_LOG_INTERVAL_S", 0.5),                 self.assertLogs(server.logger, level="INFO") as logs:
            await self.send(lag(2.0, 9.0))
            await asyncio.sleep(0.55)
            await self.send(lag(4.5, 11.0, dropped=1))
        self.assertEqual(self.lines(logs), [
            f"{LAG_LINE} {ROOM}: listeners=1 lag_s median=22.5 max=22.5 behind_slot_s median=4.5 max=4.5 "
            "queued_s median=11.0 max=11.0 dropped=1",
        ])


if __name__ == "__main__":
    unittest.main()
