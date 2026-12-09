"""Auto-pause, the broadcast cap and rooms whose host is gone (review fix 23, owner decision C2).

"After 15 minutes with no recognised speech, the room auto-pauses: the server stops forwarding audio and
closes speech recognition, and the host gets a Resume button. Any broadcast ends after 6 hours." And a
room with listeners but no host for SESSION_IDLE_TTL_SECONDS ends (a room with one idle phone in it used
to live forever). Drives host_broadcast_ws and listener_websocket with fake sockets, a fake
speech-recognition stream and a fake clock (server._broadcast_now; the sweeper's `now`). No network,
no API keys.

- Silence pauses after AUTO_PAUSE_SILENCE_S: the stream is closed, audio is dropped, the host gets
  auto_paused, listeners "Host paused — waiting"; pings are still answered. Recognised speech restarts
  the count; fillers, punctuation and interim results don't.
- Resume opens a new stream with the same settings (or reports stt_unavailable and stays paused).
- A reconnect or a takeover while paused stays paused and opens no stream.
- MAX_BROADCAST_S counts from the Start, through reconnects and takeovers (paused or not): the host gets
  broadcast_ended and close 4410, listeners an "ended" status; a reconnect after it is refused the same
  way; a new Start begins a new broadcast.
- A room with listeners and no host for the TTL ends: listeners are closed with 4410 while their
  handlers run, and the room is discarded once; a host back within the TTL keeps it.

Run: python tests/test_broadcast_limits.py   (or python -m unittest discover -s tests)
"""

from __future__ import annotations

import asyncio
import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any, List, Optional
from unittest import mock

TESTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TESTS_DIR.parent
for _p in (str(REPO_ROOT), str(TESTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import server  # noqa: E402
import test_host_takeover as takeover  # noqa: E402  (module import: its tests aren't collected here)
from _bounded import BoundedAsyncTestCase, wait_until  # noqa: E402
from test_security_limiters import Phone  # noqa: E402

ROOM = takeover.ROOM
SPEECH = "Bugün size imanın insan hayatındaki yerinden bahsedeceğim."
PAUSE_S = 900
CAP_S = 21600
TICKS = 0.03  # a few of the watcher's ticks (BROADCAST_LIMITS_TICK_S is 0.005 here)


class RecordingSTT(takeover.FakeSTT):
    """A stream that records its start options; `fail` makes its handshake fail."""

    def __init__(self, fail: bool = False) -> None:
        super().__init__()
        self.fail = fail
        self.options: Any = None
        self.addons: Any = None

    async def start(self, options: Any, addons: Any = None) -> bool:
        self.options, self.addons = options, addons
        return not self.fail

    async def emit(self, text: str, *, final: bool = True) -> None:
        alt = SimpleNamespace(transcript=text, words=[])
        result = SimpleNamespace(channel=SimpleNamespace(alternatives=[alt]), is_final=final, start=0.0, duration=2.0)
        await self.handlers[server.LiveTranscriptionEvents.Transcript](self, result)


class BroadcastLimitsTestBase(takeover.HostTakeoverTestBase):
    async def asyncSetUp(self) -> None:
        await super().asyncSetUp()
        self.clock_s = 50_000.0
        self.stt_calls: List[tuple] = []  # make_stt's (args, kwargs), one per stream
        self.fail_next_stt = False
        patcher = mock.patch.multiple(
            server,
            _broadcast_now=lambda: self.clock_s,
            BROADCAST_LIMITS_TICK_S=0.005,
            AUTO_PAUSE_SILENCE_S=PAUSE_S,
            MAX_BROADCAST_S=CAP_S,
        )
        patcher.start()
        self.addCleanup(patcher.stop)

    def fake_make_stt(self, *args: Any, **kwargs: Any) -> RecordingSTT:
        stt = RecordingSTT(fail=self.fail_next_stt)
        self.fail_next_stt = False
        self.stt_calls.append((args, kwargs))
        self.stts.append(stt)
        return stt

    def start_config(self, *, reconnect: Optional[bool] = None) -> dict:
        cfg = self.config()
        if reconnect is not None:
            cfg["reconnect"] = reconnect
        return cfg

    async def advance(self, seconds: float) -> None:
        """Move the broadcast clock, then let the host connection's watcher look at it."""
        self.clock_s += seconds
        await asyncio.sleep(TICKS)

    @staticmethod
    def send_text(ws: takeover.FakeHostSocket, data: dict) -> None:
        ws.incoming.put_nowait({"type": "websocket.receive", "text": json.dumps(data)})

    @staticmethod
    def send_audio(ws: takeover.FakeHostSocket, data: bytes) -> None:
        ws.incoming.put_nowait({"type": "websocket.receive", "bytes": data})

    async def pause(self, ws: takeover.FakeHostSocket) -> None:
        await self.advance(PAUSE_S)
        await wait_until(lambda: ws.messages("auto_paused"), what="auto_paused")

    async def resume(self, ws: takeover.FakeHostSocket) -> None:
        self.send_text(ws, {"type": "resume"})
        await wait_until(lambda: ws.messages("resumed") or ws.messages("error"), what="the answer to resume")

    def listener_statuses(self) -> List[dict]:
        return [p for p in self.listener.payloads if p.get("type") == "status"]


# ---------------------------------------------------------------------------------------------
# What counts as speech
# ---------------------------------------------------------------------------------------------


class RecognisedSpeechTest(unittest.TestCase):
    def test_speech_counts_fillers_and_noise_do_not(self) -> None:
        for text in (SPEECH, "Evet.", "tamam", "OK", "東京", "ee, bugün", "All right."):
            with self.subTest(text=text):
                self.assertTrue(server.is_recognised_speech(text))
        for text in ("", "   ", "...", "ıı", "ıı ee", "Hmm.", "hmm, ee...", "Eee ııı", "Hmmm, ummm.", "-"):
            with self.subTest(text=text):
                self.assertFalse(server.is_recognised_speech(text))

    def test_duration_text_matches_the_host_page(self) -> None:
        # host-page.js formatDuration says the same (the pause banner, the cap message).
        self.assertEqual(server._duration_text(900), "15 minutes")
        self.assertEqual(server._duration_text(21600), "6 hours")
        self.assertEqual(server._duration_text(3600), "1 hour")
        self.assertEqual(server._duration_text(20), "20 seconds")
        self.assertEqual(server._duration_text(90), "90 seconds")

    def test_defaults_and_close_code(self) -> None:
        self.assertEqual(server.BROADCAST_ENDED_CLOSE_CODE, 4410)  # host-page.js and listener.js: final
        self.assertEqual(server.auto_paused_message()["type"], "auto_paused")


# ---------------------------------------------------------------------------------------------
# Auto-pause
# ---------------------------------------------------------------------------------------------


class AutoPauseTest(BroadcastLimitsTestBase):
    async def test_silence_pauses_after_the_limit(self) -> None:
        a = takeover.FakeHostSocket("A", self.start_config())
        await self.connect_live(a)
        self.assertEqual(a.messages("ready")[0]["paused"], False)
        await self.advance(PAUSE_S - 1)
        self.assertEqual(a.messages("auto_paused"), [], "not before the limit")
        self.assertFalse(self.session.auto_paused)

        with self.assertLogs("realtime_translator", level="INFO") as logs:
            await self.pause(a)
            await wait_until(lambda: self.stts[0].finished, what="the stream closed")
        self.assertTrue(any(f"Room {ROOM} auto-paused after {PAUSE_S} s" in line for line in logs.output), logs.output)
        self.assertEqual(a.messages("auto_paused"), [{"type": "auto_paused", "reason": "no_speech", "after_s": PAUSE_S}])
        self.assertTrue(self.session.auto_paused)
        self.assertFalse(self.session.is_live)
        self.assertIs(self.session.host_ws, a, "the host stays connected")
        await self.settle()
        self.assertEqual(self.listener_statuses()[-1], {"type": "status", "is_live": False, "message": "Host paused — waiting"})

        # No speech-recognition error for the stream the pause closed, and pings are still answered.
        await self.stts[0].handlers[server.LiveTranscriptionEvents.Close](self.stts[0])
        self.send_text(a, {"type": "ping"})
        await wait_until(lambda: a.messages("pong"), what="pong while paused")
        self.assertEqual(a.messages("error"), [])
        await self.advance(10 * PAUSE_S)
        self.assertEqual(len(a.messages("auto_paused")), 1, "paused once")

    async def test_no_audio_is_forwarded_while_paused(self) -> None:
        a = takeover.FakeHostSocket("A", self.start_config())
        await self.connect_live(a)
        self.send_audio(a, b"webm-header")
        await wait_until(lambda: self.stts[0].audio, what="audio before the pause")
        await self.pause(a)
        for i in range(5):
            self.send_audio(a, b"audio-%d" % i)
        self.send_text(a, {"type": "ping"})
        await wait_until(lambda: a.messages("pong"), what="the frames before the ping were handled")
        self.assertEqual(self.stts[0].audio, [b"webm-header"])
        self.assertEqual(len(self.stts), 1, "no new stream until Resume")

    async def test_recognised_speech_restarts_the_count(self) -> None:
        a = takeover.FakeHostSocket("A", self.start_config())
        await self.connect_live(a)
        await self.advance(800)
        await self.stts[0].emit(SPEECH)
        await self.advance(800)  # 1600 s since the Start, 800 since the speech
        self.assertEqual(a.messages("auto_paused"), [])
        await self.advance(100)
        await wait_until(lambda: a.messages("auto_paused"), what="auto_paused 900 s after the speech")

    async def test_fillers_noise_and_interim_results_do_not(self) -> None:
        a = takeover.FakeHostSocket("A", self.start_config())
        await self.connect_live(a)
        await self.advance(800)
        for text in ("ıı ee", "...", "Hmm."):
            await self.stts[0].emit(text)
        await self.stts[0].emit(SPEECH, final=False)  # an interim result: its final hasn't come
        await self.advance(100)
        await wait_until(lambda: a.messages("auto_paused"), what="auto_paused despite the noise")


# ---------------------------------------------------------------------------------------------
# Resume
# ---------------------------------------------------------------------------------------------


class ResumeTest(BroadcastLimitsTestBase):
    async def test_resume_reopens_speech_recognition_with_the_same_settings(self) -> None:
        a = takeover.FakeHostSocket("A", {**self.start_config(), "stt_keywords": ["iman"], "context": "Bir ders."})
        await self.connect_live(a)
        await self.pause(a)
        await wait_until(lambda: self.stts[0].finished, what="the paused stream closed")

        with self.assertLogs("realtime_translator", level="INFO") as logs:
            await self.resume(a)
        self.assertTrue(any(f"Room {ROOM} resumed by the host" in line for line in logs.output), logs.output)
        self.assertEqual(a.messages("resumed"), [{"type": "resumed"}])
        self.assertEqual(len(self.stts), 2)
        self.assertEqual(self.stt_calls[1], self.stt_calls[0], "make_stt: the same settings")
        self.assertEqual(self.stts[1].options, self.stts[0].options, "the same start options")
        self.assertEqual(self.stts[1].addons, self.stts[0].addons, "the same keyterms")
        self.assertFalse(self.session.auto_paused)
        self.assertTrue(self.session.is_live)
        await self.settle()
        self.assertEqual(self.listener_statuses()[-1], {"type": "status", "is_live": True})

        self.send_audio(a, b"new-webm-header")
        await wait_until(lambda: self.stts[1].audio, what="audio on the new stream")
        self.assertEqual(self.stts[1].audio, [b"new-webm-header"])
        self.assertEqual(self.stts[0].audio, [])

        # The count starts again at the Resume; the new stream closes at the next pause.
        await self.advance(PAUSE_S - 1)
        self.assertEqual(len(a.messages("auto_paused")), 1)
        await self.advance(1)
        await wait_until(lambda: len(a.messages("auto_paused")) == 2, what="the second pause")
        await wait_until(lambda: self.stts[1].finished, what="the resumed stream closed")

    async def test_the_first_chunk_after_resume_continues_nothing(self) -> None:
        a = takeover.FakeHostSocket("A", self.start_config())
        await self.connect_live(a)
        proc = self.session.processor
        proc._open_speaker = 0  # a sentence was left open before the silence
        seq_before = proc._item_seq
        await self.pause(a)
        await self.resume(a)
        self.assertIsNone(proc._open_speaker, "no continuation across the pause")
        self.assertEqual(proc._item_seq, seq_before + 1, "a seq skipped: listener.js waits for the item's slot")

    async def test_a_failed_reopen_reports_stt_unavailable_and_stays_paused(self) -> None:
        a = takeover.FakeHostSocket("A", self.start_config())
        await self.connect_live(a)
        await self.pause(a)
        self.fail_next_stt = True
        await self.resume(a)
        errors = a.messages("error")
        self.assertEqual([e["code"] for e in errors], ["stt_unavailable"])
        self.assertTrue(errors[0]["message"])
        self.assertEqual(a.messages("resumed"), [])
        self.assertTrue(self.session.auto_paused)
        await wait_until(lambda: self.stts[1].finished, what="the failed stream closed")
        self.send_audio(a, b"audio")
        self.send_text(a, {"type": "ping"})
        await wait_until(lambda: a.messages("pong"), what="pong")
        self.assertEqual(self.stts[1].audio, [], "still paused: no audio forwarded")

        # Resume again once the key works.
        a.frames.clear()
        await self.resume(a)
        self.assertEqual(a.messages("resumed"), [{"type": "resumed"}])
        self.assertEqual(len(self.stts), 3)
        self.assertFalse(self.session.auto_paused)

    async def test_resume_when_not_paused_changes_nothing(self) -> None:
        a = takeover.FakeHostSocket("A", self.start_config())
        await self.connect_live(a)
        self.send_text(a, {"type": "resume"})
        self.send_text(a, {"type": "ping"})
        await wait_until(lambda: a.messages("pong"), what="pong")
        self.assertEqual(a.messages("resumed"), [])
        self.assertEqual(len(self.stts), 1)


# ---------------------------------------------------------------------------------------------
# Reconnects and takeovers while paused
# ---------------------------------------------------------------------------------------------


class PausedReconnectTest(BroadcastLimitsTestBase):
    async def test_a_reconnect_while_paused_stays_paused(self) -> None:
        a = takeover.FakeHostSocket("A", self.start_config())
        a_task = await self.connect_live(a)
        await self.pause(a)
        await self.end(a, a_task)
        self.assertTrue(self.session.auto_paused)

        b = takeover.FakeHostSocket("B", self.start_config(reconnect=True))  # host-page.js: automatic reconnect
        await self.connect_live(b)
        self.assertEqual(b.messages("ready")[0]["paused"], True)
        self.assertEqual(b.types()[:2], ["ready", "auto_paused"])
        self.assertEqual(len(self.stts), 1, "no speech-recognition stream for a paused room")
        self.assertFalse(self.session.is_live)
        await self.settle()
        self.assertEqual(self.listener_statuses()[-1]["message"], "Host paused — waiting")

        self.send_audio(b, b"audio")
        await self.advance(PAUSE_S)
        self.assertEqual(len(b.messages("auto_paused")), 1, "not paused twice")
        await self.resume(b)
        self.assertEqual(b.messages("resumed"), [{"type": "resumed"}])
        self.assertEqual(len(self.stts), 2)
        self.send_audio(b, b"webm-header")
        await wait_until(lambda: self.stts[1].audio, what="audio after Resume")
        self.assertEqual(self.stts[1].audio, [b"webm-header"], "the audio sent while paused was dropped")

    async def test_a_takeover_while_paused_stays_paused(self) -> None:
        a = takeover.FakeHostSocket("A", self.start_config())
        a_task = await self.connect_live(a)
        await self.pause(a)
        b = takeover.FakeHostSocket("B", self.start_config())  # another tab's Start, A still connected
        await self.connect_live(b)
        await asyncio.wait_for(a_task, timeout=2.0)
        self.assertEqual(a.close_codes, [server.HOST_TAKEOVER_CLOSE_CODE])
        self.assertEqual(b.messages("ready")[0]["paused"], True)
        self.assertEqual(len(self.stts), 1)
        self.assertTrue(self.session.auto_paused)

    async def test_a_new_start_after_stop_begins_a_new_broadcast(self) -> None:
        a = takeover.FakeHostSocket("A", self.start_config())
        a_task = await self.connect_live(a)
        await self.pause(a)
        await self.end(a, a_task)  # Stop
        await self.advance(60)
        b = takeover.FakeHostSocket("B", self.start_config(reconnect=False))  # Start
        await self.connect_live(b)
        self.assertEqual(b.messages("ready")[0]["paused"], False)
        self.assertEqual(b.messages("auto_paused"), [])
        self.assertEqual(len(self.stts), 2, "a new stream")
        self.assertFalse(self.session.auto_paused)
        self.assertEqual(self.session.broadcast_started_at, self.clock_s)
        self.assertTrue(self.session.is_live)
        await self.advance(PAUSE_S - 1)
        self.assertEqual(b.messages("auto_paused"), [], "the silence count starts at the new Start")


# ---------------------------------------------------------------------------------------------
# The broadcast cap
# ---------------------------------------------------------------------------------------------


class BroadcastCapTest(BroadcastLimitsTestBase):
    async def keep_talking(self, ws_stt: RecordingSTT, seconds: float) -> None:
        """Speech every 10 minutes, so only the cap can end it."""
        while seconds > 0:
            step = min(600, seconds)
            await self.advance(step)
            seconds -= step
            await ws_stt.emit(SPEECH)

    async def test_the_cap_ends_the_broadcast_through_reconnects_and_takeovers(self) -> None:
        a = takeover.FakeHostSocket("A", self.start_config())
        a_task = await self.connect_live(a)
        started = self.session.broadcast_started_at
        await self.keep_talking(self.stts[0], 7000)
        await self.end(a, a_task)  # the connection dropped...

        b = takeover.FakeHostSocket("B", self.start_config(reconnect=True))  # ...and the page reconnected
        b_task = await self.connect_live(b)
        self.assertEqual(self.session.broadcast_started_at, started, "a reconnect keeps the Start")
        await self.keep_talking(self.stts[1], 7000)

        c = takeover.FakeHostSocket("C", self.start_config())  # another tab takes it over
        c_task = await self.connect_live(c)
        await asyncio.wait_for(b_task, timeout=2.0)
        self.assertEqual(self.session.broadcast_started_at, started, "a takeover keeps the Start")
        await self.keep_talking(self.stts[2], CAP_S - 14000 - 1)
        self.assertEqual(c.messages("broadcast_ended"), [], "not before the cap")
        await self.settle()
        before = len(self.listener_statuses())

        with self.assertLogs("realtime_translator", level="INFO") as logs:
            await self.advance(1)
            await wait_until(lambda: c.messages("broadcast_ended"), what="broadcast_ended")
            await asyncio.wait_for(c_task, timeout=2.0)
        self.assertTrue(any(f"Room {ROOM}'s broadcast ended at its {CAP_S} s limit" in line for line in logs.output))
        ended = c.messages("broadcast_ended")[0]
        self.assertEqual((ended["reason"], ended["after_s"]), ("max_duration", CAP_S))
        self.assertIn("6 hours", ended["message"])
        self.assertEqual(c.close_codes, [server.BROADCAST_ENDED_CLOSE_CODE])
        await wait_until(lambda: all(s.finished for s in self.stts), what="every stream closed")
        self.assertTrue(self.session.broadcast_ended)
        self.assertIsNone(self.session.host_ws)
        self.assertFalse(self.session.is_live)
        self.assertIs(server.sessions.get(ROOM), self.session, "the room itself stays (normal lifecycle)")
        await self.settle()
        self.assertEqual(self.listener_statuses()[before:], [server.BROADCAST_ENDED_LISTENER_STATUS],
                         "listeners are told it ended, and nothing after (no 'paused')")

        # The page missed it and reconnects by itself: refused the same way, no stream opened.
        d = takeover.FakeHostSocket("D", self.start_config(reconnect=True))
        await asyncio.wait_for(self.connect(d), timeout=2.0)
        self.assertEqual(d.types(), ["broadcast_ended"])
        self.assertEqual(d.close_codes, [server.BROADCAST_ENDED_CLOSE_CODE])
        self.assertEqual(len(self.stts), 3)

        # A listener joining now is told it ended.
        phone = Phone(takeover.IP)
        phone_task = asyncio.create_task(server.listener_websocket(phone, ROOM))
        self.handlers.append(phone_task)
        await wait_until(lambda: server.BROADCAST_ENDED_LISTENER_STATUS in phone.sent, what="ended status")

        # Start begins a new broadcast.
        e = takeover.FakeHostSocket("E", self.start_config())
        await self.connect_live(e)
        self.assertFalse(self.session.broadcast_ended)
        self.assertEqual(self.session.broadcast_started_at, self.clock_s)
        self.assertTrue(self.session.is_live)
        self.assertEqual(len(self.stts), 4)
        await self.settle()
        self.assertEqual(self.listener_statuses()[-1], {"type": "status", "is_live": True})
        phone._gone.set()

    async def test_the_cap_ends_a_paused_broadcast_too(self) -> None:
        a = takeover.FakeHostSocket("A", self.start_config())
        a_task = await self.connect_live(a)
        await self.pause(a)
        await self.advance(CAP_S - PAUSE_S)
        await wait_until(lambda: a.messages("broadcast_ended"), what="broadcast_ended while paused")
        await asyncio.wait_for(a_task, timeout=2.0)
        self.assertEqual(a.close_codes, [server.BROADCAST_ENDED_CLOSE_CODE])
        self.assertTrue(self.session.broadcast_ended)
        self.assertFalse(self.session.auto_paused)
        self.assertEqual(len(self.stts), 1)


# ---------------------------------------------------------------------------------------------
# A room whose host is gone (fix 17's finding)
# ---------------------------------------------------------------------------------------------


class HostGoneRoomTest(BroadcastLimitsTestBase):
    async def asyncSetUp(self) -> None:
        await super().asyncSetUp()
        self.session.listener_ws_set.discard(self.listener)  # real listener handlers here
        self.phones: List[Phone] = []

    async def join(self) -> Phone:
        phone = Phone(takeover.IP)
        task = asyncio.create_task(server.listener_websocket(phone, ROOM))
        self.handlers.append(task)
        await asyncio.wait_for(phone.decided.wait(), timeout=2.0)
        self.phones.append(phone)
        return phone

    async def host_leaves(self) -> None:
        a = takeover.FakeHostSocket("A", self.start_config())
        a_task = await self.connect_live(a)
        await self.end(a, a_task)
        self.assertIsNone(self.session.host_ws)

    async def test_listeners_are_told_and_the_room_ends_once(self) -> None:
        await self.host_leaves()
        p1, p2 = await self.join(), await self.join()
        deadline = self.session.reserved_until
        self.assertEqual(await server._cleanup_expired_sessions(now=deadline - 1), 0, "not before the TTL")
        self.assertIs(server.sessions.get(ROOM), self.session)

        with mock.patch.object(server, "discard_session_if_idle", wraps=server.discard_session_if_idle) as discard, \
                self.assertLogs("realtime_translator", level="INFO") as logs:
            self.assertEqual(await server._cleanup_expired_sessions(now=deadline + 1), 1)
            await wait_until(lambda: p1.close_code and p2.close_code, what="both listeners closed")
            # Their handlers saw the close (sent while they ran) and ended.
            await asyncio.wait_for(asyncio.gather(*self.handlers[-2:]), timeout=2.0)
        self.assertEqual((p1.close_code, p2.close_code), (4410, 4410))
        self.assertNotIn(ROOM, server.sessions)
        self.assertEqual(self.session.listener_ws_set, set())
        self.assertEqual([c.kwargs.get("force") for c in discard.call_args_list if c.args[0] is self.session], [True],
                         "discarded once, by the sweep; the listeners' handlers leave it alone")
        self.assertTrue(any(f"Room {ROOM} ended: no host for" in line and "2 listener(s)" in line for line in logs.output),
                        logs.output)

    async def test_a_host_back_within_the_ttl_keeps_the_room(self) -> None:
        await self.host_leaves()
        phone = await self.join()
        first_deadline = self.session.reserved_until
        b = takeover.FakeHostSocket("B", self.start_config(reconnect=True))
        b_task = await self.connect_live(b)
        self.assertEqual(await server._cleanup_expired_sessions(now=first_deadline + 1), 0, "the host is back")
        self.assertIsNone(phone.close_code)

        await self.end(b, b_task)  # gone again: a new TTL from now
        self.assertGreaterEqual(self.session.reserved_until, first_deadline)
        self.assertEqual(await server._cleanup_expired_sessions(now=self.session.reserved_until - 1), 0)
        self.assertIsNone(phone.close_code)
        self.assertEqual(await server._cleanup_expired_sessions(now=self.session.reserved_until + 1), 1)
        await wait_until(lambda: phone.close_code == 4410, what="the listener closed with 4410")

    async def test_a_host_connecting_is_never_cut_off(self) -> None:
        await self.host_leaves()
        await self.join()
        async with self.session.connect_lock:  # a host connection in its speech-recognition handshake
            self.assertEqual(await server._cleanup_expired_sessions(now=self.session.reserved_until + 1), 0)
        self.assertIs(server.sessions.get(ROOM), self.session)


if __name__ == "__main__":
    unittest.main()
