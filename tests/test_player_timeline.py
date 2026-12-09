"""The listener's player timeline (review round 7 T1-T3 and the sentence-end breath; review fix 21).

PlayerTimelineTest (Node) runs tests/listener_reconnect_harness.js scenarios with the real listener page
and the real AdaptiveAudioPlayer (static/js/audio-utils.js) on a fake clock, with fake audio
(tests/player_env.js):
- T1: a piece that ends mid-sentence, with its continuation not here yet, is end-aligned (starts
  late by what its voice is shorter than its speech); never a late piece, nor one whose length is unknown;
- T2: the player plays a piece right after the one before only if its seq is the next number and the
  one before left its sentence open; a new socket (a reconnect keeps the player) breaks that chain;
- T3: a captions-only item takes its place in the queue as a silent item, shown at its slot, in order;
  in captions-only mode captions still show as they arrive;
- a 250 ms breath at sentence ends when behind, never inside a sentence.

ItemSeqTest and ItemSeqTakeoverTest check the server's seq: on every item sent to listeners (audio and
captions-only), one more each time, a number skipped for a chunk listeners never get (dropped
untranslated, a lone filler, an empty reply, no listener) and for the first item of another host
connection, none for a chunk carried into the next after a transient failure, and still increasing
across a takeover and a reconnect.

Run: python tests/test_player_timeline.py   (or python -m unittest discover -s tests)
"""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
import time
import unittest
from pathlib import Path
from typing import Any, Dict, List, Optional
from unittest import mock

TESTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TESTS_DIR.parent
for _p in (str(REPO_ROOT), str(TESTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import providers  # noqa: E402
import server  # noqa: E402
from _bounded import BoundedAsyncTestCase, wait_until  # noqa: E402
from _fakes import FAKE_AUDIO, FakeSocket  # noqa: E402
from _node import NODE, needs_node  # noqa: E402
from _pinned_env import pin_server_settings  # noqa: E402
from test_host_takeover import FakeHostSocket, HostTakeoverTestBase  # noqa: E402

HARNESS = TESTS_DIR / "listener_reconnect_harness.js"
LISTENER_JS = REPO_ROOT / "static" / "js" / "listener.js"


@needs_node("player timeline checks")
class PlayerTimelineTest(unittest.TestCase):
    def run_scenario(self, name: str) -> None:
        proc = subprocess.run(
            [NODE, str(HARNESS), str(LISTENER_JS), name],
            capture_output=True, text=True, encoding="utf-8", check=False, timeout=60,
        )
        self.assertEqual(proc.returncode, 0, f"harness exited {proc.returncode}: {proc.stderr}")
        result = json.loads(proc.stdout)
        self.assertEqual(result["failures"], [], f"scenario {name}:\n" + "\n".join(result["failures"]))

    def test_end_align_a_piece_whose_continuation_is_not_here(self) -> None:
        self.run_scenario("end_align_mid_sentence_piece")

    def test_no_end_align_when_the_continuation_is_queued(self) -> None:
        self.run_scenario("end_align_skipped_when_the_continuation_is_queued")

    def test_end_align_never_delays_a_late_piece(self) -> None:
        self.run_scenario("end_align_never_delays_a_late_piece")

    def test_a_missing_continuation_makes_the_next_sentence_wait_for_its_slot(self) -> None:
        self.run_scenario("seq_missing_continuation_waits_for_its_slot")

    def test_a_reconnect_clears_the_no_wait_state(self) -> None:
        self.run_scenario("new_socket_breaks_continuity")
        self.run_scenario("reconnect_clears_the_no_wait_state")

    def test_a_captions_only_item_shows_at_its_slot_in_order(self) -> None:
        self.run_scenario("captions_only_item_shows_at_its_slot")
        self.run_scenario("captions_only_continuation_follows_its_sentence")

    def test_captions_only_mode_still_shows_captions_at_once(self) -> None:
        self.run_scenario("captions_only_mode_shows_captions_at_once")

    def test_a_breath_at_sentence_ends_only(self) -> None:
        self.run_scenario("breath_at_sentence_ends_only")


class ScriptedTranslation:
    """server.translate_text: "EN: <source>", or as planned for a source: "fatal" (the key was refused),
    "transient" (no answer this time) or "empty" (nothing to say)."""

    def __init__(self) -> None:
        self.plan: Dict[str, str] = {}

    async def __call__(self, text: str, session: Any, history: Optional[list] = None,
                       ends_sentence: Optional[bool] = None, continues: Optional[bool] = None) -> Optional[str]:
        action = self.plan.get(text)
        if action == "fatal":
            raise providers.ProviderFailure("openai", "auth")
        if action == "transient":
            return None
        if action == "empty":
            return ""
        session.translation_context.append((text, f"EN: {text}"))
        return f"EN: {text}"


class ScriptedVoice:
    """server.generate_speech: FAKE_AUDIO, or None (the voice failed: the item goes out captions-only)
    for a translation listed in `fail`."""

    def __init__(self) -> None:
        self.fail: set = set()

    async def __call__(self, text: str, session: Any, speaker_id: int = 0, *,
                       previous_text: Optional[str] = None, ends_sentence: bool = True) -> Optional[bytes]:
        return None if text in self.fail else FAKE_AUDIO


class ItemSeqTest(BoundedAsyncTestCase):
    async def asyncSetUp(self) -> None:
        pin_server_settings(self, server)
        self.translation = ScriptedTranslation()
        self.voice = ScriptedVoice()
        patcher = mock.patch.multiple(server, translate_text=self.translation, generate_speech=self.voice)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.session = server.Session(id="975310")
        self.processor = self.session.processor
        self.host = FakeSocket("host")
        self.listener = FakeSocket("listener")
        self.session.host_ws = self.host
        self.session.listener_ws_set.add(self.listener)

    async def asyncTearDown(self) -> None:
        proc = self.processor
        tasks = [t for t in (proc._worker_task, proc._delivery_task) if t is not None]
        tasks.extend(proc._in_flight_tts)
        proc.stop()
        await asyncio.gather(*tasks, return_exceptions=True)

    async def send(self, *sources: str, ends_sentence: bool = True, host_conn_id: int = 0) -> None:
        for src in sources:
            await self.processor.enqueue(src, 0, source_span_s=2.0, ends_sentence=ends_sentence,
                                         src_start_s=0.0, src_end_s=2.0, spoken_at=time.monotonic(),
                                         host_conn_id=host_conn_id)

    def items(self) -> List[Dict[str, Any]]:
        return [f["payload"] for f in self.listener.frames if f["payload"].get("type") == "audio"]

    async def settle(self, count: int) -> List[Dict[str, Any]]:
        await asyncio.wait_for(self.processor.queue.join(), timeout=3.0)
        await wait_until(lambda: len(self.items()) >= count, what=f"{count} listener items")
        await asyncio.wait_for(self.processor._delivery_queue.join(), timeout=3.0)
        return self.items()

    async def test_every_item_audio_and_captions_only_has_the_next_number(self) -> None:
        self.voice.fail.add("EN: İkinci cümle burada.")
        await self.send("Birinci cümle burada.", "İkinci cümle burada.", "Üçüncü cümle burada.")
        items = await self.settle(3)
        kinds = [f["kind"] for f in self.listener.frames if f["payload"].get("type") == "audio"]
        self.assertEqual(kinds, ["bytes", "text", "bytes"], "the second goes out captions-only")
        self.assertIsNone(items[1].get("data"))
        self.assertEqual([i["seq"] for i in items], [1, 2, 3])

    async def test_a_split_chunk_gets_a_number_per_item(self) -> None:
        await self.send("Bu birinci cümle yedi kelimeden daha uzun olmalı. "
                        "Bu ikinci cümle de yedi kelimeden daha uzun olmalı.", "Sonraki cümle burada.")
        items = await self.settle(3)
        self.assertEqual([i["seq"] for i in items], [1, 2, 3])

    async def test_a_split_chunks_items_are_copies_of_the_chunk(self) -> None:
        # Fix 24: each part was built field by field and left host_conn_id at 0; now only its text and
        # timing differ from the chunk's.
        delivered: List[server.ProcessingTask] = []
        deliver = self.processor._deliver_audio

        async def record(task: server.ProcessingTask, *args: Any) -> None:
            delivered.append(task)
            await deliver(task, *args)

        self.processor._deliver_audio = record
        source = ("Bu birinci cümle yedi kelimeden daha uzun olmalı. "
                  "Bu ikinci cümle de yedi kelimeden daha uzun olmalı.")
        await self.processor.enqueue(source, 2, source_span_s=4.0, ends_sentence=False, src_start_s=1.0,
                                     src_end_s=5.0, speaker_gap_s=0.7, spoken_at=time.monotonic(), host_conn_id=7)
        await self.settle(2)
        self.assertEqual(len(delivered), 2)
        self.assertEqual([t.host_conn_id for t in delivered], [7, 7])
        self.assertEqual([(t.session_id, t.speaker_id, t.merged) for t in delivered], [("975310", 2, False)] * 2)
        self.assertEqual([t.text for t in delivered], [source, ""], "the source goes with the first part")
        self.assertEqual([t.ends_sentence for t in delivered], [True, False], "the last part ends as the chunk did")
        self.assertEqual([t.speaker_gap_s for t in delivered], [0.7, 0.0])
        self.assertEqual((delivered[0].src_start_s, delivered[-1].src_end_s), (1.0, 5.0))
        self.assertEqual([t.seq for t in delivered], [1, 2])

    async def test_a_number_is_skipped_where_listeners_miss_speech(self) -> None:
        self.translation.plan["Anahtar reddedilen parça burada."] = "fatal"
        with self.assertLogs(server.logger, level="INFO"):
            await self.send("Birinci cümle burada.", "Anahtar reddedilen parça burada.", "Üçüncü cümle burada.")
            items = await self.settle(2)
        self.assertEqual([i["seq"] for i in items], [1, 3], "the dropped chunk's number is skipped")

    async def test_a_filler_or_an_empty_reply_skips_a_number(self) -> None:
        # Either may have ended the sentence the first piece left open: the next item must not play as
        # its continuation (a new sentence would start early).
        self.translation.plan["ııı hmm."] = "empty"
        await self.send("Birinci parça burada", ends_sentence=False)
        await self.send("ee", "ııı hmm.")
        await self.send("Yeni cümle burada.")
        items = await self.settle(2)
        self.assertEqual([i["original"] for i in items], ["Birinci parça burada", "Yeni cümle burada."])
        self.assertEqual([i["seq"] for i in items], [1, 4])

    async def test_a_carried_chunk_skips_no_number(self) -> None:
        # A transient failure: the chunk is carried into the next one and sent with it; nothing is missed.
        self.translation.plan["Taşınan parça"] = "transient"
        await self.send("Birinci cümle burada.")
        await self.send("Taşınan parça", ends_sentence=False)
        await self.send("ve son parça.")
        items = await self.settle(2)
        self.assertEqual([i["original"] for i in items], ["Birinci cümle burada.", "Taşınan parça ve son parça."])
        self.assertEqual([i["seq"] for i in items], [1, 2])

    async def test_another_host_connection_skips_a_number(self) -> None:
        await self.send("Birinci cümle burada.", host_conn_id=1)
        await self.send("İkinci cümle burada.", host_conn_id=1)
        await self.send("Yeni bağlantının cümlesi.", host_conn_id=2)
        items = await self.settle(3)
        self.assertEqual([i["seq"] for i in items], [1, 2, 4])

    async def test_no_listener_skips_a_number(self) -> None:
        await self.send("Birinci cümle burada.")
        await self.settle(1)
        self.session.listener_ws_set.discard(self.listener)
        await self.send("Kimsenin duymadığı cümle.")
        await asyncio.wait_for(self.processor.queue.join(), timeout=3.0)
        self.session.listener_ws_set.add(self.listener)
        await self.send("Üçüncü cümle burada.")
        items = await self.settle(2)
        self.assertEqual([i["seq"] for i in items], [1, 3])


class ItemSeqTakeoverTest(HostTakeoverTestBase):
    def numbers(self) -> List[int]:
        return [p["seq"] for p in self.listener.payloads if p.get("type") == "audio"]

    async def test_numbers_keep_increasing_across_a_takeover_and_a_reconnect(self) -> None:
        a = FakeHostSocket("A", self.config())
        a_task = await self.connect_live(a)
        await self.stts[0].emit_final("Birinci bağlantının cümlesi burada bitiyor.")
        b = FakeHostSocket("B", self.config())
        b_task = await self.connect_live(b)  # takes over; A's pending text is still translated
        await asyncio.wait_for(a_task, timeout=2.0)
        await self.settle()
        await self.stts[1].emit_final("İkinci bağlantının cümlesi burada bitiyor.")
        await self.end(b, b_task)  # a normal disconnect: the host reconnects later
        await self.settle()
        c = FakeHostSocket("C", self.config())
        c_task = await self.connect_live(c)
        await self.stts[2].emit_final("Üçüncü bağlantının cümlesi burada bitiyor.")
        await self.end(c, c_task)
        await self.settle()

        texts = [p["text"] for p in self.listener.payloads if p.get("type") == "audio"]
        self.assertEqual(len(texts), 3, texts)
        numbers = self.numbers()
        self.assertEqual(numbers, sorted(set(numbers)), "increasing")
        # One number skipped at each new connection: its speech never continues the old one's.
        self.assertEqual(numbers, [1, 3, 5])


if __name__ == "__main__":
    unittest.main()
