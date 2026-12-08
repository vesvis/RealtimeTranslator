"""tests/timeline_benchmark.py: its metrics, its model of the server, and an end-to-end run on the
synthetic trace (tests/timeline_traces) through the real TranslationBuffer and the real listener page
and player in Node.

- MeasureTest: the metrics on hand-made play logs. Delays and early starts come from the true speech
  time, not from the spoken_at estimate the player schedules from (the old benchmark measured against
  the estimate, so it couldn't fail).
- BuildRunTest: the items a session sends: numbers, a dropped chunk's skipped number, sentence starts.
- SplitMatchesServerTest: the benchmark's split of a chunk into items is the real processor's.
- ReplayTest (Node): the page's default D is the server's, and seq, the source span and ends_sentence
  reach the real player (each changes when an item plays).
- EndToEndTest (Node): the synthetic trace has no mid-sentence gap and no early start (the player
  before review fix 21 had 1.02 mid-sentence gaps per 9 minutes on it, with these seeds).

Run: python tests/test_timeline_benchmark.py   (or python -m unittest discover -s tests)
"""

from __future__ import annotations

import asyncio
import random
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

import server  # noqa: E402
import timeline_benchmark as tb  # noqa: E402
from _bounded import BoundedAsyncTestCase, wait_until  # noqa: E402
from _fakes import FAKE_AUDIO, FakeSocket  # noqa: E402
from _node import needs_node  # noqa: E402
from _pinned_env import pin_server_settings  # noqa: E402

D = 18.0


def item(i: int, *, recv: float, spoken: float, true: float, true_end: float, ends: bool, starts: bool,
         after_drop: bool = False) -> Dict[str, Any]:
    return {"id": i, "recv_s": recv, "spoken_s": spoken, "dur_s": true_end - true, "ends": ends, "seq": i + 1,
            "src": [true, true_end], "text": f"item {i}", "captions_only": False, "true_s": true,
            "true_end_s": true_end, "starts_sentence": starts, "after_drop": after_drop}


def played(i: int, start: Optional[float], end: Optional[float]) -> Dict[str, Any]:
    return {"id": i, "start_s": start, "end_s": end, "rate": 1}


class MeasureTest(unittest.TestCase):
    def test_delay_and_early_starts_are_measured_against_true_speech_time(self) -> None:
        # The estimate says the sentence began at 5 s; it really began at 10 s. Played at its slot
        # (5 + 18 = 23 s) it is on time by the estimate and 5 s early by the truth.
        run = {"target_delay_s": D, "items": [item(0, recv=8, spoken=5, true=10, true_end=13, ends=True, starts=True)]}
        m = tb.measure([run], [[played(0, 23.0, 26.0)]], seconds=540.0)
        self.assertEqual(m["sentence_start_delay_s"], {"p5": 13.0, "p50": 13.0, "p95": 13.0})
        self.assertEqual(m["early_starts_per_9min"], 1.0)
        self.assertEqual(m["early_start_max_s"], 5.0)

    def test_gaps_silences_and_unplayed_items(self) -> None:
        items = [
            item(0, recv=2, spoken=0, true=0, true_end=4, ends=False, starts=True),
            # Its continuation came at its slot (4 + 18 = 22 s), 1 s after the first piece ended: a gap.
            item(1, recv=22, spoken=4, true=4, true_end=8, ends=True, starts=False),
            # The speaker went on after 0.5 s; the listener hears 4 s of silence.
            item(2, recv=12, spoken=8.5, true=8.5, true_end=10, ends=True, starts=True),
            # The speaker paused 2 s: the 5 s silence before it isn't counted.
            item(3, recv=15, spoken=12, true=12, true_end=14, ends=True, starts=True),
            item(4, recv=17, spoken=14, true=14, true_end=16, ends=False, starts=True),
            # After a dropped piece of the same sentence: the 7 s wait isn't a mid-sentence gap.
            item(5, recv=30, spoken=20, true=20, true_end=22, ends=True, starts=False, after_drop=True),
            item(6, recv=33, spoken=23, true=23, true_end=25, ends=True, starts=True),
        ]
        plays = [played(0, 18, 21), played(1, 22, 25), played(2, 29, 30), played(3, 35, 37),
                 played(4, 37.2, 38), played(5, 45, 46), played(6, None, None)]
        m = tb.measure([{"target_delay_s": D, "items": items}], [plays], seconds=1080.0)
        self.assertEqual((m["items"], m["not_played"]), (7, 1))
        # Per 9 minutes over 18 minutes: half the counts.
        self.assertEqual(m["mid_sentence_gaps_per_9min"], 0.5)
        self.assertEqual(m["mid_sentence_gap_max_s"], 1.0)
        self.assertEqual(m["mid_sentence_gaps_after_their_slot"], 0)
        self.assertEqual(m["long_sentence_end_silences_per_9min"], 0.5)
        self.assertEqual(m["sentence_end_silence_max_s"], 4.0, "the 5 s silence after a real pause isn't counted")
        # Sentence starts: items 0, 2, 3, 4 (delays 18, 20.5, 23, 23.2 s); none early.
        self.assertEqual(m["sentence_start_delay_s"], {"p5": 18.0, "p50": 23.0, "p95": 23.2})
        self.assertEqual(m["early_starts_per_9min"], 0.0)

    def test_long_session_delay_growth_and_fast_voice(self) -> None:
        # One 2 s sentence a minute for 12 minutes, each 1 s later than the one before: 1 s per minute.
        items = [item(k, recv=60 * k + 3, spoken=60 * k, true=60 * k, true_end=60 * k + 2, ends=True, starts=True)
                 for k in range(12)]
        plays = [dict(played(k, 60 * k + D + k, 60 * k + D + k + 2), rate=1.0 if k < 9 else 1.1) for k in range(12)]
        m = tb.measure([{"target_delay_s": D, "items": items}], [plays], seconds=720.0)
        self.assertEqual(m["delay_growth_s_per_min"], 1.0)
        self.assertEqual(m["delay_p50_by_minute_s"]["0"], D)
        self.assertEqual(m["delay_p50_by_minute_s"]["11"], D + 11)
        self.assertEqual(m["delay_after_10_min_s"], {"p50": D + 10, "p95": D + 10}, "the sentence in minute 11")
        self.assertEqual(m["voice_at_or_above_1_10"], 0.25, "3 of 12 equal clips at 1.10x")
        self.assertEqual(m["max_rate"], 1.1)


class ChainEventsTest(unittest.TestCase):
    def test_traces_run_back_to_back_until_the_length_is_reached(self) -> None:
        a = [{"t": 0.5, "start": 0.0, "text": "a1"}, {"t": 10.0, "start": None, "text": "a2"}]
        b = [{"t": 1.0, "start": 0.2, "text": "b1"}, {"t": 4.0, "text": "b2"}]
        events = tb.chain_events([a, b], min_seconds=20.0, gap_s=1.0)
        # a covers 0..10; b starts 11 s in (11..15); then a again from 16 s, after which 27 s >= 20 s.
        self.assertEqual([e["text"] for e in events], ["a1", "a2", "b1", "b2", "a1", "a2"])
        self.assertEqual([e["t"] for e in events], [0.5, 10.0, 12.0, 15.0, 16.5, 26.0])
        self.assertEqual([e.get("start") for e in events], [0.0, None, 11.2, None, 16.0, None])
        self.assertEqual(a[0], {"t": 0.5, "start": 0.0, "text": "a1"}, "the traces themselves are unchanged")
        self.assertEqual(tb.chain_events([], min_seconds=60.0), [])


FLUSHES = [
    tb.Flush(at=3.0, text="Birinci parça burada", ends_sentence=False, src_start_s=0.0, src_end_s=3.0,
             source_span_s=3.0, speech_dur_s=3.0, spoken_at=0.0),
    tb.Flush(at=6.0, text="ve ikinci parça burada bitiyor.", ends_sentence=True, src_start_s=3.0, src_end_s=6.0,
             source_span_s=3.0, speech_dur_s=3.0, spoken_at=3.0),
    tb.Flush(at=9.0, text="Üçüncü cümle.", ends_sentence=True, src_start_s=6.0, src_end_s=9.0,
             source_span_s=3.0, speech_dur_s=3.0, spoken_at=6.0),
]


class BuildRunTest(unittest.TestCase):
    def build(self, seed: int, drop_rate: float = 0.0) -> List[Dict[str, Any]]:
        return tb.build_run(FLUSHES, random.Random(seed), ratio=1.0, ratio_spread=0.0, drop_rate=drop_rate,
                            target_delay_s=D)["items"]

    def test_items_carry_what_the_page_gets_and_the_truth(self) -> None:
        items = self.build(0)
        self.assertEqual([i["seq"] for i in items], [1, 2, 3])
        self.assertEqual([i["ends"] for i in items], [False, True, True])
        self.assertEqual([i["starts_sentence"] for i in items], [True, False, True])
        self.assertEqual([i["true_s"] for i in items], [0.0, 3.0, 6.0])
        self.assertEqual([i["spoken_s"] for i in items], [tb.NETWORK_S, 3 + tb.NETWORK_S, 6 + tb.NETWORK_S])
        self.assertEqual([i["dur_s"] for i in items], [3.0, 3.0, 3.0], "ratio 1, no spread: the source's length")
        recv = [i["recv_s"] for i in items]
        self.assertEqual(recv, sorted(recv), "delivered in order")
        for flush, it in zip(FLUSHES, items):
            self.assertGreater(it["recv_s"], flush.at, "an item arrives after its chunk was flushed")

    def test_a_dropped_chunk_skips_a_number_and_is_missing_from_the_sentence(self) -> None:
        for seed in range(200):
            items = self.build(seed, drop_rate=0.5)
            if [i["text"] for i in items] == [FLUSHES[0].text, FLUSHES[2].text]:
                break
        else:
            self.fail("no seed dropped only the middle chunk")
        self.assertEqual([i["seq"] for i in items], [1, 3])
        self.assertEqual([i["after_drop"] for i in items], [False, True])
        self.assertTrue(items[1]["starts_sentence"], "the dropped chunk ended its sentence")
        self.assertEqual(self.build(0, drop_rate=1.0), [])


class EchoTranslation:
    """server.translate_text that returns the source: the items' texts are then the benchmark's."""

    async def __call__(self, text: str, session: Any, history: Optional[list] = None,
                       ends_sentence: Optional[bool] = None, continues: Optional[bool] = None) -> str:
        session.translation_context.append((text, text))
        return text


class SplitMatchesServerTest(BoundedAsyncTestCase):
    async def asyncSetUp(self) -> None:
        pin_server_settings(self, server)
        patcher = mock.patch.multiple(server, translate_text=EchoTranslation(),
                                      generate_speech=mock.AsyncMock(return_value=FAKE_AUDIO))
        patcher.start()
        self.addCleanup(patcher.stop)
        self.session = server.Session(id="246810")
        self.processor = self.session.processor
        self.listener = FakeSocket("listener")
        self.session.listener_ws_set.add(self.listener)

    async def asyncTearDown(self) -> None:
        proc = self.processor
        tasks = [t for t in (proc._worker_task, proc._delivery_task) if t is not None]
        tasks.extend(proc._in_flight_tts)
        proc.stop()
        await asyncio.gather(*tasks, return_exceptions=True)

    async def test_the_benchmarks_items_are_the_processors(self) -> None:
        chunks = [
            tb.Flush(at=0.0, text=("Bu birinci cümle yedi kelimeden daha uzun olmalı. "
                                   "Bu ikinci cümle de yedi kelimeden daha uzun olmalı ve devam ediyor, "
                                   "üçüncüsü ise kısa kalıyor ve"),
                     ends_sentence=False, src_start_s=10.0, src_end_s=22.0, source_span_s=12.0,
                     speech_dur_s=11.0, spoken_at=time.monotonic() - 2.0),
            tb.Flush(at=0.0, text="tek bir cümle burada bitiyor.", ends_sentence=True, src_start_s=22.0,
                     src_end_s=25.5, source_span_s=3.5, speech_dur_s=3.5, spoken_at=time.monotonic() - 1.0),
        ]
        expected = [part for chunk in chunks for part in tb.split_items(chunk)]
        self.assertGreaterEqual(len(tb.split_items(chunks[0])), 2, "the first chunk must be split")
        for chunk in chunks:
            await self.processor.enqueue(
                chunk.text, 0, source_span_s=chunk.source_span_s, ends_sentence=chunk.ends_sentence,
                src_start_s=chunk.src_start_s, src_end_s=chunk.src_end_s, spoken_at=chunk.spoken_at,
            )
        frames = lambda: [f["payload"] for f in self.listener.frames if f["payload"].get("type") == "audio"]  # noqa: E731
        await wait_until(lambda: len(frames()) >= len(expected), what=f"{len(expected)} listener frames")
        got = frames()
        self.assertEqual(len(got), len(expected))
        for g, e in zip(got, expected):
            self.assertEqual((g["text"], g["src_start_s"], g["src_end_s"], g["ends_sentence"]),
                             (e["text"], e["src_start_s"], e["src_end_s"], e["ends_sentence"]))
        self.assertEqual([g["seq"] for g in got], list(range(1, len(expected) + 1)))


@needs_node("the timeline benchmark's replay")
class ReplayTest(unittest.TestCase):
    def test_the_pages_target_delay_is_the_servers(self) -> None:
        result = tb.replay([{"target_delay_s": server.compute_target_delay_s(), "items": []}])
        self.assertEqual(result["target_delay_s"], server.compute_target_delay_s())

    def test_seq_source_span_and_sentence_ends_reach_the_player(self) -> None:
        def it(i: int, **kw: Any) -> Dict[str, Any]:
            base = {"id": i, "captions_only": False, "text": f"item {i}"}
            base.update(kw)
            return base

        run = {"target_delay_s": D, "items": [
            # 4 s of voice for 6 s of speech, its continuation not here: starts 2 s after its slot (18 s).
            it(0, recv_s=1, spoken_s=0, dur_s=4, ends=False, seq=1, src=[0, 6]),
            # Number 2 continues it: plays as it ends (24 s), not at its own slot (6 + 18 = 24 s, the same).
            it(1, recv_s=23, spoken_s=6, dur_s=3, ends=False, seq=2, src=[6, 9]),
            # Number 4: number 3 never came, so it waits for its slot (12 + 18 = 30 s), not 27 s.
            it(2, recv_s=26, spoken_s=12, dur_s=2, ends=True, seq=4, src=[12, 14]),
        ]}
        starts = [p["start_s"] for p in tb.replay([run])["runs"][0]]
        for got, want in zip(starts, (20.0, 24.0, 30.0)):
            self.assertAlmostEqual(got, want, delta=0.002, msg=f"starts {starts}")


@needs_node("the timeline benchmark")
class EndToEndTest(unittest.TestCase):
    def test_the_synthetic_trace(self) -> None:
        m = tb.run_benchmark(tb.DEFAULT_TRACES, seeds=10)
        self.assertEqual(m["config"]["traces"], ["synthetic_lecture.json"])
        self.assertGreater(m["items"], 100)
        self.assertEqual(m["not_played"], 0)
        self.assertEqual(m["mid_sentence_gaps_per_9min"], 0.0, "end-align leaves no gap inside a sentence")
        self.assertEqual(m["early_starts_per_9min"], 0.0)
        self.assertEqual(m["target_delay_s"], D)
        delay = m["sentence_start_delay_s"]
        self.assertGreaterEqual(delay["p5"], D - 1.0)
        self.assertLessEqual(delay["p50"], D + 1.0)
        self.assertLessEqual(m["max_rate"], 1.25)
        lag = m["lag_reports"]
        self.assertGreater(lag["count"], 0, "the page sends its lag report while it plays")
        self.assertEqual(lag["dropped_max"], 0)


if __name__ == "__main__":
    unittest.main()
