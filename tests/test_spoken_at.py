"""When the words of a final were spoken (spoken_at; review round 7 T8, round 5 #4, fix 22). No network, no keys.

A final arrives 0 to 2.3 s after its speech ends (finals that end on a pause are the slow ones), so a
fixed STT_LATENCY_S put spoken_at up to 1.4 s off. Each recognition result tells how late it is:
arrival - (start + duration). Within one segment (its interim results share its start) the smallest of
them, across the interims and the final, is the least late; spoken_at = speech start + that offset.

- EstimatorTest: server.TranslationBuffer on a fake clock. Interims with the same start, a slow final,
  a fast final; no interims and Soniox interims (no window): STT_LATENCY_S as before; no timestamps: the
  speech estimated from the words; a mute or a reconnect between segments, a mute inside one; the final
  ends its segment; unusable windows. extract_result_window reads Deepgram's start and duration.
- HostPipelineTest: the real host loop (host_broadcast_ws, fake speech recognition) passes each interim's
  window and the final's to the buffer, asks Deepgram for interim results, and the chunk it enqueues has
  the estimate (Soniox-shaped interims: the old formula).
- BenchmarkTest: tests/timeline_benchmark.py drives the buffer the same way, so it measures the estimator.
- JsSessionTest (Node): the Personal/Compare engine asks Deepgram for interim results, passes their
  windows from DeepgramLiveSTT through PersonalTranslatorSession to its buffer, and dates the chunk the
  same way. The buffer itself is checked against Python in tests/shared_buffer_cases.json
  (spoken_at_from_interims, run by tests/test_buffer_sync.py).

Run: python tests/test_spoken_at.py   (or python -m unittest discover -s tests)
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple
from unittest import mock

TESTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TESTS_DIR.parent
JS_ENGINE_PATH = REPO_ROOT / "static" / "js" / "personal-engine.js"
for _p in (str(REPO_ROOT), str(TESTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import server  # noqa: E402
import timeline_benchmark as tb  # noqa: E402
from _bounded import wait_until  # noqa: E402
from _node import NODE, needs_node  # noqa: E402
from test_host_takeover import FakeHostSocket, HostTakeoverTestBase  # noqa: E402

SENTENCE = "Bu kâinatta her şey büyük bir hikmet ile yaratılmıştır."  # 9 words


class EstimatorTest(unittest.TestCase):
    """The buffer on a fake clock (time.monotonic patched; no event loop runs here)."""

    def setUp(self) -> None:
        self.now = 0.0
        patcher = mock.patch.object(server.time, "monotonic", side_effect=lambda: self.now)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.buf = server.TranslationBuffer()

    def interim(self, t: float, start: Optional[float], end: Optional[float]) -> None:
        self.now = t
        self.buf.mark_activity(start, end)

    def final(self, t: float, text: str = SENTENCE, speech: Optional[Tuple[float, float]] = None,
              window: Optional[Tuple[float, float]] = None) -> float:
        """Adds a final and returns its chunk's spoken_at (the whole buffer flushed)."""
        self.now = t
        start_s, end_s = speech if speech else (None, None)
        window_start_s, window_end_s = window if window else (None, None)
        self.buf.add_segment(text, 0, start_s=start_s, end_s=end_s,
                             window_start_s=window_start_s, window_end_s=window_end_s)
        flushed = self.buf.flush_with_meta(force_all=True)
        self.assertEqual(flushed.content, text)
        return flushed.spoken_at

    def test_interims_with_the_same_start_give_the_smallest_offset(self) -> None:
        # Arrival - window end: 0.10, 0.05, 0.20; the final, cut at a pause, is 2.0 s late.
        self.interim(1.1, 0.0, 1.0)
        self.interim(2.05, 0.0, 2.0)
        self.interim(3.2, 0.0, 3.0)
        spoken_at = self.final(5.7, speech=(0.2, 3.1), window=(0.0, 3.7))
        self.assertAlmostEqual(spoken_at, 0.2 + 0.05)
        # The fixed latency would have put it 1.95 s later: 5.7 - 2.9 - 0.6 = 2.2.
        self.assertAlmostEqual(5.7 - 2.9 - server.STT_LATENCY_S - spoken_at, 1.95)

    def test_a_fast_final_counts_too(self) -> None:
        self.interim(1.4, 0.0, 1.0)            # 0.4
        spoken_at = self.final(3.3, speech=(0.1, 2.9), window=(0.0, 3.2))  # 0.1
        self.assertAlmostEqual(spoken_at, 0.1 + 0.1)

    def test_no_interims_keeps_the_fixed_latency(self) -> None:
        spoken_at = self.final(5.0, speech=(1.0, 3.5), window=(0.8, 4.0))
        self.assertAlmostEqual(spoken_at, 5.0 - 2.5 - server.STT_LATENCY_S)

    def test_soniox_interims_without_a_window_pass_through(self) -> None:
        self.interim(2.0, None, None)  # Soniox interims carry no start or end
        self.assertEqual(self.buf.last_activity_time, 2.0, "still counts as speech")
        spoken_at = self.final(4.0, speech=(1.0, 3.0), window=(1.0, 3.0))
        self.assertAlmostEqual(spoken_at, 4.0 - 2.0 - server.STT_LATENCY_S)

    def test_no_timestamps_estimates_the_speech_from_its_words(self) -> None:
        text = "Bu da zamanla herkesin anlayacağı çok güzel ve derin bir hakikattir."  # 11 words
        self.interim(20.0, None, None)
        spoken_at = self.final(24.0, text=text)
        self.assertEqual(server.NO_TIMESTAMP_WORDS_PER_S, 2.2)
        # 11 words at 2.2 words/s: 5 s of speech before the latency (it was 0 s, so the age was 5 s short).
        self.assertAlmostEqual(spoken_at, 24.0 - 5.0 - server.STT_LATENCY_S)

    def test_a_mute_between_segments_uses_each_segments_own_results(self) -> None:
        self.interim(1.05, 0.0, 1.0)
        self.assertAlmostEqual(self.final(2.5, speech=(0.1, 1.9), window=(0.0, 2.0)), 0.1 + 0.05)
        # Muted for 30 s: the clock moved on, the stream didn't. The next segment starts at 2.0.
        self.interim(33.2, 2.0, 3.0)   # 30.2
        self.interim(33.6, 2.0, 3.5)   # 30.1
        spoken_at = self.final(35.0, speech=(2.2, 4.0), window=(2.0, 4.2))  # 30.8
        self.assertAlmostEqual(spoken_at, 2.2 + 30.1)

    def test_a_reconnect_restarting_stream_time(self) -> None:
        # The old stream's last segment (start 42) never got its final.
        self.interim(43.1, 42.0, 43.0)  # 0.1
        # The new stream starts again at 0, 60 s later on the clock.
        self.interim(61.2, 0.0, 1.0)    # 60.2
        self.interim(62.1, 0.0, 2.0)    # 60.1
        spoken_at = self.final(63.0, speech=(0.3, 2.4), window=(0.0, 2.5))  # 60.5
        self.assertAlmostEqual(spoken_at, 0.3 + 60.1)

    def test_interims_of_another_segment_are_not_used(self) -> None:
        self.interim(43.1, 42.0, 43.0)  # an unfinished segment
        spoken_at = self.final(63.0, speech=(0.3, 2.4), window=(0.0, 2.5))
        self.assertAlmostEqual(spoken_at, 63.0 - 2.1 - server.STT_LATENCY_S)

    def test_a_mute_inside_a_segment_dates_the_speech_before_it(self) -> None:
        # The speaker started at 0.2 and was muted mid-segment for 20 s; the final came after.
        self.interim(1.1, 0.0, 1.0)     # 0.1
        spoken_at = self.final(22.0, speech=(0.2, 1.6), window=(0.0, 1.5))  # 20.5
        self.assertAlmostEqual(spoken_at, 0.2 + 0.1)

    def test_the_final_ends_its_segment(self) -> None:
        self.interim(1.1, 0.0, 1.0)
        self.final(2.5, speech=(0.1, 1.9), window=(0.0, 2.0))
        # A later final with the same start and no interims of its own (e.g. after a restart).
        spoken_at = self.final(9.0, speech=(0.1, 1.9), window=(0.0, 2.0))
        self.assertAlmostEqual(spoken_at, 9.0 - 1.8 - server.STT_LATENCY_S)

    def test_unusable_windows_are_ignored(self) -> None:
        for start, end in ((0.0, -1.0), (math.nan, 1.0), (0.0, math.inf), (True, 1.0), ("0", 1.0), (0.0, None)):
            with self.subTest(start=start, end=end):
                self.buf = server.TranslationBuffer()
                self.interim(1.05, start, end)
                spoken_at = self.final(3.0, speech=(0.0, 2.0), window=(0.0, 2.2))
                self.assertAlmostEqual(spoken_at, 3.0 - 2.0 - server.STT_LATENCY_S)

    def test_extract_result_window(self) -> None:
        deepgram = SimpleNamespace(start=4.76, duration=1.24, is_final=False)
        self.assertEqual(server.extract_result_window(deepgram), (4.76, 4.76 + 1.24))
        soniox_interim = SimpleNamespace(start=None, duration=None, is_final=False)
        self.assertEqual(server.extract_result_window(soniox_interim), (None, None))
        for result in (SimpleNamespace(), SimpleNamespace(start=1.0, duration=-0.1),
                       SimpleNamespace(start=True, duration=1.0), SimpleNamespace(start=1.0, duration=math.nan)):
            with self.subTest(result=result):
                self.assertEqual(server.extract_result_window(result), (None, None))


class HostPipelineTest(HostTakeoverTestBase):
    """The real host loop with a fake speech-recognition stream and a spy on the processor's enqueue."""

    LOGIN_REQUIRED = False

    async def asyncSetUp(self) -> None:
        await super().asyncSetUp()
        self.stt_calls: List[Dict[str, Any]] = []
        self.enqueued: List[Dict[str, Any]] = []
        enqueue = self.session.processor.enqueue

        async def spy(*args: Any, **kwargs: Any) -> Any:
            self.enqueued.append(dict(kwargs, text=args[0]))
            return await enqueue(*args, **kwargs)

        self.session.processor.enqueue = spy
        options = mock.patch.object(server, "stt_options", wraps=server.stt_options)
        self.stt_options = options.start()
        self.addCleanup(options.stop)

    def fake_make_stt(self, *args: Any, **kwargs: Any) -> Any:
        self.stt_calls.append(kwargs)
        return super().fake_make_stt(*args, **kwargs)

    async def emit(self, text: str, *, final: bool, start: Optional[float], duration: Optional[float],
                   words: Tuple[float, float] = (None, None)) -> Tuple[float, float]:
        """Sends one recognition result to the host loop; returns the clock before and after."""
        word_list = [SimpleNamespace(word=w, start=words[0], end=words[1], speaker=0) for w in text.split()]
        alt = SimpleNamespace(transcript=text, words=word_list, confidence=0.99)
        result = SimpleNamespace(channel=SimpleNamespace(alternatives=[alt]), is_final=final,
                                 start=start, duration=duration)
        before = time.monotonic()
        await self.stts[0].handlers[server.LiveTranscriptionEvents.Transcript](self.stts[0], result)
        return before, time.monotonic()

    async def test_the_enqueued_chunk_is_dated_from_the_least_late_interim(self) -> None:
        ws = FakeHostSocket("H1", self.config(uid=None, secret=self.session.host_secret))
        await self.connect_live(ws)
        self.assertEqual(self.stt_calls[0]["interim"], True, "the host asks for interim results")
        self.assertEqual(self.stt_options.call_args.kwargs["interim"], True)
        self.assertTrue(server.stt_options("tr", diarize=True, interim=True).interim_results)

        # Stream time 10.0 starts the segment. Arrival - window end: interim 1 about -13 s, interim 2
        # about -16 s (the least late), the final about -15 s.
        await self.emit("Bu kâinatta her", final=False, start=10.0, duration=3.0)
        lo, hi = await self.emit("Bu kâinatta her şey büyük", final=False, start=10.0, duration=6.0)
        await self.emit(SENTENCE, final=True, start=10.0, duration=5.0, words=(10.1, 14.8))
        await wait_until(lambda: self.enqueued, what="the chunk enqueued")
        chunk = self.enqueued[0]
        self.assertEqual(chunk["text"], SENTENCE)
        self.assertEqual(chunk["src_start_s"], 10.1)
        self.assertGreaterEqual(chunk["spoken_at"], 10.1 + lo - 16.0 - 1e-6)
        self.assertLessEqual(chunk["spoken_at"], 10.1 + hi - 16.0 + 1e-6)

    async def test_soniox_interims_keep_the_fixed_latency(self) -> None:
        ws = FakeHostSocket("H1", self.config(uid=None, secret=self.session.host_secret))
        await self.connect_live(ws)
        await self.emit("Bu kâinatta her şey", final=False, start=None, duration=None)
        lo, hi = await self.emit(SENTENCE, final=True, start=10.0, duration=5.0, words=(10.1, 14.8))
        await wait_until(lambda: self.enqueued, what="the chunk enqueued")
        spoken_at = self.enqueued[0]["spoken_at"]
        self.assertGreaterEqual(spoken_at, lo - 4.7 - server.STT_LATENCY_S - 1e-6)
        self.assertLessEqual(spoken_at, hi - 4.7 - server.STT_LATENCY_S + 1e-6)


class BenchmarkTest(unittest.TestCase):
    def test_the_benchmark_drives_the_estimator_like_the_host_loop(self) -> None:
        events = [
            {"t": 1.1, "is_final": False, "start": 0.0, "duration": 1.0, "transcript": "Bu kâinatta"},
            {"t": 2.05, "is_final": False, "start": 0.0, "duration": 2.0, "transcript": "Bu kâinatta her şey"},
            {"t": 5.7, "is_final": True, "start": 0.0, "duration": 3.7, "transcript": SENTENCE},
            {"t": 5.7, "type": "UtteranceEnd", "last_word_end": 3.1},
        ]
        flushes = tb.flushes_for(events)
        self.assertEqual([f.text for f in flushes], [SENTENCE])
        self.assertAlmostEqual(flushes[0].spoken_at, 0.0 + 0.05)


JS_HARNESS = r"""
import fs from 'node:fs';
import { pathToFileURL } from 'node:url';

const [enginePath] = process.argv.slice(1);
const { PersonalTranslatorSession } = await import(pathToFileURL(enginePath).href);

let nowMs = 0;
const sockets = [];
class FakeWebSocket {
    constructor(url, protocols) {
        this.url = url;
        this.readyState = 0;
        sockets.push(this);
    }
    send() {}
    close() { this.readyState = 3; }
}
FakeWebSocket.OPEN = 1;

async function run(results) {
    sockets.length = 0;
    nowMs = 0;
    const session = new PersonalTranslatorSession({
        keys: { openai: 'sk-test-not-a-key', deepgram: 'dg-test-not-a-key' },
        muted: true, WebSocketImpl: FakeWebSocket, nowFn: () => nowMs,
        fetchImpl: async () => { throw new Error('no network in this test'); },
    });
    const chunks = [];
    session._enqueue = (item) => chunks.push(item);
    const started = session.start();
    const ws = sockets[0];
    ws.readyState = 1;
    ws.onopen();
    await started;
    for (const r of results) {
        nowMs = r.t * 1000;
        const words = r.words ? r.text.split(' ').map((w) => ({ word: w, start: r.words[0], end: r.words[1] })) : [];
        ws.onmessage({ data: JSON.stringify({
            type: 'Results', is_final: r.final, speech_final: r.final, start: r.start, duration: r.duration,
            channel: { alternatives: [{ transcript: r.text, confidence: 0.99, words }] },
        }) });
    }
    if (session._buffer.hasPending()) chunks.push(session._buffer.flush({ forceAll: true }));
    session._running = false;
    session._stopWatchdog();
    session._stt._clearTimers();
    return {
        url: ws.url,
        chunks: chunks.map((c) => ({ text: c.content ?? c.text, spokenAtMs: c.spokenAtMs, srcStartSec: c.srcStartSec })),
    };
}

const input = JSON.parse(fs.readFileSync(0, 'utf8'));
const out = [];
for (const results of input) out.push(await run(results));
process.stdout.write(JSON.stringify(out));
process.exit(0);
"""


@needs_node("JS spoken_at estimator wiring")
class JsSessionTest(unittest.TestCase):
    CASES = [
        # Deepgram interims: the least late is 0.05 s (the final is 2 s late).
        [{"t": 1.1, "final": False, "start": 0.0, "duration": 1.0, "text": "Bu kâinatta"},
         {"t": 2.05, "final": False, "start": 0.0, "duration": 2.0, "text": "Bu kâinatta her şey"},
         {"t": 5.7, "final": True, "start": 0.0, "duration": 3.7, "text": SENTENCE, "words": [0.2, 3.1]}],
        # A final alone: the fixed latency, 5.0 - 2.5 - 0.6.
        [{"t": 5.0, "final": True, "start": 0.8, "duration": 3.2, "text": SENTENCE, "words": [1.0, 3.5]}],
    ]

    @classmethod
    def setUpClass(cls) -> None:
        proc = subprocess.run(
            [NODE, "--input-type=module", "-e", JS_HARNESS, str(JS_ENGINE_PATH)],
            input=json.dumps(cls.CASES, ensure_ascii=False), capture_output=True, text=True, encoding="utf-8", check=False, timeout=60,
        )
        if proc.returncode != 0:
            raise AssertionError(f"Node harness exited {proc.returncode}:\n{proc.stdout}\n{proc.stderr}")
        cls.js = json.loads(proc.stdout)

    def test_personal_asks_deepgram_for_interim_results(self) -> None:
        self.assertIn("interim_results=true", self.js[0]["url"])

    def test_interim_windows_reach_the_buffer(self) -> None:
        chunk = self.js[0]["chunks"][0]
        self.assertEqual(chunk["text"], SENTENCE)
        self.assertEqual(chunk["srcStartSec"], 0.2)
        self.assertAlmostEqual(chunk["spokenAtMs"], (0.2 + 0.05) * 1000, places=3)

    def test_a_final_alone_keeps_the_fixed_latency(self) -> None:
        chunk = self.js[1]["chunks"][0]
        self.assertAlmostEqual(chunk["spokenAtMs"], (5.0 - 2.5 - server.STT_LATENCY_S) * 1000, places=3)


if __name__ == "__main__":
    unittest.main()
