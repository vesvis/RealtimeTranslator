"""Host-mode delivery tests for server.TranslationProcessor (no network, no API keys).

Drives the real processor (_worker -> _process_task) and delivery worker (_delivery_worker ->
_deliver_audio -> broadcast) with a fake translation, a fake voice and fake listener/host sockets.
The per-item voice deadline is shrunk through the processor's tts_deadline_s to keep tests fast.

Run: python tests/test_pipeline_delivery.py   (or python -m unittest discover -s tests)
"""

from __future__ import annotations

import asyncio
import json
import struct
import sys
import time
import unittest
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional
from unittest import mock

TESTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TESTS_DIR.parent
for _p in (str(REPO_ROOT), str(TESTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import server  # noqa: E402
from _pinned_env import pin_server_settings  # noqa: E402

FAKE_AUDIO = b"ID3fake-mp3-bytes" + b"\x00" * 48


class FakeSocket:
    """Stands in for a Starlette WebSocket; records what the server sends, or fails like a dead socket."""

    def __init__(self, name: str, *, dead: bool = False) -> None:
        self.name = name
        self.dead = dead
        self.frames: List[Dict[str, Any]] = []
        self.send_attempts = 0

    def _record(self, kind: str, payload: dict, audio: Optional[bytes] = None) -> None:
        self.send_attempts += 1
        if self.dead:
            raise ConnectionError(f"{self.name}: socket closed")
        self.frames.append({"at": time.monotonic(), "kind": kind, "payload": payload, "audio": audio})

    async def send_bytes(self, data: bytes) -> None:
        header_len = struct.unpack(">I", data[:4])[0]
        meta = json.loads(data[4:4 + header_len].decode("utf-8"))
        self._record("bytes", meta, data[4 + header_len:])

    async def send_text(self, data: str) -> None:
        self._record("text", json.loads(data))

    async def send_json(self, data: dict) -> None:
        self._record("json", data)

    def messages(self, msg_type: str) -> List[dict]:
        return [f["payload"] for f in self.frames if f["payload"].get("type") == msg_type]


class FakeTranslation:
    """Replaces server.translate_text: returns 'EN: <source>' after a short delay."""

    def __init__(self) -> None:
        self.calls: List[str] = []

    async def __call__(self, text: str, session: Any, history: Optional[list] = None,
                       ends_sentence: Optional[bool] = None) -> Optional[str]:
        self.calls.append(text)
        await asyncio.sleep(0.005)
        translation = f"EN: {text}"
        session.translation_context.append((text, translation))
        return translation


class FakeVoice:
    """Replaces server.generate_speech. plan maps a source text to a delay in seconds, "none"
    (the provider failed, as the real generate_speech reports it) or "raise"."""

    def __init__(self, plan: Dict[str, Any]) -> None:
        self.plan = plan
        self.started: List[str] = []
        self.finished: List[str] = []
        self.cancelled: List[str] = []

    async def __call__(self, text: str, session: Any, speaker_id: int = 0, *,
                       previous_text: Optional[str] = None, ends_sentence: bool = True) -> Optional[bytes]:
        source = text[len("EN: "):] if text.startswith("EN: ") else text
        action = self.plan.get(source, 0.0)
        self.started.append(source)
        if action == "none":
            return None
        if action == "raise":
            raise RuntimeError("voice provider exploded")
        try:
            await asyncio.sleep(float(action))
        except asyncio.CancelledError:
            self.cancelled.append(source)
            raise
        self.finished.append(source)
        return FAKE_AUDIO


async def wait_until(predicate: Callable[[], bool], timeout: float = 3.0, what: str = "condition") -> None:
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() > deadline:
            raise AssertionError(f"timed out after {timeout}s waiting for {what}")
        await asyncio.sleep(0.01)


class PipelineDeliveryTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        pin_server_settings(self, server)
        self.translation = FakeTranslation()
        self.voice = FakeVoice({})
        for name, fake in (("translate_text", self.translation), ("generate_speech", self.voice)):
            patcher = mock.patch.object(server, name, fake)
            patcher.start()
            self.addCleanup(patcher.stop)

        # Session.__post_init__ starts the processor's worker and delivery tasks.
        self.session = server.Session(id="123456")
        self.processor = self.session.processor
        self.processor.tts_deadline_s = 2.0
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

    async def _enqueue(self, *sources: str) -> float:
        started = time.monotonic()
        for i, src in enumerate(sources):
            await self.processor.enqueue(
                src, 0, [], source_span_s=2.0, ends_sentence=True,
                src_start_s=2.0 * i, src_end_s=2.0 * i + 2.0, spoken_at=time.monotonic(),
            )
        return started

    def _audio_frames(self, sock: FakeSocket) -> List[Dict[str, Any]]:
        return [f for f in sock.frames if f["payload"].get("type") == "audio"]

    async def test_fifo_delivery_order_when_later_voices_finish_first(self) -> None:
        first, second, third = "Birinci cümle burada.", "İkinci cümle burada.", "Üçüncü cümle burada."
        self.voice.plan.update({first: 0.20, second: 0.08, third: 0.0})

        await self._enqueue(first, second, third)
        await wait_until(lambda: len(self._audio_frames(self.listener)) >= 3, what="3 listener frames")

        frames = self._audio_frames(self.listener)
        self.assertEqual([f["payload"]["text"] for f in frames], [f"EN: {s}" for s in (first, second, third)])
        for f in frames:
            self.assertEqual(f["kind"], "bytes", "every item should arrive as a binary audio frame")
            self.assertEqual(f["audio"], FAKE_AUDIO)
            self.assertIsInstance(f["payload"].get("spoken_age_ms"), int)
        # The voices finished in the opposite order, so delivery really was held back for FIFO.
        self.assertEqual(self.voice.finished, [third, second, first])
        self.assertEqual(self.translation.calls, [first, second, third])
        self.assertEqual([m["original"] for m in self.host.messages("translation")], [first, second, third])

    async def test_slow_voice_is_delivered_as_captions_at_deadline_and_cancelled(self) -> None:
        slow, fast = "Bu cümlenin sesi çok gecikiyor.", "Bu cümlenin sesi hemen hazır."
        self.processor.tts_deadline_s = 0.3
        self.voice.plan.update({slow: 5.0, fast: 0.02})

        with self.assertLogs(server.logger, level="WARNING") as logs:
            started = await self._enqueue(slow, fast)
            await wait_until(lambda: len(self._audio_frames(self.listener)) >= 2, what="2 listener frames")

        frames = self._audio_frames(self.listener)
        slow_frame, fast_frame = frames
        self.assertEqual(slow_frame["payload"]["text"], f"EN: {slow}")
        self.assertEqual(slow_frame["kind"], "text", "a late voice item must go out as captions only")
        self.assertIsNone(slow_frame["payload"].get("data"))
        waited = slow_frame["at"] - started
        self.assertGreaterEqual(waited, 0.25, "captions went out before the deadline")
        self.assertLess(waited, 2.0, "captions were held far past the 0.3s deadline")

        self.assertEqual(fast_frame["payload"]["text"], f"EN: {fast}")
        self.assertEqual(fast_frame["kind"], "bytes")
        self.assertEqual(fast_frame["audio"], FAKE_AUDIO)

        self.assertEqual(self.voice.cancelled, [slow], "the slow voice task should be cancelled at the deadline")
        self.assertNotIn(slow, self.voice.finished)
        self.assertFalse(any(not t.done() for t in self.processor._in_flight_tts))
        self.assertTrue(any("deadline" in line for line in logs.output), logs.output)

    async def test_dead_listener_is_pruned_and_host_gets_new_count(self) -> None:
        dead = FakeSocket("dead-listener", dead=True)
        self.session.listener_ws_set.add(dead)
        text = "Bağlantısı kopan dinleyici listeden çıkarılmalı."
        self.voice.plan[text] = 0.01

        await self._enqueue(text)
        await wait_until(lambda: bool(self.host.messages("status")), what="host status update")

        self.assertNotIn(dead, self.session.listener_ws_set)
        self.assertIn(self.listener, self.session.listener_ws_set)
        self.assertGreaterEqual(dead.send_attempts, 1)
        self.assertEqual(self.host.messages("status")[-1], {"type": "status", "listener_count": 1})
        frames = self._audio_frames(self.listener)
        self.assertEqual(len(frames), 1)
        self.assertEqual(frames[0]["payload"]["text"], f"EN: {text}")
        self.assertEqual(frames[0]["audio"], FAKE_AUDIO)

    async def test_voice_failure_sends_host_a_warning(self) -> None:
        returns_none, raises = "Ses servisi boş döndü.", "Ses servisi hata fırlattı."
        self.voice.plan.update({returns_none: "none", raises: "raise"})

        await self._enqueue(returns_none, raises)
        await wait_until(lambda: len(self.host.messages("warning")) >= 2, what="2 host warnings")
        await wait_until(lambda: len(self._audio_frames(self.listener)) >= 2, what="2 caption frames")

        for warning in self.host.messages("warning"):
            self.assertIn("Voice synthesis unavailable", warning["message"])
        frames = self._audio_frames(self.listener)
        self.assertEqual([f["payload"]["text"] for f in frames], [f"EN: {returns_none}", f"EN: {raises}"])
        for f in frames:
            self.assertEqual(f["kind"], "text", "captions must still reach listeners without audio")
            self.assertIsNone(f["payload"].get("data"))
        self.assertEqual(self.listener.messages("warning"), [], "host-mode warnings go to the host only")


if __name__ == "__main__":
    unittest.main()
