"""Provider logging (review round 7, O4 and O5; no network, no API keys).

- providers.py has no print(): it logs through logging.getLogger("realtime_translator.providers"), with
  the room where the caller knows it, and never the key or the provider's response text.
- server.make_stt puts a filter on the Deepgram SDK client's own logger: the "tasks cancelled error" the
  SDK logs at every normal finish() is dropped, and its other errors still pass. Runs the real SDK's
  finish() on a pending listening task (what start() leaves running).

Run: python tests/test_provider_logging.py   (or python -m unittest discover -s tests)
"""

from __future__ import annotations

import ast
import asyncio
import logging
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest import mock

TESTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TESTS_DIR.parent
for _p in (str(REPO_ROOT), str(TESTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from deepgram import DeepgramClient, DeepgramClientOptions  # noqa: E402

import providers  # noqa: E402
import server  # noqa: E402
from _bounded import BoundedAsyncTestCase  # noqa: E402
from _pinned_env import pin_server_settings  # noqa: E402

KEY = "sk-test-KEY-MARKER"
LEAK = "provider-body-LEAK-MARKER"
PROVIDERS_LOGGER = "realtime_translator.providers"


class FakeHTTP:
    """providers.get_http_client() stand-in: every post answers `status` with a body we must not log."""

    def __init__(self, status: int) -> None:
        self.status = status

    async def post(self, *args: Any, **kwargs: Any) -> SimpleNamespace:
        return SimpleNamespace(status_code=self.status, text=f'{{"detail": "{LEAK}"}}', content=b"",
                               json=lambda: {"detail": LEAK})


class ProvidersLoggingTest(BoundedAsyncTestCase):
    async def asyncSetUp(self) -> None:
        pin_server_settings(self, server)
        patcher = mock.patch.object(providers, "_TTS_RETRY_BACKOFFS", (0.0, 0.0))
        patcher.start()
        self.addCleanup(patcher.stop)

    def use_http(self, status: int) -> None:
        patcher = mock.patch.object(providers, "get_http_client", lambda: FakeHTTP(status))
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_no_print_in_providers(self) -> None:
        tree = ast.parse((REPO_ROOT / "providers.py").read_text(encoding="utf-8"))
        prints = [node.lineno for node in ast.walk(tree)
                  if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "print"]
        self.assertEqual(prints, [], "providers.py logs through its logger")
        self.assertEqual(providers.logger.name, PROVIDERS_LOGGER)

    async def test_voice_errors_name_the_room_and_never_the_key_or_the_body(self) -> None:
        self.use_http(500)
        with self.assertLogs(PROVIDERS_LOGGER, level="WARNING") as logs:
            self.assertIsNone(await providers.elevenlabs_tts(KEY, "voice123", "Hello there.", room="123456"))
            self.assertIsNone(await providers.inworld_tts(KEY, "Dennis", "Hello there.", room="123456"))
        self.use_http(401)
        with self.assertLogs(PROVIDERS_LOGGER, level="WARNING") as fatal_logs:
            with self.assertRaises(providers.ProviderFailure):
                await providers.elevenlabs_tts(KEY, "voice123", "Hello there.", room="123456")
        lines = logs.output + fatal_logs.output
        self.assertTrue(any("ElevenLabs voice error (room 123456)" in line and "HTTP 500" in line for line in lines))
        self.assertTrue(any("Inworld voice error (room 123456)" in line and "HTTP 500" in line for line in lines))
        self.assertTrue(any("HTTP 401" in line for line in fatal_logs.output))
        for line in lines:
            self.assertNotIn(KEY, line)
            self.assertNotIn(LEAK, line)

    async def test_soniox_logs_with_the_room(self) -> None:
        connection = providers.SonioxConnection(api_key="", language="tr", diarize=False, interim=True,
                                                on_error=None, room="123456")
        with self.assertLogs(PROVIDERS_LOGGER, level="WARNING") as logs:
            self.assertFalse(await connection.start())
        self.assertEqual(len(logs.records), 1)
        self.assertEqual(logs.records[0].levelno, logging.WARNING)
        self.assertIn("Soniox (room 123456): No Soniox API key", logs.output[0])


class DeepgramFinishNoiseTest(BoundedAsyncTestCase):
    async def asyncSetUp(self) -> None:
        pin_server_settings(self, server)

    @staticmethod
    def raw_connection() -> Any:
        options = DeepgramClientOptions(api_key="dg-test-not-a-key", options={"termination_exception_connect": True})
        return DeepgramClient("dg-test-not-a-key", options).listen.asyncwebsocket.v("1")

    async def finish_normally(self, connection: Any) -> None:
        # What start() leaves running: the listening task, which finish() cancels and waits for.
        connection._listen_thread = asyncio.create_task(asyncio.sleep(30))
        await asyncio.sleep(0)
        self.assertTrue(await connection.finish())

    async def test_without_the_filter_the_sdk_reports_a_normal_end_as_an_error(self) -> None:
        connection = self.raw_connection()
        with self.assertLogs(connection._logger, level="ERROR") as logs:
            await self.finish_normally(connection)
        self.assertTrue(any("tasks cancelled error" in line for line in logs.output))

    async def test_make_stt_drops_that_error_and_keeps_real_ones(self) -> None:
        async def on_error(message: str) -> None:
            pass

        connection = server.make_stt({"deepgram": "dg-test-not-a-key"}, "tr", diarize=False, interim=True,
                                     on_error=on_error, room="123456")
        with self.assertNoLogs(connection._logger, level="ERROR"):
            await self.finish_normally(connection)
        with self.assertLogs(connection._logger, level="ERROR") as logs:
            connection._logger.error("ConnectionClosed in AbstractAsyncWebSocketClient._listening with code %s: %s",
                                     1011, "internal error")
            connection._logger.error("tasks cancellation timed out: %s", "TimeoutError")
        self.assertEqual(len(logs.records), 2, "every other SDK error still passes")


if __name__ == "__main__":
    unittest.main()
