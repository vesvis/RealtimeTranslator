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
import json
import logging
import os
import subprocess
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict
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


# Imports server.py with LOG_LEVEL=DEBUG and no .env in a fresh interpreter, then drives every library
# that logs a key or a transcript at DEBUG, all on this machine: a websockets handshake with the key in a
# header and a frame holding it (Deepgram's and Soniox's shapes), the OpenAI SDK and httpx on a mock
# transport, and make_stt's real Deepgram SDK stream against a local socket. Prints the log levels.
_DEBUG_LOG_PROBE = r"""
import asyncio, json, logging, sys
import dotenv
dotenv.load_dotenv = lambda *args, **kwargs: False  # no .env: only this process's environment
sys.path.insert(0, sys.argv[1])
SECRET = sys.argv[2]
import httpx, openai, websockets
import server
try:
    from websockets.asyncio.client import connect
    HEADERS = "additional_headers"
except ImportError:  # websockets 12, as the Deepgram SDK does
    from websockets.legacy.client import connect
    HEADERS = "extra_headers"


async def main():
    async def handler(ws, *args):
        async for _ in ws:
            pass

    async with websockets.serve(handler, "127.0.0.1", 0) as listening:
        port = listening.sockets[0].getsockname()[1]
        async with connect(f"ws://127.0.0.1:{port}/v1/listen", **{HEADERS: {"Authorization": f"Token {SECRET}"}}) as ws:
            await ws.send(json.dumps({"api_key": SECRET}))

        def answer(request):
            return httpx.Response(200, json={
                "id": "chatcmpl-test", "object": "chat.completion", "created": 0, "model": "gpt-test",
                "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "ok"}}]})

        client = openai.AsyncOpenAI(api_key=SECRET, base_url="http://openai.test/v1", max_retries=0,
                                    http_client=httpx.AsyncClient(transport=httpx.MockTransport(answer)))
        await client.chat.completions.create(model="gpt-test", messages=[{"role": "user", "content": SECRET}])
        await client.close()
        async with httpx.AsyncClient(transport=httpx.MockTransport(answer)) as rest:
            await rest.get("http://deepgram.test/v1/projects", headers={"Authorization": f"Token {SECRET}"})

        async def on_error(message):
            pass

        stream = server.make_stt({"deepgram": SECRET}, "tr", diarize=False, interim=True, on_error=on_error)
        stream._websocket_url = f"ws://127.0.0.1:{port}/v1/listen"
        started = await stream.start(server.stt_options("tr", diarize=False, interim=True))
        await stream.finish()

    print(json.dumps({
        "root": logging.getLogger().getEffectiveLevel(),
        "libraries": {name: logging.getLogger(name).getEffectiveLevel() for name in server.PROVIDER_LIBRARY_LOGGERS},
        "deepgram_stream": stream._logger.getEffectiveLevel(),
        "deepgram_started": started,
    }))


asyncio.run(main())
"""


class ProviderLibraryLogLevelTest(unittest.TestCase):
    """At LOG_LEVEL=DEBUG the provider libraries log WARNING and above only, unless LOG_PROVIDER_DEBUG=1
    (unsafe: the same run then shows the key in the log, which proves the probe reaches the leaks)."""

    SECRET = "sk-DEBUG-LOG-SENTINEL-7f3a"

    @classmethod
    def probe(cls, opt_in: bool) -> Dict[str, Any]:
        # Importing server loads a .env into this process, so its provider keys are left out too: the
        # probe logs at DEBUG, and a failure message carries its stderr.
        env = {k: v for k, v in os.environ.items()
               if k not in ("LOG_PROVIDER_DEBUG", "OPENAI_LOG", "DEEPGRAM_LOGGING", "STT_PROVIDER")
               and not k.upper().endswith("_API_KEY")}
        env.update(LOG_LEVEL="DEBUG", TRANSLATOR_TIER="premium", PYTHONIOENCODING="utf-8")
        if opt_in:
            env["LOG_PROVIDER_DEBUG"] = "1"
        run = subprocess.run([sys.executable, "-c", _DEBUG_LOG_PROBE, str(REPO_ROOT), cls.SECRET],
                             cwd=str(REPO_ROOT), env=env, capture_output=True, text=True, encoding="utf-8",
                             timeout=120)
        if run.returncode != 0:
            raise AssertionError(f"the probe failed:\n{run.stderr[-3000:]}")
        return {"log": run.stdout + run.stderr, **json.loads(run.stdout.strip().splitlines()[-1])}

    @classmethod
    def setUpClass(cls) -> None:
        cls.pinned = cls.probe(opt_in=False)
        cls.opted_in = cls.probe(opt_in=True)

    def test_debug_logging_shows_no_key_or_transcript(self) -> None:
        self.assertEqual(self.pinned["root"], logging.DEBUG, "the probe runs at LOG_LEVEL=DEBUG")
        self.assertTrue(self.pinned["deepgram_started"], "the Deepgram SDK stream ran")
        self.assertNotIn(self.SECRET, self.pinned["log"])

    def test_the_provider_libraries_log_warnings_only(self) -> None:
        self.assertEqual(set(self.pinned["libraries"]), {"websockets", "httpx", "httpcore", "openai", "deepgram"})
        for name, level in self.pinned["libraries"].items():
            self.assertEqual(level, logging.WARNING, name)
        self.assertEqual(self.pinned["deepgram_stream"], logging.WARNING, "the Deepgram SDK's own logger")

    def test_the_unsafe_opt_in_follows_log_level_and_the_probe_reaches_the_leaks(self) -> None:
        for name, level in self.opted_in["libraries"].items():
            self.assertEqual(level, logging.DEBUG, name)
        self.assertEqual(self.opted_in["deepgram_stream"], logging.DEBUG)
        log = self.opted_in["log"]
        self.assertIn(f"Authorization: Token {self.SECRET}", log, "the websockets handshake")
        self.assertIn(f"combined_headers: {{'Accept': 'application/json', 'Authorization': 'Token {self.SECRET}'",
                      log, "the Deepgram SDK's headers")
        self.assertIn(f"'content': '{self.SECRET}'", log, "the OpenAI SDK's request (a transcript)")


if __name__ == "__main__":
    unittest.main()
