"""One translation's time limit (review round 7, T4), in Python and JS alike (no network or API keys).

- server.translate_text: TRANSLATION_TIMEOUT_S (30 s) bounds the whole translation, its one retry
  included. A hang returns None (a transient failure) at the limit after one request; a fast connection
  error is still retried within it. Runs the real OpenAI SDK (Session.get_openai_client) on an httpx
  MockTransport.
- The voice requests on the same client keep their own 10 s limit (TTS_ITEM_DEADLINE_S), no SDK retry.
- An answer with nothing to say (no text, only punctuation or a lone filler) is "", not None (a failure).
- static/js/personal-engine.js translateSegment: TRANSLATION_TIMEOUT_MS (30000) bounds every attempt
  together the same way; the JS checks run in Node and are skipped when Node isn't installed.

Run: python tests/test_translation_timeout.py   (or python -m unittest discover -s tests)
"""

from __future__ import annotations

import asyncio
import functools
import json
import subprocess
import sys
import time
import unittest
from pathlib import Path
from typing import Any, Callable, List
from unittest import mock

import httpx

TESTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TESTS_DIR.parent
for _p in (str(REPO_ROOT), str(TESTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import providers  # noqa: E402
import server  # noqa: E402
from _bounded import BoundedAsyncTestCase  # noqa: E402
from _node import NODE, needs_node  # noqa: E402
from _pinned_env import pin_server_settings  # noqa: E402

JS_ENGINE_PATH = REPO_ROOT / "static" / "js" / "personal-engine.js"


def _completion(content: Any) -> httpx.Response:
    return httpx.Response(200, json={
        "id": "chatcmpl-test", "object": "chat.completion", "created": 0, "model": "gpt-test",
        "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": content}}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12},
    })


class TranslateTextTimeLimitTest(BoundedAsyncTestCase):
    async def asyncSetUp(self) -> None:
        pin_server_settings(self, server)
        self.requests: List[httpx.Request] = []
        self.handler: Callable[[httpx.Request], Any] = lambda request: _completion("EN.")

        async def transport(request: httpx.Request) -> httpx.Response:
            self.requests.append(request)
            result = self.handler(request)
            return await result if asyncio.iscoroutine(result) else result

        # The real client from Session.get_openai_client, on a shared pool that talks to the fake transport.
        http_client = providers.new_openai_http_client(transport=httpx.MockTransport(transport))
        self.addAsyncCleanup(http_client.aclose)
        factory = functools.partial(server.AsyncOpenAI, base_url="http://openai.test/v1")
        for patcher in (mock.patch.object(server, "AsyncOpenAI", factory),
                        mock.patch.object(providers, "_openai_http_client", http_client)):
            patcher.start()
            self.addCleanup(patcher.stop)
        self.session = server.Session(id="975310", api_keys={"openai": "sk-test-not-a-key"})
        self.session.config = {"translation_model": "gpt-test"}

    async def asyncTearDown(self) -> None:
        proc = self.session.processor
        tasks = [t for t in (proc._worker_task, proc._delivery_task) if t is not None]
        proc.stop()
        await asyncio.gather(*tasks, return_exceptions=True)
        await self.session.close_openai_client()

    def limit(self, seconds: float) -> None:
        patcher = mock.patch.object(server, "TRANSLATION_TIMEOUT_S", seconds)
        patcher.start()
        self.addCleanup(patcher.stop)

    async def test_the_limit_is_thirty_seconds_per_request(self) -> None:
        self.assertEqual(server.TRANSLATION_TIMEOUT_S, 30.0)
        self.assertEqual(await server.translate_text("Merhaba.", self.session), "EN.")
        self.assertEqual(self.requests[0].extensions["timeout"]["read"], 30.0)

    async def test_a_hang_ends_at_the_limit_without_a_second_request(self) -> None:
        self.limit(0.3)

        async def hang(request: httpx.Request) -> httpx.Response:
            await asyncio.sleep(30)
            return _completion("too late")

        self.handler = hang
        started = time.monotonic()
        with self.assertLogs(server.logger, level="WARNING"):
            result = await server.translate_text("Merhaba.", self.session)
        elapsed = time.monotonic() - started
        self.assertIsNone(result, "a timeout is a transient failure")
        self.assertLess(elapsed, 0.6, "the retry must not double the wait")
        self.assertEqual(len(self.requests), 1)
        self.assertEqual(self.session.translation_context, [])
        usage = self.session.token_usage
        self.assertEqual((usage.requests, usage.failed), (0, 1), "the abandoned request is counted as failed")

    async def test_a_fast_connection_error_is_still_retried_within_the_limit(self) -> None:
        def fail_once(request: httpx.Request) -> httpx.Response:
            if len(self.requests) == 1:
                raise httpx.ConnectError("connection refused", request=request)
            return _completion("EN.")

        self.handler = fail_once
        self.assertEqual(await server.translate_text("Merhaba.", self.session), "EN.")
        self.assertEqual(len(self.requests), 2)
        usage = self.session.token_usage
        self.assertEqual((usage.requests, usage.failed), (1, 1), "the failed try isn't hidden by the retry")

    async def test_an_answer_with_no_text_is_not_a_failure(self) -> None:
        for content in ("", "  ", None, ",", " . ", "Um.", "…", "(…)"):  # "…": U+2026 (fix 24)
            with self.subTest(content=content):
                self.handler = lambda request, c=content: _completion(c)
                self.assertEqual(await server.translate_text("Eee, şey, yani…", self.session), "")
        self.assertEqual(self.session.translation_context, [])

    async def test_voice_requests_keep_their_own_limit(self) -> None:
        self.handler = lambda request: httpx.Response(200, content=b"ID3fake-mp3", headers={"content-type": "audio/mpeg"})
        client = self.session.get_openai_client()
        audio = await server.generate_openai_audio("Hello there.", "onyx", client, session=self.session)
        self.assertEqual(audio, b"ID3fake-mp3")
        self.assertEqual(self.requests[0].url.path, "/v1/audio/speech")
        self.assertEqual(self.requests[0].extensions["timeout"]["read"], server.TTS_ITEM_DEADLINE_S)
        self.assertEqual(server.TTS_ITEM_DEADLINE_S, 10.0)


JS_HARNESS = r"""
import { pathToFileURL } from 'node:url';

const [enginePath] = process.argv.slice(1);
const mod = await import(pathToFileURL(enginePath).href);
const { translateSegment, TRANSLATION_TIMEOUT_MS } = mod;

function ok(content) {
    return { ok: true, status: 200, json: async () => ({ choices: [{ message: { content } }] }) };
}

async function run(fetchImpl, timeoutMs) {
    const warnings = [];
    let attempts = 0;
    const started = Date.now();
    const result = await translateSegment({
        text: 'Merhaba.', apiKey: 'sk-test-not-a-key', model: 'gpt-test',
        timeoutMs, onWarning: (m) => warnings.push(m),
        fetchImpl: (url, init) => { attempts += 1; return fetchImpl(attempts, init); },
    });
    return { result, attempts, warnings: warnings.length, elapsed: Date.now() - started };
}

const hang = (attempt, init) => new Promise((resolve, reject) => {
    init.signal.addEventListener('abort', () => reject(init.signal.reason), { once: true });
});
const failOnce = async (attempt) => {
    if (attempt === 1) throw new TypeError('fetch failed');
    return ok('EN.');
};

process.stdout.write(JSON.stringify({
    limit: TRANSLATION_TIMEOUT_MS,
    hang: await run(hang, 300),
    fail_once: await run(failOnce, 3000),
    empty: await run(async () => ok(''), 3000),
    comma: await run(async () => ok(','), 3000),
    ellipsis: await run(async () => ok('…'), 3000),
}));
"""


@needs_node("JS translation time limit")
class TranslateSegmentTimeLimitTest(unittest.TestCase):
    js: dict = {}

    @classmethod
    def setUpClass(cls) -> None:
        proc = subprocess.run(
            [NODE, "--input-type=module", "-e", JS_HARNESS, str(JS_ENGINE_PATH)],
            capture_output=True, text=True, encoding="utf-8", check=False, timeout=60,
        )
        if proc.returncode != 0:
            raise AssertionError(f"Node harness exited {proc.returncode}:\n{proc.stdout}\n{proc.stderr}")
        cls.js = json.loads(proc.stdout)

    def test_the_limit_matches_the_server(self) -> None:
        self.assertEqual(self.js["limit"], round(server.TRANSLATION_TIMEOUT_S * 1000))

    def test_a_hang_ends_at_the_limit_without_a_second_request(self) -> None:
        hang = self.js["hang"]
        self.assertIsNone(hang["result"])
        self.assertEqual(hang["attempts"], 1)
        self.assertEqual(hang["warnings"], 1, "a timed-out segment still warns")
        self.assertLess(hang["elapsed"], 600, "the retry must not double the wait")

    def test_a_fast_connection_error_is_still_retried_within_the_limit(self) -> None:
        self.assertEqual(self.js["fail_once"]["result"], "EN.")
        self.assertEqual(self.js["fail_once"]["attempts"], 2)
        self.assertEqual(self.js["fail_once"]["warnings"], 0)

    def test_an_answer_with_no_text_is_not_a_failure(self) -> None:
        for name in ("empty", "comma", "ellipsis"):
            with self.subTest(answer=name):
                self.assertEqual(self.js[name]["result"], "")
                self.assertEqual(self.js[name]["warnings"], 0)


if __name__ == "__main__":
    unittest.main()
