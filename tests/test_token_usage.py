"""Token usage per session and prompt_cache_key (review round 6, C1). No network or API keys.

- providers.parse_usage reads prompt, cached, cache-write, completion and reasoning tokens from an
  SDK object or a dict; missing fields and odd values count 0. TokenUsage adds them up per request.
- chat_complete fills a TokenUsage it is given and sends prompt_cache_key: a short hash of the model
  and system prompt (stable for the same prompt, different for another; never the text itself; none
  without a system prompt). A 400 rejecting the key drops it, keeps the other parameters, and the
  translation still succeeds on the same model.
- The real translate_text adds to the room's totals, and the room logs one line (counts only) when it
  is discarded or the server shuts down: never from a host connection's cleanup, so a takeover or a
  reconnect can't log it twice.
- static/js/personal-engine.js: promptCacheKey == prompt_cache_key, parseUsage == parse_usage, the same
  summary(), the key and usage in translateSegment, the same 400 handling, and one console.info line
  per PersonalTranslatorSession.stop(). The JS checks run in Node and are skipped without it.

Run: python tests/test_token_usage.py -v   (or python -m unittest discover -s tests)
"""

from __future__ import annotations

import asyncio
import contextlib
import io
import json
import subprocess
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Dict, List
from unittest import mock

TESTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TESTS_DIR.parent
for _p in (str(REPO_ROOT), str(TESTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import openai  # noqa: E402
from openai.types import CompletionUsage  # noqa: E402
from openai.types.completion_usage import CompletionTokensDetails, PromptTokensDetails  # noqa: E402

import providers  # noqa: E402
import server  # noqa: E402
import test_host_takeover as takeover  # noqa: E402  (module import: its tests aren't collected here)
from _bounded import BoundedAsyncTestCase  # noqa: E402
from _node import NODE, needs_node  # noqa: E402
from _pinned_env import PINNED_PROVIDER_SETTINGS, pin_provider_settings, pin_server_settings  # noqa: E402
from test_prompt_parity import JS_ENGINE_PATH, PROMPT_CASES  # noqa: E402
from test_providers_fallback import status_error  # noqa: E402

PRIMARY = PINNED_PROVIDER_SETTINGS["TRANSLATION_MODEL"]
SYSTEM = "You are a translator. " * 40
MESSAGES = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": "Merhaba dünya."}]
REJECT_KEY_400 = "Unsupported parameter: 'prompt_cache_key' is not supported with this model."
USAGE_LINE = "Translation usage for room"


def sdk_usage(prompt: int, cached: int, completion: int, reasoning: int, cache_write: int = 0) -> CompletionUsage:
    return CompletionUsage(
        prompt_tokens=prompt, completion_tokens=completion, total_tokens=prompt + completion,
        prompt_tokens_details=PromptTokensDetails(cached_tokens=cached, cache_write_tokens=cache_write),
        completion_tokens_details=CompletionTokensDetails(reasoning_tokens=reasoning),
    )


class FakeOpenAIClient:
    """AsyncOpenAI.chat.completions.create stand-in; respond(kwargs) returns (text, usage) or an exception."""

    def __init__(self, respond: Callable[[Dict[str, Any]], Any]) -> None:
        self.api_key = "sk-test-not-a-real-key"
        self.calls: List[Dict[str, Any]] = []
        self._respond = respond
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    async def _create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        result = self._respond(kwargs)
        if isinstance(result, BaseException):
            raise result
        text, usage = result
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=text))], usage=usage)

    def cache_keys(self) -> List[Any]:
        return [c.get("extra_body", {}).get("prompt_cache_key") for c in self.calls]


# Usage shapes (also sent to the JS harness, so only dicts and None there)
USAGE_DICT_CASES: List[Any] = [
    {"prompt_tokens": 1895, "completion_tokens": 42, "prompt_tokens_details": {"cached_tokens": 1792, "cache_write_tokens": 103},
     "completion_tokens_details": {"reasoning_tokens": 0}},
    {"prompt_tokens": 1200, "completion_tokens": 30},                                   # no details at all
    {"prompt_tokens": 900, "completion_tokens": 12, "prompt_tokens_details": None, "completion_tokens_details": None},
    {"prompt_tokens": 1024, "completion_tokens": 7, "prompt_tokens_details": {"cached_tokens": 0},
     "completion_tokens_details": {"reasoning_tokens": 64}},
    {"prompt_tokens": "1000", "completion_tokens": True, "prompt_tokens_details": {"cached_tokens": -5},
     "completion_tokens_details": {"reasoning_tokens": 3.0}},                         # odd values
    {},
    None,
]
USAGE_DICT_EXPECTED = [
    {"prompt": 1895, "cached": 1792, "cache_write": 103, "completion": 42, "reasoning": 0},
    {"prompt": 1200, "cached": 0, "cache_write": 0, "completion": 30, "reasoning": 0},
    {"prompt": 900, "cached": 0, "cache_write": 0, "completion": 12, "reasoning": 0},
    {"prompt": 1024, "cached": 0, "cache_write": 0, "completion": 7, "reasoning": 64},
    {"prompt": 0, "cached": 0, "cache_write": 0, "completion": 0, "reasoning": 3},
    {"prompt": 0, "cached": 0, "cache_write": 0, "completion": 0, "reasoning": 0},
    {"prompt": 0, "cached": 0, "cache_write": 0, "completion": 0, "reasoning": 0},
]
# requests=7, prompt=5019, cached=1792 -> 35.7...% -> 36%
SUMMARY_ALL_CASES = ("requests=7 prompt=5019 cached=1792 cache_hit=36% cache_write=103 "
                     "completion=91 reasoning=67")


class ParseUsageTest(unittest.TestCase):
    def test_sdk_objects(self) -> None:
        self.assertEqual(providers.parse_usage(sdk_usage(1895, 1792, 42, 5, cache_write=103)),
                         {"prompt": 1895, "cached": 1792, "cache_write": 103, "completion": 42, "reasoning": 5})
        # The SDK leaves the details as None when the API omits them.
        bare = CompletionUsage(prompt_tokens=700, completion_tokens=9, total_tokens=709)
        self.assertEqual(providers.parse_usage(bare),
                         {"prompt": 700, "cached": 0, "cache_write": 0, "completion": 9, "reasoning": 0})
        loose = SimpleNamespace(prompt_tokens=10, prompt_tokens_details=SimpleNamespace(cached_tokens=None))
        self.assertEqual(providers.parse_usage(loose),
                         {"prompt": 10, "cached": 0, "cache_write": 0, "completion": 0, "reasoning": 0})

    def test_dicts_missing_fields_and_odd_values(self) -> None:
        for raw, expected in zip(USAGE_DICT_CASES, USAGE_DICT_EXPECTED):
            with self.subTest(raw=raw):
                self.assertEqual(providers.parse_usage(raw), expected)
        self.assertEqual(providers.parse_usage("not usage")["prompt"], 0)

    def test_totals_and_summary(self) -> None:
        totals = providers.TokenUsage()
        self.assertEqual(totals.summary(), "requests=0 prompt=0 cached=0 cache_hit=n/a cache_write=0 completion=0 reasoning=0")
        for raw in USAGE_DICT_CASES:
            totals.add(raw)
        self.assertEqual(totals.summary(), SUMMARY_ALL_CASES)
        half = providers.TokenUsage()
        half.add({"prompt_tokens": 400, "prompt_tokens_details": {"cached_tokens": 2}})  # 0.5% rounds up
        self.assertIn("cache_hit=1%", half.summary())


class PromptCacheKeyTest(unittest.TestCase):
    def test_stable_short_hash_of_model_and_prompt(self) -> None:
        key = providers.prompt_cache_key(PRIMARY, SYSTEM)
        self.assertRegex(key, r"^rt-[0-9a-f]{16}$")
        self.assertEqual(key, providers.prompt_cache_key(PRIMARY, SYSTEM))
        self.assertNotEqual(key, providers.prompt_cache_key(PRIMARY, SYSTEM + "Glossary: Haşir -> Hashr."))
        self.assertNotEqual(key, providers.prompt_cache_key("gpt-4o-mini", SYSTEM))
        self.assertEqual(providers.prompt_cache_key(PRIMARY, ""), "")
        prompts = {providers.prompt_cache_key(PRIMARY, server.build_system_prompt(s, t, u)) for s, t, u in PROMPT_CASES}
        self.assertEqual(len(prompts), len(PROMPT_CASES))


class ChatCompleteUsageAndCacheKeyTest(BoundedAsyncTestCase):
    def setUp(self) -> None:
        pin_provider_settings(self)
        patcher = mock.patch.object(providers, "_model_quirks", {})
        patcher.start()
        self.addCleanup(patcher.stop)
        self.stdout = io.StringIO()
        redirect = contextlib.redirect_stdout(self.stdout)
        redirect.__enter__()
        self.addCleanup(redirect.__exit__, None, None, None)

    async def test_usage_adds_up_across_calls_and_the_key_is_sent(self) -> None:
        replies = [("one", sdk_usage(1895, 0, 40, 0, cache_write=1895)), ("two", sdk_usage(1900, 1792, 38, 0)),
                   ("three", {"prompt_tokens": 1890, "completion_tokens": 35,
                              "prompt_tokens_details": {"cached_tokens": 1792}})]
        client = FakeOpenAIClient(lambda kw: replies.pop(0))
        totals = providers.TokenUsage()

        results = [await providers.chat_complete(client, MESSAGES, usage=totals) for _ in range(3)]

        self.assertEqual(results, ["one", "two", "three"])
        self.assertEqual((totals.requests, totals.prompt, totals.cached, totals.cache_write, totals.completion),
                         (3, 5685, 3584, 1895, 113))
        self.assertEqual(totals.summary(), "requests=3 prompt=5685 cached=3584 cache_hit=63% cache_write=1895 "
                                           "completion=113 reasoning=0")
        key = providers.prompt_cache_key(PRIMARY, SYSTEM)
        self.assertEqual(client.cache_keys(), [key] * 3)
        # The other parameters are as before.
        self.assertEqual(client.calls[0]["extra_body"]["reasoning_effort"], "none")
        self.assertEqual(client.calls[0]["extra_body"]["max_completion_tokens"], 500)
        self.assertNotIn("prompt_cache_retention", client.calls[0]["extra_body"])

    async def test_key_follows_the_prompt_and_is_absent_without_a_system_prompt(self) -> None:
        client = FakeOpenAIClient(lambda kw: ("ok", None))
        other = [{"role": "system", "content": SYSTEM + "Topic: optics."}, MESSAGES[1]]
        await providers.chat_complete(client, MESSAGES)
        await providers.chat_complete(client, other)
        await providers.chat_complete(client, [{"role": "user", "content": "Reply with: ok"}])  # the key check
        keys = client.cache_keys()
        self.assertEqual(keys[:2], [providers.prompt_cache_key(PRIMARY, SYSTEM),
                                    providers.prompt_cache_key(PRIMARY, other[0]["content"])])
        self.assertNotEqual(keys[0], keys[1])
        self.assertIsNone(keys[2])
        self.assertNotIn("translator", json.dumps(keys))

    async def test_a_response_without_usage_still_counts_as_a_request(self) -> None:
        client = FakeOpenAIClient(lambda kw: ("ok", None))
        totals = providers.TokenUsage()
        self.assertEqual(await providers.chat_complete(client, MESSAGES, usage=totals), "ok")
        self.assertEqual((totals.requests, totals.prompt), (1, 0))

    async def test_400_rejecting_the_key_keeps_the_other_parameters_and_the_model(self) -> None:
        def respond(kw: Dict[str, Any]) -> Any:
            if "prompt_cache_key" in kw.get("extra_body", {}):
                return status_error(openai.BadRequestError, 400, REJECT_KEY_400)
            return ("translated", sdk_usage(1895, 0, 40, 0))

        client = FakeOpenAIClient(respond)
        totals = providers.TokenUsage()

        self.assertEqual(await providers.chat_complete(client, MESSAGES, usage=totals), "translated")
        self.assertEqual([c["model"] for c in client.calls], [PRIMARY, PRIMARY], "no fallback to another model")
        retry = client.calls[1]
        self.assertNotIn("prompt_cache_key", retry["extra_body"])
        self.assertEqual(retry["extra_body"]["reasoning_effort"], "none")
        self.assertEqual(retry["extra_body"]["max_completion_tokens"], 500)
        self.assertEqual(retry["temperature"], 0.3)
        self.assertEqual(totals.requests, 1, "only the answered request is counted")
        self.assertEqual(totals.failed, 1, "the refused one is counted as failed")
        self.assertEqual(totals.models, {PRIMARY: 1})

        # Remembered: the next request goes without the key straight away.
        await providers.chat_complete(client, MESSAGES)
        self.assertEqual(len(client.calls), 3)
        self.assertNotIn("prompt_cache_key", client.calls[2]["extra_body"])

    async def test_every_rejectable_parameter_can_be_dropped_in_one_call(self) -> None:
        legacy_style = "gpt-4.1"  # starts with max_tokens, so it can learn all four quirks
        errors = {
            "prompt_cache_key": REJECT_KEY_400,
            "max_tokens": "Unsupported parameter: 'max_tokens'. Use 'max_completion_tokens' instead.",
            "temperature": "Unsupported value: 'temperature' does not support 0.3 with this model.",
            "reasoning_effort": "Unrecognized request argument supplied: reasoning_effort",
        }
        providers._quirks_for(legacy_style)["reasoning"] = True

        def respond(kw: Dict[str, Any]) -> Any:
            sent = {**kw, **kw.get("extra_body", {})}
            for name, message in errors.items():
                if name in sent:
                    return status_error(openai.BadRequestError, 400, message)
            return ("ok", None)

        client = FakeOpenAIClient(respond)
        self.assertEqual(await providers.chat_complete(client, MESSAGES, model=legacy_style), "ok")
        self.assertEqual([c["model"] for c in client.calls], [legacy_style] * 5)


class TranslateTextUsageTest(BoundedAsyncTestCase):
    """The real translate_text and chat_complete with a fake client, and the once-per-room log line."""

    async def asyncSetUp(self) -> None:
        pin_server_settings(self, server)
        patcher = mock.patch.object(providers, "_model_quirks", {})
        patcher.start()
        self.addCleanup(patcher.stop)
        self.session = server.Session(id="246810")
        self.session.config = {"source_lang_name": "Turkish", "target_lang_name": "English",
                               "user_context": "Topic: Risale-i Nur lectures."}
        self.client = FakeOpenAIClient(lambda kw: ("EN.", sdk_usage(1895, 1792, 40, 0, cache_write=103)))
        self.session.get_openai_client = lambda: self.client
        patcher = mock.patch.multiple(server, sessions={self.session.id: self.session}, _recently_ended_codes={})
        patcher.start()
        self.addCleanup(patcher.stop)

    async def asyncTearDown(self) -> None:
        proc = self.session.processor
        tasks = [t for t in (proc._worker_task, proc._delivery_task) if t is not None]
        proc.stop()
        await asyncio.gather(*tasks, return_exceptions=True)

    async def test_translations_add_to_the_room_and_it_logs_once_with_counts_only(self) -> None:
        for text in ("Merhaba.", "Bu durum adaletli,", "münasip düşmüyor."):
            self.assertEqual(await server.translate_text(text, self.session, history=[]), "EN.")
        self.assertEqual(self.session.token_usage.requests, 3)
        system_prompt = server.build_system_prompt("Turkish", "English", "Topic: Risale-i Nur lectures.")
        self.assertEqual(self.client.cache_keys(), [providers.prompt_cache_key(PRIMARY, system_prompt)] * 3)

        with self.assertLogs(server.logger, level="INFO") as logs:
            self.assertTrue(await server.discard_session_if_idle(self.session, force=True))
            await server.discard_session_if_idle(self.session, force=True)  # a second discard of the same room
            await server._cleanup_expired_sessions()
        lines = [r.getMessage() for r in logs.records if USAGE_LINE in r.getMessage()]
        self.assertEqual(lines, ["Translation usage for room 246810 in total (room ended): requests=3 prompt=5685 "
                                 "cached=5376 cache_hit=95% cache_write=309 completion=120 reasoning=0 failed=0 "
                                 f"translation_models={PRIMARY}(3) voice_models=none max_listener_lag_s=none"])
        for secret_or_text in ("Merhaba", "Risale", self.client.api_key, "rt-"):
            self.assertNotIn(secret_or_text, lines[0])

    async def test_shutdown_logs_open_rooms_once_and_unused_rooms_not_at_all(self) -> None:
        await server.translate_text("Merhaba.", self.session, history=[])
        idle = server.Session(id="135791")
        server.sessions[idle.id] = idle
        with self.assertLogs(server.logger, level="INFO") as logs, contextlib.redirect_stdout(io.StringIO()):
            async with server.lifespan(server.app):
                pass
            await server.discard_session_if_idle(self.session, force=True)
        lines = [r.getMessage() for r in logs.records if USAGE_LINE in r.getMessage()]
        self.assertEqual(len(lines), 1)
        self.assertTrue(lines[0].startswith("Translation usage for room 246810 in total (room ended): requests=1 "))


class TakeoverUsageLogTest(takeover.HostTakeoverTestBase):
    """Every host connection that ends (taken over or not) logs what the room used since its last usage
    line; discarding the room logs its total once."""

    async def test_a_line_per_host_connection_and_the_total_once(self) -> None:
        with self.assertLogs(server.logger, level="INFO") as logs:
            a = takeover.FakeHostSocket("A", self.config())
            a_task = await self.connect_live(a)
            self.session.token_usage.add(sdk_usage(1895, 0, 40, 0))
            # Listener lag reports: each line has the largest since the line before, the total the room's.
            server.record_listener_lag(self.session, 1, server.LagReport(2.5, 9.0, 0), 100.0)
            server.record_listener_lag(self.session, 2, server.LagReport(6.0, 12.0, 0), 105.0)
            b = takeover.FakeHostSocket("B", self.config())
            b_task = await self.connect_live(b)
            await asyncio.wait_for(a_task, timeout=2.0)  # the old connection's cleanup has run
            self.session.token_usage.add(sdk_usage(1900, 1792, 38, 0))
            self.session.token_usage.failed += 1         # e.g. a timed-out request
            self.session.voice_models["gpt-4o-mini-tts"] = 2
            server.record_listener_lag(self.session, 1, server.LagReport(3.5, 9.0, 0), 130.0)
            await self.end(b, b_task)                     # the owner's connection ends normally
            await self.settle()
            c = takeover.FakeHostSocket("C", self.config())
            await self.end(c, await self.connect_live(c))  # a connection that used nothing logs nothing
            during_host_cleanup = [r.getMessage() for r in logs.records if USAGE_LINE in r.getMessage()]

            self.session.listener_ws_set.clear()          # the last listener leaves; the room is reaped
            self.assertTrue(await server.discard_session_if_idle(self.session, force=True))
            await server.discard_session_if_idle(self.session, force=True)
        room = takeover.ROOM
        self.assertEqual(during_host_cleanup, [
            f"Translation usage for room {room} since its last usage line (a host connection ended): requests=1 "
            "prompt=1895 cached=0 cache_hit=0% cache_write=0 completion=40 reasoning=0 failed=0 "
            "translation_models=none voice_models=none max_listener_lag_s=24.0",
            f"Translation usage for room {room} since its last usage line (a host connection ended): requests=1 "
            "prompt=1900 cached=1792 cache_hit=94% cache_write=0 completion=38 reasoning=0 failed=1 "
            "translation_models=none voice_models=gpt-4o-mini-tts(2) max_listener_lag_s=21.5",
        ])
        lines = [r.getMessage() for r in logs.records if USAGE_LINE in r.getMessage()]
        self.assertEqual(lines[2:], [f"Translation usage for room {room} in total (room ended): requests=2 prompt=3795 "
                                     "cached=1792 cache_hit=47% cache_write=0 completion=78 reasoning=0 failed=1 "
                                     "translation_models=none voice_models=gpt-4o-mini-tts(2) "
                                     "max_listener_lag_s=24.0"])


# ---------------------------------------------------------------------------------------------
# JS (Node)
# ---------------------------------------------------------------------------------------------

JS_HARNESS = r"""
import fs from 'node:fs';
import { pathToFileURL } from 'node:url';

const [enginePath] = process.argv.slice(1);
const input = JSON.parse(fs.readFileSync(0, 'utf8'));
const mod = await import(pathToFileURL(enginePath).href);
const { promptCacheKey, parseUsage, TokenUsage, translateSegment, PersonalTranslatorSession, clearCaches } = mod;

const okBody = (content, usage) => ({ ok: true, status: 200, json: async () => ({ choices: [{ message: { content } }], usage }) });
const usageRow = (u) => ({ prompt: u.prompt, cached: u.cached, cache_write: u.cacheWrite, completion: u.completion, reasoning: u.reasoning });

const out = { keys: [], usage: [], summary: null, translate: null, reject: null, session: null };

for (const [model, prompt] of input.key_cases) {
    out.keys.push(await promptCacheKey(model, prompt));
}
out.usage = input.usage_cases.map((u) => usageRow(parseUsage(u)));
const totals = new TokenUsage();
input.usage_cases.forEach((u) => totals.add(u));
out.summary = [new TokenUsage().summary(), totals.summary()];

{   // translateSegment: the key is sent and usage adds up
    clearCaches();
    const bodies = [];
    const usage = new TokenUsage();
    const replies = input.translate_usage.slice();
    const fetchImpl = async (url, init) => { bodies.push(JSON.parse(init.body)); return okBody('EN.', replies.shift()); };
    for (const text of ['Merhaba.', 'Bu durum adaletli,']) {
        await translateSegment({ text, sourceLangName: 'Turkish', targetLangName: 'English', userContext: input.context,
                                 apiKey: 'sk-test-not-a-key', model: input.model, fetchImpl, usage });
    }
    out.translate = { keys: bodies.map((b) => b.prompt_cache_key ?? null), systems: bodies.map((b) => b.messages[0].content),
                      summary: usage.summary(), hasRetention: bodies.some((b) => 'prompt_cache_retention' in b) };
}

{   // a 400 rejecting the key: dropped, other parameters kept, same model, translation succeeds
    clearCaches();
    const bodies = [];
    const fetchImpl = async (url, init) => {
        const body = JSON.parse(init.body);
        bodies.push(body);
        if ('prompt_cache_key' in body) {
            return { ok: false, status: 400, text: async () => JSON.stringify({ error: { message: input.reject_message } }) };
        }
        return okBody('translated', { prompt_tokens: 10 });
    };
    const usage = new TokenUsage();
    const result = await translateSegment({ text: 'Merhaba.', apiKey: 'sk-test-not-a-key', model: input.model,
                                            fetchImpl, usage });
    await translateSegment({ text: 'Tekrar.', apiKey: 'sk-test-not-a-key', model: input.model, fetchImpl });
    out.reject = { result, models: bodies.map((b) => b.model), keys: bodies.map((b) => 'prompt_cache_key' in b),
                   retry: bodies[1], requests: usage.requests };
}

{   // PersonalTranslatorSession: one console.info line per stop()
    clearCaches();
    const logged = [];
    const origInfo = console.info;
    console.info = (...args) => logged.push(args.join(' '));
    let session = null;
    const replies = input.translate_usage.slice();
    session = new PersonalTranslatorSession({
        keys: { openai: 'sk-test-not-a-key', deepgram: 'dg-test-not-a-key' },
        translationModel: input.model,
        fetchImpl: async () => { session._running = false; return okBody('EN.', replies.shift()); },  // stop before any voice
    });
    for (const text of ['Merhaba.', 'Bu durum adaletli,']) {
        session._running = true;
        session._enqueue({ content: text, history: [], endsSentence: true, sourceSpanSec: 2 });
        for (let i = 0; i < 400 && session._processing; i++) {
            await new Promise((r) => setTimeout(r, 5));
        }
    }
    await session.stop();
    await session.stop();
    console.info = origInfo;
    out.session = logged;
}

process.stdout.write(JSON.stringify(out));
"""


@needs_node("JS token usage / cache key parity")
class JsTokenUsageParityTest(unittest.TestCase):
    js: Dict[str, Any] = {}
    CONTEXT = "Topic: Risale-i Nur lectures. Keep 'Üstad' as Ustad."
    TRANSLATE_USAGE = [
        {"prompt_tokens": 1895, "completion_tokens": 40, "prompt_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 1895}},
        {"prompt_tokens": 1900, "completion_tokens": 38, "prompt_tokens_details": {"cached_tokens": 1792},
         "completion_tokens_details": {"reasoning_tokens": 0}},
    ]

    @classmethod
    def setUpClass(cls) -> None:
        prompts = [server.build_system_prompt(s, t, u) for s, t, u in PROMPT_CASES]
        cls.key_cases = [[model, p] for model in (PRIMARY, "gpt-4o-mini") for p in prompts] + [[PRIMARY, ""]]
        payload = json.dumps({
            "key_cases": cls.key_cases, "usage_cases": USAGE_DICT_CASES, "translate_usage": cls.TRANSLATE_USAGE,
            "context": cls.CONTEXT, "model": PRIMARY, "reject_message": REJECT_KEY_400,
        }, ensure_ascii=False)
        proc = subprocess.run(
            [NODE, "--input-type=module", "-e", JS_HARNESS, str(JS_ENGINE_PATH)],
            input=payload, capture_output=True, text=True, encoding="utf-8", check=False, timeout=60,
        )
        if proc.returncode != 0:
            raise AssertionError(f"Node harness exited {proc.returncode}:\n{proc.stdout}\n{proc.stderr}")
        cls.js = json.loads(proc.stdout)

    def test_cache_key_matches_python(self) -> None:
        self.assertEqual(len(self.js["keys"]), len(self.key_cases))
        for (model, prompt), js_key in zip(self.key_cases, self.js["keys"]):
            with self.subTest(model=model, prompt=prompt[:40]):
                self.assertEqual(js_key, providers.prompt_cache_key(model, prompt))

    def test_usage_parsing_and_summary_match_python(self) -> None:
        self.assertEqual(self.js["usage"], USAGE_DICT_EXPECTED)
        self.assertEqual(self.js["summary"], [providers.TokenUsage().summary(), SUMMARY_ALL_CASES])

    def test_translate_segment_sends_the_key_and_adds_usage(self) -> None:
        sent = self.js["translate"]
        system_prompt = server.build_system_prompt("Turkish", "English", self.CONTEXT)
        self.assertEqual(sent["systems"], [system_prompt] * 2)
        self.assertEqual(sent["keys"], [providers.prompt_cache_key(PRIMARY, system_prompt)] * 2)
        self.assertFalse(sent["hasRetention"])
        expected = providers.TokenUsage()
        for raw in self.TRANSLATE_USAGE:
            expected.add(raw)
        self.assertEqual(sent["summary"], expected.summary())

    def test_400_rejecting_the_key_keeps_the_other_parameters(self) -> None:
        rej = self.js["reject"]
        self.assertEqual(rej["result"], "translated")
        self.assertEqual(rej["models"], [PRIMARY] * 3, "no fallback to another model")
        self.assertEqual(rej["keys"], [True, False, False], "dropped and remembered")
        self.assertEqual(rej["retry"]["reasoning_effort"], "none")
        self.assertEqual(rej["retry"]["max_completion_tokens"], 500)
        self.assertEqual(rej["retry"]["temperature"], 0.2)
        self.assertEqual(rej["requests"], 1)

    def test_session_stop_logs_one_line(self) -> None:
        expected = providers.TokenUsage()
        for raw in self.TRANSLATE_USAGE:
            expected.add(raw)
        self.assertEqual(self.js["session"], [f"Translation usage (Personal session): {expected.summary()}"])


if __name__ == "__main__":
    unittest.main()
