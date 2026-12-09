"""Provider calls (review round 7, C1 and Q5): one translation model, the voice fallback, retries (no network).

- providers.chat_complete uses one model only. A 403/404 naming it (the account can't use it) is raised
  after one request, and classify_exception calls it a "model" failure; a 400 naming a parameter adapts
  and retries the same model; any other 400 fails that request only. A failure classify_failure calls
  retryable (plain 429, 5xx, network error) is sent once more on the same model; a fatal one
  (insufficient_quota, a refused key) never is, by us or by the SDK (max_retries=0).
- server.translate_text with the real OpenAI SDK (Session.get_openai_client) on an httpx MockTransport:
  insufficient_quota and model refusals send exactly one request and raise ProviderFailure naming the
  model; a 400 sends one request and is transient. In the pipeline a model refusal is one sticky host
  error naming the model plus the listener notice, and a 400 is carried into the next chunk; every
  request goes to the configured model.
- providers.test_key("openai"): one request, on TRANSLATION_MODEL only; a 403/404 is "invalid" and names
  the model.
- server.generate_openai_audio: gpt-4o-mini-tts refused, so tts-1 is used: logged with the room and both
  models, the host warned once per room, and the room's usage line names the models used.
- static/js/personal-engine.js (Node, skipped without it): translateSegment and PersonalTranslatorSession
  do the same: a model refusal goes to onError and stops the session with no further request, a 400 is
  a per-segment warning, insufficient_quota is sent once, and the tts-1 notice comes once per session.

Run: python tests/test_providers_fallback.py   (or python -m unittest discover -s tests)
"""

from __future__ import annotations

import asyncio
import contextlib
import io
import json
import subprocess
import sys
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Optional
from unittest import mock

TESTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TESTS_DIR.parent
for _p in (str(REPO_ROOT), str(TESTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import httpx  # noqa: E402
import openai  # noqa: E402

import providers  # noqa: E402
import server  # noqa: E402
from _bounded import BoundedAsyncTestCase, wait_until  # noqa: E402
from _fakes import FAKE_AUDIO, FakeSocket  # noqa: E402
from _node import NODE, needs_node  # noqa: E402
from _pinned_env import PINNED_PROVIDER_SETTINGS, pin_provider_settings, pin_server_settings  # noqa: E402

PRIMARY = PINNED_PROVIDER_SETTINGS["TRANSLATION_MODEL"]
MESSAGES = [{"role": "system", "content": "Translate."}, {"role": "user", "content": "Merhaba dünya."}]
JS_ENGINE_PATH = REPO_ROOT / "static" / "js" / "personal-engine.js"
TEST_KEY = "sk-test-not-a-key"


def error_body(message: str, code: str, type_: str = "invalid_request_error") -> Dict[str, Any]:
    return {"error": {"message": message, "type": type_, "param": None, "code": code}}


BODIES = {
    "model_404": error_body(f"The model `{PRIMARY}` does not exist or you do not have access to it.", "model_not_found"),
    "model_403": error_body(f"Project `proj_test` does not have access to model `{PRIMARY}`", "model_not_found"),
    "quota_429": error_body("You exceeded your current quota, please check your plan and billing details.",
                            "insufficient_quota", "insufficient_quota"),
    "rate_429": error_body("Rate limit reached for requests per min (RPM). Please try again in 20ms.",
                           "rate_limit_exceeded", "requests"),
    "auth_401": error_body("Incorrect API key provided.", "invalid_api_key"),
    "bad_400": error_body("This model's maximum context length is 128000 tokens.", "context_length_exceeded"),
    "tts_model_404": error_body("The model `gpt-4o-mini-tts` does not exist or you do not have access to it.",
                                "model_not_found"),
}


def status_error(cls: type, status: int, message: str) -> openai.APIStatusError:
    request = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")
    return cls(message, response=httpx.Response(status, request=request), body=None)


def completion(content: str = "EN.") -> httpx.Response:
    return httpx.Response(200, json={
        "id": "chatcmpl-test", "object": "chat.completion", "created": 0, "model": PRIMARY,
        "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": content}}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12},
    })


class FakeOpenAIClient:
    """Mimics AsyncOpenAI.chat.completions.create; respond(kwargs) returns text or an exception."""

    def __init__(self, respond: Callable[[Dict[str, Any]], Any], api_key: str = "sk-test-not-a-real-key") -> None:
        self.api_key = api_key
        self.calls: List[Dict[str, Any]] = []
        self._respond = respond
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    async def _create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        result = self._respond(kwargs)
        if isinstance(result, BaseException):
            raise result
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=result))])

    def models(self) -> List[str]:
        return [c["model"] for c in self.calls]


def no_retry_wait(testcase: unittest.TestCase) -> None:
    for name, value in (("_model_quirks", {}), ("TRANSLATION_RETRY_BACKOFF_S", 0.0), ("_TTS_RETRY_BACKOFFS", (0.0, 0.0))):
        patcher = mock.patch.object(providers, name, value)
        patcher.start()
        testcase.addCleanup(patcher.stop)


# ---------------------------------------------------------------------------------------------
# chat_complete with a fake client
# ---------------------------------------------------------------------------------------------


class ChatCompleteTest(BoundedAsyncTestCase):
    def setUp(self) -> None:
        pin_provider_settings(self)
        no_retry_wait(self)

    async def test_a_model_the_account_cant_use_is_raised_after_one_request(self) -> None:
        for cls, status, body in ((openai.NotFoundError, 404, BODIES["model_404"]),
                                  (openai.PermissionDeniedError, 403, BODIES["model_403"])):
            with self.subTest(status=status):
                client = FakeOpenAIClient(lambda kw, c=cls, s=status, b=body: status_error(c, s, json.dumps(b)))
                for _ in range(2):  # nothing is remembered and no other model is tried, then or later
                    with self.assertRaises(cls) as ctx:
                        await providers.chat_complete(client, MESSAGES)
                    self.assertEqual(providers.classify_exception(ctx.exception), ("model", False))
                self.assertEqual(client.models(), [PRIMARY, PRIMARY])

    async def test_400_about_max_tokens_switches_parameter_and_retries_same_model(self) -> None:
        legacy_style = "gpt-4.1"  # not matched by the newer-model pattern, so it starts with max_tokens
        client = FakeOpenAIClient(
            lambda kw: status_error(
                openai.BadRequestError, 400,
                "Unsupported parameter: 'max_tokens' is not supported with this model. "
                "Use 'max_completion_tokens' instead.",
            ) if "max_tokens" in kw else "translated"
        )

        result = await providers.chat_complete(client, MESSAGES, model=legacy_style, max_tokens=321)

        self.assertEqual(result, "translated")
        self.assertEqual(client.models(), [legacy_style, legacy_style], "must retry the same model")
        self.assertEqual(client.calls[0].get("max_tokens"), 321)
        self.assertNotIn("max_tokens", client.calls[1])
        self.assertEqual(client.calls[1]["extra_body"]["max_completion_tokens"], 321)

        # The quirk is remembered: the next call goes straight to max_completion_tokens
        await providers.chat_complete(client, MESSAGES, model=legacy_style, max_tokens=321)
        self.assertEqual(client.models(), [legacy_style] * 3)
        self.assertNotIn("max_tokens", client.calls[2])

    async def test_any_other_400_fails_that_request_only(self) -> None:
        client = FakeOpenAIClient(lambda kw: status_error(openai.BadRequestError, 400, json.dumps(BODIES["bad_400"])))
        with self.assertRaises(openai.BadRequestError) as ctx:
            await providers.chat_complete(client, MESSAGES)
        self.assertEqual(client.models(), [PRIMARY])
        self.assertEqual(providers.classify_exception(ctx.exception), (None, False))

    async def test_a_retryable_failure_is_sent_once_more_on_the_same_model(self) -> None:
        for name, error in (("rate limit", status_error(openai.RateLimitError, 429, json.dumps(BODIES["rate_429"]))),
                            ("server error", status_error(openai.InternalServerError, 500, "{}"))):
            with self.subTest(name):
                client = FakeOpenAIClient(lambda kw, e=error: e)
                with self.assertRaises(type(error)):
                    await providers.chat_complete(client, MESSAGES)
                self.assertEqual(client.models(), [PRIMARY, PRIMARY])

                answers = [error, "translated"]
                client = FakeOpenAIClient(lambda kw: answers.pop(0))
                self.assertEqual(await providers.chat_complete(client, MESSAGES), "translated")
                self.assertEqual(client.models(), [PRIMARY, PRIMARY])

    async def test_a_fatal_failure_is_never_sent_again(self) -> None:
        for name, error in (("insufficient_quota", status_error(openai.RateLimitError, 429, json.dumps(BODIES["quota_429"]))),
                            ("refused key", status_error(openai.AuthenticationError, 401, json.dumps(BODIES["auth_401"])))):
            with self.subTest(name):
                client = FakeOpenAIClient(lambda kw, e=error: e)
                with self.assertRaises(type(error)):
                    await providers.chat_complete(client, MESSAGES)
                self.assertEqual(client.models(), [PRIMARY])


# ---------------------------------------------------------------------------------------------
# The real OpenAI SDK on a fake transport
# ---------------------------------------------------------------------------------------------


async def _first_openai_request() -> None:
    client = openai.AsyncOpenAI(api_key=TEST_KEY, base_url="http://openai.test/v1", max_retries=0,
                                http_client=httpx.AsyncClient(transport=httpx.MockTransport(lambda r: completion())))
    try:
        await client.chat.completions.create(model=PRIMARY, messages=MESSAGES)
    finally:
        await client.close()


class MockOpenAIMixin:
    """Routes the real OpenAI SDK to self.handle(request) and records every request.

    The SDK does part of its setup on a process's first request, not at import: it imports its chat
    resource and response types and builds their validators (0.3-0.5 s here, seconds on a cold disk).
    Classes run in name order, so in a test run that was PipelineTest's first test, inside its 3 s waits
    (and, then, the server's 7 s translation limit); it failed once in a full run (fix 24). setUpClass pays that
    cost once, before any test's clock starts."""

    _sdk_warmed = False

    @classmethod
    def setUpClass(cls) -> None:
        super().setUpClass()  # type: ignore[misc]
        if not MockOpenAIMixin._sdk_warmed:
            asyncio.run(_first_openai_request())
            MockOpenAIMixin._sdk_warmed = True

    def mock_openai(self, *, target: Any) -> None:
        self.requests: List[httpx.Request] = []
        self.handle: Callable[[httpx.Request], httpx.Response] = lambda request: completion()

        async def transport(request: httpx.Request) -> httpx.Response:
            self.requests.append(request)
            return self.handle(request)

        real = openai.AsyncOpenAI

        def factory(*args: Any, **kwargs: Any) -> openai.AsyncOpenAI:
            # In place of the pool the caller passes (a room passes the shared one, see
            # providers.openai_http_client); a client per room, like before.
            kwargs.update(base_url="http://openai.test/v1",
                          http_client=httpx.AsyncClient(transport=httpx.MockTransport(transport)))
            return real(*args, **kwargs)

        patcher = mock.patch.object(target, "AsyncOpenAI", factory)
        patcher.start()
        self.addCleanup(patcher.stop)  # type: ignore[attr-defined]

    def sent(self, path: str = "/v1/chat/completions") -> List[Dict[str, Any]]:
        return [json.loads(r.content) for r in self.requests if r.url.path == path]


def answer(status: int, body: Dict[str, Any]) -> Callable[[httpx.Request], httpx.Response]:
    return lambda request: httpx.Response(status, json=body)


class TranslateTextRealClientTest(MockOpenAIMixin, BoundedAsyncTestCase):
    async def asyncSetUp(self) -> None:
        pin_server_settings(self, server)
        no_retry_wait(self)
        self.mock_openai(target=server)
        self.session = server.Session(id="975311", api_keys={"openai": TEST_KEY})

    async def asyncTearDown(self) -> None:
        await self.session.close_openai_client()

    async def translate(self) -> Optional[str]:
        with self.assertLogs(server.logger, level="WARNING") as logs:
            try:
                return await server.translate_text("Merhaba.", self.session)
            finally:
                self.assertNotIn(TEST_KEY, "\n".join(logs.output))

    async def test_the_client_never_retries_on_its_own(self) -> None:
        self.assertEqual(self.session.get_openai_client().max_retries, 0)

    async def test_insufficient_quota_is_sent_exactly_once(self) -> None:
        self.handle = answer(429, BODIES["quota_429"])
        with self.assertRaises(providers.ProviderFailure) as ctx:
            await self.translate()
        self.assertEqual((ctx.exception.provider, ctx.exception.kind), ("OpenAI", "quota"))
        self.assertEqual(len(self.requests), 1, "a fatal failure must not be sent again (SDK or ours)")

    async def test_a_model_refusal_is_sent_once_and_names_the_model(self) -> None:
        for status in (403, 404):
            with self.subTest(status=status):
                self.requests.clear()
                self.handle = answer(status, BODIES[f"model_{status}"])
                with self.assertRaises(providers.ProviderFailure) as ctx:
                    await self.translate()
                self.assertEqual((ctx.exception.provider, ctx.exception.kind, ctx.exception.model),
                                 ("OpenAI", "model", PRIMARY))
                self.assertEqual([body["model"] for body in self.sent()], [PRIMARY], "no other model is tried")

    async def test_a_400_is_transient_and_sent_once(self) -> None:
        self.handle = answer(400, BODIES["bad_400"])
        self.assertIsNone(await self.translate())
        self.assertEqual([body["model"] for body in self.sent()], [PRIMARY])

    async def test_a_plain_429_is_sent_once_more(self) -> None:
        self.handle = answer(429, BODIES["rate_429"])
        self.assertIsNone(await self.translate())
        self.assertEqual([body["model"] for body in self.sent()], [PRIMARY, PRIMARY])


class TestKeyTest(MockOpenAIMixin, BoundedAsyncTestCase):
    """providers.test_key builds its own short-lived client (openai.AsyncOpenAI)."""

    async def asyncSetUp(self) -> None:
        pin_provider_settings(self)
        no_retry_wait(self)
        self.mock_openai(target=openai)

    async def check(self, status: int, body: Dict[str, Any]) -> Dict[str, Any]:
        self.requests.clear()
        self.handle = answer(status, body)
        with contextlib.redirect_stdout(io.StringIO()) as out:
            result = await providers.test_key("openai", TEST_KEY)
        self.assertNotIn(TEST_KEY, json.dumps(result) + out.getvalue())
        return result

    async def test_a_model_refusal_is_invalid_and_names_the_model(self) -> None:
        for status in (403, 404):
            with self.subTest(status=status):
                result = await self.check(status, BODIES[f"model_{status}"])
                self.assertEqual((result["ok"], result["status"]), (False, "invalid"))
                self.assertIn(PRIMARY, result["message"])
                self.assertIn("can't use the translation model", result["message"])
                self.assertEqual([body["model"] for body in self.sent()], [PRIMARY], "one request, one model")

    async def test_the_other_answers(self) -> None:
        cases = [(200, None, "valid", 1), (429, BODIES["quota_429"], "invalid", 1),
                 (401, BODIES["auth_401"], "invalid", 1), (429, BODIES["rate_429"], "warning", 2)]
        for status, body, expected, requests in cases:
            with self.subTest(status=status, expected=expected):
                self.requests.clear()
                self.handle = (lambda request: completion("ok")) if body is None else answer(status, body)
                with contextlib.redirect_stdout(io.StringIO()):
                    result = await providers.test_key("openai", TEST_KEY)
                self.assertEqual(result["status"], expected)
                self.assertEqual([b["model"] for b in self.sent()], [PRIMARY] * requests)
                if expected == "valid":
                    self.assertIn(PRIMARY, result["message"])

    async def test_the_word_bearer_or_token_alone_is_no_key_and_nothing_is_sent(self) -> None:
        # Fix 24: a pasted "Bearer" (or "Token") with no key after it was checked as the key itself.
        rest_requests: List[str] = []

        class RecordingClient:
            async def get(self, url: str, **kwargs: Any) -> Any:
                rest_requests.append(url)
                return SimpleNamespace(status_code=401, text="", json=lambda: {})

        patcher = mock.patch.object(providers, "get_http_client", RecordingClient)
        patcher.start()
        self.addCleanup(patcher.stop)
        for service in ("openai", "deepgram", "elevenlabs"):
            for pasted in ("Bearer", "Token", "  bearer  ", "TOKEN", '"Bearer"', "'Token '"):
                with self.subTest(service=service, pasted=pasted):
                    self.requests.clear()
                    result = await providers.test_key(service, pasted)
                    self.assertEqual((result["ok"], result["status"], result["message"]),
                                     (False, "invalid", "Paste your key first."))
                    self.assertEqual((self.requests, rest_requests), ([], []), "nothing is sent")
        # A whole header value still gives its key; a key that merely starts with the word stays whole.
        self.requests.clear()
        self.handle = lambda request: completion("ok")
        self.assertTrue((await providers.test_key("openai", f"Bearer {TEST_KEY}"))["ok"])
        self.assertEqual([r.headers["authorization"] for r in self.requests], [f"Bearer {TEST_KEY}"])
        self.requests.clear()
        await providers.test_key("openai", "Tokenized-key-123")
        self.assertEqual([r.headers["authorization"] for r in self.requests], ["Bearer Tokenized-key-123"])


# ---------------------------------------------------------------------------------------------
# The OpenAI voice fallback (gpt-4o-mini-tts -> tts-1)
# ---------------------------------------------------------------------------------------------


class VoiceFallbackTest(MockOpenAIMixin, BoundedAsyncTestCase):
    async def asyncSetUp(self) -> None:
        pin_server_settings(self, server)
        no_retry_wait(self)
        self.mock_openai(target=server)
        patcher = mock.patch.object(server, "_rejected_openai_tts_models", {})
        patcher.start()
        self.addCleanup(patcher.stop)
        self.primary, self.fallback = providers.OPENAI_TTS_MODEL, providers.OPENAI_TTS_FALLBACK_MODEL
        self.assertEqual((self.primary, self.fallback), ("gpt-4o-mini-tts", "tts-1"))

        def handle(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/v1/audio/speech":
                if json.loads(request.content)["model"] == self.primary:
                    return httpx.Response(404, json=BODIES["tts_model_404"])
                return httpx.Response(200, content=FAKE_AUDIO, headers={"content-type": "audio/mpeg"})
            return completion()

        self.handle = handle
        self.sessions: List[server.Session] = []

    async def asyncTearDown(self) -> None:
        for session in self.sessions:
            session.processor.stop()
            await session.close_openai_client()

    def room(self, room_id: str) -> server.Session:
        session = server.Session(id=room_id, api_keys={"openai": TEST_KEY})
        session.host_ws = FakeSocket(f"host {room_id}")
        self.sessions.append(session)
        return session

    def voice_models(self) -> List[str]:
        return [body["model"] for body in self.sent("/v1/audio/speech")]

    async def test_fallback_is_logged_and_told_once_per_room_and_the_usage_line_names_the_models(self) -> None:
        session = self.room("864200")
        client = session.get_openai_client()
        with self.assertLogs(server.logger, level="INFO") as logs:
            for _ in range(3):
                audio = await server.generate_openai_audio("Hello there.", "onyx", client, session=session)
                self.assertEqual(audio, FAKE_AUDIO)
            self.assertEqual(await server.translate_text("Merhaba.", session), "EN.")
            server.log_session_usage(session)

        self.assertEqual(self.voice_models(), [self.primary, self.fallback, self.fallback, self.fallback],
                         "the refused model is asked once, then skipped for the room")
        notice = server.voice_model_fallback_message(self.primary, self.fallback)
        self.assertEqual(session.host_ws.messages("warning"), [{"type": "warning", "message": notice}])
        self.assertIn(self.primary, notice)
        self.assertIn(self.fallback, notice)
        fallback_logs = [line for line in logs.output if "can't use voice model" in line]
        self.assertEqual(len(fallback_logs), 1)
        for part in (session.id, self.primary, self.fallback):
            self.assertIn(part, fallback_logs[0])
        usage = [r.getMessage() for r in logs.records if "Translation usage for room" in r.getMessage()]
        self.assertEqual(len(usage), 1)
        self.assertTrue(usage[0].endswith(f"translation_models={PRIMARY}(1) voice_models={self.fallback}(3) "
                                          "max_listener_lag_s=none"),
                        usage[0])
        self.assertNotIn(TEST_KEY, "\n".join(logs.output))

        # Another room with the same key skips the refused model at once, and its host is told too.
        other = self.room("864201")
        with self.assertLogs(server.logger, level="WARNING"):
            self.assertEqual(await server.generate_openai_audio("Hi.", "onyx", other.get_openai_client(), session=other),
                             FAKE_AUDIO)
        self.assertEqual(self.voice_models()[4:], [self.fallback])
        self.assertEqual(other.host_ws.messages("warning"), [{"type": "warning", "message": notice}])
        self.assertEqual(len(session.host_ws.messages("warning")), 1)

    async def test_a_voice_tts1_lacks_speaks_as_its_stand_in_on_the_fallback(self) -> None:
        session = self.room("864202")
        client = session.get_openai_client()
        with self.assertLogs(server.logger, level="WARNING"):
            for voice in ("cedar", "marin", "coral"):
                self.assertEqual(await server.generate_openai_audio("Hello.", voice, client, session=session), FAKE_AUDIO)
        sent = [(body["model"], body["voice"]) for body in self.sent("/v1/audio/speech")]
        self.assertEqual(sent, [(self.primary, "cedar"), (self.fallback, "echo"),
                                (self.fallback, "nova"), (self.fallback, "coral")])


class OpenAIVoiceListTest(unittest.TestCase):
    def test_every_listed_voice_is_accepted_and_every_accepted_voice_is_listed(self) -> None:
        listed = [v[0] for v in server.OPENAI_VOICES]
        self.assertEqual(len(listed), 13)
        self.assertEqual(set(listed), server.OPENAI_VOICE_IDS)
        self.assertEqual(listed[0], "onyx", "the default for a new host stays onyx until the owner picks one")
        for voice in listed:
            self.assertTrue(server._is_valid_voice_for_service(voice, "openai", "en"), voice)
            self.assertFalse(server._is_valid_voice_for_service(voice, "elevenlabs", "en"), voice)

    def test_each_voice_tts1_lacks_has_a_stand_in_it_has(self) -> None:
        lacking = server.OPENAI_VOICE_IDS - server.OPENAI_TTS1_VOICE_IDS
        self.assertEqual(lacking, {"ballad", "verse", "marin", "cedar"})
        self.assertEqual(set(server.OPENAI_TTS1_STAND_IN), lacking)
        self.assertLessEqual(set(server.OPENAI_TTS1_STAND_IN.values()), server.OPENAI_TTS1_VOICE_IDS)
        for voice in server.OPENAI_VOICE_IDS:
            for model in ("tts-1", "tts-1-hd"):
                self.assertIn(server.openai_voice_for_model(voice, model), server.OPENAI_TTS1_VOICE_IDS)
            self.assertEqual(server.openai_voice_for_model(voice, "gpt-4o-mini-tts"), voice)


# ---------------------------------------------------------------------------------------------
# The host pipeline with the real translate_text and SDK
# ---------------------------------------------------------------------------------------------


class PipelineTest(MockOpenAIMixin, BoundedAsyncTestCase):
    async def asyncSetUp(self) -> None:
        pin_server_settings(self, server)
        no_retry_wait(self)
        self.mock_openai(target=server)
        voice = mock.patch.object(server, "generate_speech", mock.AsyncMock(return_value=FAKE_AUDIO))
        voice.start()
        self.addCleanup(voice.stop)
        self.session = server.Session(id="531642", api_keys={"openai": TEST_KEY})
        self.processor = self.session.processor
        self.host = FakeSocket("host")
        self.listener = FakeSocket("listener")
        self.session.host_ws = self.host
        self.session.listener_ws_set.add(self.listener)

    async def asyncTearDown(self) -> None:
        tasks = [t for t in server._background_tasks if not t.done()]
        for t in tasks:
            t.cancel()
        proc = self.processor
        tasks.extend(t for t in (proc._worker_task, proc._delivery_task) if t is not None)
        tasks.extend(proc._in_flight_tts)
        proc.stop()
        await asyncio.gather(*tasks, return_exceptions=True)
        await self.session.close_openai_client()

    async def enqueue(self, text: str) -> None:
        await self.processor.enqueue(text, 0, source_span_s=2.0, ends_sentence=True, src_start_s=None,
                                     src_end_s=None, speaker_gap_s=0.0, spoken_at=time.monotonic())

    async def settle(self) -> None:
        await asyncio.wait_for(self.processor.queue.join(), timeout=3.0)
        await asyncio.wait_for(self.processor._delivery_queue.join(), timeout=3.0)
        for _ in range(5):
            await asyncio.sleep(0.01)

    def audio_frames(self) -> List[Dict[str, Any]]:
        return [f for f in self.listener.frames if f["payload"].get("type") == "audio"]

    async def test_a_model_refusal_is_one_sticky_host_error_naming_the_model(self) -> None:
        self.handle = answer(404, BODIES["model_404"])
        with self.assertLogs(server.logger, level="INFO") as logs:
            await self.enqueue("Birinci cümle çevrilemedi.")
            await self.enqueue("İkinci cümle de çevrilemedi.")
            await self.settle()

        host_status = self.host.messages("service_status")
        self.assertEqual(len(host_status), 1, "one sticky error, not one per segment")
        self.assertEqual((host_status[0]["stage"], host_status[0]["ok"]), ("translation", False))
        self.assertIn(f"can't use the translation model {PRIMARY}", host_status[0]["message"])
        self.assertNotIn("model_not_found", host_status[0]["message"], "our text, not the provider's")
        self.assertEqual(self.listener.messages("service_status"),
                         [server._service_status("translation", server.LISTENER_FAULT_MESSAGES["translation"])])
        self.assertEqual(self.host.messages("warning"), [])
        self.assertEqual(self.audio_frames(), [])
        self.assertEqual([body["model"] for body in self.sent()], [PRIMARY, PRIMARY],
                         "one request per chunk, every one on the configured model")
        self.assertEqual(sum(f"model {PRIMARY}" in line for line in logs.output), 1)

    async def test_a_400_is_carried_into_the_next_chunk_without_another_model(self) -> None:
        first, second = "Bu kısım ilk seferde çevrilemedi.", "Bu kısım hemen geldi."
        answers = [httpx.Response(400, json=BODIES["bad_400"])]
        self.handle = lambda request: answers.pop(0) if answers else completion()
        with self.assertLogs(server.logger, level="WARNING"):
            await self.enqueue(first)
            await self.enqueue(second)
            await wait_until(lambda: len(self.audio_frames()) == 1, what="the merged frame")
            await self.settle()

        sent = self.sent()
        self.assertEqual([body["model"] for body in sent], [PRIMARY, PRIMARY])
        self.assertIn(f"{first} {second}", sent[1]["messages"][1]["content"], "the failed chunk is carried")
        self.assertEqual(self.host.messages("warning"),
                         [{"type": "warning", "message": server.TRANSIENT_TRANSLATION_WARNING}])
        self.assertNotIn("key", server.TRANSIENT_TRANSLATION_WARNING.lower())
        self.assertEqual(self.host.messages("service_status") + self.listener.messages("service_status"), [])


# ---------------------------------------------------------------------------------------------
# JS (Node)
# ---------------------------------------------------------------------------------------------

JS_HARNESS = r"""
import { pathToFileURL } from 'node:url';

const [enginePath, inputJson] = process.argv.slice(1);
const input = JSON.parse(inputJson);
const mod = await import(pathToFileURL(enginePath).href);
const { translateSegment, PersonalTranslatorSession, clearCaches, TRANSIENT_TRANSLATION_WARNING,
        translationModelRefusedMessage, voiceModelFallbackMessage } = mod;
console.info = () => {};  // stop() prints the session's usage line; stdout is for the results

const MODEL = input.model;
const KEYS = { openai: 'sk-test-not-a-key', deepgram: 'dg-test-not-a-key' };
const reply = (status, body) => ({ ok: status >= 200 && status < 300, status,
                                   text: async () => JSON.stringify(body), json: async () => body });
const completion = (content) => reply(200, { choices: [{ message: { content } }] });
const audio = () => ({ ok: true, status: 200, arrayBuffer: async () => new Uint8Array([73, 68, 51, 1]).buffer });
const pause = (ms) => new Promise((r) => setTimeout(r, ms));

async function translateWith(answer) {
    clearCaches();
    const models = [];
    const warnings = [];
    const fatal = [];
    const result = await translateSegment({
        text: 'Merhaba.', apiKey: KEYS.openai, model: MODEL,
        onWarning: (m) => warnings.push(m), onFatal: (f) => fatal.push(f),
        fetchImpl: async (url, init) => { models.push(JSON.parse(init.body).model); return answer(models.length); },
    });
    return { result, models, warnings, fatal };
}

const out = {
    messages: { transient: TRANSIENT_TRANSLATION_WARNING, refused: translationModelRefusedMessage(MODEL),
                voice: voiceModelFallbackMessage('gpt-4o-mini-tts', 'tts-1') },
    model_404: await translateWith(() => reply(404, input.bodies.model_404)),
    model_403: await translateWith(() => reply(403, input.bodies.model_403)),
    bad_400: await translateWith(() => reply(400, input.bodies.bad_400)),
    quota_429: await translateWith(() => reply(429, input.bodies.quota_429)),
    rate_429: await translateWith((n) => (n === 1 ? reply(429, input.bodies.rate_429) : completion('EN.'))),
};

{   // A model refusal in a session: onError once, the session stops, nothing more is sent.
    clearCaches();
    let requests = 0;
    const errors = [];
    const warnings = [];
    const session = new PersonalTranslatorSession({
        keys: KEYS, translationModel: MODEL, muted: true,
        onError: (m) => errors.push(m), onWarning: (m) => warnings.push(m),
        fetchImpl: async () => { requests += 1; return reply(404, input.bodies.model_404); },
    });
    session._running = true;
    for (const text of ['Birinci cümle.', 'İkinci cümle.', 'Üçüncü cümle.']) {
        session._enqueue({ content: text, history: [], endsSentence: true, sourceSpanSec: 2 });
    }
    for (let i = 0; i < 400 && (session._processing || session._running); i++) await pause(5);
    session._enqueue({ content: 'Dördüncü cümle.', history: [], endsSentence: true, sourceSpanSec: 2 });
    await pause(30);
    out.session_fatal = { requests, errors, warnings, running: session._running, queued: session._queue.length };
}

{   // The tts-1 fallback: one notice per session.
    clearCaches();
    const speech = [];
    const runSession = async (texts) => {
        const warnings = [];
        const session = new PersonalTranslatorSession({
            keys: KEYS, translationModel: MODEL, ttsService: 'openai', voiceId: 'onyx',
            onWarning: (m) => warnings.push(m),
            fetchImpl: async (url, init) => {
                const body = JSON.parse(init.body);
                if (String(url).endsWith('/v1/audio/speech')) {
                    speech.push(body.model);
                    return body.model === 'gpt-4o-mini-tts' ? reply(404, input.bodies.tts_model_404) : audio();
                }
                return completion('EN.');
            },
        });
        session._running = true;
        for (const text of texts) {  // one at a time, so each voice request sees the one before
            session._enqueue({ content: text, history: [], endsSentence: true, sourceSpanSec: 2 });
            for (let i = 0; i < 400 && !session.isIdle(); i++) await pause(5);
        }
        await session.stop();
        return warnings;
    };
    const first = await runSession(['Birinci cümle.', 'İkinci cümle.', 'Üçüncü cümle.']);
    const firstSpeech = speech.slice();
    const second = await runSession(['Dördüncü cümle.']);
    out.voice = { first, second, first_speech: firstSpeech, second_speech: speech.slice(firstSpeech.length) };
}

{   // A voice tts-1 lacks speaks as its stand-in on the fallback; the voice lists, for the parity check.
    clearCaches();
    const sent = [];
    for (const voiceId of ['cedar', 'marin', 'coral']) {
        const session = new PersonalTranslatorSession({
            keys: KEYS, translationModel: MODEL, ttsService: 'openai', voiceId,
            fetchImpl: async (url, init) => {
                const body = JSON.parse(init.body);
                if (String(url).endsWith('/v1/audio/speech')) {
                    sent.push([body.model, body.voice]);
                    return body.model === 'gpt-4o-mini-tts' ? reply(404, input.bodies.tts_model_404) : audio();
                }
                return completion('EN.');
            },
        });
        session._running = true;
        session._enqueue({ content: 'Birinci cümle.', history: [], endsSentence: true, sourceSpanSec: 2 });
        for (let i = 0; i < 400 && !session.isIdle(); i++) await pause(5);
        await session.stop();
    }
    out.voice_stand_in = {
        sent,
        voices: mod.OPENAI_VOICES.map((v) => [v.id, v.name, v.description]),
        ids: [...mod.OPENAI_VOICE_IDS].sort(),
        tts1_ids: [...mod.OPENAI_TTS1_VOICE_IDS].sort(),
        stand_in: mod.OPENAI_TTS1_STAND_IN,
        listed: mod.OPENAI_VOICES.map((v) => mod.isValidVoiceForService(v.id, 'openai')),
    };
}

{   // The word "Bearer" or "Token" alone is no key: nothing is sent (fix 24, as providers.test_key).
    const sent = [];
    const record = async (url, init) => { sent.push(init.headers.Authorization); return completion('EN.'); };
    const bare = [];
    for (const pasted of ['Bearer', 'Token', '  bearer  ', '"Token"']) {
        const warnings = [];
        const result = await translateSegment({ text: 'Merhaba.', apiKey: pasted, model: MODEL,
                                                onWarning: (m) => warnings.push(m), fetchImpl: record });
        bare.push({ result, warnings });
    }
    const bareSent = sent.length;
    const whole = await translateSegment({ text: 'Merhaba.', apiKey: `Bearer ${KEYS.openai}`, model: MODEL,
                                           fetchImpl: record });
    out.bare_scheme = { bare, bare_sent: bareSent, whole, sent };
}

process.stdout.write(JSON.stringify(out));
"""


@needs_node("JS provider calls")
class JsProviderCallsTest(unittest.TestCase):
    js: Dict[str, Any] = {}

    @classmethod
    def setUpClass(cls) -> None:
        payload = json.dumps({"model": PRIMARY, "bodies": BODIES})
        proc = subprocess.run(
            [NODE, "--input-type=module", "-e", JS_HARNESS, str(JS_ENGINE_PATH), payload],
            capture_output=True, text=True, encoding="utf-8", check=False, timeout=60,
        )
        if proc.returncode != 0:
            raise AssertionError(f"Node harness exited {proc.returncode}:\n{proc.stdout}\n{proc.stderr}")
        cls.js = json.loads(proc.stdout)

    def test_messages_match_the_server(self) -> None:
        messages = self.js["messages"]
        self.assertEqual(messages["transient"], server.TRANSIENT_TRANSLATION_WARNING)
        self.assertEqual(messages["voice"], server.voice_model_fallback_message("gpt-4o-mini-tts", "tts-1"))
        self.assertIn(f"can't use the translation model {PRIMARY}", messages["refused"])

    def test_a_model_refusal_is_fatal_after_one_request(self) -> None:
        for name in ("model_404", "model_403"):
            with self.subTest(name):
                run = self.js[name]
                self.assertIsNone(run["result"])
                self.assertEqual(run["models"], [PRIMARY], "one request, no other model")
                self.assertEqual(run["fatal"], [{"kind": "model", "model": PRIMARY,
                                                 "message": self.js["messages"]["refused"]}])
                self.assertEqual(run["warnings"], [])

    def test_a_400_is_a_segment_warning_without_another_model(self) -> None:
        run = self.js["bad_400"]
        self.assertIsNone(run["result"])
        self.assertEqual(run["models"], [PRIMARY])
        self.assertEqual(run["warnings"], [server.TRANSIENT_TRANSLATION_WARNING])
        self.assertEqual(run["fatal"], [])

    def test_insufficient_quota_is_sent_once_and_a_rate_limit_twice(self) -> None:
        self.assertEqual(self.js["quota_429"]["models"], [PRIMARY])
        self.assertEqual(len(self.js["quota_429"]["warnings"]), 1)
        self.assertIn("credit", self.js["quota_429"]["warnings"][0])
        self.assertEqual(self.js["rate_429"]["models"], [PRIMARY, PRIMARY])
        self.assertEqual(self.js["rate_429"]["result"], "EN.")

    def test_a_session_stops_on_a_model_refusal(self) -> None:
        run = self.js["session_fatal"]
        self.assertEqual(run["errors"], [self.js["messages"]["refused"]], "reported once, through onError")
        self.assertEqual(run["requests"], 1, "no request after the refusal")
        self.assertFalse(run["running"])
        self.assertEqual(run["queued"], 0)
        self.assertEqual(run["warnings"], [])

    def test_the_word_bearer_or_token_alone_is_no_key(self) -> None:
        run = self.js["bare_scheme"]
        for case in run["bare"]:
            self.assertIsNone(case["result"])
            self.assertEqual(case["warnings"], ["Translation skipped: missing OpenAI API key."])
        self.assertEqual(run["bare_sent"], 0, "nothing is sent")
        self.assertEqual(run["whole"], "EN.")
        self.assertEqual(run["sent"], ["Bearer sk-test-not-a-key"], "a whole header value still gives its key")

    def test_the_voice_fallback_notice_comes_once_per_session(self) -> None:
        voice = self.js["voice"]
        notice = self.js["messages"]["voice"]
        self.assertEqual(voice["first"], [notice])
        self.assertEqual(voice["first_speech"], ["gpt-4o-mini-tts", "tts-1", "tts-1", "tts-1"])
        self.assertEqual(voice["second"], [notice], "a new session is told again")
        self.assertEqual(voice["second_speech"], ["tts-1"], "the refused model is still skipped for this key")

    def test_a_voice_tts1_lacks_speaks_as_its_stand_in_on_the_fallback(self) -> None:
        self.assertEqual(self.js["voice_stand_in"]["sent"],
                         [["gpt-4o-mini-tts", "cedar"], ["tts-1", "echo"], ["tts-1", "nova"], ["tts-1", "coral"]])

    def test_the_voice_lists_match_the_server(self) -> None:
        run = self.js["voice_stand_in"]
        self.assertEqual(run["voices"], [list(v) for v in server.OPENAI_VOICES], "same voices, names, notes, order")
        self.assertEqual(run["ids"], sorted(server.OPENAI_VOICE_IDS))
        self.assertEqual(run["tts1_ids"], sorted(server.OPENAI_TTS1_VOICE_IDS))
        self.assertEqual(run["stand_in"], server.OPENAI_TTS1_STAND_IN)
        self.assertEqual(run["listed"], [True] * len(server.OPENAI_VOICES))


if __name__ == "__main__":
    unittest.main()
