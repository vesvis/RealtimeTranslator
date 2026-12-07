"""Failure reporting and lost-text recovery in host mode (no network, no API keys).

- providers.classify_exception reads the status and body of SDK and HTTP errors (the status/body
  cases are in failure_cases.json, run by test_failure_cases.py): quota, a refused key and a 403/404
  naming the model are fatal; timeouts, network errors, 5xx, plain 429 rate limits and other 400s
  are transient. translate_text and the provider TTS helpers raise ProviderFailure only for fatal ones.
- A fatal translation or voice failure sends the host one sticky service_status and listeners one
  notice, however many segments fail; the stage working again clears both. Voice failures still
  deliver captions, and transient failures still send the host a warning.
- A transient translation failure keeps the chunk and puts it in front of the next one: translated
  once, with the earlier spoken_at, and not also as [PREVIOUS_SOURCE], also after 2 or 3 failures in
  a row; continues comes from the chunk before the first failure, and the merged chunk is not fed to
  the speed controller. A chunk that is too long, too old, from another speaker or failed fatally is
  dropped (logged without its text), left out of [PREVIOUS_SOURCE], and the next chunk doesn't
  continue across it.
- [PREVIOUS_SOURCE] and continues come from what the lane translated: a speaker change, a full queue
  and a host (re)connect also end the open sentence; an empty model reply (fillers only) is neither a
  failure nor a translated chunk.
- Host and listener messages never contain the provider's response text.

Run: python tests/test_failure_reporting.py   (or python -m unittest discover -s tests)
"""

from __future__ import annotations

import asyncio
import json
import sys
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional
from unittest import mock

import httpx
import openai

TESTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TESTS_DIR.parent
for _p in (str(REPO_ROOT), str(TESTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import providers  # noqa: E402
import server  # noqa: E402
from _bounded import BoundedAsyncTestCase, wait_until  # noqa: E402
from _fakes import FAKE_AUDIO, FakeSocket  # noqa: E402
from _pinned_env import pin_server_settings  # noqa: E402

REAL_TRANSLATE_TEXT = server.translate_text  # the pipeline tests replace it; one test puts it back
LEAK ="sk-test-LEAK-MARKER"  # stands in for anything in a provider's response we must not forward

QUOTA_429 = json.dumps({"error": {
    "message": f"You exceeded your current quota, please check your plan and billing details. {LEAK}",
    "type": "insufficient_quota", "code": "insufficient_quota"}})
CREDIT_429 = json.dumps({"error": {"type": "credit_balance_exhausted", "message": f"Credit balance is too low. {LEAK}"}})
ELEVENLABS_QUOTA_401 = json.dumps({"detail": {"status": "quota_exceeded", "message": "This request exceeds your quota."}})
AUTH_401 = json.dumps({"error": {"message": f"Incorrect API key provided: {LEAK}.", "code": "invalid_api_key"}})
MODEL_404 = json.dumps({"error": {"message": "The model `gpt-test` does not exist or you do not have access to it.",
                                  "type": "invalid_request_error", "code": "model_not_found"}})
MODEL_403 = json.dumps({"error": {"message": "Project `proj_test` does not have access to model `gpt-test`",
                                  "type": "invalid_request_error", "code": "model_not_found"}})
RATE_429 = json.dumps({"error": {
    "message": "Rate limit reached for gpt-4o-mini on requests per min (RPM): Limit 500. Please try again in "
               "120ms. Visit https://platform.openai.com/account/billing to add a payment method.",
    "type": "requests", "code": "rate_limit_exceeded"}})

LISTENER_TRANSLATION_DOWN = {"type": "service_status", "stage": "translation", "ok": False,
                             "message": "Translation has stopped — the speaker has been told"}
LISTENER_VOICE_DOWN = {"type": "service_status", "stage": "voice", "ok": False,
                       "message": "Voice unavailable — captions continue"}


class FakeAPIError(Exception):
    """Looks like an openai/httpx status error: a status_code and a response carrying the raw body."""

    def __init__(self, status_code: int, body: str) -> None:
        super().__init__(f"Error code: {status_code} - {body}")
        self.status_code = status_code
        self.response = SimpleNamespace(text=body)


def _sdk_error(cls: type, status: int, body: str) -> Exception:
    """A real openai SDK exception, built offline, to check the attributes we read."""
    request = httpx.Request("POST", "https://api.openai.invalid/v1/chat/completions")
    return cls(f"Error code: {status}", response=httpx.Response(status, request=request, text=body), body=None)


class ScriptedTranslation:
    """Replaces server.translate_text. plan: source text -> "ok" (default), "none" (a transient
    failure, as the real function reports it), "empty" (the model answered with no text), an
    asyncio.Event to wait for before answering, or an exception to raise.
    Records (text, history, continues)."""

    def __init__(self) -> None:
        self.plan: Dict[str, Any] = {}
        self.calls: List[tuple] = []

    async def __call__(self, text: str, session: Any, history: Optional[list] = None,
                       ends_sentence: Optional[bool] = None, continues: Optional[bool] = None) -> Optional[str]:
        self.calls.append((text, list(history or []), continues))
        await asyncio.sleep(0.005)
        action = self.plan.get(text, "ok")
        if isinstance(action, asyncio.Event):
            await action.wait()
            action = "ok"
        if action == "none":
            return None
        if action == "empty":
            return ""
        if isinstance(action, BaseException):
            raise action
        translation = f"EN: {text}"
        session.translation_context.append((text, translation))
        return translation


class ScriptedVoice:
    """Replaces server.generate_speech. plan: source text -> "ok" (default), "none", an exception, or
    (delay_s, exception) to fail while the delivery lane is already waiting for it."""

    def __init__(self) -> None:
        self.plan: Dict[str, Any] = {}

    async def __call__(self, text: str, session: Any, speaker_id: int = 0, *,
                       previous_text: Optional[str] = None, ends_sentence: bool = True) -> Optional[bytes]:
        action = self.plan.get(text[len("EN: "):] if text.startswith("EN: ") else text, "ok")
        if isinstance(action, tuple):
            delay_s, action = action
            await asyncio.sleep(delay_s)
        if action == "none":
            return None
        if isinstance(action, BaseException):
            raise action
        return FAKE_AUDIO


# ---------------------------------------------------------------------------------------------
# Classification
# ---------------------------------------------------------------------------------------------


class ClassificationTest(unittest.TestCase):
    """The status/body cases are in tests/failure_cases.json (test_failure_cases.py runs them in Python
    and JS); these check what classify_exception reads from exceptions."""

    def test_exceptions(self) -> None:
        cases = [
            (FakeAPIError(429, QUOTA_429), ("quota", False)),
            (FakeAPIError(401, AUTH_401), ("auth", False)),
            (FakeAPIError(404, MODEL_404), ("model", False)),
            (FakeAPIError(503, ""), (None, True)),
            (FakeAPIError(429, RATE_429), (None, True)),
            # Real SDK exception classes expose status_code and response.text the same way.
            (_sdk_error(openai.RateLimitError, 429, QUOTA_429), ("quota", False)),
            (_sdk_error(openai.RateLimitError, 429, CREDIT_429), ("quota", False)),
            (_sdk_error(openai.AuthenticationError, 401, AUTH_401), ("auth", False)),
            (_sdk_error(openai.PermissionDeniedError, 403, "{}"), ("auth", False)),
            (_sdk_error(openai.PermissionDeniedError, 403, MODEL_403), ("model", False)),
            (_sdk_error(openai.NotFoundError, 404, MODEL_404), ("model", False)),
            (_sdk_error(openai.BadRequestError, 400, "{}"), (None, False)),
            (_sdk_error(openai.RateLimitError, 429, RATE_429), (None, True)),
            (_sdk_error(openai.InternalServerError, 500, "{}"), (None, True)),
        ]
        for exc, expected in cases:
            with self.subTest(exc=f"{type(exc).__name__} {exc.status_code}"):
                self.assertEqual(providers.classify_exception(exc), expected)

    def test_exceptions_without_a_status(self) -> None:
        request = httpx.Request("POST", "https://api.openai.invalid/v1/chat/completions")
        for exc in (asyncio.TimeoutError(), TimeoutError(), httpx.ReadTimeout("slow", request=request),
                    httpx.ConnectError("down", request=request), openai.APITimeoutError(request=request),
                    openai.APIConnectionError(request=request)):
            with self.subTest(exc=type(exc).__name__):
                self.assertEqual(providers.classify_exception(exc), (None, True), "network errors are retried")
        self.assertEqual(providers.classify_exception(ValueError("unexpected")), (None, False), "a bug is not")

    def test_provider_failure_carries_only_labels(self) -> None:
        with self.assertRaises(providers.ProviderFailure) as ctx:
            providers.raise_if_fatal("ElevenLabs", 401, ELEVENLABS_QUOTA_401 + LEAK)
        self.assertEqual((ctx.exception.provider, ctx.exception.kind), ("ElevenLabs", "quota"))
        self.assertNotIn(LEAK, str(ctx.exception))
        self.assertIsNone(providers.raise_if_fatal("ElevenLabs", 503, LEAK))

    def test_host_messages_are_fixed_and_plain(self) -> None:
        for stage in ("translation", "voice"):
            for provider, kind, phrase in (("OpenAI", "quota", "run out of credit"),
                                           ("ElevenLabs", "auth", "did not accept the API key")):
                with self.subTest(stage=stage, kind=kind):
                    msg = server._host_fault_message(stage, providers.ProviderFailure(provider, kind))
                    self.assertIn(phrase, msg)
                    self.assertIn(provider, msg)
                    self.assertTrue(msg.startswith("Translation" if stage == "translation" else "Voice"))
        self.assertIn("captions", server._host_fault_message("voice", providers.ProviderFailure("Inworld", "quota")))
        refused = server._host_fault_message("translation", providers.ProviderFailure("OpenAI", "model", model="gpt-x"))
        self.assertIn("this OpenAI account can't use the translation model gpt-x", refused)
        voice = server._host_fault_message("voice", providers.ProviderFailure("ElevenLabs", "model", model="eleven_x"))
        self.assertIn("can't use the voice model eleven_x", voice)
        self.assertIn("captions", voice)


# ---------------------------------------------------------------------------------------------
# Provider call sites raise ProviderFailure only for fatal failures
# ---------------------------------------------------------------------------------------------


class FakeHTTP:
    """providers.get_http_client() stand-in: every post answers with the next (status, body)."""

    def __init__(self, *responses: tuple) -> None:
        self.responses = list(responses)
        self.posts = 0

    async def post(self, *args: Any, **kwargs: Any) -> SimpleNamespace:
        status, body = self.responses[min(self.posts, len(self.responses) - 1)]
        self.posts += 1
        return SimpleNamespace(status_code=status, text=body, content=b"", json=lambda: {})


class ProviderCallSiteTest(BoundedAsyncTestCase):
    async def asyncSetUp(self) -> None:
        pin_server_settings(self, server)
        patcher = mock.patch.object(providers, "_TTS_RETRY_BACKOFFS", (0.0, 0.0))
        patcher.start()
        self.addCleanup(patcher.stop)
        self.session = server.Session(id="654321")
        self.addAsyncCleanup(self._stop_session)

    async def _stop_session(self) -> None:
        proc = self.session.processor
        tasks = [t for t in (proc._worker_task, proc._delivery_task) if t is not None]
        proc.stop()
        await asyncio.gather(*tasks, return_exceptions=True)

    def use_http(self, *responses: tuple) -> FakeHTTP:
        fake = FakeHTTP(*responses)
        patcher = mock.patch.object(providers, "get_http_client", lambda: fake)
        patcher.start()
        self.addCleanup(patcher.stop)
        return fake

    async def test_translate_text_raises_only_for_fatal_failures(self) -> None:
        self.session.get_openai_client = lambda: object()
        self.session.config = {"translation_model": "gpt-test"}
        cases = [(FakeAPIError(429, QUOTA_429), "quota"), (FakeAPIError(401, AUTH_401), "auth"),
                 (FakeAPIError(404, MODEL_404), "model"), (FakeAPIError(403, MODEL_403), "model"),
                 (FakeAPIError(503, ""), None), (FakeAPIError(429, RATE_429), None),
                 (FakeAPIError(400, '{"error": {"message": "bad request"}}'), None), (asyncio.TimeoutError(), None)]
        for error, kind in cases:
            with self.subTest(error=repr(error)[:40]):
                with mock.patch.object(providers, "chat_complete", mock.AsyncMock(side_effect=error)):
                    if kind is None:
                        self.assertIsNone(await server.translate_text("Merhaba dünya.", self.session))
                        continue
                    with self.assertRaises(providers.ProviderFailure) as ctx:
                        await server.translate_text("Merhaba dünya.", self.session)
                self.assertEqual((ctx.exception.provider, ctx.exception.kind, ctx.exception.model),
                                 ("OpenAI", kind, "gpt-test"))
                self.assertIsNone(ctx.exception.__cause__)
                self.assertTrue(ctx.exception.__suppress_context__, "the raw SDK error must not be chained")
        self.assertEqual(self.session.translation_context, [])

    async def test_elevenlabs_and_inworld(self) -> None:
        self.use_http((401, ELEVENLABS_QUOTA_401))
        with self.assertRaises(providers.ProviderFailure) as ctx:
            await providers.elevenlabs_tts("test-key", "voice123", "Hello there.")
        self.assertEqual((ctx.exception.provider, ctx.exception.kind), ("ElevenLabs", "quota"))

        fake = self.use_http((503, ""))
        self.assertIsNone(await providers.elevenlabs_tts("test-key", "voice123", "Hello there."))
        self.assertEqual(fake.posts, 3, "transient failures are still retried, then reported as None")

        self.use_http((401, AUTH_401))
        with self.assertRaises(providers.ProviderFailure) as ctx:
            await providers.inworld_tts("test-key", "Dennis", "Hello there.")
        self.assertEqual((ctx.exception.provider, ctx.exception.kind), ("Inworld", "auth"))

        self.use_http((429, RATE_429))
        self.assertIsNone(await providers.inworld_tts("test-key", "Dennis", "Hello there."))

    async def test_deepgram_and_openai_voice(self) -> None:
        self.use_http((402, '{"err_code": "ASR_PAYMENT_REQUIRED"}'))
        with self.assertRaises(providers.ProviderFailure) as ctx:
            await server.generate_deepgram_audio("Hello there.", "aura-2-orion-en", "test-key")
        self.assertEqual((ctx.exception.provider, ctx.exception.kind), ("Deepgram", "quota"))

        def openai_client(error: Exception) -> SimpleNamespace:
            create = mock.AsyncMock(side_effect=error)
            return SimpleNamespace(api_key="test-key", audio=SimpleNamespace(speech=SimpleNamespace(create=create)))

        with self.assertRaises(providers.ProviderFailure) as ctx:
            await server.generate_openai_audio("Hello there.", "onyx", openai_client(FakeAPIError(429, QUOTA_429)))
        self.assertEqual((ctx.exception.provider, ctx.exception.kind), ("OpenAI", "quota"))
        self.assertIsNone(await server.generate_openai_audio("Hello there.", "onyx", openai_client(FakeAPIError(500, ""))))

    async def test_generate_speech_passes_fatal_failures_on(self) -> None:
        self.session.config = {"tts_service": "elevenlabs", "target_lang": "en"}
        self.session.api_keys = {"elevenlabs": "test-key"}
        failure = providers.ProviderFailure("ElevenLabs", "auth")
        with mock.patch.object(providers, "elevenlabs_tts", mock.AsyncMock(side_effect=failure)):
            with self.assertRaises(providers.ProviderFailure):
                await server.generate_speech("Hello there.", self.session)
        with mock.patch.object(providers, "elevenlabs_tts", mock.AsyncMock(side_effect=RuntimeError("boom"))):
            self.assertIsNone(await server.generate_speech("Hello there.", self.session))

    async def test_deepgram_failure_still_falls_back_to_openai(self) -> None:
        self.session.config = {"tts_service": "deepgram", "target_lang": "es"}
        self.session.api_keys = {"deepgram": "test-key"}
        dg_failure = providers.ProviderFailure("Deepgram", "auth")
        with mock.patch.object(server, "generate_deepgram_audio", mock.AsyncMock(side_effect=dg_failure)), \
                mock.patch.object(server, "generate_openai_audio", mock.AsyncMock(return_value=FAKE_AUDIO)):
            self.session.get_openai_client = lambda: object()
            self.assertEqual(await server.generate_speech("Hola.", self.session), FAKE_AUDIO)
            self.session.get_openai_client = lambda: None
            with self.assertRaises(providers.ProviderFailure) as ctx:
                await server.generate_speech("Hola.", self.session)
        self.assertIs(ctx.exception, dg_failure)


# ---------------------------------------------------------------------------------------------
# Pipeline: host and listener reporting, carrying a failed chunk
# ---------------------------------------------------------------------------------------------


class PipelineTestBase(BoundedAsyncTestCase):
    async def asyncSetUp(self) -> None:
        pin_server_settings(self, server)
        self.translation = ScriptedTranslation()
        self.voice = ScriptedVoice()
        for name, fake in (("translate_text", self.translation), ("generate_speech", self.voice)):
            patcher = mock.patch.object(server, name, fake)
            patcher.start()
            self.addCleanup(patcher.stop)

        self.session = server.Session(id="123456")
        self.processor = self.session.processor
        self.processor.tts_deadline_s = 2.0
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

    async def enqueue(self, text: str, *, speaker_id: int = 0, ends_sentence: bool = True,
                      span: float = 2.0, spoken_at: Optional[float] = None, src_start_s: Optional[float] = None,
                      src_end_s: Optional[float] = None, speaker_gap_s: float = 0.0) -> None:
        await self.processor.enqueue(
            text, speaker_id, source_span_s=span, ends_sentence=ends_sentence,
            src_start_s=src_start_s, src_end_s=src_end_s, speaker_gap_s=speaker_gap_s,
            spoken_at=time.monotonic() if spoken_at is None else spoken_at,
        )

    def audio_frames(self) -> List[Dict[str, Any]]:
        return [f for f in self.listener.frames if f["payload"].get("type") == "audio"]

    async def settle(self) -> None:
        """Let the worker and delivery lanes and the listener's sender finish what is queued."""
        await asyncio.wait_for(self.processor.queue.join(), timeout=3.0)
        await asyncio.wait_for(self.processor._delivery_queue.join(), timeout=3.0)
        for _ in range(5):
            await asyncio.sleep(0.01)


class FaultReportingTest(PipelineTestBase):
    async def test_fatal_translation_failure_reported_once_and_cleared_by_success(self) -> None:
        failing = ["Birinci cümle çevrilemedi.", "İkinci cümle de çevrilemedi.", "Üçüncü cümle yine olmadı."]
        for text in failing:
            self.translation.plan[text] = providers.ProviderFailure("OpenAI", "quota")

        with self.assertLogs(server.logger, level="INFO") as logs:
            for text in failing:
                await self.enqueue(text)
            await self.settle()

        host_status = self.host.messages("service_status")
        self.assertEqual(len(host_status), 1, "one sticky error per condition, not per segment")
        self.assertEqual(host_status[0]["stage"], "translation")
        self.assertIs(host_status[0]["ok"], False)
        self.assertIn("OpenAI account has run out of credit", host_status[0]["message"])
        self.assertEqual(self.listener.messages("service_status"), [LISTENER_TRANSLATION_DOWN])
        self.assertEqual(self.host.messages("warning"), [], "a fatal failure is not also a per-segment warning")
        self.assertEqual(self.audio_frames(), [])
        self.assertEqual([c[0] for c in self.translation.calls], failing, "fatal chunks are not carried")
        self.assertEqual(self.processor.fault_notices(), [LISTENER_TRANSLATION_DOWN])
        self.assertEqual(sum("dropped an untranslated chunk" in line for line in logs.output), 3)
        self.assertEqual(sum("translation stopped (OpenAI quota failure)" in line for line in logs.output), 1)
        for text in failing:
            self.assertFalse(any(text in line for line in logs.output), "logs must not contain the speech")

        working = "Dördüncü cümle çevrildi."
        await self.enqueue(working)
        await wait_until(lambda: len(self.audio_frames()) == 1, what="the next segment's audio")

        cleared = {"type": "service_status", "stage": "translation", "ok": True}
        self.assertEqual(self.host.messages("service_status")[-1], cleared)
        self.assertEqual(self.listener.messages("service_status"), [LISTENER_TRANSLATION_DOWN, cleared])
        types = self.listener.types()
        self.assertLess(types.index("service_status", 1), types.index("audio"), "cleared before the audio")
        self.assertEqual(self.translation.calls[-1][0], working)
        self.assertEqual(self.processor.fault_notices(), [])
        self.assertNotIn(LEAK, self.host.raw() + self.listener.raw())

    async def test_fatal_voice_failure_keeps_captions_and_reports_once(self) -> None:
        first, second = "Ses servisi kredisi bitti.", "Altyazı yine de gitmeli."
        # The first fails while delivery waits for it, the second has already failed when its turn
        # comes: both of the delivery lane's paths must see the failure.
        self.voice.plan[first] = (0.15, providers.ProviderFailure("ElevenLabs", "quota"))
        self.voice.plan[second] = providers.ProviderFailure("ElevenLabs", "quota")

        await self.enqueue(first)
        await self.enqueue(second)
        await wait_until(lambda: len(self.audio_frames()) == 2, what="2 caption frames")
        await self.settle()

        frames = self.audio_frames()
        self.assertEqual([f["payload"]["text"] for f in frames], [f"EN: {first}", f"EN: {second}"])
        for f in frames:
            self.assertEqual(f["kind"], "text", "captions still reach listeners without audio")
            self.assertIsNone(f["payload"].get("data"))
        self.assertEqual(self.listener.messages("service_status"), [LISTENER_VOICE_DOWN])
        self.assertLess(self.listener.types().index("service_status"), self.listener.types().index("audio"))
        host_status = self.host.messages("service_status")
        self.assertEqual(len(host_status), 1)
        self.assertEqual((host_status[0]["stage"], host_status[0]["ok"]), ("voice", False))
        self.assertIn("ElevenLabs account has run out of credit", host_status[0]["message"])
        self.assertIn("captions", host_status[0]["message"])
        self.assertEqual(self.host.messages("warning"), [])
        self.assertEqual(len(self.host.messages("translation")), 2, "translation itself kept working")

        await self.enqueue("Ses yeniden çalışıyor.")
        await wait_until(lambda: len(self.audio_frames()) == 3, what="the next audio frame")
        await self.settle()
        self.assertEqual(self.audio_frames()[-1]["kind"], "bytes")
        cleared = {"type": "service_status", "stage": "voice", "ok": True}
        self.assertEqual(self.listener.messages("service_status"), [LISTENER_VOICE_DOWN, cleared])
        self.assertEqual(self.host.messages("service_status")[-1], cleared)

    async def test_transient_voice_failure_still_only_warns(self) -> None:
        text = "Ses bu sefer zaman aşımına uğradı."
        self.voice.plan[text] = "none"
        await self.enqueue(text)
        await wait_until(lambda: len(self.audio_frames()) == 1, what="the caption frame")
        await self.settle()
        self.assertEqual(len(self.host.messages("warning")), 1)
        self.assertIn("Voice synthesis unavailable", self.host.messages("warning")[0]["message"])
        self.assertEqual(self.host.messages("service_status") + self.listener.messages("service_status"), [])

    async def test_real_translate_text_quota_error_reaches_host_without_provider_text(self) -> None:
        # Use the real translate_text here (the base class replaced it) with a failing chat call.
        real = mock.patch.object(server, "translate_text", REAL_TRANSLATE_TEXT)
        real.start()
        self.addCleanup(real.stop)
        self.session.get_openai_client = lambda: object()
        failing = mock.patch.object(providers, "chat_complete",
                                    mock.AsyncMock(side_effect=_sdk_error(openai.RateLimitError, 429, QUOTA_429)))
        failing.start()
        self.addCleanup(failing.stop)

        await self.enqueue("Kredi bitince ne olur?")
        await self.enqueue("Yine aynı hata gelir.")
        await self.settle()

        self.assertEqual(len(self.host.messages("service_status")), 1)
        self.assertEqual(self.listener.messages("service_status"), [LISTENER_TRANSLATION_DOWN])
        self.assertNotIn(LEAK, self.host.raw() + self.listener.raw())
        self.assertNotIn("insufficient_quota", self.host.raw() + self.listener.raw())

    async def test_listener_joining_mid_outage_and_host_reconnect(self) -> None:
        self.translation.plan["Çeviri durdu."] = providers.ProviderFailure("OpenAI", "auth")
        await self.enqueue("Çeviri durdu.")
        await self.settle()

        # A listener joining now gets the notice right after session_info.
        patcher = mock.patch.multiple(
            server,
            ALLOWED_ORIGINS=set(), TRUSTED_PROXY_HOPS=0, CLIENT_IP_HEADER="",
            sessions={self.session.id: self.session},
            _listener_miss_limiter=server.RateLimiter(limit=10, window_seconds=60.0),
            _recent_listener_joins=server.RecentRoomJoins(),
            _ws_connections_by_ip=server.defaultdict(int),
            _listener_ws_connections_by_ip=server.defaultdict(int),
        )
        patcher.start()
        self.addCleanup(patcher.stop)
        late = FakeSocket("late listener")
        endpoint = asyncio.create_task(server.listener_websocket(late, self.session.id))
        await wait_until(lambda: len(late.frames) >= 2, what="the late listener's first messages")
        self.assertEqual(late.types()[:2], ["session_info", "service_status"])
        self.assertEqual(late.messages("service_status"), [LISTENER_TRANSLATION_DOWN])
        late.incoming.put_nowait({"type": "websocket.disconnect", "code": 1001})
        await asyncio.wait_for(endpoint, timeout=2.0)

        # A host connect re-sends what is still down (after the "live" status), then forgets on reset.
        await self.processor.resend_faults()
        await self.settle()
        self.assertEqual(len(self.host.messages("service_status")), 2)
        self.assertEqual(self.listener.messages("service_status"), [LISTENER_TRANSLATION_DOWN] * 2)
        self.processor.reset_faults()
        self.assertEqual(self.processor.fault_notices(), [])
        await self.enqueue("Çeviri durdu.")
        await self.settle()
        self.assertEqual(len(self.host.messages("service_status")), 3, "reported again after a reset")


class CarryTest(PipelineTestBase):
    async def asyncSetUp(self) -> None:
        await super().asyncSetUp()
        self.observed: List[float] = []  # source spans fed to the speed controller
        self.session.rate_controller.observe = (  # type: ignore[method-assign]
            lambda source_span_s, actual_tts_dur_s: self.observed.append(source_span_s))

    async def test_transient_failure_carries_chunk_into_next_task_once(self) -> None:
        context = "Önceki cümle zaten çevrildi."
        first, second, third = "Bu kısım ilk seferde çevrilemedi.", "Bu kısım hemen geldi.", "Sonraki cümle tek başına."
        self.translation.plan[first] = "none"
        now = time.monotonic()

        await self.enqueue(context, span=3.0)
        await self.enqueue(first, span=2.0, spoken_at=now - 10.0, src_start_s=20.0, src_end_s=22.0, speaker_gap_s=0.7)
        await self.enqueue(second, span=1.5, spoken_at=now - 2.0, src_start_s=22.4, src_end_s=24.0, speaker_gap_s=0.4)
        await wait_until(lambda: len(self.audio_frames()) == 2, what="the context and merged frames")

        merged = f"{first} {second}"
        self.assertEqual(self.translation.calls, [(context, [], False), (first, [context], False),
                                                  (merged, [context], False)],
                         "the carried chunk goes in front of the next one, and not also into its context")
        self.assertEqual(len(self.host.messages("warning")), 1, "the host still gets a transient warning")
        self.assertEqual(self.host.messages("warning")[0]["message"], server.TRANSIENT_TRANSLATION_WARNING)
        self.assertEqual([m["original"] for m in self.host.messages("translation")], [context, merged])

        payload = self.audio_frames()[1]["payload"]
        self.assertEqual(payload["text"], f"EN: {merged}")
        self.assertEqual(payload["original"], merged)
        self.assertEqual((payload["src_start_s"], payload["src_end_s"], payload["speaker_gap_s"]), (20.0, 24.0, 0.7))
        self.assertGreaterEqual(payload["spoken_age_ms"], 10000, "keeps the earlier chunk's spoken_at")
        self.assertLess(payload["spoken_age_ms"], 13000)
        self.assertEqual(self.session.translation_context,
                         [(context, f"EN: {context}"), (merged, f"EN: {merged}")])
        self.assertEqual(self.observed, [3.0], "the merged chunk is not fed to the speed controller")

        await self.enqueue(third)
        await wait_until(lambda: len(self.audio_frames()) == 3, what="the third frame")
        self.assertEqual(self.translation.calls[-1], (third, [context, merged], False), "the carried chunk is used once")
        self.assertEqual(self.host.messages("service_status"), [])
        self.assertEqual(self.observed, [3.0, 2.0])

    async def assert_failures_in_a_row(self, failures: int) -> None:
        # The context leaves the sentence open; then `failures` transient failures in a row, each request
        # holding all the chunks carried so far, and the chunk after them ends the sentence.
        context = "Şunu söyleyeyim,"
        opening = ["dünyada gördüğümüz bu muntazam eserler", "ve bu hikmetli sanatlar", "ve bu güzel nizam"]
        chunks = opening[:failures] + ["hiç tesadüf eseri olamaz."]
        requests = [" ".join(chunks[:i + 1]) for i in range(len(chunks))]
        for text in requests[:-1]:
            self.translation.plan[text] = "none"
        now = time.monotonic()

        await self.enqueue(context, ends_sentence=False)
        for i, text in enumerate(chunks):
            await self.enqueue(text, ends_sentence=text.endswith("."), spoken_at=now - 10.0 + i)
        await wait_until(lambda: len(self.audio_frames()) == 2, what="the context and merged frames")

        merged = requests[-1]
        self.assertEqual(self.translation.calls, [(context, [], False)] + [(r, [context], True) for r in requests],
                         "the carried chunks are never [PREVIOUS_SOURCE], and continues comes from the context")
        self.assertEqual(len(self.host.messages("warning")), failures)
        self.assertEqual([f["payload"]["original"] for f in self.audio_frames()], [context, merged])
        self.assertGreaterEqual(self.audio_frames()[1]["payload"]["spoken_age_ms"], 10000,
                                "keeps the first carried chunk's spoken_at")
        self.assertEqual([src for src, _ in self.session.translation_context], [context, merged])
        self.assertEqual(len(self.observed), 1, "the merged chunk is not fed to the speed controller")

        await self.enqueue("Sonraki cümle.")
        await wait_until(lambda: len(self.audio_frames()) == 3, what="the next frame")
        self.assertEqual(self.translation.calls[-1], ("Sonraki cümle.", [context, merged], False))

    async def test_two_failures_in_a_row(self) -> None:
        await self.assert_failures_in_a_row(2)

    async def test_three_failures_in_a_row(self) -> None:
        await self.assert_failures_in_a_row(3)

    async def assert_dropped(self, failed: str, follower: str, reason: str, *, action: Any = "none",
                             follower_speaker: int = 0, **failed_kwargs: Any) -> None:
        context = "Bu durum adaletli,"  # translated, and leaves the sentence open
        self.translation.plan[failed] = action
        with self.assertLogs(server.logger, level="INFO") as logs:
            await self.enqueue(context, ends_sentence=False)
            await self.enqueue(failed, ends_sentence=False, **failed_kwargs)
            await self.settle()
            await self.after_failure()
            await self.enqueue(follower, speaker_id=follower_speaker)
            await wait_until(lambda: len(self.audio_frames()) == 2, what="the follower's frame")
        self.assertEqual(self.translation.calls[-1], (follower, [context], False),
                         "the follower is translated alone, without the dropped chunk, and doesn't continue across it")
        drops = [line for line in logs.output if "dropped an untranslated chunk" in line]
        self.assertEqual(len(drops), 1, logs.output)
        self.assertIn(reason, drops[0])
        self.assertNotIn(failed.split()[0], drops[0], "the log must not contain the speech")

    async def after_failure(self) -> None:
        pass

    async def test_chunk_with_too_many_words_is_dropped(self) -> None:
        long_chunk = " ".join(["kelime"] * 41)
        await self.assert_dropped(long_chunk, "münasip düşmüyor.", "too long to carry")

    async def test_chunk_with_too_much_speech_is_dropped(self) -> None:
        await self.assert_dropped("yavaş söylenmiş kısa bir parça", "münasip düşmüyor.", "too long to carry",
                                  span=server.CARRY_MAX_SPEECH_S + 1.0)

    async def test_chunk_is_dropped_when_the_next_one_comes_too_late(self) -> None:
        patcher = mock.patch.object(server, "CARRY_MAX_AGE_S", 0.05)
        patcher.start()
        self.addCleanup(patcher.stop)

        async def wait_past_limit() -> None:
            await asyncio.sleep(0.15)

        self.after_failure = wait_past_limit  # type: ignore[method-assign]
        await self.assert_dropped("bu kısım bekledi", "münasip düşmüyor.", "came too late")

    async def test_chunk_is_not_carried_to_another_speaker(self) -> None:
        await self.assert_dropped("birinci konuşmacının devamı", "İkinci konuşmacı konuşuyor.",
                                  "the next chunk is another speaker", follower_speaker=1)

    async def test_fatal_failure_is_not_carried(self) -> None:
        await self.assert_dropped("kredi bitti", "münasip düşmüyor.", "translation stopped",
                                  action=providers.ProviderFailure("OpenAI", "quota"))


class ContinuityTest(PipelineTestBase):
    """[PREVIOUS_SOURCE] and continues come from the chunks the lane translated."""

    def sent(self) -> List[tuple]:
        return [(text, continues) for text, _history, continues in self.translation.calls]

    async def test_empty_reply_is_not_a_failure_or_a_translated_chunk(self) -> None:
        before, fillers, after = "Bu durum adaletli,", "Eee, şey, yani…", "münasip düşmüyor."
        self.translation.plan[fillers] = "empty"
        await self.enqueue(before, ends_sentence=False)
        await self.enqueue(fillers, ends_sentence=False)
        await self.enqueue(after)
        await wait_until(lambda: len(self.audio_frames()) == 2, what="two frames")
        await self.settle()

        self.assertEqual(self.translation.calls, [(before, [], False), (fillers, [before], True),
                                                  (after, [before], True)],
                         "the fillers are neither context nor an end to the open sentence")
        self.assertEqual(self.host.messages("warning"), [], "an empty answer is not a failure")
        self.assertIsNone(self.processor._carry, "nor carried")
        self.assertEqual([m["original"] for m in self.host.messages("translation")], [before, after])
        self.assertEqual([f["payload"]["original"] for f in self.audio_frames()], [before, after])
        self.assertEqual(self.host.messages("service_status") + self.listener.messages("service_status"), [])

    async def test_speaker_change_ends_the_open_sentence(self) -> None:
        steps = [("Bu meseleyi böylece bitirdik ve şimdi asıl önemli olan", 0, False),
                 ("Hocam bir sorum var,", 1, False), ("sorabilir miyim?", 1, True), ("Buyurun.", 0, True)]
        for text, speaker, ends in steps:
            await self.enqueue(text, speaker_id=speaker, ends_sentence=ends)
        await self.settle()
        self.assertEqual(self.sent(), [(steps[0][0], False), (steps[1][0], False), (steps[2][0], True),
                                       (steps[3][0], False)])

    async def test_full_queue_drop_ends_the_open_sentence(self) -> None:
        gate = asyncio.Event()
        first = "Bu durum adaletli,"
        self.translation.plan[first] = gate
        await self.enqueue(first, ends_sentence=False)
        await wait_until(lambda: len(self.translation.calls) == 1, what="the first request")
        queued = [f"parça {i}," for i in range(server.SESSION_QUEUE_MAXSIZE + 1)]
        with self.assertLogs(server.logger, level="WARNING"):
            for text in queued:  # the last one makes the full queue drop queued[0]
                await self.enqueue(text, ends_sentence=False)
        gate.set()
        await self.settle()
        self.assertEqual([text for text, _ in self.sent()], [first] + queued[1:])
        self.assertEqual(self.sent()[1:3], [(queued[1], False), (queued[2], True)])

    async def test_host_reconnect_keeps_the_context_but_never_continues(self) -> None:
        await self.enqueue("Bu durum adaletli,", ends_sentence=False)
        await self.settle()
        self.processor.reset_faults()  # what every host (re)connect does
        await self.enqueue("münasip düşmüyor.")
        await self.settle()
        self.assertEqual(self.translation.calls[-1], ("münasip düşmüyor.", ["Bu durum adaletli,"], False))
        self.assertEqual(len(self.session.translation_context), 2)

        self.processor.forget_context()  # what a reconnect in other languages adds
        self.assertEqual(self.session.translation_context, [])
        await self.enqueue("Yeni bir konu.")
        await self.settle()
        self.assertEqual(self.translation.calls[-1], ("Yeni bir konu.", [], False))


if __name__ == "__main__":
    unittest.main()
