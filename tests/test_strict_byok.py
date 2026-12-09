"""Strict bring-your-own-key: no request made for a user carries a server key (no network, no API keys).

Every provider key variable (DEEPGRAM_API_KEY, OPENAI_API_KEY, ELEVENLABS_API_KEY, SONIOX_API_KEY,
INWORLD_API_KEY, GEMINI_API_KEY) is set to a sentinel for each test. Fakes replace the OpenAI and
Deepgram SDK constructors, the Soniox connection, the Soniox socket and the shared HTTP client, and
record every key they would send. The SDK fakes read the environment the way the real SDKs do when
given None or "". Every path is driven: hosting start on both tiers, speech-to-text creation,
translation, every voice service, /api/voices for every service and /api/keys/test. No sentinel may
reach a fake.

Hosting:
- A host with only an OpenAI key is refused with 4003 on both tiers; the message names the missing key
  and points to Settings, and nothing is built.
- A budget host with its own Soniox, OpenAI and Inworld keys is accepted, and those keys are used.
- A host whose voice service has no key of its own gets OpenAI voices on its own OpenAI key, and is told.

Run: python tests/test_strict_byok.py   (or python -m unittest discover -s tests)
"""

from __future__ import annotations

import asyncio
import base64
import functools
import os
import sys
import unittest
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple
from unittest import mock
from urllib.parse import urlparse

import openai
from fastapi import HTTPException
from starlette.datastructures import Headers

TESTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TESTS_DIR.parent
for _p in (str(REPO_ROOT), str(TESTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import providers  # noqa: E402
import server  # noqa: E402
from _bounded import BoundedAsyncTestCase, wait_until  # noqa: E402
from _fakes import FAKE_AUDIO, FakeSocket  # noqa: E402
from _pinned_env import pin_provider_settings, pin_server_settings  # noqa: E402

REAL_SONIOX = providers.SonioxConnection
ROOM = "246802"
IP = "203.0.113.44"
SENTINELS = {name: f"SENTINEL-DO-NOT-USE-{name}" for name in server.PROVIDER_KEY_ENV_VARS}
USER = {  # the user's own keys (placeholders, never real)
    "deepgram": "user-deepgram-key",
    "openai": "sk-user-openai-key",
    "elevenlabs": "user-elevenlabs-key",
    "soniox": "user-soniox-key",
    "inworld": "user-inworld-key",
    "gemini": "user-gemini-key",
}
HOSTS = {name: urlparse(url).hostname for name, url in (
    ("elevenlabs", providers.ELEVENLABS_BASE_URL), ("inworld", providers.INWORLD_BASE_URL),
    ("deepgram", providers.DEEPGRAM_BASE_URL))}
BUDGET = {"TIER": "budget", "STT_PROVIDER": "soniox", "TRANSLATION_MODEL": "gpt-6-luna", "TTS_PROVIDER": "inworld"}
KEY_HEADERS = ("authorization", "xi-api-key", "x-goog-api-key")


class KeyLedger:
    """Every key a fake would have sent to a provider, as (where, key)."""

    def __init__(self) -> None:
        self.sent: List[Tuple[str, str]] = []

    def record(self, where: str, key: Any) -> None:
        self.sent.append((where, "" if key is None else str(key)))

    def keys(self, where: str) -> List[str]:
        return [key for w, key in self.sent if w.startswith(where)]

    def sentinel_hits(self) -> List[str]:
        return [where for where, key in self.sent if any(s in key for s in SENTINELS.values())]


class FakeAsyncOpenAI:
    """openai.AsyncOpenAI stand-in. Like the SDK, api_key=None means OPENAI_API_KEY from the environment."""

    def __init__(self, ledger: KeyLedger, api_key: Optional[str] = None, **_: Any) -> None:
        if api_key is None:
            api_key = os.environ.get("OPENAI_API_KEY")
        self.api_key = api_key
        self._ledger = ledger
        ledger.record("openai.AsyncOpenAI", api_key)
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._chat))
        self.audio = SimpleNamespace(speech=SimpleNamespace(create=self._speech))

    def with_options(self, **_: Any) -> "FakeAsyncOpenAI":
        return self

    async def _chat(self, **_: Any) -> SimpleNamespace:
        self._ledger.record("openai.chat", self.api_key)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="Hello there."))], usage=None)

    async def _speech(self, **_: Any) -> SimpleNamespace:
        self._ledger.record("openai.speech", self.api_key)
        return SimpleNamespace(content=FAKE_AUDIO)

    async def close(self) -> None:
        pass


class FakeSTT:
    """A speech-recognition stream that connects and records nothing else."""

    def __init__(self) -> None:
        self.finished = False

    def on(self, event: Any, handler: Any) -> None:
        pass

    async def start(self, options: Any = None, addons: Any = None) -> bool:
        return True

    async def send(self, data: bytes) -> None:
        pass

    async def keep_alive(self) -> bool:
        return True

    async def finish(self) -> None:
        self.finished = True


class FakeDeepgramClient:
    """deepgram.DeepgramClient stand-in. Like the SDK, "" means the config's key, then DEEPGRAM_API_KEY."""

    def __init__(self, ledger: KeyLedger, api_key: str = "", config: Any = None) -> None:
        if api_key == "" and config is not None:
            api_key = config.api_key
        if api_key == "":
            api_key = os.getenv("DEEPGRAM_API_KEY", "")
        ledger.record("deepgram.DeepgramClient", api_key)
        self.listen = SimpleNamespace(asyncwebsocket=SimpleNamespace(v=lambda _version: FakeSTT()))


class FakeHTTP:
    """providers.get_http_client() stand-in: records each key header, answers 200 with a body for any caller."""

    def __init__(self, ledger: KeyLedger) -> None:
        self.ledger = ledger
        self.calls = 0

    def _answer(self, url: str, headers: Optional[dict]) -> SimpleNamespace:
        self.calls += 1
        host = urlparse(url).hostname or url
        for name, value in (headers or {}).items():
            if name.lower() in KEY_HEADERS:
                self.ledger.record(f"http {host} {name}", value)
        body = {"audioContent": base64.b64encode(FAKE_AUDIO).decode(), "voices": [], "models": [], "subscription": {}}
        return SimpleNamespace(status_code=200, text="", content=FAKE_AUDIO, json=lambda: body)

    async def get(self, url: str, headers: Optional[dict] = None, **_: Any) -> SimpleNamespace:
        return self._answer(url, headers)

    async def post(self, url: str, headers: Optional[dict] = None, **_: Any) -> SimpleNamespace:
        return self._answer(url, headers)


class FakeHostSocket(FakeSocket):
    def __init__(self, config: dict) -> None:
        super().__init__("host", ip=IP)
        self.config = config

    async def receive_json(self) -> dict:
        return self.config


class StrictByokTestBase(BoundedAsyncTestCase):
    async def asyncSetUp(self) -> None:
        pin_server_settings(self, server)
        env = mock.patch.dict(os.environ, SENTINELS)
        env.start()
        self.addCleanup(env.stop)

        self.ledger = KeyLedger()
        self.http = FakeHTTP(self.ledger)
        self.sessions: List[server.Session] = []
        patches = [
            mock.patch.object(server, "AsyncOpenAI", functools.partial(FakeAsyncOpenAI, self.ledger)),
            mock.patch.object(openai, "AsyncOpenAI", functools.partial(FakeAsyncOpenAI, self.ledger)),
            mock.patch.object(server, "DeepgramClient", functools.partial(FakeDeepgramClient, self.ledger)),
            mock.patch.object(providers, "SonioxConnection", self.fake_soniox),
            mock.patch.object(providers, "get_http_client", lambda: self.http),
            mock.patch.object(providers, "_TTS_RETRY_BACKOFFS", (0.0, 0.0)),
            mock.patch.multiple(
                server,
                HOST_LOGIN_REQUIRED=False,
                ALLOWED_ORIGINS=set(),
                TRUSTED_PROXY_HOPS=0,
                CLIENT_IP_HEADER="",
                API_VOICE_CACHE={},
                _voices_limiter=server.RateLimiter(limit=1000, window_seconds=60.0),
                _key_test_limiter=server.RateLimiter(limit=1000, window_seconds=60.0),
                _ws_connections_by_ip=defaultdict(int),
            ),
        ]
        for patcher in patches:
            patcher.start()
            self.addCleanup(patcher.stop)

    async def asyncTearDown(self) -> None:
        tasks: List[asyncio.Task] = []
        for session in self.sessions:
            proc = session.processor
            tasks.extend(t for t in (proc._worker_task, proc._delivery_task) if t is not None)
            tasks.extend(proc._in_flight_tts)
            proc.stop()
        tasks.extend(t for t in server._background_tasks if not t.done())
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        self.assertEqual(self.ledger.sentinel_hits(), [], "a server key from the environment reached a provider")

    # ---- fakes and helpers ----
    def fake_soniox(self, api_key: Any = "", **_: Any) -> FakeSTT:
        self.ledger.record("soniox.SonioxConnection", api_key)
        return FakeSTT()

    def new_session(self, *, keys: Optional[dict] = None, config: Optional[dict] = None) -> server.Session:
        session = server.Session(id=ROOM)
        session.api_keys = dict(keys or {})
        session.config = {"target_lang": "en", "source_lang_name": "Turkish", "target_lang_name": "English",
                          **(config or {})}
        self.sessions.append(session)
        return session

    def request(self) -> SimpleNamespace:
        return SimpleNamespace(client=SimpleNamespace(host=IP, port=1234), headers=Headers(raw=[]))

    def assert_no_sentinel(self) -> None:
        self.assertEqual(self.ledger.sentinel_hits(), [], "a server key from the environment reached a provider")


class SessionKeyTest(StrictByokTestBase):
    async def test_session_key_never_reads_the_environment(self) -> None:
        for provider in ("deepgram", "openai", "elevenlabs", "soniox", "inworld", "gemini"):
            with self.subTest(provider=provider):
                for keys in (None, {}, {provider: ""}, {provider: "   "}, {provider: "dummy_key"}, {provider: 42}):
                    self.assertIsNone(providers.session_key(keys, provider))
                self.assertEqual(providers.session_key({provider: f" {USER[provider]} "}, provider), USER[provider])

    async def test_the_fakes_catch_an_sdk_reading_the_environment(self) -> None:
        # Guards this file: if server code ever passed None or "" to an SDK, the sentinel would show.
        FakeAsyncOpenAI(self.ledger, api_key=None)
        FakeDeepgramClient(self.ledger, "", SimpleNamespace(api_key=""))
        self.assertEqual(self.ledger.sentinel_hits(), ["openai.AsyncOpenAI", "deepgram.DeepgramClient"])
        self.ledger.sent.clear()


class SpeechToTextTest(StrictByokTestBase):
    def make(self, keys: dict) -> Any:
        return server.make_stt(keys, "tr", diarize=True, interim=True, on_error=mock.AsyncMock())

    async def test_no_stream_is_built_without_the_sessions_own_key(self) -> None:
        for tier in ({}, BUDGET):
            with self.subTest(stt=tier.get("STT_PROVIDER", "deepgram")):
                pin_provider_settings(self, **tier)
                with self.assertRaises(ValueError):
                    self.make({"openai": USER["openai"]})
        self.assertEqual(self.ledger.sent, [], "no SDK client or connection may be built")

    async def test_each_stream_gets_the_sessions_own_key(self) -> None:
        pin_provider_settings(self)
        self.make(dict(USER))
        pin_provider_settings(self, **BUDGET)
        self.make(dict(USER))
        self.assertEqual(self.ledger.keys("deepgram.DeepgramClient"), [USER["deepgram"]])
        self.assertEqual(self.ledger.keys("soniox.SonioxConnection"), [USER["soniox"]])

    async def test_soniox_socket_carries_only_its_own_key(self) -> None:
        attempts: List[dict] = []

        async def refuse(url: str, **kwargs: Any) -> None:
            attempts.append(kwargs)
            for item in kwargs.get("subprotocols") or []:
                self.ledger.record("soniox websocket subprotocol", item)
            raise OSError("connection refused (test)")

        with mock.patch.object(providers.websockets, "connect", refuse):
            self.assertFalse(await REAL_SONIOX(api_key="", language="tr").start())
            self.assertEqual(attempts, [], "no connection without a key")
            self.assertFalse(await REAL_SONIOX(api_key=USER["soniox"], language="tr").start())
        self.assertIn(USER["soniox"], self.ledger.keys("soniox websocket"))
        self.assert_no_sentinel()


class TranslationTest(StrictByokTestBase):
    async def test_translation_uses_only_the_sessions_openai_key(self) -> None:
        self.assertIsNone(await server.translate_text("Merhaba dünya.", self.new_session(keys={})))
        self.assertEqual(self.ledger.sent, [], "no OpenAI client without the session's key")

        translated = await server.translate_text("Merhaba dünya.", self.new_session(keys={"openai": USER["openai"]}))
        self.assertEqual(translated, "Hello there.")
        self.assertEqual(self.ledger.keys("openai"), [USER["openai"], USER["openai"]])


class VoiceServiceTest(StrictByokTestBase):
    async def test_no_voice_request_without_the_sessions_own_key(self) -> None:
        for service in sorted(server.ALLOWED_TTS_SERVICES):
            with self.subTest(service=service):
                session = self.new_session(keys={}, config={"tts_service": service})
                self.assertIsNone(await server.generate_speech("Hello there.", session))
        self.assertEqual(self.ledger.sent, [])
        self.assertEqual(self.http.calls, 0)

    async def test_each_voice_service_uses_the_sessions_own_key(self) -> None:
        expected = {
            "elevenlabs": (f"http {HOSTS['elevenlabs']} xi-api-key", USER["elevenlabs"]),
            "inworld": (f"http {HOSTS['inworld']} Authorization", f"Basic {USER['inworld']}"),
            "openai": ("openai.speech", USER["openai"]),
            "deepgram": (f"http {HOSTS['deepgram']} Authorization", f"Token {USER['deepgram']}"),
        }
        for service, (where, key) in expected.items():
            with self.subTest(service=service):
                self.ledger.sent.clear()
                session = self.new_session(keys=dict(USER), config={"tts_service": service})
                self.assertEqual(await server.generate_speech("Hello there.", session), FAKE_AUDIO)
                self.assertIn(key, self.ledger.keys(where))
                self.assert_no_sentinel()


class VoicesEndpointTest(StrictByokTestBase):
    async def test_no_key_no_voices_for_every_service(self) -> None:
        for service in sorted(server.ALLOWED_TTS_SERVICES):
            for header in (None, "", "   ", "dummy_key", "''"):
                with self.subTest(service=service, header=header):
                    answer = await server.get_voices(self.request(), service=service, refresh=True, x_api_key=header)
                    self.assertEqual(answer, {"voices": [], "error": "API key required"})
        self.assertEqual(self.ledger.sent, [])
        self.assertEqual(self.http.calls, 0)
        self.assertEqual(server.API_VOICE_CACHE, {}, "nothing is cached without a key (no 'fallback' entry)")

    async def test_voices_are_listed_with_the_callers_own_key(self) -> None:
        for service, header in (("elevenlabs", "xi-api-key"), ("deepgram", "Authorization"), ("inworld", "Authorization")):
            with self.subTest(service=service):
                answer = await server.get_voices(self.request(), service=service, refresh=True, x_api_key=USER[service])
                self.assertIsInstance(answer.get("voices"), list)
                self.assertNotIn("error", answer)
                self.assertTrue(any(USER[service] in key for key in self.ledger.keys("http ")), self.ledger.sent)
        answer = await server.get_voices(self.request(), service="openai", refresh=True, x_api_key=USER["openai"])
        self.assertTrue(answer["voices"], "OpenAI's voice list is built in; no request is made")
        self.assert_no_sentinel()


class KeyTestEndpointTest(StrictByokTestBase):
    async def test_an_empty_header_is_refused_without_calling_a_provider(self) -> None:
        for service in ("deepgram", "openai", "elevenlabs", "gemini"):
            for header in (None, "", "   ", '""', "' '"):
                with self.subTest(service=service, header=header):
                    result = await server.test_api_key(self.request(), service, x_api_key=header)
                    self.assertEqual((result["ok"], result["status"]), (False, "invalid"))
        self.assertEqual(self.ledger.sent, [])
        self.assertEqual(self.http.calls, 0)

    async def test_only_the_header_key_is_tested(self) -> None:
        for service in ("deepgram", "openai", "elevenlabs", "gemini"):
            with self.subTest(service=service):
                self.ledger.sent.clear()
                result = await server.test_api_key(self.request(), service, x_api_key=USER[service])
                self.assertTrue(result["ok"], result)
                self.assertTrue(self.ledger.sent)
                for where, key in self.ledger.sent:
                    self.assertIn(USER[service], key, where)

    async def test_unsupported_services_are_refused(self) -> None:
        for service in ("soniox", "inworld"):
            with self.assertRaises(HTTPException) as ctx:
                await server.test_api_key(self.request(), service, x_api_key=USER[service])
            self.assertEqual(ctx.exception.status_code, 400)
        self.assertEqual(self.ledger.sent, [])


class HostingTest(StrictByokTestBase):
    async def host(self, keys: dict, tts_service: Optional[str] = None) -> Tuple[FakeHostSocket, asyncio.Task, server.Session]:
        session = self.new_session()
        session.api_keys = {}
        session.config = {}
        patcher = mock.patch.object(server, "sessions", {ROOM: session})
        patcher.start()
        self.addCleanup(patcher.stop)
        config = {"type": "config", "api_keys": keys, "source_lang": "tr", "target_lang": "en",
                  "host_secret": session.host_secret}
        if tts_service is not None:
            config["tts_service"] = tts_service
        ws = FakeHostSocket(config)
        task = asyncio.create_task(server.host_broadcast_ws(ws, ROOM))
        self.addAsyncCleanup(self._end_host, ws, task)
        await wait_until(lambda: task.done() or "ready" in ws.types(), what="host refused or ready")
        return ws, task, session

    async def _end_host(self, ws: FakeHostSocket, task: asyncio.Task) -> None:
        if not task.done():
            ws.incoming.put_nowait({"type": "websocket.disconnect", "code": 1000})
        await asyncio.wait_for(task, timeout=3.0)

    async def test_openai_only_host_is_refused_with_4003_on_both_tiers(self) -> None:
        for tier, stt_name in (({}, "Deepgram"), (BUDGET, "Soniox")):
            with self.subTest(stt=stt_name):
                pin_provider_settings(self, **tier)
                ws, task, session = await self.host({"openai": USER["openai"]})
                await asyncio.wait_for(task, timeout=3.0)
                self.assertEqual(ws.close_codes, [4003])
                [error] = ws.messages("error")
                self.assertIn("Missing API Keys", error["message"])
                self.assertIn(stt_name, error["message"])
                self.assertIn("Settings", error["message"])
                self.assertNotIn("OpenAI API", error["message"])
                self.assertFalse(session.is_live)
        self.assertEqual(self.ledger.sent, [], "a refused host builds no speech, translation or voice client")

    async def test_host_with_no_keys_is_told_every_missing_key(self) -> None:
        pin_provider_settings(self)
        ws, task, _ = await self.host({})
        await asyncio.wait_for(task, timeout=3.0)
        self.assertEqual(ws.close_codes, [4003])
        self.assertIn("Deepgram and OpenAI API keys", ws.messages("error")[0]["message"])

    async def test_budget_host_with_its_own_keys_is_accepted(self) -> None:
        pin_provider_settings(self, **BUDGET)
        keys = {name: USER[name] for name in ("soniox", "openai", "inworld")}
        ws, _, session = await self.host(keys)
        self.assertIn("ready", ws.types())
        self.assertEqual(ws.messages("warning"), [])
        self.assertEqual(session.config["tts_service"], "inworld")
        self.assertEqual(self.ledger.keys("soniox"), [USER["soniox"]])

        self.assertEqual(await server.generate_speech("Hello there.", session), FAKE_AUDIO)
        self.assertEqual(await server.translate_text("Merhaba dünya.", session), "Hello there.")
        self.assertEqual(self.ledger.keys(f"http {HOSTS['inworld']}"), [f"Basic {USER['inworld']}"])
        self.assertIn(USER["openai"], self.ledger.keys("openai.chat"))
        self.assert_no_sentinel()

    async def test_premium_host_uses_its_own_deepgram_key(self) -> None:
        pin_provider_settings(self)
        ws, _, session = await self.host({"deepgram": USER["deepgram"], "openai": USER["openai"]}, "openai")
        self.assertIn("ready", ws.types())
        self.assertEqual(self.ledger.keys("deepgram.DeepgramClient"), [USER["deepgram"]])
        self.assertEqual(session.config["tts_service"], "openai")

    async def test_a_voice_without_a_key_falls_back_to_the_hosts_openai_key(self) -> None:
        cases = [
            (BUDGET, {"soniox", "openai"}, "inworld", "Inworld"),
            (BUDGET, {"soniox", "openai"}, None, "Inworld"),  # the tier's default voice
            ({}, {"deepgram", "openai"}, "elevenlabs", "ElevenLabs"),
            ({}, {"openai", "deepgram"}, "inworld", "Inworld"),
        ]
        for tier, key_names, requested, name in cases:
            with self.subTest(tier=tier.get("TIER", "premium"), requested=requested):
                pin_provider_settings(self, **tier)
                self.ledger.sent.clear()
                ws, task, session = await self.host({k: USER[k] for k in key_names}, requested)
                self.assertIn("ready", ws.types())
                self.assertEqual(session.config["tts_service"], "openai")
                [warning] = ws.messages("warning")
                self.assertIn(f"No {name} key", warning["message"])
                self.assertIn("OpenAI voices", warning["message"])

                self.assertEqual(await server.generate_speech("Hello there.", session), FAKE_AUDIO)
                self.assertEqual(self.ledger.keys("openai.speech"), [USER["openai"]])
                self.assertEqual(self.ledger.keys("http"), [], "no voice request to the keyless service")
                self.assert_no_sentinel()
                await self._end_host(ws, task)

    async def test_unchanged_voice_needs_no_warning(self) -> None:
        pin_provider_settings(self)
        ws, _, session = await self.host(dict(USER), "elevenlabs")
        self.assertEqual(session.config["tts_service"], "elevenlabs")
        self.assertEqual(ws.messages("warning"), [])

    async def test_a_bare_bearer_or_token_is_no_key(self) -> None:
        # Fix 24: the word alone was kept as the key, so the host went live and every request got a 401.
        pin_provider_settings(self)
        ws, task, session = await self.host({"deepgram": "Bearer", "openai": " Token "})
        await asyncio.wait_for(task, timeout=3.0)
        self.assertEqual(ws.close_codes, [4003])
        self.assertIn("Deepgram and OpenAI API keys", ws.messages("error")[0]["message"])
        self.assertFalse(session.is_live)
        self.assertEqual(self.ledger.sent, [], "a refused host builds no speech, translation or voice client")


class TtsServiceRuleTest(unittest.TestCase):
    def setUp(self) -> None:
        pin_provider_settings(self, **BUDGET)

    def test_resolve_tts_service_needs_the_sessions_own_key(self) -> None:
        with mock.patch.dict(os.environ, SENTINELS):
            self.assertEqual(server.resolve_tts_service("inworld", {"openai": USER["openai"]}), "openai")
            self.assertEqual(server.resolve_tts_service(None, {"openai": USER["openai"]}), "openai")
            self.assertEqual(server.resolve_tts_service(None, {"inworld": USER["inworld"]}), "inworld")
            self.assertEqual(server.resolve_tts_service(" ElevenLabs ", {"elevenlabs": USER["elevenlabs"]}), "elevenlabs")
            self.assertEqual(server.resolve_tts_service(123, {"inworld": USER["inworld"]}), "inworld")
            self.assertEqual(server.resolve_tts_service("bogus", {}), "openai")

    def test_missing_api_keys_lists_stt_openai_and_voice(self) -> None:
        self.assertEqual(server.missing_api_keys({}, "inworld"), ["soniox", "openai", "inworld"])
        self.assertEqual(server.missing_api_keys({"soniox": "k", "openai": "k"}, "openai"), [])
        self.assertFalse(server.check_api_keys({"deepgram": "k", "openai": "k"}))
        pin_provider_settings(self)
        self.assertEqual(server.missing_api_keys({"openai": "k"}), ["deepgram"])
        self.assertTrue(server.check_api_keys({"deepgram": "k", "openai": "k"}, "openai"))


class CleanApiKeyTest(unittest.TestCase):
    """A pasted key is trimmed of quotes and a "Token "/"Bearer " prefix; the word alone is no key
    (fix 24: as providers.test_key and personal-engine.js cleanKey)."""

    def test_the_word_alone_is_no_key(self) -> None:
        for raw in ("Bearer", "Token", "  bearer  ", "TOKEN", '"Bearer"', "'Token '", "Bearer   ", "dummy_key"):
            with self.subTest(raw=raw):
                self.assertEqual(server.clean_api_key(raw), "")

    def test_a_prefixed_key_keeps_the_key(self) -> None:
        self.assertEqual(server.clean_api_key("Bearer sk-test"), "sk-test")
        self.assertEqual(server.clean_api_key(' "Token dg-test" '), "dg-test")
        self.assertEqual(server.clean_api_key("Tokenized-key-123"), "Tokenized-key-123")
        self.assertEqual(server.clean_api_key("Bearer-abc"), "Bearer-abc")


if __name__ == "__main__":
    unittest.main()
