"""
Provider tiers for Realtime Translator.

One environment variable picks the whole stack so quality and cost can be compared:

    TRANSLATOR_TIER=premium   Deepgram Nova-3  ->  gpt-6.1-terra  ->  OpenAI
    TRANSLATOR_TIER=budget    Soniox           ->  gpt-6-luna     ->  Inworld

Each part can also be overridden on its own (to test one change at a time):

    STT_PROVIDER=deepgram|soniox
    TRANSLATION_MODEL=<any OpenAI chat model id>
    TTS_PROVIDER=elevenlabs|inworld|openai|deepgram     (default voice service shown on the pages)

Strict bring-your-own-key: every provider key comes from the user's own session (see session_key).
The server never reads provider keys from its environment and has no fallback to keys of its own.
"""

import os
import re
import json
import math
import base64
import hashlib
import asyncio
import logging
from types import SimpleNamespace
from typing import Optional, Callable, Awaitable, Dict, List, NamedTuple, Tuple

import httpx
import websockets

# Never log a key, a token or a provider's response body: the exception type and HTTP status only.
logger = logging.getLogger("realtime_translator.providers")


def _in_room(room: Optional[str]) -> str:
    """The room for a log line, as ' (room 123456)', when the caller knows it; otherwise nothing."""
    return f" (room {room})" if room else ""


# ============== Request timeouts ==============

TRANSLATION_TIMEOUT_S = 12.0
# One more try after this pause for a translation that failed in a way that may pass by itself (see
# classify_failure); personal-engine.js TRANSLATION_RETRY_BACKOFF_MS is the same.
TRANSLATION_RETRY_BACKOFF_S = 0.5
TTS_REQUEST_TIMEOUT_S = 10.0


# ============== Shared HTTP client ==============
# One pooled client for all provider REST calls (keeps TLS connections warm), shared by every user's
# requests. API keys are NEVER stored on it - they travel in per-request headers only - and it keeps
# no cookies: one a provider set in answer to one user's request would go out with the next user's.

_http_client: Optional[httpx.AsyncClient] = None


def _no_cookies():
    """A cookie jar that never stores or sends a cookie (allowed_domains=[] matches no domain)."""
    from http.cookiejar import CookieJar, DefaultCookiePolicy
    return CookieJar(DefaultCookiePolicy(allowed_domains=[]))


def new_http_client(**kwargs) -> httpx.AsyncClient:
    """A client like the shared one (kwargs go to httpx, e.g. a test's transport)."""
    return httpx.AsyncClient(timeout=httpx.Timeout(20.0, connect=10.0), cookies=_no_cookies(), **kwargs)


def get_http_client() -> httpx.AsyncClient:
    """Lazily create the shared httpx client (call from inside the running event loop)."""
    global _http_client
    if _http_client is None or _http_client.is_closed:
        _http_client = new_http_client()
    return _http_client


# One connection pool for every room's OpenAI SDK client (AsyncOpenAI(http_client=...)): without it each
# room builds its own, about 0.8 MB and 0.27 s of certificate loading that blocks the event loop. The pool
# shares connections only: each client sends its own key in each request's headers (strict BYOK; the pool
# has no auth headers of its own) and the pool keeps no cookies. AsyncOpenAI.close() closes the http_client
# it was given, so a room never closes its client (see server.Session.close_openai_client).
_openai_http_client: Optional[httpx.AsyncClient] = None


def new_openai_http_client(**kwargs) -> httpx.AsyncClient:
    """A pool like the shared one (kwargs go to httpx, e.g. a test's transport)."""
    from openai import DefaultAsyncHttpxClient

    # The SDK's own settings (connection limits, redirects), which each room's client used to get; every
    # request sets its own timeout. No cookie is stored or sent.
    return DefaultAsyncHttpxClient(cookies=_no_cookies(), **kwargs)


def openai_http_client() -> httpx.AsyncClient:
    """The shared pool for the OpenAI SDK clients (created on first use; closed by close_http_client)."""
    global _openai_http_client
    if _openai_http_client is None or _openai_http_client.is_closed:
        _openai_http_client = new_openai_http_client()
    return _openai_http_client


async def close_http_client() -> None:
    """Close the shared clients (call from the app's shutdown hook)."""
    global _http_client, _openai_http_client
    clients = (_http_client, _openai_http_client)
    _http_client = _openai_http_client = None
    for client in clients:
        if client is not None:
            try:
                await client.aclose()
            except Exception:
                pass


# ============== Tier selection ==============

TIERS = {
    "premium": {"stt": "deepgram", "translation_model": "gpt-6.1-terra", "tts": "openai"},
    "budget": {"stt": "soniox", "translation_model": "gpt-6-luna", "tts": "inworld"},
}


def _env(name: str, default: str = "") -> str:
    return (os.getenv(name) or default).strip()


TIER = _env("TRANSLATOR_TIER", "premium").lower()
if TIER not in TIERS:
    logger.warning("Unknown TRANSLATOR_TIER '%s'; using 'premium'. Valid values: %s", TIER, ", ".join(TIERS))
    TIER = "premium"

STT_PROVIDER = _env("STT_PROVIDER", TIERS[TIER]["stt"]).lower()
if STT_PROVIDER not in ("deepgram", "soniox"):
    logger.warning("Unknown STT_PROVIDER '%s'; using '%s'", STT_PROVIDER, TIERS[TIER]["stt"])
    STT_PROVIDER = TIERS[TIER]["stt"]

# The only model translations use. If the OpenAI account can't use it, translation stops with an error
# for the host (a "model" failure, see classify_failure); no other model is ever tried.
TRANSLATION_MODEL = _env("TRANSLATION_MODEL", TIERS[TIER]["translation_model"])

TTS_PROVIDER = _env("TTS_PROVIDER", TIERS[TIER]["tts"]).lower()
if TTS_PROVIDER not in ("elevenlabs", "inworld", "openai", "deepgram"):
    logger.warning("Unknown TTS_PROVIDER '%s'; using '%s'", TTS_PROVIDER, TIERS[TIER]["tts"])
    TTS_PROVIDER = TIERS[TIER]["tts"]

# Model ids (override to try others, e.g. ELEVENLABS_MODEL=eleven_v4_turbo for 90+ languages)
OPENAI_TTS_MODEL = _env("OPENAI_TTS_MODEL", "gpt-4o-mini-tts")
OPENAI_TTS_FALLBACK_MODEL = _env("OPENAI_TTS_FALLBACK_MODEL", "tts-1")
OPENAI_TTS_INSTRUCTIONS = _env(
    "OPENAI_TTS_INSTRUCTIONS",
    "Voice Affect: Warm, clear, resonant broadcast studio microphone with zero background noise.\n"
    "Tone: Calm, dignified simultaneous conference interpreter delivering a live lecture.\n"
    "Pacing: Deliberate, unhurried, steady narration cadence; articulate every word calmly without rushing.\n"
    "Pauses: Smooth connected phrasing with brief, natural breaths at punctuation.",
)
ELEVENLABS_MODEL = _env("ELEVENLABS_MODEL", "eleven_flash_v2_5")
_VALID_ELEVENLABS_MP3_FORMATS = frozenset({
    "mp3_22050_32",
    "mp3_44100_32",
    "mp3_44100_64",
    "mp3_44100_96",
    "mp3_44100_128",
    "mp3_44100_192",
})
ELEVENLABS_OUTPUT_FORMAT = _env("ELEVENLABS_OUTPUT_FORMAT", "mp3_44100_64")
if ELEVENLABS_OUTPUT_FORMAT not in _VALID_ELEVENLABS_MP3_FORMATS:
    logger.warning("Unknown ELEVENLABS_OUTPUT_FORMAT '%s'; using 'mp3_44100_64'", ELEVENLABS_OUTPUT_FORMAT)
    ELEVENLABS_OUTPUT_FORMAT = "mp3_44100_64"
INWORLD_MODEL = _env("INWORLD_MODEL", "inworld-tts-2-flash")
INWORLD_DEFAULT_VOICE = _env("INWORLD_DEFAULT_VOICE", "Dennis")
SONIOX_MODEL = _env("SONIOX_MODEL", "stt-rt-v6")

# Endpoints (overridable so the integrations can be tested against local stand-ins)
SONIOX_URL = _env("SONIOX_URL", "wss://stt-rt.soniox.com/transcribe-websocket")
INWORLD_BASE_URL = _env("INWORLD_BASE_URL", "https://api.inworld.ai").rstrip("/")
ELEVENLABS_BASE_URL = _env("ELEVENLABS_BASE_URL", "https://api.elevenlabs.io").rstrip("/")
GEMINI_BASE_URL = _env("GEMINI_BASE_URL", "https://generativelanguage.googleapis.com").rstrip("/")
GEMINI_LIVE_TRANSLATE_MODEL = _env("GEMINI_LIVE_TRANSLATE_MODEL", "gemini-3.5-live-translate-preview")


def session_key(user_keys: Optional[dict], provider: str) -> Optional[str]:
    """The session's own key for `provider`, or None when the user sent none.

    Strict BYOK: there is no fallback. <PROVIDER>_API_KEY in the server's environment is never read,
    and callers must refuse before building a client: the OpenAI and Deepgram SDKs read
    OPENAI_API_KEY / DEEPGRAM_API_KEY themselves when given None or "".
    """
    key = user_keys.get(provider) if isinstance(user_keys, dict) else None
    if not isinstance(key, str):
        return None
    key = key.strip()
    return key if key and key != "dummy_key" else None


def describe() -> dict:
    """Non-secret summary of the active stack (shown at startup and served to the pages)."""
    return {
        "tier": TIER,
        "stt_provider": STT_PROVIDER,
        "translation_model": TRANSLATION_MODEL,
        "tts_provider": TTS_PROVIDER,
        "openai_tts_model": OPENAI_TTS_MODEL,
    }


# ============== Translation (OpenAI chat models) ==============

# What each model turned out to accept, learned from the API's own error messages.
_model_quirks: dict = {}


def _quirks_for(model: str) -> dict:
    if model not in _model_quirks:
        newer = bool(re.match(r"^(gpt-[5-9]|o\d)", model))
        _model_quirks[model] = {
            "temperature": True,
            "max_key": "max_completion_tokens" if newer else "max_tokens",
            # Newer models reason by default (slow); "none" keeps live translation fast.
            "reasoning": newer,
            "cache_key": True,
        }
    return _model_quirks[model]


def prompt_cache_key(model: str, system_prompt: str) -> str:
    """OpenAI `prompt_cache_key` for requests that start with `system_prompt` on `model` ("" if none).

    A short hash only (never the text, a key or an id), so a session's requests, which share that
    prefix, are routed to the same prompt cache. personal-engine.js promptCacheKey gives the same key.
    """
    if not system_prompt:
        return ""
    digest = hashlib.sha256(f"{model}\n{system_prompt}".encode("utf-8", "replace")).hexdigest()
    return f"rt-{digest[:16]}"


def _token_count(value) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        return 0
    return int(value)


def _usage_field(obj, name: str):
    return obj.get(name) if isinstance(obj, dict) else getattr(obj, name, None)


def parse_usage(usage) -> dict:
    """Token counts from a chat completion's `usage` (an SDK object or a dict); missing fields count 0."""
    prompt_details = _usage_field(usage, "prompt_tokens_details")
    completion_details = _usage_field(usage, "completion_tokens_details")
    return {
        "prompt": _token_count(_usage_field(usage, "prompt_tokens")),
        "cached": _token_count(_usage_field(prompt_details, "cached_tokens")),
        "cache_write": _token_count(_usage_field(prompt_details, "cache_write_tokens")),
        "completion": _token_count(_usage_field(usage, "completion_tokens")),
        "reasoning": _token_count(_usage_field(completion_details, "reasoning_tokens")),
    }


class TokenUsage:
    """Running token totals of one session's chat completions: counts only, never text.

    personal-engine.js TokenUsage keeps the same token totals and gives the same summary(); `failed` and
    `models` (for the server's usage line) are the server's only.
    """

    _COUNTS = ("requests", "failed", "prompt", "cached", "cache_write", "completion", "reasoning")

    def __init__(self) -> None:
        self.requests = 0
        # Requests sent that got no answer: an error, a timeout, or abandoned in flight; a failed try that
        # was retried counts here too (see _chat_once). Shown in the server's usage line, not in summary().
        self.failed = 0
        self.prompt = self.cached = self.cache_write = self.completion = self.reasoning = 0
        # Answered requests per model (the server's usage line names the models; not part of summary())
        self.models: Dict[str, int] = {}

    def copy(self) -> "TokenUsage":
        other = TokenUsage()
        for name in self._COUNTS:
            setattr(other, name, getattr(self, name))
        other.models = dict(self.models)
        return other

    def since(self, earlier: "TokenUsage") -> "TokenUsage":
        """What was added after `earlier`, an earlier copy() of this object."""
        delta = TokenUsage()
        for name in self._COUNTS:
            setattr(delta, name, getattr(self, name) - getattr(earlier, name))
        delta.models = {m: n - earlier.models.get(m, 0) for m, n in self.models.items() if n > earlier.models.get(m, 0)}
        return delta

    def add(self, usage, model: Optional[str] = None) -> None:
        """Count one answered request on `model` and its `usage` (an SDK object, a dict or None)."""
        self.requests += 1
        if model:
            self.models[model] = self.models.get(model, 0) + 1
        for name, count in parse_usage(usage).items():
            setattr(self, name, getattr(self, name) + count)

    def summary(self) -> str:
        # Integer percent, rounded half up with integer maths so Python and JS print the same.
        hit = f"{(self.cached * 100 + self.prompt // 2) // self.prompt}%" if self.prompt else "n/a"
        return (f"requests={self.requests} prompt={self.prompt} cached={self.cached} cache_hit={hit} "
                f"cache_write={self.cache_write} completion={self.completion} reasoning={self.reasoning}")


async def _chat_once(client, model: str, messages: list, temperature: float, max_tokens: int,
                     usage: Optional[TokenUsage] = None) -> str:
    """One chat completion on `model`, adapting to the parameters it turns out to reject (a 400 naming
    one), plus one more try after TRANSLATION_RETRY_BACKOFF_S for a failure classify_failure calls
    retryable (network error, timeout, rate limit, 5xx). Never another model, and never a repeat of a
    request that failed for good (quota, key, model access): the client must not retry on its own either
    (max_retries=0). personal-engine.js chatOnce does the same."""
    q = _quirks_for(model)
    first = messages[0] if messages else None
    system_prompt = first.get("content") if isinstance(first, dict) and first.get("role") == "system" else ""
    cache_key = prompt_cache_key(model, system_prompt if isinstance(system_prompt, str) else "")
    last_error = None
    quirk_tries = 0
    retried = False
    while quirk_tries < 5:  # one try per parameter a model can turn out to reject, plus one
        kwargs = {"model": model, "messages": messages}
        extra = {}
        if q["temperature"]:
            kwargs["temperature"] = temperature
        if q["max_key"] == "max_tokens":
            kwargs["max_tokens"] = max_tokens
        else:
            extra["max_completion_tokens"] = max_tokens
        if q["reasoning"]:
            extra["reasoning_effort"] = "none"
        if cache_key and q["cache_key"]:
            extra["prompt_cache_key"] = cache_key
        if extra:
            kwargs["extra_body"] = extra
        try:
            response = await client.chat.completions.create(**kwargs)
        except asyncio.CancelledError:
            if usage is not None:
                usage.failed += 1  # sent, then abandoned in flight (e.g. at the caller's time limit)
            raise
        except Exception as e:
            if usage is not None:
                usage.failed += 1
            last_error = e
            if getattr(e, "status_code", None) == 400:
                quirk_tries += 1
                msg = str(e).lower()
                # Adapt to what this model accepts, remember it, and try again.
                if "prompt_cache_key" in msg and q["cache_key"]:
                    q["cache_key"] = False
                elif "max_tokens" in msg and q["max_key"] == "max_tokens":
                    q["max_key"] = "max_completion_tokens"
                elif "temperature" in msg and q["temperature"]:
                    q["temperature"] = False
                elif "reasoning" in msg and q["reasoning"]:
                    q["reasoning"] = False
                else:
                    raise  # any other 400 fails this request only (a transient failure for the caller)
                continue
            if not retried and classify_exception(e).retryable:
                retried = True
                await asyncio.sleep(TRANSLATION_RETRY_BACKOFF_S)
                continue
            raise
        if usage is not None:
            usage.add(getattr(response, "usage", None), model=model)
        return (response.choices[0].message.content or "").strip()
    raise last_error


async def chat_complete(client, messages: list, temperature: float = 0.3, max_tokens: int = 500,
                        model: Optional[str] = None, api_key: Optional[str] = None,
                        usage: Optional[TokenUsage] = None) -> str:
    """Run a chat completion on `model` (default: the tier's translation model), and only on that model.

    A model the account can't use fails like any other request: classify_exception calls a 403/404
    naming the model a "model" failure, and the caller stops translating (see server.translate_text).
    Pass an existing AsyncOpenAI (built with max_retries=0, see _chat_once) as `client` to reuse its
    connection pool. If `client` is None, a short-lived one is built from `api_key` and closed afterwards.
    `usage`, if given, adds up the token counts of the answered request (see TokenUsage).
    """
    owns_client = client is None
    if owns_client:
        if not api_key:
            raise ValueError("chat_complete needs either a client or an api_key")
        from openai import AsyncOpenAI
        # Its own connection pool, for this one call: nothing it keeps (a cookie) reaches another user.
        client = AsyncOpenAI(api_key=api_key, timeout=TRANSLATION_TIMEOUT_S, max_retries=0)
    try:
        return await _chat_once(client, model or TRANSLATION_MODEL, messages, temperature, max_tokens, usage)
    finally:
        if owns_client:
            try:
                await client.close()
            except Exception:
                pass


# ============== Key checks (used by the guided setup page) ==============

DEEPGRAM_BASE_URL = _env("DEEPGRAM_BASE_URL", "https://api.deepgram.com").rstrip("/")


def _result(status: str, message: str) -> dict:
    """status: valid | warning | invalid | error.  ok is True when the key can be used."""
    return {"ok": status in ("valid", "warning"), "status": status, "message": message}


async def test_key(service: str, key: str) -> dict:
    """Check one API key with the cheapest possible real request. Never logs the key."""
    key = (key or "").strip()
    if len(key) >= 2 and key[0] == key[-1] and key[0] in ("'", '"'):
        key = key[1:-1].strip()
    # A pasted "Token <key>" / "Bearer <key>" header value; the word alone is no key (nothing is sent).
    key = re.sub(r"^(?:Token|Bearer)(?:\s+|$)", "", key, flags=re.IGNORECASE).strip()
    if not key:
        return _result("invalid", "Paste your key first.")
    if len(key) > 512 or any(c.isspace() for c in key):
        return _result("invalid", "That doesn't look like a key - it should be one long string with no spaces.")

    try:
        if service == "deepgram":
            client = get_http_client()
            r = await client.get(f"{DEEPGRAM_BASE_URL}/v1/projects",
                                 headers={"Authorization": f"Token {key}"},
                                 timeout=10.0)
            if r.status_code == 200:
                return _result("valid", "Deepgram key works.")
            if r.status_code == 401:
                return _result("invalid", "Deepgram did not accept this key. Copy it again from the Deepgram console - the full key is only shown once, when you create it.")
            if r.status_code == 403:
                return _result("warning", "Deepgram recognised the key, but it has limited permissions so it could not be fully checked. It may still work.")
            return _result("error", f"Deepgram answered with an unexpected status ({r.status_code}). Try again in a moment.")

        if service == "openai":
            model = TRANSLATION_MODEL
            try:
                # One tiny request on the model hosting translates with, and only on that model: checks
                # the key, the account's credit and its access to the model in one go.
                await chat_complete(None, [{"role": "user", "content": "Reply with: ok"}],
                                    temperature=0, max_tokens=16, model=model, api_key=key)
                return _result("valid", f"OpenAI key works with the translation model {model}.")
            except Exception as e:
                status = getattr(e, "status_code", None)
                kind = classify_exception(e).kind
                if kind == "quota":
                    return _result("invalid", "The key is correct, but the OpenAI account has no credit. Add a payment method and a small amount of credit under Billing, then test again.")
                if kind == "model":
                    return _result("invalid", f"The key is correct, but this OpenAI account can't use the translation model {model}, so it can't be used for hosting. Use a key from an account that has access to {model} (new accounts sometimes need credit added first).")
                if kind == "auth" and status == 401:
                    return _result("invalid", "OpenAI did not accept this key. Create a new secret key and paste the whole thing (it starts with sk-).")
                if kind == "auth":
                    return _result("invalid", "OpenAI refused requests with this key (permission denied). Check the key's permissions, or create a new secret key, then test again.")
                if status == 429:
                    return _result("warning", "The key is correct, but OpenAI is rate-limiting it right now. It should work in a moment.")
                if isinstance(status, int):
                    return _result("error", f"OpenAI answered with an unexpected status ({status}). Try again in a moment.")
                return _result("error", "Could not reach OpenAI to check the key. Try again in a moment.")

        if service == "elevenlabs":
            client = get_http_client()
            r = await client.get(f"{ELEVENLABS_BASE_URL}/v1/user",
                                 headers={"xi-api-key": key},
                                 timeout=10.0)
            if r.status_code == 200:
                note = ""
                try:
                    sub = r.json().get("subscription", {})
                    used, limit = sub.get("character_count"), sub.get("character_limit")
                    if isinstance(used, int) and isinstance(limit, int) and limit > 0:
                        note = f" {max(0, limit - used):,} characters left in this billing period."
                except Exception:
                    pass
                return _result("valid", "ElevenLabs key works." + note)
            if r.status_code == 401:
                if "missing_permissions" in r.text:
                    return _result("warning", "ElevenLabs recognised the key, but it is a restricted key. Make sure Text to Speech and Voices access are switched on for it.")
                return _result("invalid", "ElevenLabs did not accept this key. Copy it again from your ElevenLabs API keys page.")
            return _result("error", f"ElevenLabs answered with an unexpected status ({r.status_code}). Try again in a moment.")

        if service == "gemini":
            client = get_http_client()
            r = await client.get(
                f"{GEMINI_BASE_URL}/v1beta/models/{GEMINI_LIVE_TRANSLATE_MODEL}",
                headers={"x-goog-api-key": key},
                timeout=10.0,
            )
            if r.status_code == 200:
                return _result("valid", f"Gemini key works and can access {GEMINI_LIVE_TRANSLATE_MODEL}.")
            if r.status_code in (400, 401, 403):
                body_lower = r.text.lower()
                if "api_key_invalid" in body_lower or "api key not valid" in body_lower or r.status_code == 401:
                    return _result("invalid", "Google Gemini did not accept this key. Create or copy a Gemini API key from Google AI Studio.")
                if r.status_code == 403:
                    return _result("warning", "Gemini recognised the key, but it may lack permission or billing for this model.")
                return _result("invalid", "Google Gemini did not accept this key. Copy it again from Google AI Studio.")
            if r.status_code == 404:
                return _result("warning", f"Gemini key looks valid, but {GEMINI_LIVE_TRANSLATE_MODEL} was not found for this account.")
            if r.status_code == 429:
                return _result("warning", "Gemini key is valid, but rate-limited right now. Try again in a moment.")
            return _result("error", f"Gemini answered with an unexpected status ({r.status_code}). Try again in a moment.")

        return _result("error", "Unknown service.")
    except Exception as e:
        logger.warning("Key test (%s) failed: %s", service, type(e).__name__)
        return _result("error", "Could not reach the provider to check the key. Check the server's internet connection and try again.")


# ============== Speech-to-text: Soniox (real-time WebSocket) ==============

_SENTENCE_END = ".?!…。？！؟"


class SonioxConnection:
    """Soniox real-time STT with the same small interface the server uses for Deepgram:
    on(event, handler) / start(options) / send(bytes) / finish().

    The handler is called as handler(connection, result) where result looks like a Deepgram
    result: result.is_final and result.channel.alternatives[0] with .transcript, .confidence,
    .speaker and .words[0].speaker (0-based speaker numbers).
    """

    def __init__(self, api_key: str, language: str, diarize: bool = False, interim: bool = False,
                 on_error: Optional[Callable[[str], Awaitable[None]]] = None,
                 stt_keywords: Optional[List[str]] = None,
                 stt_context_text: str = "",
                 stt_topic: str = "",
                 room: str = ""):
        self.api_key = api_key
        self.room = room  # for log lines only
        self.language = language
        self.diarize = diarize
        self.interim = interim
        self.on_error = on_error
        self.stt_keywords = [str(k).strip() for k in (stt_keywords or []) if str(k).strip()]
        self.stt_context_text = (stt_context_text or "").strip()
        self.stt_topic = (stt_topic or "").strip()
        self.error: Optional[str] = None
        self._handler = None
        self._error_handler: Optional[Callable] = None
        self._close_handler: Optional[Callable] = None
        self._ws = None
        self._reader: Optional[asyncio.Task] = None
        self._keepalive: Optional[asyncio.Task] = None
        self._first_message = asyncio.Event()  # set on first WS message or on error
        self._starting = False  # True while start() is running (it reports failures itself)
        self._finished = False  # True once finish() was called
        self._closed = False  # True once the socket is known dead/closed
        self._final_text = ""
        self._final_speaker: Optional[int] = None
        self._final_start_s: Optional[float] = None
        self._final_end_s: Optional[float] = None
        self._confidences: List[float] = []
        self._last_interim = ""

    def on(self, event, handler):
        """Register a handler by event. Accepts Deepgram's LiveTranscriptionEvents or plain names:
        transcript/results -> handler(connection, result); error -> handler(connection, message);
        close -> handler(connection)."""
        name = str(getattr(event, "value", event)).strip().lower()
        if name in ("transcript", "results"):
            self._handler = handler
        elif name == "error":
            self._error_handler = handler
        elif name == "close":
            self._close_handler = handler
        # other events (open, metadata, utterance end, ...) do not exist for Soniox - ignored

    def _build_context(self) -> Optional[dict]:
        """Adapt generic profile inputs (topic, instructions, keywords) into Soniox's context object."""
        ctx: dict = {}

        if self.stt_topic:
            ctx["general"] = [{"key": "topic", "value": self.stt_topic[:120]}]

        if self.stt_context_text:
            ctx["text"] = self.stt_context_text[:1500]

        merged_terms: List[str] = []
        seen = set()
        for t in self.stt_keywords:
            clean = t.strip()[:80]
            if not clean:
                continue
            key = clean.lower()
            if key not in seen:
                seen.add(key)
                merged_terms.append(clean)
                if len(merged_terms) >= 400:
                    break
        if merged_terms:
            ctx["terms"] = merged_terms

        return ctx or None

    def _config(self, include_key: bool) -> dict:
        cfg = {
            "model": SONIOX_MODEL,
            "audio_format": "auto",  # the browser sends WebM/Opus; detected from the stream header
            "language_hints": [self.language],
            "enable_speaker_diarization": bool(self.diarize),
            "enable_endpoint_detection": True,
        }
        ctx = self._build_context()
        if ctx:
            cfg["context"] = ctx
        if include_key:
            cfg["api_key"] = self.api_key
        return cfg

    async def _close_ws(self, ws):
        if ws is not None:
            try:
                await ws.close()
            except Exception:
                pass

    async def start(self, options=None, addons=None) -> bool:
        if not self.api_key:
            self.error = "No Soniox API key (add your own in Settings)"
            logger.warning("Soniox%s: %s", _in_room(self.room), self.error)
            return False
        self._starting = True
        try:
            try:
                try:
                    # Current auth: key in the WebSocket protocols list.
                    self._ws = await websockets.connect(
                        SONIOX_URL, subprotocols=["soniox-api-key", self.api_key], max_size=2**20)
                    await self._ws.send(json.dumps(self._config(include_key=False)))
                except Exception as first:
                    # Older auth: key inside the first message. Close the first socket first.
                    logger.info("Soniox%s: protocols-list auth failed (%s); trying key-in-message",
                                _in_room(self.room), type(first).__name__)
                    await self._close_ws(self._ws)
                    self._ws = None
                    self._ws = await websockets.connect(SONIOX_URL, max_size=2**20)
                    await self._ws.send(json.dumps(self._config(include_key=True)))
            except Exception as e:
                await self._close_ws(self._ws)
                self._ws = None
                self.error = f"Could not connect to Soniox ({type(e).__name__})"
                logger.warning("Soniox%s: %s", _in_room(self.room), self.error)
                return False

            self._reader = asyncio.create_task(self._read_loop())
            self._keepalive = asyncio.create_task(self._keepalive_loop())
            # A bad key or config is reported straight away - wait for the first message/error
            # (up to 0.7 s) instead of always sleeping.
            try:
                await asyncio.wait_for(self._first_message.wait(), timeout=0.7)
            except asyncio.TimeoutError:
                pass
            return self.error is None
        finally:
            self._starting = False

    async def send(self, data: bytes):
        if self._ws is None or self._closed or self.error is not None or self._finished:
            return
        try:
            await self._ws.send(data)
        except Exception:
            # Dead socket: stop feeding it (the read loop reports the disconnect).
            self._closed = True
            self._first_message.set()

    async def finish(self):
        self._finished = True
        self._closed = True
        tasks = [t for t in (self._keepalive, self._reader) if t is not None]
        if self._keepalive:
            self._keepalive.cancel()
        ws = self._ws
        self._ws = None
        if ws is not None:
            try:
                await ws.send("")  # empty text frame = end of audio
                if self._reader and not self._reader.done():
                    await asyncio.wait_for(asyncio.shield(self._reader), timeout=2.0)
            except Exception:
                pass
            await self._close_ws(ws)
        for t in tasks:
            t.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        if self._close_handler:
            try:
                await self._close_handler(self)
            except Exception:
                pass

    async def _keepalive_loop(self):
        try:
            while True:
                await asyncio.sleep(15)
                await self._ws.send(json.dumps({"type": "keepalive"}))
        except Exception:
            pass

    async def _emit(self, text: str, is_final: bool):
        text = text.strip()
        if not text or self._handler is None:
            return
        confidence = (sum(self._confidences) / len(self._confidences)) if self._confidences else 1.0
        speaker = self._final_speaker
        start_s = self._final_start_s if is_final else None
        end_s = self._final_end_s if is_final else None
        duration_s = max(0.0, end_s - start_s) if (start_s is not None and end_s is not None) else None
        alt = SimpleNamespace(
            transcript=text,
            confidence=confidence,
            speaker=speaker,
            words=[SimpleNamespace(speaker=speaker, start=start_s, end=end_s)],
        )
        result = SimpleNamespace(
            channel=SimpleNamespace(alternatives=[alt]),
            is_final=is_final,
            start=start_s,
            duration=duration_s,
        )
        try:
            await self._handler(self, result)
        except Exception as e:
            logger.error("Soniox%s: transcript handler error: %s", _in_room(self.room), type(e).__name__)

    async def _flush(self):
        text = self._final_text
        self._final_text = ""
        await self._emit(text, True)
        self._confidences = []
        self._final_start_s = None
        self._final_end_s = None
        self._last_interim = ""

    async def _read_loop(self):
        try:
            async for raw in self._ws:
                self._first_message.set()
                if isinstance(raw, bytes):
                    continue
                msg = json.loads(raw)

                if msg.get("error_code"):
                    self.error = f"Soniox error {msg.get('error_code')}"
                    logger.warning("Soniox%s: %s", _in_room(self.room), self.error)
                    if not self._starting and not self._finished:
                        if self.on_error:
                            try:
                                await self.on_error("Speech recognition stopped (Soniox). Check the server log.")
                            except Exception:
                                pass
                        if self._error_handler:
                            try:
                                await self._error_handler(self, self.error)
                            except Exception:
                                pass
                    break

                non_final = ""
                for tok in msg.get("tokens", []):
                    text = tok.get("text", "")
                    if tok.get("translation_status") == "translation":
                        continue
                    if not tok.get("is_final"):
                        non_final += text
                        continue
                    if text in ("<end>", "<fin>"):
                        await self._flush()
                        continue
                    speaker = None
                    if tok.get("speaker") is not None:
                        try:
                            speaker = max(0, int(tok["speaker"]) - 1)  # Soniox counts from "1"
                        except (TypeError, ValueError):
                            speaker = None
                    if (speaker is not None and self._final_speaker is not None
                            and speaker != self._final_speaker and self._final_text.strip()):
                        await self._flush()  # speaker changed - close the previous speaker's text
                    if speaker is not None:
                        self._final_speaker = speaker
                    start_ms = tok.get("start_ms")
                    end_ms = tok.get("end_ms")
                    if isinstance(start_ms, (int, float)):
                        tok_start_s = float(start_ms) / 1000.0
                        if self._final_start_s is None or tok_start_s < self._final_start_s:
                            self._final_start_s = tok_start_s
                    if isinstance(end_ms, (int, float)):
                        tok_end_s = float(end_ms) / 1000.0
                        if self._final_end_s is None or tok_end_s > self._final_end_s:
                            self._final_end_s = tok_end_s
                    if isinstance(tok.get("confidence"), (int, float)):
                        self._confidences.append(float(tok["confidence"]))
                    self._final_text += text

                finished_text = self._final_text.rstrip()
                if (finished_text and finished_text[-1] in _SENTENCE_END
                        and (not non_final or non_final[:1].isspace())):
                    # A full sentence is final: hand it over now instead of waiting for a pause.
                    await self._flush()
                elif self.interim:
                    current = (self._final_text + non_final).strip()
                    if current and current != self._last_interim:
                        self._last_interim = current
                        await self._emit(current, False)

                if msg.get("finished"):
                    break
        except asyncio.CancelledError:
            raise
        except Exception as e:
            if self.error is None:
                self.error = f"Soniox connection lost ({type(e).__name__})"
                logger.warning("Soniox%s: %s", _in_room(self.room), self.error)
                if not self._starting and not self._finished:
                    if self.on_error:
                        try:
                            await self.on_error("Speech recognition disconnected (Soniox).")
                        except Exception:
                            pass
                    if self._error_handler:
                        try:
                            await self._error_handler(self, self.error)
                        except Exception:
                            pass
        finally:
            self._closed = True
            self._first_message.set()
            if not self._finished and self._final_text.strip():
                await self._flush()


# ============== Classifying provider failures ==============

_TTS_RETRY_BACKOFFS: Tuple[float, ...] = (0.6, 1.4)
_QUOTA_MARKERS: Tuple[str, ...] = ("insufficient_quota", "credit_balance_exhausted")
_QUOTA_WORDS: Tuple[str, ...] = ("quota", "billing", "credit")


class FailureClass(NamedTuple):
    """What a failed provider request means. kind: "quota" (out of credit), "auth" (key refused),
    "model" (the account can't use the requested model), or None (this request only: transient).
    retryable: repeating the same request at once may work (never for a kind)."""
    kind: Optional[str]
    retryable: bool


def classify_failure(status_code: Optional[int], body_text: str = "") -> FailureClass:
    """The one classifier for every provider failure; personal-engine.js classifyFailure gives the same
    answers, and tests/failure_cases.json holds the cases both are checked against.

    - "quota": HTTP 402, or 401/403/429 whose body says insufficient_quota or credit_balance_exhausted,
      or names quota, billing or credit without "rate limit" (ElevenLabs reports used-up credit as 401
      quota_exceeded; OpenAI rate limits link to the billing page).
    - "auth": any other 401, and a 403 that doesn't name a model.
    - "model": a 403 or 404 whose body names a model (OpenAI: model_not_found, "does not have access to
      model"). A 404 that doesn't (e.g. an unknown voice) is a transient failure of that request.
    - None: everything else. Retryable: a plain 429 (rate limit), a 5xx, and no HTTP status at all (a
      network error or a timeout). Not retryable: any other status, e.g. a 400.
    """
    if not isinstance(status_code, int) or status_code <= 0:
        return FailureClass(None, True)
    lower = (body_text or "").lower()
    if status_code == 402 or (status_code in (401, 403, 429) and (
        any(marker in lower for marker in _QUOTA_MARKERS)
        or ("rate limit" not in lower and any(word in lower for word in _QUOTA_WORDS))
    )):
        return FailureClass("quota", False)
    if status_code == 401:
        return FailureClass("auth", False)
    if status_code in (403, 404) and "model" in lower:
        return FailureClass("model", False)
    if status_code == 403:
        return FailureClass("auth", False)
    return FailureClass(None, status_code == 429 or 500 <= status_code <= 599)


def _status_and_body(exc: BaseException) -> Tuple[Optional[int], str]:
    """HTTP status and response text of an SDK/HTTP exception, or (None, "") when it has no status."""
    status = getattr(exc, "status_code", None)
    if not isinstance(status, int):
        return None, ""
    body = ""
    resp = getattr(exc, "response", None)
    if resp is not None:
        try:
            body = resp.text or ""
        except Exception:
            body = ""
    return status, body or str(exc)


def classify_exception(exc: BaseException) -> FailureClass:
    """classify_failure for an SDK/HTTP exception. One without an HTTP status is transient, and
    retryable only when it is a network error or a timeout (not, say, a bug of ours)."""
    status, body = _status_and_body(exc)
    if status is not None:
        return classify_failure(status, body)
    network = isinstance(exc, (httpx.TransportError, asyncio.TimeoutError, TimeoutError, ConnectionError)) \
        or type(exc).__name__ in ("APIConnectionError", "APITimeoutError")
    return FailureClass(None, network)


class ProviderFailure(Exception):
    """A provider call failed in a way retrying can't fix: kind "auth" (key refused), "quota" (account
    out of credit) or "model" (the account can't use `model`). Holds only our own labels (the provider's
    name, the kind, the model we asked for), never the provider's response."""

    def __init__(self, provider: str, kind: str, model: Optional[str] = None) -> None:
        super().__init__(f"{provider} {kind} failure")
        self.provider = provider
        self.kind = kind
        self.model = model


def raise_if_fatal(provider: str, status_code: Optional[int], body_text: str = "",
                   model: Optional[str] = None) -> None:
    """Raise ProviderFailure when an HTTP failure won't fix itself; return for transient ones."""
    kind = classify_failure(status_code, body_text).kind
    if kind:
        raise ProviderFailure(provider, kind, model=model)


# ============== Text-to-speech: ElevenLabs (REST) ==============

_BREAK_TAG = re.compile(r"\s*<break[^>]*/>\s*")
_ELEVENLABS_VOICE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


async def elevenlabs_tts(api_key: str, voice_id: str, text: str, speed: float = 1.0,
                         language_code: Optional[str] = None, model: Optional[str] = None,
                         previous_text: Optional[str] = None, room: Optional[str] = None) -> Optional[bytes]:
    """Generate MP3 speech with ElevenLabs using the configured model.

    Returns None on a transient failure; raises ProviderFailure for a rejected key, no credit or a
    model the account can't use. `room` only labels the log lines.
    """
    if not api_key:
        logger.warning("ElevenLabs voice error%s: no API key", _in_room(room))
        return None
    if not voice_id or not _ELEVENLABS_VOICE_ID_RE.match(voice_id):
        logger.warning("ElevenLabs voice error%s: invalid voice_id", _in_room(room))
        return None
    model = model or ELEVENLABS_MODEL
    v3_or_v4 = model.startswith(("eleven_v3", "eleven_v4"))
    voice_settings = {"stability": 0.5, "similarity_boost": 0.75}
    if v3_or_v4:
        # These models take no SSML break tags and no speed setting.
        text = _BREAK_TAG.sub(" ", text).strip()
    else:
        voice_settings["speed"] = max(0.7, min(1.2, speed))

    body = {"text": text, "model_id": model, "voice_settings": voice_settings}
    english_only = model in ("eleven_turbo_v2", "eleven_flash_v2", "eleven_monolingual_v1")
    if language_code and not english_only and "multilingual_v2" not in model:
        body["language_code"] = language_code
    if previous_text and not v3_or_v4:
        prev_clean = re.sub(r"\s+", " ", previous_text).strip()[-250:]
        if prev_clean:
            body["previous_text"] = prev_clean

    client = get_http_client()
    for attempt in range(len(_TTS_RETRY_BACKOFFS) + 1):
        try:
            r = await client.post(
                f"{ELEVENLABS_BASE_URL}/v1/text-to-speech/{voice_id}",
                params={"output_format": ELEVENLABS_OUTPUT_FORMAT},
                headers={"xi-api-key": api_key},
                json=body,
                timeout=TTS_REQUEST_TIMEOUT_S,
            )
            if r.status_code == 200:
                return r.content
            if attempt < len(_TTS_RETRY_BACKOFFS) and classify_failure(r.status_code, r.text).retryable:
                await asyncio.sleep(_TTS_RETRY_BACKOFFS[attempt])
                continue
            logger.warning("ElevenLabs voice error%s (%s): HTTP %s", _in_room(room), model, r.status_code)
            raise_if_fatal("ElevenLabs", r.status_code, r.text, model=model)
            return None
        except (asyncio.CancelledError, ProviderFailure):
            raise
        except Exception as e:
            if attempt < len(_TTS_RETRY_BACKOFFS) and classify_exception(e).retryable:
                await asyncio.sleep(_TTS_RETRY_BACKOFFS[attempt])
                continue
            logger.warning("ElevenLabs voice error%s (%s): %s", _in_room(room), model, type(e).__name__)
            return None
    return None


async def fetch_elevenlabs_voices(api_key: str) -> List[dict]:
    """Fetch voices from ElevenLabs as [{"id", "name", "description"}]."""
    if not api_key or api_key == "dummy_key":
        return []
    try:
        client = get_http_client()
        r = await client.get(
            f"{ELEVENLABS_BASE_URL}/v1/voices",
            headers={"xi-api-key": api_key},
            timeout=10.0,
        )
        if r.status_code != 200:
            logger.warning("ElevenLabs voices: HTTP %s", r.status_code)
            return []
        voices = []
        for v in r.json().get("voices", []):
            vid = v.get("voice_id")
            if not vid:
                continue
            labels = v.get("labels") or {}
            desc = labels.get("description") or v.get("category", "generated")
            gender = labels.get("gender", "")
            accent = labels.get("accent", "")
            if gender or accent:
                desc = f"{gender} {accent} - {desc}".strip()
            voices.append({"id": vid, "name": v.get("name") or vid, "description": desc})
        return voices
    except Exception as e:
        logger.warning("ElevenLabs voices: %s", type(e).__name__)
        return []


async def fetch_deepgram_voices(api_key: str, fallback_descriptions: Optional[dict] = None) -> List[dict]:
    """Fetch Deepgram Aura voices as [{"id", "name", "description"}]."""
    if not api_key or api_key == "dummy_key":
        return []
    desc_map = fallback_descriptions or {}
    try:
        client = get_http_client()
        r = await client.get(
            f"{DEEPGRAM_BASE_URL}/v1/models",
            params={"tier": "aura"},
            headers={"Authorization": f"Token {api_key}"},
            timeout=10.0,
        )
        if r.status_code != 200:
            logger.warning("Deepgram voices: HTTP %s", r.status_code)
            return []
        voices = []
        seen_ids = set()
        for m in r.json().get("models", []):
            mid = m.get("model_id") or m.get("canonical_name")
            if not mid or mid in seen_ids:
                continue
            seen_ids.add(mid)
            name = (m.get("name") or mid).replace("Aura ", "").replace(" English", "")
            desc = desc_map.get(mid, "Deepgram Aura")
            voices.append({"id": mid, "name": name, "description": desc})
        return voices
    except Exception as e:
        logger.warning("Deepgram voices: %s", type(e).__name__)
        return []


# ============== Text-to-speech: Inworld (REST) ==============

INWORLD_MAX_CHARS = 1900  # API limit is 2,000 UTF-16 units per request

INWORLD_FALLBACK_VOICES: List[Tuple[str, str, str]] = [
    ("Dennis", "Dennis", "Male - Smooth, calm and friendly"),
    ("Ashley", "Ashley", "Female - Warm, natural"),
    ("Alex", "Alex", "Male - Energetic, expressive"),
]


def _split_for_tts(text: str, limit: int) -> List[str]:
    """Split long text at sentence ends so each piece fits one request."""
    if len(text) <= limit:
        return [text]
    pieces, current = [], ""
    for sentence in re.split(r"(?<=[.?!…。？！؟])\s+", text):
        while len(sentence) > limit:  # one enormous sentence: hard split
            pieces.append(sentence[:limit])
            sentence = sentence[limit:]
        if len(current) + len(sentence) + 1 > limit and current:
            pieces.append(current)
            current = sentence
        else:
            current = (current + " " + sentence).strip()
    if current:
        pieces.append(current)
    return pieces


async def inworld_tts(api_key: str, voice_id: str, text: str, language: Optional[str] = None,
                      speaking_rate: float = 1.0, model: Optional[str] = None,
                      room: Optional[str] = None) -> Optional[bytes]:
    """Generate MP3 speech with Inworld.

    Returns None on a transient failure; raises ProviderFailure for a rejected key, no credit or a
    model the account can't use. `room` only labels the log lines.
    """
    if not api_key:
        logger.warning("Inworld voice error%s: no API key", _in_room(room))
        return None
    model = model or INWORLD_MODEL
    # Plain text only: strip any legacy section markers cleanly.
    text = re.sub(r"\s*\|\|\s*", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return None

    audio = b""
    client = get_http_client()
    for piece in _split_for_tts(text, INWORLD_MAX_CHARS):
        body = {
            "text": piece,
            "voiceId": voice_id or INWORLD_DEFAULT_VOICE,
            "modelId": model,
            "audioConfig": {
                "audioEncoding": "MP3",
                "speakingRate": max(0.5, min(1.5, speaking_rate)),
            },
        }
        if language:
            body["language"] = language
        piece_audio: Optional[bytes] = None
        for attempt in range(len(_TTS_RETRY_BACKOFFS) + 1):
            try:
                r = await client.post(
                    f"{INWORLD_BASE_URL}/tts/v1/voice",
                    headers={"Authorization": f"Basic {api_key}", "Content-Type": "application/json"},
                    json=body,
                    timeout=TTS_REQUEST_TIMEOUT_S,
                )
                if r.status_code == 200:
                    content = r.json().get("audioContent")
                    if not content:
                        logger.warning("Inworld voice error%s (%s): response had no audioContent", _in_room(room), model)
                        return None
                    piece_audio = base64.b64decode(content)
                    break
                if attempt < len(_TTS_RETRY_BACKOFFS) and classify_failure(r.status_code, r.text).retryable:
                    await asyncio.sleep(_TTS_RETRY_BACKOFFS[attempt])
                    continue
                logger.warning("Inworld voice error%s (%s): HTTP %s", _in_room(room), model, r.status_code)
                raise_if_fatal("Inworld", r.status_code, r.text, model=model)
                return None
            except (asyncio.CancelledError, ProviderFailure):
                raise
            except Exception as e:
                if attempt < len(_TTS_RETRY_BACKOFFS) and classify_exception(e).retryable:
                    await asyncio.sleep(_TTS_RETRY_BACKOFFS[attempt])
                    continue
                logger.warning("Inworld voice error%s (%s): %s", _in_room(room), model, type(e).__name__)
                return None
        if piece_audio is None:
            return None
        audio += piece_audio
    return audio or None


async def inworld_voices(api_key: Optional[str]) -> List[Tuple[str, str, str]]:
    """List Inworld's built-in voices as (id, name, description)."""
    if not api_key:
        return INWORLD_FALLBACK_VOICES
    try:
        client = get_http_client()
        r = await client.get(
            f"{INWORLD_BASE_URL}/voices/v1/voices",
            params={"filter": 'source = "SYSTEM"', "pageSize": 500},
            headers={"Authorization": f"Basic {api_key}"},
            timeout=10.0,
        )
        if r.status_code != 200:
            logger.warning("Inworld voices: HTTP %s", r.status_code)
            return INWORLD_FALLBACK_VOICES
        voices = []
        for v in r.json().get("voices", []):
            vid = v.get("voiceId")
            if not vid:
                continue
            bits = [b for b in (str(v.get("gender") or "").capitalize(), v.get("languageCode") or "") if b]
            desc = " ".join(bits)
            if v.get("description"):
                desc = (desc + " - " if desc else "") + str(v["description"])[:70]
            voices.append((vid, v.get("displayName") or vid, desc))
        return voices or INWORLD_FALLBACK_VOICES
    except Exception as e:
        logger.warning("Inworld voices: %s", type(e).__name__)
        return INWORLD_FALLBACK_VOICES
