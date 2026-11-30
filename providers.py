"""
Provider tiers for Realtime Translator.

One environment variable picks the whole stack so quality and cost can be compared:

    TRANSLATOR_TIER=premium   Deepgram Nova-3  ->  gpt-6.1-terra  ->  ElevenLabs
    TRANSLATOR_TIER=budget    Soniox           ->  gpt-6-luna     ->  Inworld

Each part can also be overridden on its own (to test one change at a time):

    STT_PROVIDER=deepgram|soniox
    TRANSLATION_MODEL=<any OpenAI chat model id>
    TTS_PROVIDER=elevenlabs|inworld|openai|deepgram     (default voice service shown on the pages)

Soniox and Inworld keys are read from the session (if the browser sends them) and otherwise
from SONIOX_API_KEY / INWORLD_API_KEY in the environment - but the environment keys are used
only for signed-in users (see resolve_key).
"""

import os
import re
import json
import base64
import asyncio
from types import SimpleNamespace
from typing import Optional, Callable, Awaitable, List, Tuple

import httpx
import websockets


# ============== Tier selection ==============

TIERS = {
    "premium": {"stt": "deepgram", "translation_model": "gpt-6.1-terra", "tts": "elevenlabs"},
    "budget": {"stt": "soniox", "translation_model": "gpt-6-luna", "tts": "inworld"},
}


def _env(name: str, default: str = "") -> str:
    return (os.getenv(name) or default).strip()


TIER = _env("TRANSLATOR_TIER", "premium").lower()
if TIER not in TIERS:
    print(f"⚠️  Unknown TRANSLATOR_TIER '{TIER}' - using 'premium'. Valid values: {', '.join(TIERS)}")
    TIER = "premium"

STT_PROVIDER = _env("STT_PROVIDER", TIERS[TIER]["stt"]).lower()
if STT_PROVIDER not in ("deepgram", "soniox"):
    print(f"⚠️  Unknown STT_PROVIDER '{STT_PROVIDER}' - using '{TIERS[TIER]['stt']}'")
    STT_PROVIDER = TIERS[TIER]["stt"]

TRANSLATION_MODEL = _env("TRANSLATION_MODEL", TIERS[TIER]["translation_model"])
# Used automatically if the tier's model is rejected by the API (wrong id, no access, ...)
FALLBACK_TRANSLATION_MODEL = _env("FALLBACK_TRANSLATION_MODEL", "gpt-4o-mini")

TTS_PROVIDER = _env("TTS_PROVIDER", TIERS[TIER]["tts"]).lower()

# Model ids (override to try others, e.g. ELEVENLABS_MODEL=eleven_v4_turbo for 90+ languages)
ELEVENLABS_MODEL = _env("ELEVENLABS_MODEL", "eleven_flash_v2_5")
INWORLD_MODEL = _env("INWORLD_MODEL", "inworld-tts-2-flash")
INWORLD_DEFAULT_VOICE = _env("INWORLD_DEFAULT_VOICE", "Dennis")
SONIOX_MODEL = _env("SONIOX_MODEL", "stt-rt-v6")

# Endpoints (overridable so the integrations can be tested against local stand-ins)
SONIOX_URL = _env("SONIOX_URL", "wss://stt-rt.soniox.com/transcribe-websocket")
INWORLD_BASE_URL = _env("INWORLD_BASE_URL", "https://api.inworld.ai").rstrip("/")
ELEVENLABS_BASE_URL = _env("ELEVENLABS_BASE_URL", "https://api.elevenlabs.io").rstrip("/")


def resolve_key(user_keys: Optional[dict], provider: str,
                allow_server_key: bool = False) -> Optional[str]:
    """Key for a provider: the session's own key first, then <PROVIDER>_API_KEY from the environment.

    The server's own key is used only when allow_server_key is True - a signed-in user, or local
    development with HOST_LOGIN_REQUIRED=false. Anonymous visitors must bring their own key so
    they can't spend the server owner's account.
    """
    key = (user_keys or {}).get(provider)
    if key and key != "dummy_key":
        return key
    if not allow_server_key:
        return None
    return os.getenv(f"{provider.upper()}_API_KEY") or None


def describe() -> dict:
    """Non-secret summary of the active stack (shown at startup and served to the pages)."""
    return {
        "tier": TIER,
        "stt_provider": STT_PROVIDER,
        "translation_model": TRANSLATION_MODEL,
        "tts_provider": TTS_PROVIDER,
    }


# ============== Translation (OpenAI chat models) ==============

# What each model turned out to accept, learned from the API's own error messages.
_model_quirks: dict = {}


def _quirks_for(model: str) -> dict:
    if model not in _model_quirks:
        newer = bool(re.match(r"^(gpt-[5-9]|o\d)", model))
        _model_quirks[model] = {
            "temperature": True,
            "max_key": "max_tokens",
            # Newer models reason by default (slow); "none" keeps live translation fast.
            "reasoning": newer,
        }
    return _model_quirks[model]


async def _chat_once(client, model: str, messages: list, temperature: float, max_tokens: int) -> str:
    q = _quirks_for(model)
    last_error = None
    for _ in range(4):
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
        if extra:
            kwargs["extra_body"] = extra
        try:
            response = await client.chat.completions.create(**kwargs)
            return (response.choices[0].message.content or "").strip()
        except Exception as e:
            last_error = e
            if getattr(e, "status_code", None) != 400:
                raise
            msg = str(e).lower()
            # Adapt to what this model accepts, remember it, and try again.
            if "max_tokens" in msg and q["max_key"] == "max_tokens":
                q["max_key"] = "max_completion_tokens"
            elif "temperature" in msg and q["temperature"]:
                q["temperature"] = False
            elif "reasoning" in msg and q["reasoning"]:
                q["reasoning"] = False
            else:
                raise
    raise last_error


async def chat_complete(client, messages: list, temperature: float = 0.3, max_tokens: int = 500,
                        model: Optional[str] = None) -> str:
    """Run a chat completion on the tier's translation model, falling back once if it is rejected."""
    model = model or TRANSLATION_MODEL
    try:
        return await _chat_once(client, model, messages, temperature, max_tokens)
    except Exception as e:
        status = getattr(e, "status_code", None)
        if model != FALLBACK_TRANSLATION_MODEL and status in (400, 403, 404):
            print(f"⚠️  Translation model '{model}' was rejected ({status}: {str(e)[:160]}). "
                  f"Falling back to '{FALLBACK_TRANSLATION_MODEL}' for this request.")
            return await _chat_once(client, FALLBACK_TRANSLATION_MODEL, messages, temperature, max_tokens)
        raise


# ============== Key checks (used by the guided setup page) ==============

DEEPGRAM_BASE_URL = _env("DEEPGRAM_BASE_URL", "https://api.deepgram.com").rstrip("/")


def _result(status: str, message: str) -> dict:
    """status: valid | warning | invalid | error.  ok is True when the key can be used."""
    return {"ok": status in ("valid", "warning"), "status": status, "message": message}


async def test_key(service: str, key: str) -> dict:
    """Check one API key with the cheapest possible real request. Never logs the key."""
    key = (key or "").strip()
    if not key:
        return _result("invalid", "Paste your key first.")
    if len(key) > 512 or any(c.isspace() for c in key):
        return _result("invalid", "That doesn't look like a key - it should be one long string with no spaces.")

    try:
        if service == "deepgram":
            async with httpx.AsyncClient(timeout=10.0) as client:
                r = await client.get(f"{DEEPGRAM_BASE_URL}/v1/projects",
                                     headers={"Authorization": f"Token {key}"})
            if r.status_code == 200:
                return _result("valid", "Deepgram key works.")
            if r.status_code == 401:
                return _result("invalid", "Deepgram did not accept this key. Copy it again from the Deepgram console - the full key is only shown once, when you create it.")
            if r.status_code == 403:
                return _result("warning", "Deepgram recognised the key, but it has limited permissions so it could not be fully checked. It may still work.")
            return _result("error", f"Deepgram answered with an unexpected status ({r.status_code}). Try again in a moment.")

        if service == "openai":
            from openai import AsyncOpenAI
            client = AsyncOpenAI(api_key=key, timeout=20.0, max_retries=0)
            try:
                # One tiny request on the model the app will actually use: checks the key,
                # the account's credit and access to the model in one go.
                await chat_complete(client, [{"role": "user", "content": "Reply with: ok"}],
                                    temperature=0, max_tokens=16)
                return _result("valid", "OpenAI key works.")
            except Exception as e:
                status = getattr(e, "status_code", None)
                text = str(e).lower()
                if status == 401:
                    return _result("invalid", "OpenAI did not accept this key. Create a new secret key and paste the whole thing (it starts with sk-).")
                if status == 429 and ("quota" in text or "billing" in text):
                    return _result("invalid", "The key is correct, but the OpenAI account has no credit. Add a payment method and a small amount of credit under Billing, then test again.")
                if status == 429:
                    return _result("warning", "The key is correct, but OpenAI is rate-limiting it right now. It should work in a moment.")
                if status in (403, 404):
                    return _result("warning", "The key is correct, but this account cannot use the translation model yet. New OpenAI accounts sometimes need credit added first.")
                return _result("error", "Could not reach OpenAI to check the key. Try again in a moment.")

        if service == "elevenlabs":
            async with httpx.AsyncClient(timeout=10.0) as client:
                r = await client.get(f"{ELEVENLABS_BASE_URL}/v1/user", headers={"xi-api-key": key})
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

        return _result("error", "Unknown service.")
    except Exception as e:
        print(f"Key test ({service}) failed: {type(e).__name__}")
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
                 on_error: Optional[Callable[[str], Awaitable[None]]] = None):
        self.api_key = api_key
        self.language = language
        self.diarize = diarize
        self.interim = interim
        self.on_error = on_error
        self.error: Optional[str] = None
        self._handler = None
        self._ws = None
        self._reader: Optional[asyncio.Task] = None
        self._keepalive: Optional[asyncio.Task] = None
        self._final_text = ""
        self._final_speaker: Optional[int] = None
        self._confidences: List[float] = []
        self._last_interim = ""

    def on(self, event, handler):
        self._handler = handler

    def _config(self, include_key: bool) -> dict:
        cfg = {
            "model": SONIOX_MODEL,
            "audio_format": "auto",  # the browser sends WebM/Opus; detected from the stream header
            "language_hints": [self.language],
            "enable_speaker_diarization": bool(self.diarize),
            "enable_endpoint_detection": True,
        }
        if include_key:
            cfg["api_key"] = self.api_key
        return cfg

    async def start(self, options=None) -> bool:
        if not self.api_key:
            self.error = "No Soniox API key (set SONIOX_API_KEY)"
            print(f"Soniox: {self.error}")
            return False
        try:
            try:
                # Current auth: key in the WebSocket protocols list.
                self._ws = await websockets.connect(
                    SONIOX_URL, subprotocols=["soniox-api-key", self.api_key], max_size=None)
                await self._ws.send(json.dumps(self._config(include_key=False)))
            except Exception as first:
                # Older auth: key inside the first message.
                print(f"Soniox: protocols-list auth failed ({type(first).__name__}); trying key-in-message")
                self._ws = await websockets.connect(SONIOX_URL, max_size=None)
                await self._ws.send(json.dumps(self._config(include_key=True)))
        except Exception as e:
            self.error = f"Could not connect to Soniox ({type(e).__name__})"
            print(f"Soniox: {self.error}: {str(e)[:200]}")
            return False

        self._reader = asyncio.create_task(self._read_loop())
        self._keepalive = asyncio.create_task(self._keepalive_loop())
        # A bad key or config is reported straight away - give it a moment to arrive.
        await asyncio.sleep(0.7)
        return self.error is None

    async def send(self, data: bytes):
        if self._ws is not None and self.error is None:
            try:
                await self._ws.send(data)
            except Exception:
                pass

    async def finish(self):
        for task in (self._keepalive,):
            if task:
                task.cancel()
        if self._ws is not None:
            try:
                await self._ws.send("")  # empty text frame = end of audio
                if self._reader:
                    await asyncio.wait_for(asyncio.shield(self._reader), timeout=2.0)
            except Exception:
                pass
            try:
                await self._ws.close()
            except Exception:
                pass
        if self._reader:
            self._reader.cancel()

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
        alt = SimpleNamespace(transcript=text, confidence=confidence, speaker=speaker,
                              words=[SimpleNamespace(speaker=speaker)])
        result = SimpleNamespace(channel=SimpleNamespace(alternatives=[alt]), is_final=is_final)
        try:
            await self._handler(self, result)
        except Exception as e:
            print(f"Soniox: transcript handler error: {e}")

    async def _flush(self):
        text = self._final_text
        self._final_text = ""
        await self._emit(text, True)
        self._confidences = []
        self._last_interim = ""

    async def _read_loop(self):
        try:
            async for raw in self._ws:
                if isinstance(raw, bytes):
                    continue
                msg = json.loads(raw)

                if msg.get("error_code"):
                    self.error = f"Soniox error {msg.get('error_code')}: {msg.get('error_message', '')}"
                    print(self.error)
                    if self.on_error:
                        try:
                            await self.on_error("Speech recognition stopped (Soniox). Check the server log.")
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
                print(f"{self.error}: {str(e)[:200]}")
        finally:
            if self._final_text.strip():
                await self._flush()


# ============== Text-to-speech: ElevenLabs (REST) ==============

_BREAK_TAG = re.compile(r"\s*<break[^>]*/>\s*")


async def elevenlabs_tts(api_key: str, voice_id: str, text: str, speed: float = 1.0,
                         language_code: Optional[str] = None, model: Optional[str] = None) -> Optional[bytes]:
    """Generate MP3 speech with ElevenLabs using the configured model."""
    model = model or ELEVENLABS_MODEL
    v3_or_v4 = model.startswith(("eleven_v3", "eleven_v4"))
    voice_settings = {"stability": 0.5, "similarity_boost": 0.75}
    if v3_or_v4:
        # These models take no SSML break tags and no speed setting.
        text = _BREAK_TAG.sub(" ... ", text).strip()
    else:
        voice_settings["speed"] = max(0.7, min(1.2, speed))

    body = {"text": text, "model_id": model, "voice_settings": voice_settings}
    english_only = model in ("eleven_turbo_v2", "eleven_flash_v2", "eleven_monolingual_v1")
    if language_code and not english_only and "multilingual_v2" not in model:
        body["language_code"] = language_code

    try:
        async with httpx.AsyncClient(timeout=30.0) as client:
            r = await client.post(
                f"{ELEVENLABS_BASE_URL}/v1/text-to-speech/{voice_id}",
                params={"output_format": "mp3_44100_128"},
                headers={"xi-api-key": api_key},
                json=body,
            )
        if r.status_code != 200:
            print(f"ElevenLabs TTS Error ({model}): HTTP {r.status_code} {r.text[:300]}")
            return None
        return r.content
    except Exception as e:
        print(f"ElevenLabs TTS Error ({model}): {type(e).__name__}: {e}")
        return None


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
                      speaking_rate: float = 1.0, model: Optional[str] = None) -> Optional[bytes]:
    """Generate MP3 speech with Inworld."""
    model = model or INWORLD_MODEL
    # Plain text only: section markers and line breaks become pauses in punctuation.
    text = re.sub(r"\s*\|\|\s*", " ... ", text)
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return None

    audio = b""
    try:
        async with httpx.AsyncClient(timeout=30.0) as client:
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
                r = await client.post(
                    f"{INWORLD_BASE_URL}/tts/v1/voice",
                    headers={"Authorization": f"Basic {api_key}", "Content-Type": "application/json"},
                    json=body,
                )
                if r.status_code != 200:
                    print(f"Inworld TTS Error ({model}): HTTP {r.status_code} {r.text[:300]}")
                    return None
                content = r.json().get("audioContent")
                if not content:
                    print(f"Inworld TTS Error ({model}): response had no audioContent")
                    return None
                audio += base64.b64decode(content)
        return audio or None
    except Exception as e:
        print(f"Inworld TTS Error ({model}): {type(e).__name__}: {e}")
        return None


async def inworld_voices(api_key: Optional[str]) -> List[Tuple[str, str, str]]:
    """List Inworld's built-in voices as (id, name, description)."""
    if not api_key:
        return INWORLD_FALLBACK_VOICES
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            r = await client.get(
                f"{INWORLD_BASE_URL}/voices/v1/voices",
                params={"filter": 'source = "SYSTEM"', "pageSize": 500},
                headers={"Authorization": f"Basic {api_key}"},
            )
        if r.status_code != 200:
            print(f"Inworld voices: HTTP {r.status_code} {r.text[:200]}")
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
        print(f"Inworld voices: {type(e).__name__}: {e}")
        return INWORLD_FALLBACK_VOICES
