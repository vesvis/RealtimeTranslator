"""
Realtime Translator Server

Web-based translation server that:
1. Receives audio from browser via WebSocket
2. Transcribes via Deepgram or Soniox
3. Translates via OpenAI
4. Generates TTS via ElevenLabs / Inworld / OpenAI / Deepgram
5. Broadcasts to listeners via WebSocket
"""

import os
import json
import asyncio
import time
import base64
import hashlib
import logging
import re
import secrets
import struct
import threading
from collections import defaultdict
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Coroutine, Dict, List, Optional, Set, Tuple
from dataclasses import dataclass, field
from urllib.parse import urlparse

from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException, Header, Request
from fastapi.responses import JSONResponse, HTMLResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from dotenv import load_dotenv

from deepgram import DeepgramClient, LiveTranscriptionEvents, LiveOptions
from openai import AsyncOpenAI


# Load environment variables (for server config only, NOT for default API keys in strict BYOK mode)
load_dotenv(override=True)

# Provider tiers (TRANSLATOR_TIER=premium|budget) - must be imported after load_dotenv()
import providers

# ============== Logging ==============

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("realtime_translator")
LOG_TRANSCRIPTS = os.getenv("LOG_TRANSCRIPTS", "false").strip().lower() in ("1", "true", "yes", "on")


def _int_env(name: str, default: int, minimum: int = 1) -> int:
    try:
        return max(minimum, int(os.getenv(name, str(default))))
    except (TypeError, ValueError):
        return default


# ============== Limits & Security Configuration ==============

FIREBASE_PROJECT_ID = os.getenv("FIREBASE_PROJECT_ID", "realtimetranslator-b89fe")
HOST_LOGIN_REQUIRED = os.getenv("HOST_LOGIN_REQUIRED", "true").strip().lower() not in ("0", "false", "no", "off")
HOST_ALLOWED_EMAILS: Set[str] = {
    e.strip().lower()
    for e in os.getenv("HOST_ALLOWED_EMAILS", "").split(",")
    if e.strip()
}
ALLOWED_ORIGINS: Set[str] = {
    o.strip().rstrip("/").lower()
    for o in os.getenv("ALLOWED_ORIGINS", "").split(",")
    if o.strip()
}

MAX_SESSIONS = _int_env("MAX_SESSIONS", 100)
MAX_LISTENERS_PER_SESSION = _int_env("MAX_LISTENERS_PER_SESSION", 200)
MAX_WS_PER_IP = _int_env("MAX_WS_PER_IP", 20)
WS_CONFIG_TIMEOUT = 10.0
MAX_CONTEXT_CHARS = 8000
MAX_PROFILE_NAME_CHARS = 120
MAX_STT_KEYWORDS = 400
MAX_DEEPGRAM_KEYTERMS = 100
MAX_STT_TERM_CHARS = 80
MAX_SPEAKERS = 10
MAX_SESSION_NAME_CHARS = 80
SESSION_QUEUE_MAXSIZE = 20
SESSION_IDLE_TTL_SECONDS = _int_env("SESSION_IDLE_TTL_SECONDS", 3600)
SESSION_CODE_COOLDOWN_SECONDS = _int_env("SESSION_CODE_COOLDOWN_SECONDS", 1800)
MAX_PENDING_SESSIONS_PER_HOST = _int_env("MAX_PENDING_SESSIONS_PER_HOST", 5)

ALLOWED_TTS_SERVICES = {"elevenlabs", "openai", "deepgram", "inworld"}
OPENAI_VOICE_IDS = {"alloy", "echo", "fable", "onyx", "nova", "shimmer", "ash", "sage", "coral"}

SESSION_ID_RE = re.compile(r"^\d{6}$")
ELEVENLABS_VOICE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
# Sentence splitter: ASCII terminators require whitespace/end (avoids splitting 3.14);
# CJK/Arabic/Devanagari terminators split immediately without requiring whitespace.
_SENTENCE_SPLIT_RE = re.compile(
    r"((?:[^.!?。？！؟।]|[.!?](?!\s|$))+?(?:[.!?]+(?=\s|$)|[。？！؟।]+))\s*"
)
_NO_SPACE_SCRIPT_RE = re.compile(
    r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\u0e00-\u0e7f\u0e80-\u0eff\u1780-\u17ff\u1000-\u109f]"
)
_PUNCT_WS_RE = re.compile(r"[\s.!?。？！؟।,;:'\"()\[\]{}\-—–]+")
_CACHE_MAX_AGE_RE = re.compile(r"max-age\s*=\s*(\d+)", re.IGNORECASE)

MIN_WORDS_TO_PROCESS = 3
MIN_NO_SPACE_CHARS = 4

# ============== Rate Limiting & Per-IP Connection Tracking ==============


class RateLimiter:
    """In-memory sliding-window per-IP rate limiter."""

    def __init__(self, limit: int, window_seconds: float = 60.0, max_keys: int = 5000):
        self.limit = limit
        self.window = window_seconds
        self.max_keys = max_keys
        self._hits: Dict[str, List[float]] = {}

    def _prune(self, key: str, now: float) -> List[float]:
        recent = [t for t in self._hits.get(key, []) if now - t < self.window]
        if recent:
            self._hits[key] = recent
        else:
            self._hits.pop(key, None)
        return recent

    def _evict_if_large(self, now: float) -> None:
        if len(self._hits) <= self.max_keys:
            return
        for k in [k for k, v in self._hits.items() if not v or now - v[-1] >= self.window]:
            self._hits.pop(k, None)
        while len(self._hits) > self.max_keys:
            self._hits.pop(next(iter(self._hits)), None)

    def is_limited(self, key: str) -> bool:
        now = time.monotonic()
        return len(self._prune(key, now)) >= self.limit

    def record(self, key: str) -> None:
        now = time.monotonic()
        recent = self._prune(key, now)
        recent.append(now)
        self._hits[key] = recent
        self._evict_if_large(now)

    def allow(self, key: str) -> bool:
        """Check and record in one step. Returns True if allowed, False if rate-limited."""
        now = time.monotonic()
        recent = self._prune(key, now)
        if len(recent) >= self.limit:
            return False
        recent.append(now)
        self._hits[key] = recent
        self._evict_if_large(now)
        return True


_key_test_limiter = RateLimiter(limit=20, window_seconds=60.0)
_voices_limiter = RateLimiter(limit=30, window_seconds=60.0)
_session_info_limiter = RateLimiter(limit=60, window_seconds=60.0)
_session_create_limiter = RateLimiter(limit=20, window_seconds=60.0)
_listener_miss_limiter = RateLimiter(limit=10, window_seconds=60.0)
_host_auth_fail_limiter = RateLimiter(limit=10, window_seconds=60.0)

_ws_connections_by_ip: Dict[str, int] = defaultdict(int)


def _client_ip(conn: Any) -> str:
    return conn.client.host if getattr(conn, "client", None) else "unknown"


def _acquire_ip_ws_slot(ip: str) -> bool:
    if _ws_connections_by_ip[ip] >= MAX_WS_PER_IP:
        return False
    _ws_connections_by_ip[ip] += 1
    return True


def _release_ip_ws_slot(ip: str) -> None:
    remaining = _ws_connections_by_ip.get(ip, 0) - 1
    if remaining <= 0:
        _ws_connections_by_ip.pop(ip, None)
    else:
        _ws_connections_by_ip[ip] = remaining


def _normalize_host_netloc(host: str, scheme: str) -> str:
    host = (host or "").strip().lower()
    if scheme == "https" and host.endswith(":443"):
        return host[:-4]
    if scheme == "http" and host.endswith(":80"):
        return host[:-3]
    return host


def is_ws_origin_allowed(websocket: WebSocket) -> bool:
    """Validate WebSocket Origin header against ALLOWED_ORIGINS or same-host policy."""
    origin = (websocket.headers.get("origin") or "").strip()
    if ALLOWED_ORIGINS:
        if not origin:
            return False
        return origin.rstrip("/").lower() in ALLOWED_ORIGINS

    # When ALLOWED_ORIGINS is unset: allow absent Origin (CLI/test clients),
    # but when a browser sends Origin, require its netloc to match the Host header.
    if not origin:
        return True
    parsed = urlparse(origin)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        return False
    req_host = (websocket.headers.get("host") or "").strip().lower()
    if not req_host:
        return False
    return _normalize_host_netloc(parsed.netloc, parsed.scheme) == _normalize_host_netloc(req_host, parsed.scheme)


# ============== Host Authentication ==============


class _CachedCertRequest:
    """Thread-safe TTL-cached wrapper around google.auth.transport.requests.Request."""

    def __init__(self, default_ttl: float = 3600.0, min_refresh_interval: float = 60.0):
        self._lock = threading.Lock()
        self._request = None
        self._cache: Dict[str, Tuple[float, Any]] = {}
        self._default_ttl = default_ttl
        self._min_refresh_interval = min_refresh_interval
        self._last_forced_clear = 0.0

    def _get_transport(self):
        if self._request is None:
            import requests as std_requests
            from google.auth.transport import requests as google_requests
            self._request = google_requests.Request(session=std_requests.Session())
        return self._request

    def __call__(self, url, method="GET", body=None, headers=None, timeout=10, **kwargs):
        now = time.monotonic()
        if method.upper() == "GET" and body is None:
            with self._lock:
                entry = self._cache.get(url)
                if entry is not None and entry[0] > now:
                    return entry[1]

        transport = self._get_transport()
        response = transport(url, method=method, body=body, headers=headers, timeout=timeout, **kwargs)

        if method.upper() == "GET" and body is None and getattr(response, "status", None) == 200:
            ttl = self._default_ttl
            cc = (getattr(response, "headers", None) or {}).get("cache-control", "")
            m = _CACHE_MAX_AGE_RE.search(cc)
            if m:
                ttl = max(60.0, min(self._default_ttl, float(m.group(1))))
            with self._lock:
                self._cache[url] = (time.monotonic() + ttl, response)
        return response

    def clear_if_allowed(self) -> bool:
        """Invalidate cert cache with a cooldown so bogus kids cannot cause a refetch DoS."""
        now = time.monotonic()
        with self._lock:
            if now - self._last_forced_clear < self._min_refresh_interval:
                return False
            self._last_forced_clear = now
            self._cache.clear()
            return True


_cert_request = _CachedCertRequest()


def _prevalidate_firebase_jwt(token: Any) -> bool:
    """Cheap syntactic pre-check on JWT before hitting Google certs / threadpool."""
    if not isinstance(token, str) or not token or len(token) > 8192:
        return False
    parts = token.split(".")
    if len(parts) != 3 or any(not p for p in parts):
        return False
    try:
        header_b64 = parts[0]
        padding = "=" * (-len(header_b64) % 4)
        header_bytes = base64.urlsafe_b64decode(header_b64 + padding)
        header = json.loads(header_bytes.decode("utf-8"))
    except Exception:
        return False
    if not isinstance(header, dict):
        return False
    if header.get("alg") != "RS256":
        return False
    kid = header.get("kid")
    return isinstance(kid, str) and bool(kid.strip())


def _verify_firebase_token_sync(token: str) -> Optional[str]:
    """Verify a Firebase ID token and return the user's uid."""
    from google.oauth2 import id_token as google_id_token

    try:
        claims = google_id_token.verify_firebase_token(
            token, _cert_request, audience=FIREBASE_PROJECT_ID
        )
    except ValueError as e:
        if "certificate" in str(e).lower() and _cert_request.clear_if_allowed():
            claims = google_id_token.verify_firebase_token(
                token, _cert_request, audience=FIREBASE_PROJECT_ID
            )
        else:
            raise

    if not claims:
        return None
    if claims.get("iss") != f"https://securetoken.google.com/{FIREBASE_PROJECT_ID}":
        return None

    firebase_info = claims.get("firebase")
    if isinstance(firebase_info, dict) and firebase_info.get("sign_in_provider") == "anonymous":
        return None

    if HOST_ALLOWED_EMAILS:
        email = (claims.get("email") or "").strip().lower()
        if email not in HOST_ALLOWED_EMAILS:
            return None

    uid = claims.get("sub") or claims.get("user_id")
    return uid if isinstance(uid, str) and uid else None


async def verify_host_token(token: Any) -> Optional[str]:
    """Return the signed-in user's uid for a valid Firebase ID token, otherwise None."""
    if not _prevalidate_firebase_jwt(token):
        return None
    try:
        return await asyncio.to_thread(_verify_firebase_token_sync, token)
    except Exception as e:
        # Invalid/expired/forged token, or Google's certs unreachable. Never log the token itself.
        logger.warning("Host login check failed: %s", type(e).__name__)
        return None


# ============== Configuration ==============

# Available languages (code, name)
LANGUAGES: List[Tuple[str, str]] = [
    ("en", "English"),
    ("es", "Spanish"),
    ("fr", "French"),
    ("de", "German"),
    ("it", "Italian"),
    ("pt", "Portuguese"),
    ("ru", "Russian"),
    ("zh", "Chinese"),
    ("ja", "Japanese"),
    ("ko", "Korean"),
    ("ar", "Arabic"),
    ("tr", "Turkish"),
    ("nl", "Dutch"),
    ("pl", "Polish"),
    ("hi", "Hindi"),
]
_LANG_NAME_BY_CODE: Dict[str, str] = dict(LANGUAGES)

# Available OpenAI voices (male first, female at end)
OPENAI_VOICES: List[Tuple[str, str, str]] = [
    ("onyx", "Onyx", "Male - Deep, Authoritative"),
    ("echo", "Echo", "Male - Warm, Soft"),
    ("fable", "Fable", "Male - British, Expressive"),
    ("alloy", "Alloy", "Neutral, Versatile"),
    ("nova", "Nova", "Female - Energetic"),
    ("shimmer", "Shimmer", "Female - Clear"),
]

# Available Deepgram TTS voices (Aura-2 models, male first)
DEEPGRAM_VOICES: List[Tuple[str, str, str]] = [
    ("aura-2-orion-en", "Orion", "Male - Strong, Confident"),
    ("aura-2-arcas-en", "Arcas", "Male - Warm, Friendly"),
    ("aura-2-apollo-en", "Apollo", "Male - Professional"),
    ("aura-2-zeus-en", "Zeus", "Male - Authoritative"),
    ("aura-2-orpheus-en", "Orpheus", "Male - Expressive"),
    ("aura-2-atlas-en", "Atlas", "Male - Deep"),
    ("aura-2-thalia-en", "Thalia", "Female - Vibrant"),
    ("aura-2-andromeda-en", "Andromeda", "Female - Warm"),
    ("aura-2-helena-en", "Helena", "Female - Clear"),
    ("aura-2-luna-en", "Luna", "Female - Calm"),
]
_DEEPGRAM_VOICE_DESCRIPTIONS: Dict[str, str] = {v[0]: v[2] for v in DEEPGRAM_VOICES}

# Verified Aura-2 default voices by target language
DEEPGRAM_VOICE_MAP: Dict[str, str] = {
    "en": "aura-2-orion-en",
    "es": "aura-2-celeste-es",
    "fr": "aura-2-agathe-fr",
    "de": "aura-2-viktoria-de",
    "nl": "aura-2-beatrix-nl",
    "it": "aura-2-livia-it",
    "ja": "aura-2-fujin-ja",
}

# Custom voices cache (mtime-based to avoid sync disk reads on every /api/voices request)
_CUSTOM_VOICES_FILE = Path(__file__).resolve().parent / "custom_voices.json"
_custom_voices_mtime: Optional[float] = None
_custom_voices_data: List[dict] = []


def load_custom_voices() -> List[dict]:
    """Load custom voices from custom_voices.json with mtime caching."""
    global _custom_voices_mtime, _custom_voices_data
    try:
        mtime = _CUSTOM_VOICES_FILE.stat().st_mtime
    except FileNotFoundError:
        _custom_voices_mtime = None
        _custom_voices_data = []
        return []

    if _custom_voices_mtime == mtime:
        return _custom_voices_data

    try:
        with open(_CUSTOM_VOICES_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        custom = data.get("custom_voices", [])
        parsed = [
            {"id": v["id"], "name": v["name"], "description": v.get("description", "Custom")}
            for v in custom
            if isinstance(v, dict) and v.get("id") and v.get("name")
        ]
        _custom_voices_mtime = mtime
        _custom_voices_data = parsed
        return parsed
    except (json.JSONDecodeError, KeyError, OSError) as e:
        logger.warning("Error loading custom_voices.json: %s", type(e).__name__)
        return []


def _voices_to_dicts(voices: List[Any]) -> List[dict]:
    """Normalize (id, name, desc) tuples or dicts into [{"id", "name", "description"}]."""
    result: List[dict] = []
    for v in voices:
        if isinstance(v, dict):
            result.append({
                "id": v.get("id", ""),
                "name": v.get("name", v.get("id", "")),
                "description": v.get("description", ""),
            })
        elif isinstance(v, (tuple, list)) and len(v) >= 3:
            result.append({"id": v[0], "name": v[1], "description": v[2]})
    return result


# Hashed, bounded TTL cache for provider voice lists (never stores raw API keys)
API_VOICE_CACHE_TTL = 3600.0
API_VOICE_CACHE_MAX = 128
API_VOICE_CACHE: Dict[str, Tuple[float, List[dict]]] = {}


def _voice_cache_key(service: str, api_key: str) -> str:
    digest = hashlib.sha256(api_key.encode("utf-8")).hexdigest()[:16]
    return f"{service}:{digest}"


def get_cached_voices(service: str, api_key: str) -> Optional[List[dict]]:
    if not api_key:
        return None
    cache_key = _voice_cache_key(service, api_key)
    entry = API_VOICE_CACHE.get(cache_key)
    if entry is None:
        return None
    ts, voices = entry
    if time.monotonic() - ts < API_VOICE_CACHE_TTL:
        return voices
    API_VOICE_CACHE.pop(cache_key, None)
    return None


def set_cached_voices(service: str, api_key: str, voices: List[dict]) -> None:
    if not api_key:
        return
    now = time.monotonic()
    for k in [k for k, (ts, _) in API_VOICE_CACHE.items() if now - ts >= API_VOICE_CACHE_TTL]:
        API_VOICE_CACHE.pop(k, None)
    cache_key = _voice_cache_key(service, api_key)
    if cache_key not in API_VOICE_CACHE and len(API_VOICE_CACHE) >= API_VOICE_CACHE_MAX:
        oldest_key = min(API_VOICE_CACHE, key=lambda k: API_VOICE_CACHE[k][0])
        API_VOICE_CACHE.pop(oldest_key, None)
    API_VOICE_CACHE[cache_key] = (now, voices)


# ============== Translation Prompt Assembly ==============

DEFAULT_STYLE_INSTRUCTIONS = """- Preserve the speaker's meaning, tone, and intent accurately.
- Favor natural, idiomatic phrasing in the target language over stiff word-for-word translation.
- Restructure long spoken sentences for clarity while keeping the speaker's logic intact."""


def build_system_prompt(source_lang: str, target_lang: str, user_instructions: str = "") -> str:
    """Combine app-owned pipeline mechanics (system layer) with optional user domain/style rules."""
    cleaned_user = (user_instructions or "").strip()[:MAX_CONTEXT_CHARS]

    style_section = (
        f"**DOMAIN, STYLE & TERMINOLOGY GUIDANCE (prioritize these over generic defaults):**\n{cleaned_user}"
        if cleaned_user
        else f"**STYLE & APPROACH:**\n{DEFAULT_STYLE_INSTRUCTIONS}"
    )

    return (
        f"You are an expert simultaneous interpreter translating live spoken {source_lang} into {target_lang}.\n\n"
        f"**TRANSLATION DIRECTION:** {source_lang} → {target_lang}\n"
        f"You MUST output ONLY in {target_lang}. Ignore any conflicting language instructions.\n\n"
        f"**INPUT FORMAT:**\n"
        f"- [CONTEXT]: Previous source sentences (read-only, for continuity and pronoun/topic resolution).\n"
        f"- [TARGET_BATCH]: The current spoken text to translate.\n\n"
        f"**SPOKEN INTERPRETATION MECHANICS:**\n"
        f"1. Read the full [TARGET_BATCH] and locate main verbs before structuring clear target sentences.\n"
        f"2. Silently remove stuttering, false starts, filler words, and speech-recognition repetitions.\n"
        f"3. Infer and repair obvious speech-to-text mishearings from context.\n\n"
        f"{style_section}\n\n"
        f"**OUTPUT FORMAT (REQUIRED):**\n"
        f"- Output ONLY the translation in {target_lang} as plain spoken text (no markdown, bullets, or notes).\n"
        f"- Put each distinct sentence on a NEW LINE.\n"
        f"- Insert \"||\" on its own line for major topic shifts or transitions.\n"
    )


# ============== Session & Speaker Helpers ==============


@dataclass
class ProcessingTask:
    """Task for the per-session translation queue."""
    text: str
    session_id: str
    speaker_id: int
    history: list = field(default_factory=list)


def has_minimum_content(text: str) -> bool:
    """Script-aware minimum content filter (avoids dropping CJK/no-space sentences)."""
    cleaned = (text or "").strip()
    if not cleaned:
        return False
    if _NO_SPACE_SCRIPT_RE.search(cleaned):
        content_chars = _PUNCT_WS_RE.sub("", cleaned)
        return len(content_chars) >= MIN_NO_SPACE_CHARS
    return len(cleaned.split()) >= MIN_WORDS_TO_PROCESS


def _effective_word_units(text: str) -> int:
    """Estimate word-equivalent units for batching (handles CJK/no-space scripts)."""
    cleaned = (text or "").strip()
    if not cleaned:
        return 0
    if _NO_SPACE_SCRIPT_RE.search(cleaned):
        content_chars = _PUNCT_WS_RE.sub("", cleaned)
        return max(1, (len(content_chars) + 1) // 2)
    return len(cleaned.split())


class TranslationProcessor:
    """Per-session background processor for translation and TTS tasks."""

    def __init__(self, session_obj: "Session"):
        self.queue: asyncio.Queue = asyncio.Queue(maxsize=SESSION_QUEUE_MAXSIZE)
        self.is_running = False
        self.session = session_obj
        self._worker_task: Optional[asyncio.Task] = None

    def start(self) -> None:
        if not self.is_running:
            self.is_running = True
            self._worker_task = asyncio.create_task(self._worker())
            logger.info("Translation processor started for session %s", self.session.id)

    def stop(self) -> None:
        self.is_running = False
        task, self._worker_task = self._worker_task, None
        if task is not None and not task.done():
            task.cancel()
        logger.info("Translation processor stopped for session %s", self.session.id)

    async def enqueue(self, text: str, speaker_id: int = 0, history: Optional[list] = None) -> None:
        if not self.is_running:
            return
        task = ProcessingTask(text, self.session.id, speaker_id, history or [])
        if self.queue.full():
            try:
                self.queue.get_nowait()
                self.queue.task_done()
                logger.warning("Session %s queue full; dropped oldest segment", self.session.id)
            except asyncio.QueueEmpty:
                pass
        try:
            self.queue.put_nowait(task)
        except asyncio.QueueFull:
            logger.warning("Session %s queue full; dropped incoming segment", self.session.id)

    async def _worker(self) -> None:
        try:
            while self.is_running:
                task = await self.queue.get()
                try:
                    await self._process_task(task)
                except asyncio.CancelledError:
                    raise
                except Exception as e:
                    logger.error("Worker error (%s): %s", self.session.id, type(e).__name__)
                finally:
                    self.queue.task_done()
        except asyncio.CancelledError:
            pass

    async def _notify_warning(self, message: str) -> None:
        session = self.session
        payload = {"type": "warning", "message": message}
        if session.is_personal:
            for ws in list(session.listener_ws_set):
                try:
                    await ws.send_json(payload)
                except Exception:
                    pass
        elif session.host_ws is not None:
            try:
                await session.host_ws.send_json(payload)
            except Exception:
                pass

    async def _process_task(self, task: ProcessingTask) -> None:
        text = task.text
        speaker_id = task.speaker_id
        history = task.history
        session = self.session

        if not session or not has_minimum_content(text):
            return

        speaker_name = get_speaker_name(speaker_id, session=session)
        if LOG_TRANSCRIPTS:
            logger.info("[%s/%s] SRC: %s", session.id, speaker_name, text)

        translation = await translate_text(text, session, history=history)
        if not translation:
            await self._notify_warning("Translation failed for a segment. Please check your OpenAI key or connection.")
            return

        if LOG_TRANSCRIPTS:
            logger.info("[%s/%s] TGT: %s", session.id, speaker_name, translation)

        # Host Mode: send finalized translation (including original source) to the host UI
        host_ws = session.host_ws
        if not session.is_personal and host_ws is not None:
            try:
                await host_ws.send_json({
                    "type": "translation",
                    "text": translation,
                    "original": text,
                    "speaker": speaker_name,
                })
            except Exception:
                pass

        # In Host mode, skip TTS and base64 encoding when no listeners are connected
        if not session.is_personal and not session.listener_ws_set:
            return

        audio_data = await generate_speech(translation, session, speaker_id)
        if audio_data is None:
            await self._notify_warning("Voice synthesis unavailable for a segment; captions were still delivered.")

        if session.is_personal:
            if audio_data:
                audio_base64 = base64.b64encode(audio_data).decode("utf-8")
                payload = {
                    "type": "audio",
                    "audio": audio_base64,
                    "text": translation,
                    "original": text,
                    "speaker": speaker_name,
                }
            else:
                payload = {
                    "type": "translation",
                    "text": translation,
                    "original": text,
                    "speaker": speaker_name,
                }
            for ws in list(session.listener_ws_set):
                try:
                    await asyncio.wait_for(ws.send_json(payload), timeout=5.0)
                except Exception as e:
                    logger.warning("Error sending to personal client: %s", type(e).__name__)
        else:
            await broadcast_audio_to_listeners(
                session,
                {
                    "text": translation,
                    "original": text,
                    "speaker_id": speaker_id,
                    "speaker_name": speaker_name,
                },
                audio_data,
            )


@dataclass
class Session:
    """Represents a translation session."""
    id: str
    name: str = ""
    is_personal: bool = False
    source_lang: str = "tr"
    target_lang: str = "en"
    source_lang_name: str = "Turkish"
    target_lang_name: str = "English"
    is_live: bool = False
    created_at: datetime = field(default_factory=datetime.now)
    listener_ws_set: Set[WebSocket] = field(default_factory=set)
    speaker_map: Dict[int, str] = field(default_factory=dict)

    # Session-specific API keys (strict BYOK) and config
    api_keys: Dict[str, str] = field(default_factory=dict)
    config: Dict[str, Any] = field(default_factory=dict)

    # Context buffer (per session)
    translation_context: list = field(default_factory=list)
    context_buffer_size: int = 5

    # Ownership, reservation lifecycle & concurrency
    host_ws: Optional[WebSocket] = None
    owner_uid: Optional[str] = None
    owner_ip: Optional[str] = None
    host_secret: str = field(default_factory=lambda: secrets.token_urlsafe(24), repr=False)
    reserved_until: float = field(default_factory=lambda: time.monotonic() + SESSION_IDLE_TTL_SECONDS)
    had_activity: bool = False
    openai_client: Optional[AsyncOpenAI] = None
    _openai_client_key: Optional[str] = field(default=None, repr=False)
    connect_lock: asyncio.Lock = field(default_factory=asyncio.Lock)

    processor: TranslationProcessor = field(init=False)

    def __post_init__(self):
        self.processor = TranslationProcessor(self)
        self.processor.start()

    def touch(self) -> None:
        self.reserved_until = time.monotonic() + SESSION_IDLE_TTL_SECONDS

    def get_openai_client(self) -> Optional[AsyncOpenAI]:
        key = self.api_keys.get("openai")
        if not key or key == "dummy_key":
            return None
        if self.openai_client is not None and self._openai_client_key == key:
            return self.openai_client
        # Key changed or not initialized yet; create a pooled client with explicit timeout
        old_client = self.openai_client
        self.openai_client = AsyncOpenAI(api_key=key, timeout=20.0, max_retries=1)
        self._openai_client_key = key
        if old_client is not None:
            try:
                asyncio.create_task(old_client.close())
            except RuntimeError:
                pass
        return self.openai_client

    async def close_openai_client(self) -> None:
        client, self.openai_client = self.openai_client, None
        self._openai_client_key = None
        if client is not None:
            try:
                await client.close()
            except Exception:
                pass

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "name": self.name,
            "source_lang": self.source_lang,
            "target_lang": self.target_lang,
            "source_lang_name": self.source_lang_name,
            "target_lang_name": self.target_lang_name,
            "is_live": self.is_live,
            "listener_count": len(self.listener_ws_set),
            "created_at": self.created_at.isoformat(),
        }


# Active host sessions: 6-digit join code -> Session
sessions: Dict[str, Session] = {}
# Recently retired 6-digit codes kept on cooldown: code -> monotonic expiry timestamp
_recently_ended_codes: Dict[str, float] = {}
# Active ephemeral personal sessions (for clean shutdown)
_active_personal_sessions: Set[int] = set()
_personal_sessions_by_id: Dict[int, Session] = {}
# Per-session-id connect locks so concurrent host connections serialize cleanly
_connect_locks: Dict[str, asyncio.Lock] = {}
# Lock serializing 6-digit code allocation & eviction
_session_alloc_lock = asyncio.Lock()


def _get_connect_lock(session_id: str) -> asyncio.Lock:
    existing = sessions.get(session_id)
    if existing is not None:
        return existing.connect_lock
    lock = _connect_locks.get(session_id)
    if lock is None:
        lock = asyncio.Lock()
        _connect_locks[session_id] = lock
    return lock


def sanitize_session_name(raw: Any) -> str:
    """Sanitize optional non-unique display name for a session."""
    if not isinstance(raw, str):
        return ""
    cleaned = re.sub(r"[\x00-\x1f\x7f]+", " ", raw)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned[:MAX_SESSION_NAME_CHARS]


def validate_session_id(session_id: str, *, allow_reserved: bool = False) -> str:
    """Strictly validate a server-issued 6-digit numeric room code."""
    if not isinstance(session_id, str) or not session_id.strip():
        raise HTTPException(status_code=400, detail="Room code required")

    cleaned = session_id.strip()
    if allow_reserved and cleaned.upper() == "PERSONAL":
        return "PERSONAL"

    if not SESSION_ID_RE.fullmatch(cleaned):
        raise HTTPException(status_code=400, detail="Invalid 6-digit room code")

    return cleaned


def _prune_recently_ended_codes(now: Optional[float] = None) -> None:
    ts = time.monotonic() if now is None else now
    expired = [code for code, until in _recently_ended_codes.items() if until <= ts]
    for code in expired:
        _recently_ended_codes.pop(code, None)


def _allocate_join_code() -> str:
    """Generate a cryptographically random 6-digit numeric code not active or in cooldown."""
    now = time.monotonic()
    _prune_recently_ended_codes(now)
    for _ in range(100):
        code = f"{secrets.randbelow(1_000_000):06d}"
        if code not in sessions and code not in _recently_ended_codes:
            return code
    # Fallback if cooldown table is unusually dense: only avoid active sessions
    for _ in range(100):
        code = f"{secrets.randbelow(1_000_000):06d}"
        if code not in sessions:
            return code
    raise HTTPException(status_code=503, detail="Unable to allocate a room code. Please try again.")


def _extract_bearer_token(authorization: Optional[str]) -> Optional[str]:
    if not isinstance(authorization, str):
        return None
    parts = authorization.strip().split(" ", 1)
    if len(parts) != 2 or parts[0].lower() != "bearer":
        return None
    token = parts[1].strip()
    return token or None


async def _authenticate_host_http(request: Request, authorization: Optional[str]) -> Optional[str]:
    """Verify Firebase host token on HTTP endpoints when HOST_LOGIN_REQUIRED is enabled."""
    if not HOST_LOGIN_REQUIRED:
        return None
    ip = _client_ip(request)
    if _host_auth_fail_limiter.is_limited(ip):
        raise HTTPException(
            status_code=429,
            detail="Too many failed login attempts. Wait a minute and try again.",
        )
    token = _extract_bearer_token(authorization)
    host_uid = await verify_host_token(token)
    if not host_uid:
        _host_auth_fail_limiter.record(ip)
        raise HTTPException(status_code=401, detail="Sign in required to host a session.")
    return host_uid


def _is_session_owner(
    session: Session,
    host_uid: Optional[str],
    host_secret: Optional[str],
) -> bool:
    """Check whether the caller owns this session (UID when login required, host_secret otherwise)."""
    if HOST_LOGIN_REQUIRED:
        return bool(host_uid) and bool(session.owner_uid) and session.owner_uid == host_uid
    return (
        isinstance(host_secret, str)
        and bool(host_secret)
        and secrets.compare_digest(session.host_secret, host_secret)
    )


def get_session(session_id: str) -> Optional[Session]:
    return sessions.get(session_id.strip())


def get_speaker_name(speaker_id: int, session: Optional[Session] = None, config_dict: Optional[dict] = None) -> str:
    cfg = config_dict or (session.config if session else {})
    if speaker_id == 0:
        return cfg.get("main_speaker_name", "Speaker")
    return f"Contributor {speaker_id}"


def _is_valid_voice_for_service(vid: Any, service: str, target_lang: str) -> bool:
    if not isinstance(vid, str):
        return False
    vid = vid.strip()
    if not vid:
        return False
    if service == "openai":
        return vid in OPENAI_VOICE_IDS
    if service == "deepgram":
        if not vid.startswith("aura-"):
            return False
        # Require language suffix to match target_lang when suffix is present
        parts = vid.rsplit("-", 1)
        if len(parts) == 2 and len(parts[1]) == 2 and parts[1].isalpha():
            return parts[1].lower() == target_lang.lower()
        return True
    if service == "elevenlabs":
        if vid.startswith("aura-") or vid in OPENAI_VOICE_IDS:
            return False
        return bool(ELEVENLABS_VOICE_ID_RE.fullmatch(vid))
    if service == "inworld":
        if vid.startswith("aura-") or vid in OPENAI_VOICE_IDS:
            return False
        return len(vid) <= 128
    return False


def get_speaker_voice(speaker_id: int, session: Optional[Session] = None, config_dict: Optional[dict] = None) -> str:
    """Get a validated voice ID for a speaker based on session configuration."""
    cfg = config_dict or (session.config if session else {})
    service = cfg.get("tts_service", "elevenlabs")
    target_lang = cfg.get("target_lang", "en")

    # 1. Per-speaker mapping (validated against active service)
    if session and speaker_id in session.speaker_map:
        mapped = (session.speaker_map[speaker_id] or "").strip()
        if _is_valid_voice_for_service(mapped, service, target_lang):
            return mapped

    # 2. Primary voice_id from config (validated against active service)
    cfg_vid = (cfg.get("voice_id") or "").strip() if isinstance(cfg.get("voice_id"), str) else ""
    if cfg_vid and _is_valid_voice_for_service(cfg_vid, service, target_lang):
        return cfg_vid

    # 3. Service defaults
    if service == "deepgram":
        return DEEPGRAM_VOICE_MAP.get(target_lang, "aura-2-orion-en")
    if service == "openai":
        return "onyx"
    if service == "inworld":
        return providers.INWORLD_DEFAULT_VOICE
    return "29vD33N1CtxCmqQRPOHJ"  # ElevenLabs Drew default


def resolve_tts_service(requested: Optional[str], user_keys: dict) -> str:
    """Validate requested TTS service and prevent cross-tier server key abuse."""
    service = (requested or providers.TTS_PROVIDER).strip().lower()
    if service not in ALLOWED_TTS_SERVICES:
        service = providers.TTS_PROVIDER

    if service == "inworld":
        has_user_inworld = bool((user_keys or {}).get("inworld")) and (user_keys or {}).get("inworld") != "dummy_key"
        if not has_user_inworld and providers.TTS_PROVIDER != "inworld":
            # Prevent clients in premium tier from using a server-side INWORLD_API_KEY
            if (user_keys or {}).get("elevenlabs"):
                return "elevenlabs"
            if (user_keys or {}).get("deepgram"):
                return "deepgram"
            return "openai"

    return service


def check_api_keys(user_keys: dict) -> bool:
    """Validate that required API keys are present in the provided dictionary."""
    if not isinstance(user_keys, dict) or not user_keys:
        return False

    dg = user_keys.get("deepgram")
    oai = user_keys.get("openai")

    missing = []
    if providers.STT_PROVIDER == "soniox":
        if not providers.resolve_key(user_keys, "soniox"):
            logger.warning("Missing Soniox API key: set SONIOX_API_KEY in .env (STT provider is 'soniox')")
            missing.append("soniox")
    elif not isinstance(dg, str) or not dg.strip() or dg == "dummy_key":
        missing.append("deepgram")

    if not isinstance(oai, str) or not oai.strip() or oai == "dummy_key":
        missing.append("openai")

    return not missing


# ============== Translation Buffer ==============


class TranslationBuffer:
    """Sentence-based translation buffer with silence-timeout support."""

    def __init__(self, timeout_seconds: float = 5.0, batch_threshold: int = 10):
        self.pending_text = ""
        self.sentence_queue: List[str] = []
        self.last_flush_time: Optional[float] = None
        self.history: List[str] = []
        self.timeout_seconds = timeout_seconds
        self.batch_threshold = batch_threshold
        self.current_speaker = 0

    def add_segment(self, text: str, speaker_id: int = 0) -> None:
        """Add incoming ASR text, extracting complete sentences."""
        text = (text or "").strip()
        if not text:
            return
        was_empty = not self.has_pending()
        self.pending_text = f"{self.pending_text} {text}".strip() if self.pending_text else text
        self.current_speaker = speaker_id
        if was_empty:
            self.last_flush_time = time.monotonic()
        self._extract_sentences()

    def _extract_sentences(self) -> None:
        while self.pending_text:
            match = _SENTENCE_SPLIT_RE.match(self.pending_text)
            if not match:
                break
            sentence = match.group(1).strip()
            if sentence:
                self.sentence_queue.append(sentence)
            self.pending_text = self.pending_text[match.end():].strip()

    def is_timed_out(self) -> bool:
        if not self.has_pending() or self.last_flush_time is None:
            return False
        return (time.monotonic() - self.last_flush_time) >= self.timeout_seconds

    def should_flush(self) -> bool:
        if not self.has_pending():
            return False

        if self.sentence_queue:
            total_units = sum(_effective_word_units(s) for s in self.sentence_queue)
            if total_units >= self.batch_threshold or len(self.sentence_queue) >= 2:
                return True

        return self.is_timed_out()

    def get_buffer_content(self) -> str:
        queued = " ".join(self.sentence_queue)
        if self.pending_text:
            return f"{queued} {self.pending_text}".strip()
        return queued

    def get_word_count(self) -> int:
        content = self.get_buffer_content()
        return _effective_word_units(content) if content else 0

    def get_time_elapsed(self) -> float:
        if self.last_flush_time is None:
            return 0.0
        return time.monotonic() - self.last_flush_time

    def flush(self, force_all: bool = False) -> Tuple[str, int, list]:
        """Flush buffered text for translation.

        When force_all=True (speaker change, silence timeout, or graceful close),
        drains both sentence_queue and pending_text together.
        """
        if force_all:
            parts = list(self.sentence_queue)
            if self.pending_text.strip():
                parts.append(self.pending_text.strip())
            content = " ".join(parts).strip()
            self.sentence_queue = []
            self.pending_text = ""
        elif self.sentence_queue:
            content = " ".join(self.sentence_queue).strip()
            self.sentence_queue = []
        elif self.pending_text.strip():
            content = self.pending_text.strip()
            self.pending_text = ""
        else:
            content = ""

        history = self.history.copy()
        speaker_id = self.current_speaker

        if content:
            self.history.append(content)
            if len(self.history) > 5:
                self.history.pop(0)

        # Reset timer: None if empty, fresh monotonic timestamp if pending text remains
        self.last_flush_time = time.monotonic() if self.has_pending() else None
        return content, speaker_id, history

    def has_pending(self) -> bool:
        return bool(self.sentence_queue) or bool(self.pending_text.strip())


# ============== Translation & TTS Pipeline ==============


def construct_payload(history: list, current: str) -> str:
    """Construct a structured payload with context for translation."""
    payload_parts = []
    if history:
        payload_parts.append("[CONTEXT]")
        for segment in history[-3:]:
            payload_parts.append(segment)
        payload_parts.append("[/CONTEXT]")
        payload_parts.append("")

    payload_parts.append("[TARGET_BATCH]")
    payload_parts.append(current)
    payload_parts.append("[/TARGET_BATCH]")
    return "\n".join(payload_parts)


async def translate_text(text: str, session: Session, history: Optional[list] = None) -> Optional[str]:
    """Translate text using OpenAI with context-aware prompting. Returns None on failure."""
    client = session.get_openai_client()
    if client is None:
        logger.warning("Translation skipped (%s): missing OpenAI key", session.id)
        return None

    try:
        source_lang = session.config.get("source_lang_name", "English")
        target_lang = session.config.get("target_lang_name", "Turkish")
        user_instructions = session.config.get("user_context", "")

        system_prompt = build_system_prompt(source_lang, target_lang, user_instructions)
        user_content = construct_payload(history=history or [], current=text)

        translation = await providers.chat_complete(
            client,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ],
            temperature=0.3,
            max_tokens=500,
            model=session.config.get("translation_model") or providers.TRANSLATION_MODEL,
        )

        if not translation:
            return None

        session.translation_context.append((text, translation))
        if len(session.translation_context) > session.context_buffer_size:
            session.translation_context.pop(0)

        return translation
    except Exception as e:
        status = getattr(e, "status_code", None)
        logger.warning("Translation error (%s): %s (HTTP %s)", session.id, type(e).__name__, status)
        return None


def format_text_for_tts(text: str) -> str:
    """Format translation text for ElevenLabs SSML breaks."""
    text = re.sub(r"\s*\|\|\s*", ' <break time="1.5s"/> ', text)
    text = re.sub(r"\n+", ' <break time="0.5s"/> ', text)
    return re.sub(r"\s+", " ", text).strip()


def _clean_plain_tts_text(text: str) -> str:
    """Strip section markers and newlines for plain-text TTS engines (OpenAI / Deepgram)."""
    text = re.sub(r"\s*\|\|\s*", "... ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


async def generate_openai_audio(text: str, voice_id: str, client: AsyncOpenAI) -> Optional[bytes]:
    """Generate speech using OpenAI TTS via the session's pooled AsyncOpenAI client."""
    clean_text = _clean_plain_tts_text(text)
    if not clean_text:
        return None
    try:
        response = await client.audio.speech.create(
            model="tts-1",
            voice=voice_id,
            input=clean_text,
        )
        return response.content
    except Exception as e:
        status = getattr(e, "status_code", None)
        logger.warning("OpenAI TTS error: %s (HTTP %s)", type(e).__name__, status)
        return None


async def generate_deepgram_audio(text: str, voice_id: str, api_key: str) -> Optional[bytes]:
    """Generate speech using Deepgram TTS (Aura-2) asynchronously via shared httpx pool."""
    clean_text = _clean_plain_tts_text(text)
    if not clean_text:
        return None
    try:
        client = providers.get_http_client()
        r = await client.post(
            f"{providers.DEEPGRAM_BASE_URL}/v1/speak",
            params={"model": voice_id, "encoding": "mp3"},
            headers={"Authorization": f"Token {api_key}", "Content-Type": "application/json"},
            json={"text": clean_text},
            timeout=30.0,
        )
        if r.status_code != 200:
            logger.warning("Deepgram TTS error (%s): HTTP %s", voice_id, r.status_code)
            return None
        return r.content
    except Exception as e:
        logger.warning("Deepgram TTS error: %s", type(e).__name__)
        return None


async def generate_speech(text: str, session: Session, speaker_id: int = 0) -> Optional[bytes]:
    """Generate speech using the configured service."""
    service = session.config.get("tts_service", providers.TTS_PROVIDER)
    target_lang = session.config.get("target_lang", "en")

    # Fallback: if Deepgram does not support target_lang, use OpenAI TTS
    if service == "deepgram" and target_lang not in DEEPGRAM_VOICE_MAP:
        logger.info("Deepgram TTS unsupported for '%s'; falling back to OpenAI", target_lang)
        service = "openai"
        voice_id = "onyx"
    else:
        voice_id = get_speaker_voice(speaker_id, session=session)

    try:
        if service == "elevenlabs":
            el_key = session.api_keys.get("elevenlabs")
            if not el_key or el_key == "dummy_key":
                logger.warning("TTS error (elevenlabs): missing ElevenLabs API key for session %s", session.id)
                return None
            speed = float(session.config.get("tts_speed", 1.0))
            formatted_text = format_text_for_tts(text)
            return await providers.elevenlabs_tts(
                el_key, voice_id, formatted_text, speed=speed, language_code=target_lang
            )

        if service == "inworld":
            user_iw = session.api_keys.get("inworld")
            if user_iw and user_iw != "dummy_key":
                iw_key = user_iw
            elif providers.TTS_PROVIDER == "inworld":
                iw_key = providers.resolve_key(session.api_keys, "inworld")
            else:
                logger.warning("TTS error (inworld): server key fallback disallowed when TTS_PROVIDER != inworld")
                return None
            if not iw_key:
                logger.warning("TTS error (inworld): missing Inworld API key")
                return None
            return await providers.inworld_tts(
                iw_key, voice_id, text, language=target_lang,
                speaking_rate=float(session.config.get("tts_speed", 1.0)),
            )

        if service == "openai":
            oai_client = session.get_openai_client()
            if oai_client is None:
                return None
            return await generate_openai_audio(text, voice_id, oai_client)

        if service == "deepgram":
            dg_key = session.api_keys.get("deepgram")
            if not dg_key or dg_key == "dummy_key":
                return None
            audio = await generate_deepgram_audio(text, voice_id, dg_key)
            if audio is None and target_lang != "en":
                oai_client = session.get_openai_client()
                if oai_client is not None:
                    logger.info("Deepgram TTS failed for '%s'; falling back to OpenAI", target_lang)
                    return await generate_openai_audio(text, "onyx", oai_client)
            return audio

        logger.warning("Unknown TTS service: %s", service)
        return None
    except Exception as e:
        logger.warning("TTS error (%s): %s", service, type(e).__name__)
        return None


def pack_audio_frame(metadata: dict, audio_data: bytes) -> bytes:
    """Pack JSON metadata and raw audio bytes into a single atomic binary WS frame.

    Layout: [4-byte big-endian uint32 header_len][UTF-8 JSON header][raw audio bytes]
    """
    header_bytes = json.dumps(metadata, separators=(",", ":")).encode("utf-8")
    return struct.pack(">I", len(header_bytes)) + header_bytes + audio_data


async def _broadcast_raw_to_listeners(
    session: Session,
    send_fn: Callable[[WebSocket], Coroutine[Any, Any, None]],
) -> None:
    """Send a pre-serialized payload to all connected listeners in parallel and prune dropped sockets."""
    if not session or not session.listener_ws_set:
        return

    targets = list(session.listener_ws_set)

    async def safe_send(ws: WebSocket) -> Optional[WebSocket]:
        try:
            await asyncio.wait_for(send_fn(ws), timeout=5.0)
            return None
        except Exception:
            return ws

    results = await asyncio.gather(*(safe_send(ws) for ws in targets))
    disconnected = {ws for ws in results if ws is not None}

    if disconnected:
        session.listener_ws_set -= disconnected
        logger.info("Removed %d disconnected listener(s) from %s", len(disconnected), session.id)
        await notify_host_status(session)


async def broadcast_to_listeners(session: Session, message: dict) -> None:
    """Broadcast a JSON message to all connected listeners in parallel."""
    if not session or not session.listener_ws_set:
        return
    payload = json.dumps(message)
    await _broadcast_raw_to_listeners(session, lambda ws: ws.send_text(payload))


async def broadcast_audio_to_listeners(
    session: Session,
    metadata: dict,
    audio_data: Optional[bytes],
    mime_type: str = "audio/mpeg",
) -> None:
    """Broadcast audio as an atomic binary WS frame (or JSON captions fallback when audio is absent)."""
    if not session or not session.listener_ws_set:
        return
    if audio_data:
        frame = pack_audio_frame({**metadata, "type": "audio", "mime": mime_type}, audio_data)
        await _broadcast_raw_to_listeners(session, lambda ws: ws.send_bytes(frame))
    else:
        await broadcast_to_listeners(session, {**metadata, "type": "audio", "data": None})


async def notify_host_status(session: Session) -> None:
    """Tell the host how many listeners are connected."""
    host_ws = session.host_ws
    if host_ws is None:
        return
    try:
        await asyncio.wait_for(
            host_ws.send_json({
                "type": "status",
                "listener_count": len(session.listener_ws_set),
            }),
            timeout=5.0,
        )
    except Exception:
        pass


async def discard_session_if_idle(session: Optional[Session], *, force: bool = False) -> bool:
    """Remove a host session that has neither a host nor listeners once its reservation expires (or when forced)."""
    if session is None or session.is_personal:
        return False
    if session.host_ws is not None or session.listener_ws_set:
        return False
    now = time.monotonic()
    if not force and now < session.reserved_until:
        return False
    if sessions.get(session.id) is session:
        sessions.pop(session.id, None)
    if session.had_activity:
        _recently_ended_codes[session.id] = now + SESSION_CODE_COOLDOWN_SECONDS
    lock = _connect_locks.get(session.id)
    if lock is not None and not lock.locked():
        _connect_locks.pop(session.id, None)
    session.processor.stop()
    await session.close_openai_client()
    return True


async def _cleanup_expired_sessions() -> int:
    """Reap idle sessions whose reservation TTL has expired."""
    now = time.monotonic()
    _prune_recently_ended_codes(now)
    candidates = [
        s for s in list(sessions.values())
        if s.host_ws is None and not s.listener_ws_set and now >= s.reserved_until
    ]
    removed = 0
    for sess in candidates:
        if await discard_session_if_idle(sess, force=True):
            removed += 1
    return removed


async def _session_sweeper_loop(interval: float = 60.0) -> None:
    """Periodically reap expired idle room reservations."""
    try:
        while True:
            await asyncio.sleep(interval)
            removed = await _cleanup_expired_sessions()
            if removed:
                logger.info("Reaped %d expired idle room(s)", removed)
    except asyncio.CancelledError:
        raise
    except Exception as e:
        logger.warning("Session sweeper error: %s", type(e).__name__)


# ============== Shared WebSocket Helpers ==============


def resolve_langs(config_msg: dict) -> Tuple[str, str, str, str, str]:
    """Resolve source/target language codes and display names consistently."""
    raw_src = config_msg.get("source_lang")
    raw_tgt = config_msg.get("target_lang")

    src_code = raw_src.strip().lower() if isinstance(raw_src, str) and raw_src.strip() else "tr"
    tgt_code = raw_tgt.strip().lower() if isinstance(raw_tgt, str) and raw_tgt.strip() else "en"

    if src_code not in _LANG_NAME_BY_CODE:
        src_code = "tr"
    if tgt_code not in _LANG_NAME_BY_CODE:
        tgt_code = "en"

    src_name = _LANG_NAME_BY_CODE[src_code]
    tgt_name = _LANG_NAME_BY_CODE[tgt_code]
    return src_code, tgt_code, src_name, tgt_name, src_code


def extract_speaker_id(alt: Any, default: int = 0) -> int:
    """Extract speaker ID from Deepgram (words[0].speaker) or Soniox (alt.speaker)."""
    words = getattr(alt, "words", None)
    if words:
        spk = getattr(words[0], "speaker", None)
        if spk is not None:
            try:
                return max(0, int(spk))
            except (TypeError, ValueError):
                pass
    spk = getattr(alt, "speaker", None)
    if spk is not None:
        try:
            return max(0, int(spk))
        except (TypeError, ValueError):
            pass
    return default


_STT_WEIGHT_SUFFIX_RE = re.compile(r":[-+]?\d+(?:\.\d+)?$")


def sanitize_stt_keywords(raw: Any, *, limit: int = MAX_STT_KEYWORDS) -> List[str]:
    """Normalize and cap priority-ordered vocabulary terms (plain phrases only)."""
    if raw is None:
        return []
    if isinstance(raw, str):
        items = re.split(r"[\r\n,;]+", raw)
    elif isinstance(raw, list):
        items = [str(item) for item in raw if isinstance(item, (str, int, float))]
    else:
        return []

    cleaned: List[str] = []
    seen: Set[str] = set()
    for item in items:
        term = re.sub(r"\s+", " ", item).strip()
        term = _STT_WEIGHT_SUFFIX_RE.sub("", term).strip()
        term = term.replace(",", "").replace(";", "")[:MAX_STT_TERM_CHARS].strip()
        if not term:
            continue
        key = term.lower()
        if key not in seen:
            seen.add(key)
            cleaned.append(term)
            if len(cleaned) >= limit:
                break
    return cleaned


def parse_ws_config(config_msg: Any) -> Tuple[Optional[dict], Optional[str]]:
    """Validate and sanitize initial WebSocket config payload."""
    if not isinstance(config_msg, dict):
        return None, "Invalid config payload"
    if config_msg.get("type") != "config":
        return None, "Expected config message first"

    raw_keys = config_msg.get("api_keys", {})
    if raw_keys is None:
        raw_keys = {}
    if not isinstance(raw_keys, dict):
        return None, "Invalid api_keys format"
    api_keys = {
        str(k): v.strip()
        for k, v in raw_keys.items()
        if isinstance(k, str) and isinstance(v, str) and v.strip()
    }

    raw_context = config_msg.get("context", "")
    if raw_context is None:
        raw_context = ""
    if not isinstance(raw_context, str):
        return None, "Invalid context format"
    user_context = raw_context[:MAX_CONTEXT_CHARS]

    raw_profile_name = config_msg.get("profile_name", "")
    profile_name = (
        raw_profile_name.strip()[:MAX_PROFILE_NAME_CHARS]
        if isinstance(raw_profile_name, str)
        else ""
    )

    raw_speakers = config_msg.get("speakers")
    speakers: Dict[int, str] = {}
    if raw_speakers is not None:
        if not isinstance(raw_speakers, dict):
            return None, "Invalid speakers format"
        for idx, (sid, vid) in enumerate(raw_speakers.items()):
            if idx >= MAX_SPEAKERS:
                break
            if not isinstance(vid, str) or not vid.strip():
                continue
            try:
                speakers[int(sid)] = vid.strip()
            except (TypeError, ValueError):
                continue

    raw_voice_id = config_msg.get("voice_id")
    voice_id = raw_voice_id.strip() if isinstance(raw_voice_id, str) and raw_voice_id.strip() else None

    stt_keywords = sanitize_stt_keywords(config_msg.get("stt_keywords"), limit=MAX_STT_KEYWORDS)

    return {
        "raw": config_msg,
        "api_keys": api_keys,
        "context": user_context,
        "profile_name": profile_name,
        "speakers": speakers,
        "voice_id": voice_id,
        "stt_keywords": stt_keywords,
    }, None


def make_stt_error_sender(websocket: WebSocket) -> Callable[[str], Coroutine[Any, Any, None]]:
    async def _send(message: str) -> None:
        try:
            await websocket.send_json({"type": "error", "message": message})
        except Exception:
            pass
    return _send


def make_stt(
    user_keys: dict,
    source_lang_code: str,
    *,
    diarize: bool,
    interim: bool,
    on_error: Callable[[str], Coroutine[Any, Any, None]],
    stt_keywords: Optional[List[str]] = None,
    stt_context_text: str = "",
    stt_topic: str = "",
):
    """Create the configured STT streaming connection (Soniox or Deepgram)."""
    if providers.STT_PROVIDER == "soniox":
        return providers.SonioxConnection(
            api_key=providers.resolve_key(user_keys, "soniox") or "",
            language=source_lang_code,
            diarize=diarize,
            interim=interim,
            on_error=on_error,
            stt_keywords=stt_keywords,
            stt_context_text=stt_context_text,
            stt_topic=stt_topic,
        )
    dg_client = DeepgramClient(user_keys["deepgram"])
    return dg_client.listen.asyncwebsocket.v("1")


def stt_options(dg_lang_code: str, *, diarize: bool, interim: bool) -> LiveOptions:
    kwargs: Dict[str, Any] = {
        "model": "nova-3",
        "language": dg_lang_code,
        "smart_format": True,
        "punctuate": True,
        "diarize": diarize,
        "interim_results": interim,
        "endpointing": 300,
    }
    if diarize:
        kwargs["diarize_version"] = "3"
    return LiveOptions(**kwargs)


def stt_addons(stt_keywords: Optional[List[str]]) -> Optional[Dict[str, Any]]:
    """Build Deepgram Nova-3 addons dict for keyterm prompting."""
    if providers.STT_PROVIDER != "deepgram" or not stt_keywords:
        return None
    terms = sanitize_stt_keywords(stt_keywords, limit=MAX_DEEPGRAM_KEYTERMS)
    return {"keyterm": terms} if terms else None


async def _deepgram_keepalive_loop(stt_connection: Any, interval: float = 6.0) -> None:
    """Keep Deepgram WebSocket alive during microphone mute or long silences."""
    try:
        while True:
            await asyncio.sleep(interval)
            if hasattr(stt_connection, "keep_alive"):
                ok = await stt_connection.keep_alive()
                if not ok:
                    break
    except asyncio.CancelledError:
        raise
    except Exception:
        pass


async def _buffer_watchdog_loop(
    transcript_buffer: TranslationBuffer,
    on_flush: Callable[[str, int, list], Coroutine[Any, Any, None]],
    interval: float = 0.5,
) -> None:
    """Periodically flush buffered text once silence timeout elapses."""
    try:
        while True:
            await asyncio.sleep(interval)
            if transcript_buffer.is_timed_out():
                content, spk_id, history = transcript_buffer.flush(force_all=True)
                if content:
                    await on_flush(content, spk_id, history)
    except asyncio.CancelledError:
        raise
    except Exception as e:
        logger.warning("Buffer watchdog error: %s", type(e).__name__)


async def pump_audio(
    websocket: WebSocket,
    stt_connection: Any,
    stt_dead_event: asyncio.Event,
    on_ping: Callable[[], Coroutine[Any, Any, None]],
) -> None:
    """Forward binary audio frames to STT and respond to JSON ping frames."""
    while True:
        message = await websocket.receive()
        if message["type"] == "websocket.disconnect":
            break
        raw_bytes = message.get("bytes")
        if raw_bytes is not None:
            if not stt_dead_event.is_set():
                await stt_connection.send(raw_bytes)
            continue
        raw_text = message.get("text")
        if raw_text is not None:
            try:
                data = json.loads(raw_text)
                if isinstance(data, dict) and data.get("type") == "ping":
                    await on_ping()
            except Exception:
                pass


# ============== FastAPI App & Lifespan ==============

STATIC_DIR = Path(__file__).resolve().parent / "static"


@asynccontextmanager
async def lifespan(app: FastAPI):
    d = providers.describe()
    print(f"\n{'='*50}")
    print("[ Realtime Translator Server ]")
    print("   Landing:  http://localhost:8000/")
    print("   Host:     http://localhost:8000/host")
    print("   Personal: http://localhost:8000/personal")
    print(f"{'='*50}\n")
    print("Running in strict BYOK mode - Keys required per session")
    print(
        f"Tier: {d['tier'].upper()}  |  speech-to-text: {d['stt_provider']}  |  "
        f"translation: {d['translation_model']}  |  default voice service: {d['tts_provider']}"
    )
    sweeper_task = asyncio.create_task(_session_sweeper_loop())
    try:
        yield
    finally:
        sweeper_task.cancel()
        await asyncio.gather(sweeper_task, return_exceptions=True)
        # Stop all active host & personal session processors and close clients
        all_sessions = list(sessions.values()) + list(_personal_sessions_by_id.values())
        sessions.clear()
        _recently_ended_codes.clear()
        _personal_sessions_by_id.clear()
        _active_personal_sessions.clear()
        for sess in all_sessions:
            sess.processor.stop()
            await sess.close_openai_client()
        await providers.close_http_client()


app = FastAPI(title="Realtime Translator", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.middleware("http")
async def add_security_headers(request: Request, call_next):
    response = await call_next(request)
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
    return response


# ============== Static File Routes ==============


@app.get("/", response_class=HTMLResponse)
async def serve_landing():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/listen", response_class=HTMLResponse)
@app.get("/listen/", response_class=HTMLResponse)
async def serve_listener_join():
    return FileResponse(STATIC_DIR / "listener.html")


@app.get("/listen/{session_code}", response_class=HTMLResponse)
@app.get("/listen/{session_code}/", response_class=HTMLResponse)
async def serve_listener(session_code: str):
    return FileResponse(STATIC_DIR / "listener.html")


@app.get("/settings", response_class=HTMLResponse)
async def serve_settings():
    return FileResponse(STATIC_DIR / "settings.html")


@app.get("/host", response_class=HTMLResponse)
async def serve_host():
    return FileResponse(STATIC_DIR / "host.html")


@app.get("/personal", response_class=HTMLResponse)
async def serve_personal():
    return FileResponse(STATIC_DIR / "personal.html")


@app.get("/compare", response_class=HTMLResponse)
async def serve_compare():
    return FileResponse(STATIC_DIR / "compare.html")


@app.get("/setup", response_class=HTMLResponse)
async def serve_setup():
    return FileResponse(STATIC_DIR / "setup.html")


@app.get("/login", response_class=HTMLResponse)
async def serve_login():
    return FileResponse(STATIC_DIR / "login.html")


@app.get("/favicon.ico", include_in_schema=False)
async def serve_favicon():
    return FileResponse(STATIC_DIR / "icon.svg", media_type="image/svg+xml")


# ============== API Routes ==============


@app.get("/health")
async def health_check():
    return {"status": "healthy", "timestamp": datetime.now().isoformat()}


@app.post("/api/sessions")
async def create_or_resume_session(
    request: Request,
    authorization: Optional[str] = Header(default=None),
    x_host_secret: Optional[str] = Header(default=None),
):
    """Allocate a server-generated 6-digit room code (or resume an owned pending room)."""
    ip = _client_ip(request)
    if not _session_create_limiter.allow(ip):
        raise HTTPException(status_code=429, detail="Too many room requests. Please wait a minute.")

    host_uid = await _authenticate_host_http(request, authorization)

    body: dict = {}
    try:
        raw_bytes = await request.body()
        if raw_bytes:
            parsed_body = json.loads(raw_bytes)
            if isinstance(parsed_body, dict):
                body = parsed_body
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid JSON body")

    name = sanitize_session_name(body.get("name", ""))
    src_code, tgt_code, src_name, tgt_name, _ = resolve_langs(body)
    provided_secret = (
        (x_host_secret or "").strip()
        or (body.get("host_secret").strip() if isinstance(body.get("host_secret"), str) else "")
    )

    raw_resume = body.get("resume_code")
    raw_replace = body.get("replace_code")

    async with _session_alloc_lock:
        # 1. Resume an existing owned room if requested (e.g., host refreshed /host)
        if isinstance(raw_resume, str) and SESSION_ID_RE.fullmatch(raw_resume.strip()):
            existing = sessions.get(raw_resume.strip())
            if existing is not None and _is_session_owner(existing, host_uid, provided_secret):
                existing.touch()
                if not existing.is_live:
                    if "name" in body:
                        existing.name = name
                    if "source_lang" in body or "target_lang" in body:
                        existing.source_lang = src_code
                        existing.target_lang = tgt_code
                        existing.source_lang_name = src_name
                        existing.target_lang_name = tgt_name
                return {
                    **existing.to_dict(),
                    "session_id": existing.id,
                    "host_secret": existing.host_secret,
                }

        # 2. Clean up expired idle reservations before checking caps
        await _cleanup_expired_sessions()

        # 3. Explicitly retire the host's previous idle room when requesting a new code
        if isinstance(raw_replace, str) and SESSION_ID_RE.fullmatch(raw_replace.strip()):
            old = sessions.get(raw_replace.strip())
            if (
                old is not None
                and old.host_ws is None
                and not old.listener_ws_set
                and _is_session_owner(old, host_uid, provided_secret)
            ):
                await discard_session_if_idle(old, force=True)

        # 4. Cap idle pending rooms per host (evict oldest 0-listener reservation)
        owner_key = host_uid or ip
        owned_idle = [
            s for s in sessions.values()
            if s.host_ws is None
            and not s.listener_ws_set
            and ((s.owner_uid == owner_key) if host_uid else (s.owner_uid is None and s.owner_ip == owner_key))
        ]
        if len(owned_idle) >= MAX_PENDING_SESSIONS_PER_HOST:
            owned_idle.sort(key=lambda s: s.created_at)
            for stale in owned_idle[: len(owned_idle) - MAX_PENDING_SESSIONS_PER_HOST + 1]:
                await discard_session_if_idle(stale, force=True)

        if len(sessions) >= MAX_SESSIONS:
            raise HTTPException(
                status_code=503,
                detail="Server has reached its maximum number of active sessions. Please try again later.",
            )

        code = _allocate_join_code()
        session = Session(
            id=code,
            name=name,
            source_lang=src_code,
            target_lang=tgt_code,
            source_lang_name=src_name,
            target_lang_name=tgt_name,
            is_live=False,
            owner_uid=host_uid,
            owner_ip=None if host_uid else ip,
            connect_lock=_get_connect_lock(code),
        )
        sessions[code] = session

    logger.info("Host Mode: Reserved room %s", code)
    return {
        **session.to_dict(),
        "session_id": session.id,
        "host_secret": session.host_secret,
    }


@app.get("/api/sessions/{session_id}")
async def get_owned_session_status(
    request: Request,
    session_id: str,
    authorization: Optional[str] = Header(default=None),
    x_host_secret: Optional[str] = Header(default=None),
):
    """Return owned room status & listener count for the host standby bar (anti-oracle 404)."""
    host_uid = await _authenticate_host_http(request, authorization)
    validated = validate_session_id(session_id)
    session = get_session(validated)
    if not session or not _is_session_owner(session, host_uid, (x_host_secret or "").strip()):
        raise HTTPException(status_code=404, detail="Room not found")
    session.touch()
    return session.to_dict()


@app.patch("/api/sessions/{session_id}")
async def update_owned_session_metadata(
    request: Request,
    session_id: str,
    authorization: Optional[str] = Header(default=None),
    x_host_secret: Optional[str] = Header(default=None),
):
    """Update optional display name and language pair before going live (broadcasts to waiting listeners)."""
    host_uid = await _authenticate_host_http(request, authorization)
    validated = validate_session_id(session_id)
    session = get_session(validated)
    if not session or not _is_session_owner(session, host_uid, (x_host_secret or "").strip()):
        raise HTTPException(status_code=404, detail="Room not found")
    if session.is_live:
        raise HTTPException(status_code=409, detail="Session settings are locked while live")

    try:
        body = await request.json()
        if not isinstance(body, dict):
            raise ValueError("not dict")
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid JSON body")

    if "name" in body:
        session.name = sanitize_session_name(body.get("name", ""))
    if "source_lang" in body or "target_lang" in body:
        src_code, tgt_code, src_name, tgt_name, _ = resolve_langs({
            "source_lang": body.get("source_lang", session.source_lang),
            "target_lang": body.get("target_lang", session.target_lang),
        })
        session.source_lang = src_code
        session.target_lang = tgt_code
        session.source_lang_name = src_name
        session.target_lang_name = tgt_name

    session.touch()
    if session.listener_ws_set:
        await broadcast_to_listeners(session, {"type": "session_info", "session": session.to_dict()})
    return session.to_dict()


@app.get("/api/session/{session_id}")
async def get_session_info(request: Request, session_id: str):
    """Minimal public session existence/liveness probe with strict failed-lookup throttling."""
    ip = _client_ip(request)
    if not _session_info_limiter.allow(ip) or _listener_miss_limiter.is_limited(ip):
        raise HTTPException(status_code=429, detail="Too many requests")
    validated = validate_session_id(session_id)
    session = get_session(validated)
    if not session:
        _listener_miss_limiter.record(ip)
        raise HTTPException(status_code=404, detail="Session not found")
    return {"exists": True, "is_live": session.is_live}


@app.get("/api/config")
async def get_public_config():
    """Public, non-secret settings the web pages need."""
    return {"host_login_required": HOST_LOGIN_REQUIRED, **providers.describe()}


@app.post("/api/keys/test")
async def test_api_key(
    request: Request,
    service: str,
    x_api_key: Optional[str] = Header(default=None),
):
    """Check that an API key works (used by the guided setup page)."""
    if service not in ("deepgram", "openai", "elevenlabs", "gemini"):
        raise HTTPException(status_code=400, detail="Unknown service")

    if not _key_test_limiter.allow(_client_ip(request)):
        return JSONResponse(
            status_code=429,
            content={
                "ok": False,
                "status": "error",
                "message": "Too many tests in a short time. Wait a minute and try again.",
            },
        )

    return await providers.test_key(service, x_api_key or "")


@app.get("/api/languages")
async def get_languages():
    """Get available languages."""
    return {"languages": [{"code": c, "name": n} for c, n in LANGUAGES]}


@app.get("/api/voices")
async def get_voices(
    request: Request,
    service: str = "elevenlabs",
    refresh: bool = False,
    x_api_key: Optional[str] = Header(default=None),
):
    """Get available voices for a specific TTS service."""
    if not _voices_limiter.allow(_client_ip(request)):
        raise HTTPException(status_code=429, detail="Too many requests")

    service = (service or "").strip().lower()
    if service not in ALLOWED_TTS_SERVICES:
        raise HTTPException(status_code=400, detail="Unknown service")

    api_key = (x_api_key or "").strip() or None

    if service == "elevenlabs":
        if not api_key:
            return {"voices": [], "error": "API key required"}
        voices = None if refresh else get_cached_voices("elevenlabs", api_key)
        if voices is None:
            voices = await providers.fetch_elevenlabs_voices(api_key)
            if voices:
                set_cached_voices("elevenlabs", api_key, voices)
        custom_voices = load_custom_voices()
        return {"voices": custom_voices + voices}

    if service == "openai":
        return {"voices": _voices_to_dicts(OPENAI_VOICES)}

    if service == "deepgram":
        if not api_key:
            return {"voices": [], "error": "API key required"}
        voices = None if refresh else get_cached_voices("deepgram", api_key)
        if voices is None:
            fetched = await providers.fetch_deepgram_voices(
                api_key, fallback_descriptions=_DEEPGRAM_VOICE_DESCRIPTIONS
            )
            voices = fetched if fetched else _voices_to_dicts(DEEPGRAM_VOICES)
            if fetched:
                set_cached_voices("deepgram", api_key, voices)
        return {"voices": voices}

    if service == "inworld":
        # Only allow server INWORLD_API_KEY fallback when Inworld is the active tier TTS
        effective_key = api_key
        if not effective_key and providers.TTS_PROVIDER == "inworld":
            effective_key = providers.resolve_key(None, "inworld")
        cache_id = effective_key or "fallback"
        voices = None if refresh else get_cached_voices("inworld", cache_id)
        if voices is None:
            voices = _voices_to_dicts(await providers.inworld_voices(effective_key))
            if effective_key:
                set_cached_voices("inworld", cache_id, voices)
        return {"voices": voices}

    return {"voices": []}


# ============== WebSocket Routes ==============

MISSING_KEYS_MESSAGE = (
    "Missing API Keys. Please provide Deepgram and OpenAI keys in Settings "
    "(budget tier also needs SONIOX_API_KEY on the server)."
)


@app.websocket("/ws/listener/{session_id}")
async def listener_websocket(websocket: WebSocket, session_id: str):
    """WebSocket endpoint for listeners."""
    if not is_ws_origin_allowed(websocket):
        await websocket.accept()
        await websocket.close(code=4403, reason="Origin not allowed")
        return

    ip = _client_ip(websocket)
    if not _acquire_ip_ws_slot(ip):
        await websocket.accept()
        await websocket.close(code=4029, reason="Too many connections")
        return

    session: Optional[Session] = None
    added = False
    try:
        try:
            session_id = validate_session_id(session_id)
        except HTTPException:
            await websocket.accept()
            await websocket.close(code=4000, reason="Invalid room code")
            return

        if _listener_miss_limiter.is_limited(ip):
            await websocket.accept()
            await websocket.close(code=4029, reason="Too many invalid attempts. Please wait a minute.")
            return

        session = get_session(session_id)
        if not session:
            _listener_miss_limiter.record(ip)
            await websocket.accept()
            await websocket.close(code=4004, reason="Session not found")
            return

        if len(session.listener_ws_set) >= MAX_LISTENERS_PER_SESSION:
            await websocket.accept()
            await websocket.close(code=4029, reason="Session is full")
            return

        await websocket.accept()
        session.listener_ws_set.add(websocket)
        session.had_activity = True
        added = True

        await notify_host_status(session)
        logger.info("Listener connected to %s (%d total)", session_id, len(session.listener_ws_set))

        await websocket.send_json({
            "type": "session_info",
            "session": session.to_dict(),
        })

        while True:
            try:
                message = await asyncio.wait_for(websocket.receive(), timeout=30.0)
                if message["type"] == "websocket.disconnect":
                    break
                if message.get("type") == "websocket.receive" and message.get("text") == "ping":
                    await websocket.send_text("pong")
            except asyncio.TimeoutError:
                try:
                    await websocket.send_json({"type": "ping"})
                except Exception:
                    break

    except WebSocketDisconnect:
        pass
    except Exception as e:
        logger.warning("Listener WS error (%s): %s", session_id, type(e).__name__)
    finally:
        if added and session is not None:
            session.listener_ws_set.discard(websocket)
            logger.info("Listener disconnected from %s (%d remaining)", session.id, len(session.listener_ws_set))
            await notify_host_status(session)
            await discard_session_if_idle(session)
        _release_ip_ws_slot(ip)


@app.websocket("/ws/personal")
async def personal_translation_ws(websocket: WebSocket):
    """WebSocket endpoint for Personal Mode translation."""
    if not is_ws_origin_allowed(websocket):
        await websocket.accept()
        await websocket.close(code=4403, reason="Origin not allowed")
        return

    ip = _client_ip(websocket)
    if not _acquire_ip_ws_slot(ip):
        await websocket.accept()
        await websocket.close(code=4029, reason="Too many connections")
        return

    await websocket.accept()
    logger.info("Personal Mode: Client connected")

    stt_connection = None
    session: Optional[Session] = None
    watchdog_task: Optional[asyncio.Task] = None
    keepalive_task: Optional[asyncio.Task] = None
    stt_closing = False
    stt_error_sent = False
    stt_dead_event = asyncio.Event()

    try:
        try:
            raw_config = await asyncio.wait_for(websocket.receive_json(), timeout=WS_CONFIG_TIMEOUT)
        except asyncio.TimeoutError:
            await websocket.send_json({"type": "error", "message": "Timed out waiting for configuration."})
            await websocket.close(code=4008, reason="Config timeout")
            return
        except Exception:
            await websocket.send_json({"type": "error", "message": "Invalid configuration message."})
            await websocket.close(code=4000, reason="Invalid config")
            return

        parsed, err = parse_ws_config(raw_config)
        if err or parsed is None:
            await websocket.send_json({"type": "error", "message": err or "Invalid config"})
            await websocket.close(code=4000, reason="Invalid config")
            return

        config_msg = parsed["raw"]
        user_keys = parsed["api_keys"]
        user_context = parsed["context"]
        profile_name = parsed["profile_name"]
        stt_keywords = parsed["stt_keywords"]

        if not check_api_keys(user_keys):
            logger.info("Personal Mode: Rejected missing API keys")
            await websocket.send_json({"type": "error", "message": MISSING_KEYS_MESSAGE})
            await websocket.close(code=4003, reason="Missing API Keys")
            return

        source_lang_code, target_lang_code, source_lang_name, target_lang_name, dg_lang_code = resolve_langs(config_msg)
        tts_service = resolve_tts_service(config_msg.get("tts_service"), user_keys)

        local_config = {
            "source_lang": source_lang_code,
            "target_lang": target_lang_code,
            "source_lang_name": source_lang_name,
            "target_lang_name": target_lang_name,
            "tts_service": tts_service,
            "voice_id": parsed["voice_id"],
            "user_context": user_context,
        }

        session = Session(id="PERSONAL", is_personal=True)
        session.api_keys = user_keys
        session.config = local_config
        session.listener_ws_set.add(websocket)
        _personal_sessions_by_id[id(session)] = session
        _active_personal_sessions.add(id(session))

        send_stt_error = make_stt_error_sender(websocket)

        async def _report_stt_failure(message: str) -> None:
            nonlocal stt_error_sent
            if stt_closing or stt_error_sent:
                return
            stt_error_sent = True
            stt_dead_event.set()
            await send_stt_error(message)

        stt_connection = make_stt(
            user_keys,
            source_lang_code,
            diarize=False,
            interim=True,
            on_error=_report_stt_failure,
            stt_keywords=stt_keywords,
            stt_context_text=user_context,
            stt_topic=profile_name,
        )

        transcript_buffer = TranslationBuffer(timeout_seconds=15.0, batch_threshold=10)
        current_speaker = 0

        async def enqueue_segment(text: str, speaker_id: int, history: list) -> None:
            if session is not None:
                await session.processor.enqueue(text, speaker_id, history)

        async def on_transcript(self, result, **kwargs):
            nonlocal current_speaker
            alt = result.channel.alternatives[0]
            transcript = alt.transcript
            is_final = result.is_final
            if not transcript:
                return

            confidence = getattr(alt, "confidence", None)
            if confidence is not None and confidence < 0.7 and is_final:
                try:
                    await websocket.send_json({
                        "type": "warning",
                        "message": "Low audio quality detected. Try moving closer to the speaker or reducing background noise.",
                        "confidence": round(confidence, 2),
                    })
                except Exception:
                    pass

            speaker_id = min(extract_speaker_id(alt, default=current_speaker), 2)

            if is_final:
                if speaker_id != current_speaker and transcript_buffer.has_pending():
                    content, old_speaker, history = transcript_buffer.flush(force_all=True)
                    if content:
                        await enqueue_segment(content, old_speaker, history)

                current_speaker = speaker_id
                transcript_buffer.add_segment(transcript, speaker_id)

                if transcript_buffer.should_flush():
                    content, flush_speaker, history = transcript_buffer.flush(
                        force_all=transcript_buffer.is_timed_out()
                    )
                    if content:
                        await enqueue_segment(content, flush_speaker, history)
                else:
                    buffer_content = transcript_buffer.get_buffer_content()
                    try:
                        await websocket.send_json({
                            "type": "transcript",
                            "text": buffer_content,
                            "buffering": True,
                            "word_count": transcript_buffer.get_word_count(),
                            "time_elapsed": round(transcript_buffer.get_time_elapsed(), 1),
                        })
                    except Exception:
                        pass
            else:
                buffer_content = transcript_buffer.get_buffer_content()
                current = f"{buffer_content} {transcript}" if buffer_content else transcript
                try:
                    await websocket.send_json({
                        "type": "transcript",
                        "text": current,
                        "interim": True,
                    })
                except Exception:
                    pass

        async def on_stt_error(*args, **kwargs):
            await _report_stt_failure(f"Speech recognition error ({providers.STT_PROVIDER}).")

        async def on_stt_close(*args, **kwargs):
            await _report_stt_failure(f"Speech recognition disconnected ({providers.STT_PROVIDER}).")

        stt_connection.on(LiveTranscriptionEvents.Transcript, on_transcript)
        stt_connection.on(LiveTranscriptionEvents.Error, on_stt_error)
        stt_connection.on(LiveTranscriptionEvents.Close, on_stt_close)

        options = stt_options(dg_lang_code, diarize=False, interim=True)
        addons = stt_addons(stt_keywords)
        connected = await stt_connection.start(options, addons=addons)
        if not connected:
            await websocket.send_json({
                "type": "error",
                "message": f"Failed to connect to speech recognition ({providers.STT_PROVIDER}). Check the API key.",
            })
            return

        logger.info("Personal Mode: STT connected (%s -> %s)", source_lang_code, target_lang_code)
        await websocket.send_json({"type": "ready"})

        watchdog_task = asyncio.create_task(_buffer_watchdog_loop(transcript_buffer, enqueue_segment))
        if providers.STT_PROVIDER == "deepgram":
            keepalive_task = asyncio.create_task(_deepgram_keepalive_loop(stt_connection))

        async def handle_ping() -> None:
            await websocket.send_json({"type": "pong"})

        await pump_audio(websocket, stt_connection, stt_dead_event, handle_ping)

    except WebSocketDisconnect:
        logger.info("Personal Mode: Client disconnected")
    except Exception as e:
        logger.error("Personal Mode error: %s", type(e).__name__)
        try:
            await websocket.send_json({
                "type": "error",
                "message": "Something went wrong on the server. Please try again.",
            })
        except Exception:
            pass
    finally:
        stt_closing = True
        for t in (watchdog_task, keepalive_task):
            if t is not None and not t.done():
                t.cancel()
        if watchdog_task or keepalive_task:
            await asyncio.gather(*(t for t in (watchdog_task, keepalive_task) if t), return_exceptions=True)

        if stt_connection is not None:
            try:
                await stt_connection.finish()
            except Exception:
                pass

        if session is not None:
            _personal_sessions_by_id.pop(id(session), None)
            _active_personal_sessions.discard(id(session))
            session.processor.stop()
            await session.close_openai_client()

        _release_ip_ws_slot(ip)
        logger.info("Personal Mode: Connection closed")


@app.websocket("/ws/host/{session_id}")
async def host_broadcast_ws(websocket: WebSocket, session_id: str):
    """WebSocket endpoint for Host Mode broadcasting from browser."""
    if not is_ws_origin_allowed(websocket):
        await websocket.accept()
        await websocket.close(code=4403, reason="Origin not allowed")
        return

    ip = _client_ip(websocket)
    if not _acquire_ip_ws_slot(ip):
        await websocket.accept()
        await websocket.close(code=4029, reason="Too many connections")
        return

    stt_connection = None
    session: Optional[Session] = None
    transcript_buffer: Optional[TranslationBuffer] = None
    watchdog_task: Optional[asyncio.Task] = None
    keepalive_task: Optional[asyncio.Task] = None
    stt_closing = False
    stt_error_sent = False
    stt_dead_event = asyncio.Event()

    try:
        try:
            session_id = validate_session_id(session_id)
        except HTTPException:
            await websocket.accept()
            await websocket.close(code=4000, reason="Invalid Session ID")
            return

        await websocket.accept()
        logger.info("Host Mode: Client connected for session %s", session_id)

        try:
            raw_config = await asyncio.wait_for(websocket.receive_json(), timeout=WS_CONFIG_TIMEOUT)
        except asyncio.TimeoutError:
            await websocket.send_json({"type": "error", "message": "Timed out waiting for configuration."})
            await websocket.close(code=4008, reason="Config timeout")
            return
        except Exception:
            await websocket.send_json({"type": "error", "message": "Invalid configuration message."})
            await websocket.close(code=4000, reason="Invalid config")
            return

        parsed, err = parse_ws_config(raw_config)
        if err or parsed is None:
            await websocket.send_json({"type": "error", "message": err or "Invalid config"})
            await websocket.close(code=4000, reason="Invalid config")
            return

        config_msg = parsed["raw"]

        # Host authentication
        host_uid: Optional[str] = None
        if HOST_LOGIN_REQUIRED:
            if _host_auth_fail_limiter.is_limited(ip):
                await websocket.send_json({
                    "type": "error",
                    "code": "login_required",
                    "message": "Too many failed login attempts. Wait a minute and try again.",
                })
                await websocket.close(code=4429, reason="Too many auth failures")
                return

            host_uid = await verify_host_token(config_msg.get("id_token"))
            if not host_uid:
                _host_auth_fail_limiter.record(ip)
                logger.warning("Host Mode: Rejected unauthenticated host for session %s", session_id)
                await websocket.send_json({
                    "type": "error",
                    "code": "login_required",
                    "message": "Please sign in to host a session. If you are signed in, sign out and back in, then try again.",
                })
                await websocket.close(code=4001, reason="Login required")
                return

        user_keys = parsed["api_keys"]
        if not check_api_keys(user_keys):
            await websocket.send_json({"type": "error", "message": MISSING_KEYS_MESSAGE})
            await websocket.close(code=4003, reason="Missing API Keys")
            return

        user_context = parsed["context"]
        profile_name = parsed["profile_name"]
        stt_keywords = parsed["stt_keywords"]
        source_lang_code, target_lang_code, source_lang_name, target_lang_name, dg_lang_code = resolve_langs(config_msg)
        tts_service = resolve_tts_service(config_msg.get("tts_service"), user_keys)

        raw_speed = config_msg.get("tts_speed", 0.8)
        try:
            tts_speed = max(0.5, min(1.5, float(raw_speed)))
        except (TypeError, ValueError):
            tts_speed = 0.8

        transcript_buffer = TranslationBuffer(timeout_seconds=8.0, batch_threshold=10)
        current_speaker = 0

        send_stt_error = make_stt_error_sender(websocket)

        async def _report_stt_failure(message: str) -> None:
            nonlocal stt_error_sent
            if stt_closing or stt_error_sent:
                return
            stt_error_sent = True
            stt_dead_event.set()
            await send_stt_error(message)

        async def enqueue_segment(text: str, speaker_id: int, history: list) -> None:
            if session is not None:
                await session.processor.enqueue(text, speaker_id, history)

        async def on_transcript(self, result, **kwargs):
            nonlocal current_speaker
            if session is None or transcript_buffer is None:
                return
            alt = result.channel.alternatives[0]
            transcript = alt.transcript
            if not transcript:
                return

            speaker_id = extract_speaker_id(alt, default=current_speaker)
            if speaker_id != current_speaker and transcript_buffer.has_pending():
                content, old_speaker, history = transcript_buffer.flush(force_all=True)
                if content:
                    await enqueue_segment(content, old_speaker, history)

            current_speaker = speaker_id
            speaker_name = get_speaker_name(speaker_id, session=session)

            transcript_buffer.add_segment(transcript, speaker_id)
            buffer_content = transcript_buffer.get_buffer_content()
            if buffer_content:
                try:
                    await websocket.send_json({
                        "type": "transcript",
                        "text": buffer_content,
                        "speaker": speaker_name,
                    })
                except Exception:
                    pass

            if transcript_buffer.should_flush():
                content, spk_id, history = transcript_buffer.flush(
                    force_all=transcript_buffer.is_timed_out()
                )
                if content:
                    await enqueue_segment(content, spk_id, history)

        async def on_stt_error(*args, **kwargs):
            await _report_stt_failure(f"Speech recognition error ({providers.STT_PROVIDER}).")

        async def on_stt_close(*args, **kwargs):
            await _report_stt_failure(f"Speech recognition disconnected ({providers.STT_PROVIDER}).")

        # Serialize host connect per session_id and start STT BEFORE publishing host_ws/is_live
        connect_lock = _get_connect_lock(session_id)
        provided_host_secret = (
            config_msg.get("host_secret").strip()
            if isinstance(config_msg.get("host_secret"), str)
            else ""
        )
        async with connect_lock:
            existing = sessions.get(session_id)
            if existing is None or not _is_session_owner(existing, host_uid, provided_host_secret):
                logger.warning("Host Mode: Rejected unavailable/unowned room %s", session_id)
                await websocket.send_json({
                    "type": "error",
                    "code": "session_not_found",
                    "message": "This room code has expired or is unavailable. Please generate a new room code.",
                })
                await websocket.close(code=4004, reason="Room unavailable")
                return

            if existing.host_ws is not None:
                logger.warning("Host Mode: Rejected duplicate host tab for live room %s", session_id)
                await websocket.send_json({
                    "type": "error",
                    "code": "session_in_use",
                    "message": "You are already broadcasting to this room in another tab.",
                })
                await websocket.close(code=4009, reason="Session in use")
                return

            stt_connection = make_stt(
                user_keys,
                source_lang_code,
                diarize=True,
                interim=False,
                on_error=_report_stt_failure,
                stt_keywords=stt_keywords,
                stt_context_text=user_context,
                stt_topic=profile_name,
            )
            stt_connection.on(LiveTranscriptionEvents.Transcript, on_transcript)
            stt_connection.on(LiveTranscriptionEvents.Error, on_stt_error)
            stt_connection.on(LiveTranscriptionEvents.Close, on_stt_close)

            options = stt_options(dg_lang_code, diarize=True, interim=False)
            addons = stt_addons(stt_keywords)
            connected = await stt_connection.start(options, addons=addons)
            if not connected:
                await websocket.send_json({
                    "type": "error",
                    "message": f"Failed to connect to speech recognition ({providers.STT_PROVIDER}). Check the API key.",
                })
                return

            session = existing
            if "name" in config_msg:
                session.name = sanitize_session_name(config_msg.get("name", ""))
            session.source_lang = source_lang_code
            session.target_lang = target_lang_code
            session.source_lang_name = source_lang_name
            session.target_lang_name = target_lang_name
            session.is_live = True
            session.had_activity = True
            session.touch()

            session.host_ws = websocket
            if host_uid:
                session.owner_uid = host_uid

            session.api_keys = user_keys
            session.config = {
                "source_lang": source_lang_code,
                "target_lang": target_lang_code,
                "source_lang_name": source_lang_name,
                "target_lang_name": target_lang_name,
                "tts_service": tts_service,
                "voice_id": parsed["voice_id"],
                "translation_model": providers.TRANSLATION_MODEL,
                "tts_speed": tts_speed,
                "main_speaker_name": "Speaker",
            }
            if user_context:
                session.config["user_context"] = user_context

            # Reset speaker_map cleanly so prior voice engines never leak across reconnects
            session.speaker_map.clear()
            if parsed["speakers"]:
                session.speaker_map.update(parsed["speakers"])
            elif parsed["voice_id"]:
                session.speaker_map[0] = parsed["voice_id"]

        logger.info("Host Mode: Broadcasting room %s (%s -> %s)", session_id, source_lang_code, target_lang_code)
        await websocket.send_json({
            "type": "ready",
            "session_id": session_id,
            "name": session.name,
            "listener_count": len(session.listener_ws_set),
        })
        await notify_host_status(session)
        if session.listener_ws_set:
            await broadcast_to_listeners(session, {"type": "session_info", "session": session.to_dict()})
        await broadcast_to_listeners(session, {"type": "status", "is_live": True})

        watchdog_task = asyncio.create_task(_buffer_watchdog_loop(transcript_buffer, enqueue_segment))
        if providers.STT_PROVIDER == "deepgram":
            keepalive_task = asyncio.create_task(_deepgram_keepalive_loop(stt_connection))

        async def handle_ping() -> None:
            await websocket.send_json({
                "type": "pong",
                "listener_count": len(session.listener_ws_set) if session else 0,
            })

        await pump_audio(websocket, stt_connection, stt_dead_event, handle_ping)

    except WebSocketDisconnect:
        logger.info("Host Mode: Client disconnected from session %s", session_id)
    except Exception as e:
        logger.error("Host Mode error (%s): %s", session_id, type(e).__name__)
        try:
            await websocket.send_json({
                "type": "error",
                "message": "Something went wrong on the server. Please try again.",
            })
        except Exception:
            pass
    finally:
        # Release session ownership immediately BEFORE slow STT finish() so host can reconnect without 4009
        was_owner = session is not None and session.host_ws is websocket
        if was_owner:
            session.is_live = False
            session.host_ws = None
            session.touch()

        stt_closing = True
        for t in (watchdog_task, keepalive_task):
            if t is not None and not t.done():
                t.cancel()
        if watchdog_task or keepalive_task:
            await asyncio.gather(*(t for t in (watchdog_task, keepalive_task) if t), return_exceptions=True)

        if stt_connection is not None:
            try:
                await stt_connection.finish()
            except Exception:
                pass

        # Flush any trailing buffered text so connected listeners receive the final sentence
        if was_owner and transcript_buffer is not None and transcript_buffer.has_pending() and session.listener_ws_set:
            content, spk_id, history = transcript_buffer.flush(force_all=True)
            if content:
                await session.processor.enqueue(content, spk_id, history)

        if was_owner:
            await broadcast_to_listeners(session, {
                "type": "status",
                "is_live": False,
                "message": "The speaker has paused or ended the session.",
            })
            await discard_session_if_idle(session)

        _release_ip_ws_slot(ip)
        logger.info("Host Mode: Session %s ended", session_id)


# ============== Main ==============

if __name__ == "__main__":
    import uvicorn
    import argparse

    parser = argparse.ArgumentParser(description="Realtime Translator Server")
    parser.add_argument("--host", default="0.0.0.0", help="Host to bind to")
    parser.add_argument("--port", type=int, default=8000, help="Port to bind to")
    args = parser.parse_args()

    print("\n[ REALTIME TRANSLATOR ]")
    print("   Web-based translation server")
    print(f"\n   Open http://localhost:{args.port} in your browser")
    print("   - Host Mode: Broadcast translations to listeners")
    print("   - Personal Mode: Private translation for yourself")

    uvicorn.run(
        app,
        host=args.host,
        port=args.port,
        ws_ping_interval=30,
        ws_ping_timeout=60,
        ws_max_size=1048576,
    )
