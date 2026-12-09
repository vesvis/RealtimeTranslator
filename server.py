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
import ipaddress
import itertools
import logging
import math
import re
import secrets
import statistics
import struct
import threading
from collections import OrderedDict, defaultdict
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Coroutine, Dict, List, Optional, Set, Tuple
from dataclasses import dataclass, field, replace
from urllib.parse import quote, urlparse

from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException, Header, Request
from fastapi.responses import JSONResponse, HTMLResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from dotenv import load_dotenv

from deepgram import DeepgramClient, DeepgramClientOptions, LiveTranscriptionEvents, LiveOptions
from openai import AsyncOpenAI


# Load environment variables (server config only). Provider API keys never come from here: every key
# comes from the user's own session (strict BYOK, providers.session_key); any set are ignored (see
# provider_key_env_vars).
load_dotenv(override=True)

# ============== Logging ==============
# Before importing providers, so its import-time warnings (realtime_translator.providers) get this format.

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("realtime_translator")

# At DEBUG these libraries log what can hold a user's key or speech: the websockets handshake to Deepgram
# ("Authorization: Token ...") and a Soniox stream's first frame (its key), the OpenAI SDK's request
# options (the transcript). Whatever LOG_LEVEL says, they log WARNING and above only.
# LOG_PROVIDER_DEBUG=1 lets them follow LOG_LEVEL: unsafe (keys reach the log), for local debugging only.
PROVIDER_LIBRARY_LOGGERS = ("websockets", "httpx", "httpcore", "openai", "deepgram")
LOG_PROVIDER_DEBUG = os.getenv("LOG_PROVIDER_DEBUG", "false").strip().lower() in ("1", "true", "yes", "on")
# The Deepgram SDK 3.x builds its loggers itself, one per client, so the "deepgram" name above doesn't reach
# them (it is pinned in case a version logs by name): make_stt passes this level to each client.
DEEPGRAM_SDK_LOG_LEVEL = logging.NOTSET if LOG_PROVIDER_DEBUG else logging.WARNING
if not LOG_PROVIDER_DEBUG:
    for _name in PROVIDER_LIBRARY_LOGGERS:
        logging.getLogger(_name).setLevel(logging.WARNING)

# Provider tiers (TRANSLATOR_TIER=premium|budget) - must be imported after load_dotenv()
import providers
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
# Listener sockets in all rooms together. Sized for one small instance (Render's starter plan: 512 MB,
# half a CPU): every listener gets every audio frame, and each socket holds its own buffers and queue.
MAX_LISTENERS_TOTAL = _int_env("MAX_LISTENERS_TOTAL", 1000)
# Per-IP limits key an IPv6 client on its /64 (see _client_key): "per IP" below means per network.
# Host sockets per IP (each one can open a paid speech-recognition stream).
MAX_WS_PER_IP = _int_env("MAX_WS_PER_IP", 20)
# Listener sockets per IP, counted separately: a lecture hall or mosque often puts every phone
# behind one public IP, so this must fit a whole room.
MAX_LISTENER_WS_PER_IP = _int_env("MAX_LISTENER_WS_PER_IP", MAX_LISTENERS_PER_SESSION)
# New listener sockets per IP per minute, after a burst of as many (ListenerJoinRate). Reconnects
# don't count, so at 60 a 200-phone hall that all arrives at once is in within 3 minutes.
LISTENER_JOINS_PER_MINUTE = _int_env("LISTENER_JOINS_PER_MINUTE", 60)
# Wrong room codes allowed per IP a minute. Past LISTENER_GLOBAL_MISSES_PER_MINUTE from all clients
# together, an IP that already missed gets no more (_listener_lookup_blocked); 300 leaves room for a
# 200-phone hall that all mistype the code at once.
LISTENER_MISSES_PER_MINUTE = 10
LISTENER_GLOBAL_MISSES_PER_MINUTE = 300
# Where the client IP comes from (see _client_ip). Defaults trust no header: the socket peer is used.
TRUSTED_PROXY_HOPS = _int_env("TRUSTED_PROXY_HOPS", 0, minimum=0)
CLIENT_IP_HEADER = os.getenv("CLIENT_IP_HEADER", "").strip().lower()
LISTENER_JOIN_MEMORY_SECONDS = 2 * 3600.0
WS_CONFIG_TIMEOUT = 10.0
MAX_CONTEXT_CHARS = 8000
MAX_PROFILE_NAME_CHARS = 120
MAX_STT_KEYWORDS = 400
MAX_DEEPGRAM_KEYTERMS = 50
MAX_DEEPGRAM_KEYTERM_EST_TOKENS = 280
MAX_DEEPGRAM_KEYTERM_QUERY_CHARS = 1400
MAX_STT_TERM_CHARS = 80
MAX_SPEAKERS = 10
MAX_SESSION_NAME_CHARS = 80
SESSION_QUEUE_MAXSIZE = 20
TTS_ITEM_DEADLINE_S = 10.0
# Wall-clock limit for one translation, its one retry included (translate_text, providers._chat_once);
# past it the chunk is a transient failure. A safety net for a request that never answers, not a cutoff
# for a slow one: translations normally take about 2 s, but in a slow spell of the model (the live run of
# review fix 24: 3-9 s, six in a row over 7 s) a late translation is better than a lost one, and the
# listener's catch-up wins the delay back. Translations run one at a time, so while one waits the next
# chunks queue (SESSION_QUEUE_MAXSIZE). Voice requests set their own limit (generate_openai_audio).
TRANSLATION_TIMEOUT_S = 30.0
# A chunk whose translation failed for a transient reason is put in front of the next chunk when it
# is short (speech and words) and the next chunk starts soon after the failure; otherwise it is dropped.
CARRY_MAX_WORDS = 40
CARRY_MAX_SPEECH_S = 15.0
CARRY_MAX_AGE_S = 15.0
# A room with no host for this long ends (_cleanup_expired_sessions); with listeners still in, they are
# told the broadcast ended (end_room_without_host).
SESSION_IDLE_TTL_SECONDS = _int_env("SESSION_IDLE_TTL_SECONDS", 3600)
# A forgotten broadcast bills speech recognition for every minute the host's audio streams, speech or not
# (owner decision, review round 7 C2). After AUTO_PAUSE_SILENCE_S without recognised speech the room
# auto-pauses (speech recognition closed, audio dropped) until the host presses Resume; a broadcast ends
# MAX_BROADCAST_S after its Start, however often the host page reconnected or another tab took it over.
AUTO_PAUSE_SILENCE_S = _int_env("AUTO_PAUSE_SILENCE_S", 900)
MAX_BROADCAST_S = _int_env("MAX_BROADCAST_S", 21600)
BROADCAST_LIMITS_TICK_S = 1.0  # how often a host connection checks both
# Close code for a broadcast that ended (the cap, for the host; a room whose host is gone, for listeners).
# host-page.js and listener.js treat it as final, like HTTP 410 Gone.
BROADCAST_ENDED_CLOSE_CODE = 4410
SESSION_CODE_COOLDOWN_SECONDS = _int_env("SESSION_CODE_COOLDOWN_SECONDS", 1800)
MAX_PENDING_SESSIONS_PER_HOST = _int_env("MAX_PENDING_SESSIONS_PER_HOST", 5)
# Rooms one owner (signed-in user, or IP with login off) may hold, live or not. A room with a listener is
# never idle, so without this one account could keep MAX_SESSIONS rooms alive with one phone each. Past it
# the owner's oldest idle room goes first; the host's own flow reuses one room (resume, reconnect, takeover).
MAX_ROOMS_PER_HOST = _int_env("MAX_ROOMS_PER_HOST", 5)

ALLOWED_TTS_SERVICES = {"elevenlabs", "openai", "deepgram", "inworld"}
# OpenAI's built-in voices (text-to-speech guide and speech API reference): gpt-4o-mini-tts has all 13,
# tts-1 (the fallback model, generate_openai_audio) only these nine. Same lists in personal-engine.js.
OPENAI_TTS1_VOICE_IDS = {"alloy", "ash", "coral", "echo", "fable", "onyx", "nova", "sage", "shimmer"}
OPENAI_VOICE_IDS = OPENAI_TTS1_VOICE_IDS | {"ballad", "verse", "marin", "cedar"}

SESSION_ID_RE = re.compile(r"^\d{6}$")
ELEVENLABS_VOICE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
# Sentence splitter: ASCII terminators require whitespace/end (avoids splitting 3.14),
# skips standalone pure-digit ordinals (^[0-9]+\.$ followed by whitespace, e.g. "19. Mektup")
# and common abbreviations (Hz., Dr., Prof., vb., vs., a.s.m., a.s., r.a., s.a.v., Mr., Mrs., Ms., St.);
# CJK/Arabic/Devanagari terminators split immediately without requiring whitespace.
# Non-standalone numeric suffixes like "COVID-19. Next sentence." DO split cleanly.
_SENTENCE_END_CANDIDATE_RE = re.compile(
    r'([.!?]+["\'”’)\]]*(?=\s|$)|[。？！؟।]+["\'”’)\]]*)'
)
_NON_SPLIT_ABBREVS = frozenset({
    "hz.", "dr.", "prof.", "vb.", "vs.",
    "a.s.m.", "a.s.", "r.a.", "s.a.v.",
    "mr.", "mrs.", "ms.", "st.",
})
_LEADING_WRAP_RE = re.compile(r'^["\'“‘(\[]+')
_STANDALONE_ORDINAL_RE = re.compile(r"^[0-9]+\.$")
_NO_SPACE_SCRIPT_RE = re.compile(
    r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\u0e00-\u0e7f\u0e80-\u0eff\u1780-\u17ff\u1000-\u109f]"
)
_PUNCT_WS_RE = re.compile(r"[\s.!?。？！؟।,;:'\"()\[\]{}\-—–…]+")
_CACHE_MAX_AGE_RE = re.compile(r"max-age\s*=\s*(\d+)", re.IGNORECASE)
_FILLER_INTERJECTIONS = frozenset({"uh", "um", "er", "ah", "hm", "hmm", "mm", "ıı", "ee", "şey"})

MIN_WORDS_TO_PROCESS = 1
MIN_NO_SPACE_CHARS = 1


def _split_next_sentence(text: str) -> Optional[Tuple[str, str]]:
    """Extract the next complete sentence without splitting on standalone ordinals or abbreviations."""
    if not isinstance(text, str):
        return None
    trimmed = text.strip()
    if not trimmed:
        return None

    for m in _SENTENCE_END_CANDIDATE_RE.finditer(trimmed):
        match_str = m.group(0)
        end_idx = m.end()
        followed_by_space = end_idx < len(trimmed) and trimmed[end_idx].isspace()

        # Only single-period terminators can be ordinals or abbreviations
        if match_str.startswith(".") and not match_str.startswith(".."):
            before_end = m.start() + 1
            token_start = before_end - 1
            while token_start > 0 and not trimmed[token_start - 1].isspace():
                token_start -= 1
            raw_token = trimmed[token_start:before_end]
            clean_token = _LEADING_WRAP_RE.sub("", raw_token)
            lower_token = clean_token.lower()

            if lower_token in _NON_SPLIT_ABBREVS:
                continue
            if followed_by_space and match_str == "." and _STANDALONE_ORDINAL_RE.match(clean_token):
                continue

        sentence = trimmed[:end_idx].strip()
        remainder = trimmed[end_idx:].strip()
        if sentence:
            return sentence, remainder
    return None

# ============== Rate Limiting & Per-IP Connection Tracking ==============


class RateLimiter:
    """In-memory sliding-window rate limiter per key (per IP: see _client_key).

    Keys are kept in the order they were last hit. Past max_keys the one hit least recently is
    dropped, in O(1), however many keys a client rotates through.
    """

    def __init__(self, limit: int, window_seconds: float = 60.0, max_keys: int = 5000,
                 clock: Callable[[], float] = time.monotonic):
        self.limit = limit
        self.window = window_seconds
        self.max_keys = max_keys
        self._clock = clock
        self._hits: "OrderedDict[str, List[float]]" = OrderedDict()

    def _prune(self, key: str, now: float) -> List[float]:
        hits = self._hits.get(key)
        if not hits:
            return []
        recent = [t for t in hits if now - t < self.window]
        if recent:
            self._hits[key] = recent  # keeps the key's place in the order
        else:
            del self._hits[key]
        return recent

    def _hit(self, key: str, recent: List[float], now: float) -> None:
        recent.append(now)
        self._hits[key] = recent
        self._hits.move_to_end(key)
        while len(self._hits) > self.max_keys:
            self._hits.popitem(last=False)

    def count(self, key: str) -> int:
        """Hits in the current window."""
        return len(self._prune(key, self._clock()))

    def is_limited(self, key: str) -> bool:
        return self.count(key) >= self.limit

    def allow(self, key: str) -> bool:
        """Check and record in one step. Returns True if allowed, False if rate-limited (then nothing is
        recorded, so a limited key's list stops growing)."""
        now = self._clock()
        recent = self._prune(key, now)
        if len(recent) >= self.limit:
            return False
        self._hit(key, recent, now)
        return True


class RecentRoomJoins:
    """Per-IP memory of the room codes an IP joined recently.

    Lets a miss-limited network (shared Wi-Fi) still join or rejoin rooms that someone on it
    already joined. Bounded: max_ips IPs, max_codes_per_ip codes each (oldest dropped first),
    and entries older than ttl_seconds are swept at most once a minute.
    """

    def __init__(
        self,
        ttl_seconds: float = LISTENER_JOIN_MEMORY_SECONDS,
        max_ips: int = 5000,
        max_codes_per_ip: int = 20,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.ttl = ttl_seconds
        self.max_ips = max_ips
        self.max_codes_per_ip = max_codes_per_ip
        self._clock = clock
        self._joins: Dict[str, Dict[str, float]] = {}
        self._last_sweep = clock()

    def _sweep(self, now: float) -> None:
        for ip in list(self._joins):
            fresh = {code: t for code, t in self._joins[ip].items() if now - t < self.ttl}
            if fresh:
                self._joins[ip] = fresh
            else:
                del self._joins[ip]
        self._last_sweep = now

    def record(self, ip: str, code: str) -> None:
        now = self._clock()
        if now - self._last_sweep >= 60.0:
            self._sweep(now)
        codes = self._joins.pop(ip, {})  # re-insert so the least recently used IP is evicted first
        codes.pop(code, None)
        codes[code] = now
        while len(codes) > self.max_codes_per_ip:
            codes.pop(next(iter(codes)))
        self._joins[ip] = codes
        while len(self._joins) > self.max_ips:
            self._joins.pop(next(iter(self._joins)))

    def contains(self, ip: str, code: str) -> bool:
        joined_at = self._joins.get(ip, {}).get(code)
        return joined_at is not None and self._clock() - joined_at < self.ttl


@dataclass(slots=True)
class _JoinBudget:
    tokens: float
    updated_at: float
    peak: int  # the most listeners this IP had in rooms at once, as of peak_at
    peak_at: float


class ListenerJoinRate:
    """How fast one IP (see _client_key) may add listener sockets, without ever slowing a reconnect.

    A token bucket per IP: `per_minute` tokens, refilled at per_minute a minute. Only growth costs a
    token: a join that takes the IP's listeners in rooms above its peak, the most it had at once in the
    last memory_s seconds. Joining again up to that peak (phones back after a Wi-Fi blip, a dropped
    socket reconnecting) is free and never refused, so nothing another device on the same network does,
    joining and leaving in a loop included, can use up those phones' way back in.

    Bounded: the counts of listeners in rooms are exact and kept only while an IP has some; budgets and
    peaks are kept for at most max_keys IPs, the one seen least recently dropped first (O(1)), and a
    dropped IP starts again with a full bucket and no peak.
    """

    def __init__(self, per_minute: int, memory_s: float = LISTENER_JOIN_MEMORY_SECONDS,
                 max_keys: int = 5000, clock: Callable[[], float] = time.monotonic):
        self.capacity = float(per_minute)
        self.refill_per_s = per_minute / 60.0
        self.memory = memory_s
        self.max_keys = max_keys
        self._clock = clock
        self._in_rooms: Dict[str, int] = {}
        self._budgets: "OrderedDict[str, _JoinBudget]" = OrderedDict()

    def _budget(self, key: str, now: float) -> _JoinBudget:
        budget = self._budgets.pop(key, None)
        if budget is None:
            budget = _JoinBudget(self.capacity, now, 0, now)
        else:
            budget.tokens = min(self.capacity, budget.tokens + (now - budget.updated_at) * self.refill_per_s)
            budget.updated_at = now
            if now - budget.peak_at >= self.memory:
                budget.peak = 0
        self._budgets[key] = budget  # most recently seen last
        while len(self._budgets) > self.max_keys:
            self._budgets.popitem(last=False)
        return budget

    def admit(self, key: str) -> bool:
        """Whether this IP may add a listener to a room now. If so it is counted: call leave() when it goes."""
        now = self._clock()
        budget = self._budget(key, now)
        in_rooms = self._in_rooms.get(key, 0)
        if in_rooms >= budget.peak:  # growth
            if budget.tokens < 1:
                return False
            budget.tokens -= 1
        self._in_rooms[key] = in_rooms + 1
        budget.peak, budget.peak_at = max(budget.peak, in_rooms + 1), now
        return True

    def leave(self, key: str) -> None:
        """A listener admitted for this IP left. Its count is kept as the IP's peak for memory_s more,
        also when the IP had no join for longer than that (a long lecture), so it can come back for free."""
        in_rooms = self._in_rooms.get(key, 0)
        if in_rooms <= 0:
            return
        now = self._clock()
        budget = self._budget(key, now)
        budget.peak, budget.peak_at = max(budget.peak, in_rooms), now
        if in_rooms == 1:
            del self._in_rooms[key]
        else:
            self._in_rooms[key] = in_rooms - 1


_key_test_limiter = RateLimiter(limit=20, window_seconds=60.0)
_voices_limiter = RateLimiter(limit=30, window_seconds=60.0)
_session_info_limiter = RateLimiter(limit=60, window_seconds=60.0)
_session_create_limiter = RateLimiter(limit=20, window_seconds=60.0)
_listener_miss_limiter = RateLimiter(limit=LISTENER_MISSES_PER_MINUTE, window_seconds=60.0)
# Wrong codes from every client together, under one key: past its limit, many addresses are guessing.
_listener_global_misses = RateLimiter(limit=LISTENER_GLOBAL_MISSES_PER_MINUTE, window_seconds=60.0, max_keys=1)
_ALL_CLIENTS = "*"
_host_auth_fail_limiter = RateLimiter(limit=10, window_seconds=60.0)
_recent_listener_joins = RecentRoomJoins()
_listener_join_rate = ListenerJoinRate(per_minute=LISTENER_JOINS_PER_MINUTE)

_ws_connections_by_ip: Dict[str, int] = defaultdict(int)  # host sockets
_listener_ws_connections_by_ip: Dict[str, int] = defaultdict(int)


def _parse_ip(value: Optional[str]) -> Optional[str]:
    """Normalize one IP address (optionally "[v6]:port" or "v4:port"); None if it isn't one."""
    text = (value or "").strip()
    if text.startswith("[") and "]" in text:
        text = text[1:text.index("]")]
    elif text.count(":") == 1:
        text = text.split(":", 1)[0]
    try:
        addr = ipaddress.ip_address(text)
    except ValueError:
        return None
    mapped = getattr(addr, "ipv4_mapped", None)
    return str(mapped or addr)


def _client_ip(conn: Any) -> str:
    """The client IP. Every per-IP limit is keyed on _client_key, which groups IPv6 by /64. Never log it.

    Sources, in order (configured per deployment, see render.yaml):
    1. CLIENT_IP_HEADER (e.g. CF-Connecting-IP), when set and its last value is a valid IP. Only
       safe when the edge in front of us always overwrites that header.
    2. TRUSTED_PROXY_HOPS = N > 0: the Nth X-Forwarded-For entry from the right, i.e. the client
       address our own N proxies appended. Entries further left are written by the client and ignored.
    3. Otherwise (N = 0, header missing or too short, or a garbage value): the socket peer.
    """
    headers = getattr(conn, "headers", None)
    if headers is not None:
        if CLIENT_IP_HEADER:
            values = headers.getlist(CLIENT_IP_HEADER)
            ip = _parse_ip(values[-1]) if values else None
            if ip:
                return ip
        if TRUSTED_PROXY_HOPS > 0:
            entries = [e for v in headers.getlist("x-forwarded-for") for e in v.split(",")]
            if len(entries) >= TRUSTED_PROXY_HOPS:
                ip = _parse_ip(entries[-TRUSTED_PROXY_HOPS])
                if ip:
                    return ip
    client = getattr(conn, "client", None)
    peer = client.host if client else None
    return _parse_ip(peer) or peer or "unknown"


def _network_key(ip: str) -> str:
    """The key per-IP limits use for one client address: an IPv6 address's /64, an IPv4 address as is,
    an IPv4-mapped IPv6 address as its IPv4 address. A home, a phone or a server gets a whole /64, so
    keys per IPv6 address could be rotated at will. Anything that isn't an address is returned unchanged."""
    try:
        addr = ipaddress.ip_address(ip)
    except ValueError:
        return ip
    if addr.version == 4:
        return str(addr)
    if addr.ipv4_mapped:
        return str(addr.ipv4_mapped)
    return str(ipaddress.IPv6Network((int(addr) >> 64 << 64, 64)))


def _client_key(conn: Any) -> str:
    """The key of every per-IP limit and count: the client IP (_client_ip), an IPv6 one grouped by its
    /64 (_network_key). Never log it."""
    return _network_key(_client_ip(conn))


def _acquire_ip_ws_slot(ip: str, listener: bool = False) -> bool:
    counts = _listener_ws_connections_by_ip if listener else _ws_connections_by_ip
    if counts[ip] >= (MAX_LISTENER_WS_PER_IP if listener else MAX_WS_PER_IP):
        return False
    counts[ip] += 1
    return True


def _release_ip_ws_slot(ip: str, listener: bool = False) -> None:
    counts = _listener_ws_connections_by_ip if listener else _ws_connections_by_ip
    remaining = counts.get(ip, 0) - 1
    if remaining <= 0:
        counts.pop(ip, None)
    else:
        counts[ip] = remaining


def _listener_lookup_blocked(ip: str, session_id: str) -> bool:
    """Whether the wrong-code limits stop this IP (_client_key) from looking up session_id.

    Checked before the room lookup, so a limited guesser gains nothing from a hit.
    - A code this IP joined in the last two hours is never blocked: phones reconnecting, classmates on
      the same Wi-Fi. No number of wrong codes from any device on the network changes that.
    - Any other code is blocked once the IP had LISTENER_MISSES_PER_MINUTE wrong codes in the last
      minute, or just one while wrong codes from all clients together pass
      LISTENER_GLOBAL_MISSES_PER_MINUTE (many addresses guessing at once). An IP without a recent
      wrong code is never blocked, so valid codes keep working.
    """
    if _recent_listener_joins.contains(ip, session_id):
        return False
    allowed = 1 if _listener_global_misses.is_limited(_ALL_CLIENTS) else _listener_miss_limiter.limit
    return _listener_miss_limiter.count(ip) >= allowed


def _record_listener_miss(ip: str) -> None:
    """A lookup of a room code that doesn't exist. Neither count grows past its limit."""
    _listener_miss_limiter.allow(ip)
    _listener_global_misses.allow(_ALL_CLIENTS)


def _listener_total() -> int:
    """Listener sockets in all rooms together (MAX_LISTENERS_TOTAL)."""
    return sum(len(s.listener_ws_set) for s in sessions.values())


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


class HostEmailNotVerified(Exception):
    """A valid sign-in whose email is on HOST_ALLOWED_EMAILS but not verified (_verify_firebase_token_sync).
    Refused like any failing token, with HOST_EMAIL_NOT_VERIFIED_MESSAGE."""


HOST_EMAIL_NOT_VERIFIED_MESSAGE = (
    "Your email address is not verified, so this account can't host yet. Verify the address (or sign in "
    "with Google), then sign out and back in."
)


class HostLoginUnavailable(Exception):
    """The sign-in check couldn't run: Google's certificates were unreachable (a network error or an HTTP
    error status). Not the token's fault, so it isn't counted as a failed login. The host is asked to try
    again (login_unavailable and close 1013 on /ws/host, 503 on HTTP); host.html retries a live broadcast."""


HOST_LOGIN_UNAVAILABLE_MESSAGE = "The sign-in check is unavailable right now. Try again in a moment."


def _is_cert_fetch_failure(exc: BaseException) -> bool:
    from google.auth.exceptions import TransportError

    return isinstance(exc, TransportError)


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

    # Open hosting by default: anyone signed in may host with their own keys. Only an allowlist makes
    # the email matter, and then it must be proven: email sign-up accepts any address unverified.
    if HOST_ALLOWED_EMAILS:
        email = (claims.get("email") or "").strip().lower()
        if email not in HOST_ALLOWED_EMAILS:
            return None
        if claims.get("email_verified") is not True:
            raise HostEmailNotVerified()

    uid = claims.get("sub") or claims.get("user_id")
    return uid if isinstance(uid, str) and uid else None


async def verify_host_token(token: Any) -> Optional[str]:
    """Return the signed-in user's uid for a valid Firebase ID token, otherwise None.
    Raises HostEmailNotVerified for a listed email that isn't verified, so the host can be told why, and
    HostLoginUnavailable when Google's certificates can't be fetched (the token wasn't checked)."""
    if not _prevalidate_firebase_jwt(token):
        return None
    try:
        return await asyncio.to_thread(_verify_firebase_token_sync, token)
    except HostEmailNotVerified:
        raise
    except Exception as e:
        # Never log the token itself.
        if _is_cert_fetch_failure(e):
            logger.warning("Host login check unavailable: %s", type(e).__name__)
            raise HostLoginUnavailable() from None
        # Invalid/expired/forged token.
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

# Available OpenAI voices (male first, female at end; the first is what a new host starts with). "Lively" and
# "slower" come from one listening test (round6-live/voice-liveliness): onyx's pitch moved about 3.5 semitones,
# every other voice 6-10; "slower" voices spoke about 15% fewer words a minute. OpenAI recommends marin or cedar.
OPENAI_VOICES: List[Tuple[str, str, str]] = [
    ("onyx", "Onyx", "Male - Deep, Even"),
    ("cedar", "Cedar", "Male - Natural, Lively, OpenAI's pick"),
    ("echo", "Echo", "Male - Warm, Soft"),
    ("ash", "Ash", "Male - Clear, Slower"),
    ("verse", "Verse", "Male - Expressive, Slower"),
    ("ballad", "Ballad", "Male - Expressive, Slower"),
    ("fable", "Fable", "Male - British, Expressive"),
    ("alloy", "Alloy", "Neutral, Versatile"),
    ("marin", "Marin", "Female - Natural, Lively, OpenAI's pick"),
    ("nova", "Nova", "Female - Energetic"),
    ("shimmer", "Shimmer", "Female - Clear"),
    ("coral", "Coral", "Female - Warm, Expressive, Slower"),
    ("sage", "Sage", "Female - Calm, Slower"),
]
# tts-1 lacks four of them; on that model each speaks as a voice it has, of the same register and pace.
OPENAI_TTS1_STAND_IN: Dict[str, str] = {"cedar": "echo", "verse": "ash", "ballad": "fable", "marin": "nova"}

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
        f"**DOMAIN, STYLE & TERMINOLOGY GUIDANCE (prioritize these over generic defaults, never over rules 1-5 above):**\n{cleaned_user}"
        if cleaned_user
        else f"**STYLE & APPROACH:**\n{DEFAULT_STYLE_INSTRUCTIONS}"
    )

    return (
        f"You are an expert simultaneous interpreter translating live spoken {source_lang} into {target_lang}.\n\n"
        f"**TRANSLATION DIRECTION:** {source_lang} -> {target_lang}\n"
        f"You MUST output ONLY in {target_lang}. Ignore any conflicting language instructions.\n\n"
        f"**INPUT FORMAT:**\n"
        f"- [PREVIOUS_SOURCE]: Prior spoken {source_lang} segments (read-only context for continuity and pronoun/topic resolution).\n"
        f"- [PREVIOUS_TRANSLATION]: What you ALREADY spoke aloud in {target_lang} (read-only continuity anchor).\n"
        f"- [TARGET_BATCH]: The NEW spoken {source_lang} text to translate now.\n\n"
        f"**SPOKEN INTERPRETATION & CONTINUITY MECHANICS:**\n"
        f"1. Read the full [TARGET_BATCH] and locate its main verbs before crafting clear, eloquent {target_lang} sentences. When the batch is finished (unfinished=no), make every sentence complete; rule 5 covers unfinished batches.\n"
        f"2. Continue seamlessly from [PREVIOUS_TRANSLATION]. Never re-translate [PREVIOUS_SOURCE]; translate everything in [TARGET_BATCH] faithfully, preserving intentional emphasis or rhetorical repetition while maintaining consistent terminology and flow.\n"
        f"3. Silently remove stuttering, false starts, filler words, and speech-recognition repetitions.\n"
        f"4. Carefully infer and repair speech-to-text mishearings using both [PREVIOUS_SOURCE] and the domain glossary.\n"
        f"5. Batches are cut by time, not at sentence ends. The [TARGET_BATCH] tag says whether the batch picks up a sentence the previous batch left open (continues=yes) and whether the speaker was still mid-sentence when it was cut (unfinished=yes):\n"
        f"   - unfinished=yes: only the batch's last sentence is unfinished; every earlier sentence in the batch is complete. Of that last sentence, translate ONLY what was said, as the opening of a sentence that is still going. Never invent an ending, a verb or an unstated claim; if the main verb has not been spoken yet, leave it out (it may still turn out negative). End with a comma, never a period or trailing ellipses ('...').\n"
        f"   - continues=yes: carry on the open sentence from [PREVIOUS_TRANSLATION], starting in lowercase where {target_lang} allows, without restating what was already translated.\n\n"
        f"{style_section}\n\n"
        f"**OUTPUT FORMAT (REQUIRED FOR LIVE VOICE SYNTHESIS):**\n"
        f"- Output ONLY the translation of [TARGET_BATCH] in {target_lang} as clean, natural spoken prose (no markdown, bullets, notes, or '||' markers).\n"
        f"- Write smooth, well-connected sentences with natural punctuation (commas and periods; an unfinished=yes batch ends with a comma) suitable for fluid live speech synthesis.\n"
        f"- If [TARGET_BATCH] holds only fillers or false starts, output nothing (an empty reply).\n"
    )


# ============== Timeline Delay Constants ==============

DEFAULT_BUFFER_CEILING_S = 13.0
PROCESSING_ALLOWANCE_S = 5.0


def compute_target_delay_s(ceiling_s: float = DEFAULT_BUFFER_CEILING_S) -> float:
    """Derive target playback timeline delay D = ceiling + processing allowance."""
    return round(max(0.0, float(ceiling_s)) + PROCESSING_ALLOWANCE_S, 3)


def _compute_spoken_age_ms(spoken_at: Optional[float]) -> Optional[int]:
    """Elapsed ms since monotonic `spoken_at`, when a message is made: sent to the host, or queued for
    every listener. A listener's frame then waits in its own queue and is sent, which this age leaves
    out: under LISTENER_MAX_QUEUE_WAIT_S + LISTENER_SEND_TIMEOUT_S, as a listener whose frames wait or
    send longer is dropped (see ListenerOutbox)."""
    if spoken_at is None or not math.isfinite(spoken_at):
        return None
    return max(0, round((time.monotonic() - spoken_at) * 1000))


# ============== Session & Speaker Helpers ==============


@dataclass
class ProcessingTask:
    """Task for the per-session translation queue."""
    text: str = field(repr=False)  # what the host said: kept out of logs (see LOG_TRANSCRIPTS)
    session_id: str
    speaker_id: int
    source_span_s: float = 4.0
    ends_sentence: bool = True
    src_start_s: Optional[float] = None
    src_end_s: Optional[float] = None
    speaker_gap_s: float = 0.0
    spoken_at: Optional[float] = None
    # Holds a carried chunk in front of its own text (see TranslationProcessor._take_carry)
    merged: bool = False
    # The host connection whose speech this is (Session.host_conn_id; 0 if none)
    host_conn_id: int = 0
    # Its number in the room's listener stream, given when it is queued for delivery
    # (TranslationProcessor._next_item_seq)
    seq: Optional[int] = None


_MP3_BITRATES_V1_L3 = (0, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 0)
_MP3_BITRATES_V2_L3 = (0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160, 0)
_MP3_SR_V1 = (44100, 48000, 32000, 0)
_MP3_SR_V2 = (22050, 24000, 16000, 0)
_MP3_SR_V25 = (11025, 12000, 8000, 0)


def _estimate_mp3_duration_s(data: Optional[bytes]) -> Optional[float]:
    """Lightweight pure-Python MPEG Layer-3 frame duration parser (zero external deps)."""
    if not data or len(data) < 4:
        return None
    n = len(data)
    pos = 0
    # Skip leading ID3v2 tag if present
    if n >= 10 and data[:3] == b"ID3":
        tag_size = (
            ((data[6] & 0x7F) << 21)
            | ((data[7] & 0x7F) << 14)
            | ((data[8] & 0x7F) << 7)
            | (data[9] & 0x7F)
        )
        pos = 10 + tag_size

    total_dur = 0.0
    frames = 0
    while pos + 4 <= n:
        b0 = data[pos]
        if b0 != 0xFF or (data[pos + 1] & 0xE0) != 0xE0:
            pos += 1
            continue
        b1, b2 = data[pos + 1], data[pos + 2]
        version_id = (b1 >> 3) & 0x03
        layer = (b1 >> 1) & 0x03
        bitrate_idx = (b2 >> 4) & 0x0F
        sr_idx = (b2 >> 2) & 0x03
        padding = (b2 >> 1) & 0x01
        if version_id == 1 or layer != 1 or bitrate_idx in (0, 15) or sr_idx == 3:
            pos += 1
            continue
        if version_id == 3:  # MPEG 1 Layer III
            bitrate = _MP3_BITRATES_V1_L3[bitrate_idx] * 1000
            sr = _MP3_SR_V1[sr_idx]
            samples_per_frame = 1152
            frame_len = (144 * bitrate) // sr + padding
        else:  # MPEG 2 / 2.5 Layer III
            bitrate = _MP3_BITRATES_V2_L3[bitrate_idx] * 1000
            sr = _MP3_SR_V2[sr_idx] if version_id == 2 else _MP3_SR_V25[sr_idx]
            samples_per_frame = 576
            frame_len = (72 * bitrate) // sr + padding
        if frame_len <= 4 or pos + frame_len > n + 2:
            pos += 1
            continue
        total_dur += samples_per_frame / sr
        frames += 1
        pos += frame_len

    return total_dur if frames >= 2 else None


class ClosedLoopRateController:
    """Smoothly adapts TTS speed using actual returned audio duration vs elapsed source speech span."""

    def __init__(self, initial_speed: float = 0.95, min_speed: float = 0.88, max_speed: float = 1.08):
        self.speed = initial_speed
        self.min_speed = min_speed
        self.max_speed = max_speed
        self.cum_src_s = 0.0
        self.cum_tts_s = 0.0

    def get_speed(self, base_multiplier: float = 1.0) -> float:
        scaled = self.speed * max(0.7, min(1.3, base_multiplier))
        return round(max(self.min_speed, min(self.max_speed, scaled)), 2)

    def observe(self, source_span_s: float, actual_tts_dur_s: Optional[float]) -> None:
        if not actual_tts_dur_s or actual_tts_dur_s <= 0.2:
            return
        decay = 0.72
        clamped_src = min(14.0, max(1.5, source_span_s))
        # Account for ~0.35s typical MP3 padding trimmed on the client
        effective_tts = max(0.4, actual_tts_dur_s - 0.30)
        self.cum_src_s = self.cum_src_s * decay + clamped_src
        self.cum_tts_s = self.cum_tts_s * decay + effective_tts
        if self.cum_src_s > 0:
            ratio = self.cum_tts_s / self.cum_src_s
            target_speed = max(self.min_speed, min(self.max_speed, self.speed * ratio))
            self.speed = max(self.min_speed, min(self.max_speed, 0.55 * self.speed + 0.45 * target_speed))


def has_minimum_content(text: str) -> bool:
    """Allow meaningful 1-2 word sentences while rejecting empty, punctuation-only, or lone fillers."""
    cleaned = (text or "").strip()
    if not cleaned:
        return False
    content_chars = _PUNCT_WS_RE.sub("", cleaned)
    if not content_chars:
        return False
    if _NO_SPACE_SCRIPT_RE.search(cleaned):
        return len(content_chars) >= MIN_NO_SPACE_CHARS
    tokens = [_PUNCT_WS_RE.sub("", tok).lower() for tok in cleaned.split()]
    tokens = [t for t in tokens if t]
    if not tokens:
        return False
    if len(tokens) == 1 and tokens[0] in _FILLER_INTERJECTIONS:
        return False
    return True


_REPEATED_CHAR_RE = re.compile(r"(.)\1+")
# The fillers with each run of one letter cut to one, so "eee", "ııı" and "hmmm" are fillers too.
_FILLER_SOUNDS = frozenset(_REPEATED_CHAR_RE.sub(r"\1", f) for f in _FILLER_INTERJECTIONS)


def is_recognised_speech(text: str) -> bool:
    """A final transcript that counts as speech for the auto-pause (AUTO_PAUSE_SILENCE_S): content beyond
    punctuation and fillers. Unlike has_minimum_content (the buffer's rule, kept in parity with JS), a
    run of fillers ("ıı ee", "eee") doesn't count either: a noisy hall must not keep a forgotten broadcast going."""
    if not has_minimum_content(text):
        return False
    if _NO_SPACE_SCRIPT_RE.search(text):
        return True
    tokens = (_REPEATED_CHAR_RE.sub(r"\1", _PUNCT_WS_RE.sub("", tok).lower()) for tok in text.split())
    return any(t and t not in _FILLER_SOUNDS for t in tokens)


def _effective_word_units(text: str) -> int:
    """Estimate word-equivalent units for batching (handles CJK/no-space scripts)."""
    cleaned = (text or "").strip()
    if not cleaned:
        return 0
    if _NO_SPACE_SCRIPT_RE.search(cleaned):
        content_chars = _PUNCT_WS_RE.sub("", cleaned)
        return max(1, (len(content_chars) + 1) // 2)
    return len(cleaned.split())


def _split_tts_sentences(translation: str, min_words: int = 7) -> List[str]:
    """Split a multi-sentence translation for concurrent TTS only when >= 2 substantial parts result."""
    cleaned = (translation or "").strip()
    if not cleaned:
        return []

    raw_parts: List[str] = []
    remaining = cleaned
    while remaining:
        split = _split_next_sentence(remaining)
        if split is None:
            if remaining:
                raw_parts.append(remaining)
            break
        sent, remaining = split
        raw_parts.append(sent)

    if len(raw_parts) < 2:
        return [cleaned]

    merged: List[str] = []
    buf = ""
    for part in raw_parts:
        buf = f"{buf} {part}".strip() if buf else part
        if _effective_word_units(buf) >= min_words:
            merged.append(buf)
            buf = ""

    if buf:
        if _effective_word_units(buf) >= min_words or not merged:
            merged.append(buf)
        else:
            merged[-1] = f"{merged[-1]} {buf}".strip()

    if len(merged) < 2:
        return [cleaned]
    return merged


# Fixed texts for a stage ("translation" or "voice") that stopped for a reason retrying won't fix.
# Built only from our own labels (see providers.ProviderFailure), never from a provider's response.
# One neutral text for every kind (quota, auth, model): only the host can fix it, and the host gets
# the details (_host_fault_message).
LISTENER_FAULT_MESSAGES = {
    "translation": "Translation has stopped — the speaker has been told",
    "voice": "Voice unavailable — captions continue",
}
# Host warning for one chunk whose translation failed for a reason that may pass (network, timeout, rate
# limit, a 400): the lane goes on (the chunk may be carried into the next one). personal-engine.js has the same.
TRANSIENT_TRANSLATION_WARNING = "A segment could not be translated; translation continues with the next one."


def _host_fault_message(stage: str, failure: providers.ProviderFailure) -> str:
    who = failure.provider
    # The model we asked for (our own setting), named so the host knows what the account is missing
    model = f"the {'translation' if stage == 'translation' else 'voice'} model" + (f" {failure.model}" if failure.model else "")
    if stage == "translation":
        if failure.kind == "quota":
            return (
                f"Translation has stopped: the {who} account has run out of credit. Add credit in your "
                f"{who} billing settings; translation resumes on its own once it works again."
            )
        if failure.kind == "model":
            return (
                f"Translation has stopped: this {who} account can't use {model}. Use an {who} API key "
                "from an account that has access to it, then start the broadcast again."
            )
        return (
            f"Translation has stopped: {who} did not accept the API key. "
            "Check the key in Settings, then start the broadcast again."
        )
    if failure.kind == "quota":
        return f"Voice has stopped: the {who} account has run out of credit. Listeners still get captions."
    if failure.kind == "model":
        return f"Voice has stopped: this {who} account can't use {model}. Listeners still get captions."
    return f"Voice has stopped: {who} did not accept the API key. Listeners still get captions; check the key in Settings."


def voice_model_fallback_message(primary: str, fallback: str) -> str:
    """Host warning (once per room) when the OpenAI voice runs on its fallback model; personal-engine.js
    shows the same text."""
    return f"This OpenAI account can't use the voice model {primary}; the voice continues with {fallback}."


def _service_status(stage: str, message: Optional[str]) -> dict:
    """Host/listener message for a stage going down (with a message) or working again (None)."""
    payload: Dict[str, Any] = {"type": "service_status", "stage": stage, "ok": message is None}
    if message is not None:
        payload["message"] = message
    return payload


class TranslationProcessor:
    """Per-session pipelined processor: sequential translation + concurrent TTS with FIFO delivery."""

    def __init__(self, session_obj: "Session", tts_deadline_s: float = TTS_ITEM_DEADLINE_S):
        self.queue: asyncio.Queue = asyncio.Queue(maxsize=SESSION_QUEUE_MAXSIZE)
        self._delivery_queue: asyncio.Queue = asyncio.Queue(maxsize=SESSION_QUEUE_MAXSIZE)
        self.is_running = False
        self.session = session_obj
        try:
            parsed_deadline = float(tts_deadline_s)
        except (TypeError, ValueError):
            parsed_deadline = TTS_ITEM_DEADLINE_S
        self.tts_deadline_s = (
            max(0.0, parsed_deadline) if math.isfinite(parsed_deadline) else TTS_ITEM_DEADLINE_S
        )
        self._worker_task: Optional[asyncio.Task] = None
        self._delivery_task: Optional[asyncio.Task] = None
        self._in_flight_tts: Set[asyncio.Task] = set()
        # Stages that stopped for a reason retrying won't fix: stage -> host message. Each is reported
        # once when it starts and once when the stage works again.
        self._faults: Dict[str, str] = {}
        # The last chunk whose translation failed for a transient reason (see _take_carry).
        self._carry: Optional[ProcessingTask] = None
        self._carry_failed_at = 0.0
        # What this lane translated, for the next request: the source texts ([PREVIOUS_SOURCE], newest
        # last; kept across a host reconnect in the same languages, see forget_context) and the speaker
        # whose sentence the last one left open (continues=yes for that speaker's next chunk; None after a
        # finished sentence, a drop or a host (re)connect).
        # Chunks never translated (carried, dropped, fillers, empty replies) are in neither.
        self._sources: List[str] = []
        self._open_speaker: Optional[int] = None
        # The full queue dropped a chunk that was due after the one being translated (see enqueue)
        self._queue_dropped = False
        # The room's listener stream numbers (see _next_item_seq): the last number used, and the host
        # connection of the last item.
        self._item_seq = 0
        self._item_seq_conn: Optional[int] = None

    def start(self) -> None:
        if not self.is_running:
            self.is_running = True
            self._worker_task = asyncio.create_task(self._worker())
            self._delivery_task = asyncio.create_task(self._delivery_worker())
            logger.info("Translation processor started for session %s", self.session.id)

    def stop(self) -> None:
        self.is_running = False
        for attr in ("_worker_task", "_delivery_task"):
            task = getattr(self, attr)
            setattr(self, attr, None)
            if task is not None and not task.done():
                task.cancel()
        for tts_t in list(self._in_flight_tts):
            if not tts_t.done():
                tts_t.cancel()
        self._in_flight_tts.clear()
        logger.info("Translation processor stopped for session %s", self.session.id)

    async def enqueue(
        self,
        text: str,
        speaker_id: int = 0,
        source_span_s: float = 4.0,
        ends_sentence: bool = True,
        src_start_s: Optional[float] = None,
        src_end_s: Optional[float] = None,
        speaker_gap_s: float = 0.0,
        spoken_at: Optional[float] = None,
        host_conn_id: int = 0,
    ) -> None:
        if not self.is_running:
            return
        task = ProcessingTask(
            text=text,
            session_id=self.session.id,
            speaker_id=speaker_id,
            source_span_s=source_span_s,
            ends_sentence=ends_sentence,
            src_start_s=src_start_s,
            src_end_s=src_end_s,
            speaker_gap_s=speaker_gap_s,
            spoken_at=spoken_at,
            host_conn_id=host_conn_id,
        )
        if self.queue.full():
            try:
                self.queue.get_nowait()
                self.queue.task_done()
                self._queue_dropped = True
                logger.warning("Session %s queue full; dropped oldest segment", self.session.id)
            except asyncio.QueueEmpty:
                pass
        try:
            self.queue.put_nowait(task)
        except asyncio.QueueFull:
            logger.warning("Session %s queue full; dropped incoming segment", self.session.id)

    async def _worker(self) -> None:
        """Translation lane: runs translations sequentially for [PREVIOUS_TRANSLATION] continuity
        and dispatches TTS concurrently so the next translation starts immediately."""
        try:
            while self.is_running:
                task = await self.queue.get()
                try:
                    await self._process_task(task)
                except asyncio.CancelledError:
                    raise
                except Exception as e:
                    logger.error("Worker error (%s): %s", self.session.id, type(e).__name__)
                    self._skip_item_seq()
                finally:
                    self.queue.task_done()
        except asyncio.CancelledError:
            pass

    async def _delivery_worker(self) -> None:
        """Delivery lane: awaits concurrent TTS tasks in strict FIFO order with per-item creation deadlines."""
        while self.is_running:
            item = await self._delivery_queue.get()
            tts_task: Optional[asyncio.Task] = None
            try:
                task, translation, speaker_name, tts_task, deadline = item
                audio_data: Optional[bytes] = None
                voice_failure: Optional[providers.ProviderFailure] = None
                if tts_task.done():
                    try:
                        audio_data = tts_task.result()
                    except asyncio.CancelledError:
                        if not self.is_running:
                            raise
                        audio_data = None
                    except Exception as e:
                        logger.warning(
                            "TTS task failed (%s): %s; delivering captions only",
                            self.session.id,
                            type(e).__name__,
                        )
                        audio_data = None
                        if isinstance(e, providers.ProviderFailure):
                            voice_failure = e
                else:
                    remaining = max(0.0, deadline - time.monotonic())
                    try:
                        audio_data = await asyncio.wait_for(tts_task, timeout=remaining)
                    except asyncio.TimeoutError:
                        if not tts_task.done():
                            tts_task.cancel()
                        try:
                            await tts_task
                        except asyncio.CancelledError:
                            current = asyncio.current_task()
                            if not self.is_running or (
                                current is not None and getattr(current, "cancelling", lambda: 0)() > 0
                            ):
                                raise
                        except Exception:
                            pass
                        logger.warning(
                            "TTS timed out past %.1fs deadline; delivering captions only (session=%s)",
                            self.tts_deadline_s,
                            self.session.id,
                        )
                        audio_data = None
                    except asyncio.CancelledError:
                        if not tts_task.done():
                            tts_task.cancel()
                        current = asyncio.current_task()
                        is_outer_cancel = (
                            not self.is_running
                            or current is None
                            or not hasattr(current, "cancelling")
                            or current.cancelling() > 0
                        )
                        if is_outer_cancel:
                            raise
                        audio_data = None
                    except Exception as e:
                        logger.warning(
                            "TTS task failed (%s): %s; delivering captions only",
                            self.session.id,
                            type(e).__name__,
                        )
                        audio_data = None
                        if isinstance(e, providers.ProviderFailure):
                            voice_failure = e
                await self._deliver_audio(task, translation, speaker_name, audio_data, voice_failure)
            except asyncio.CancelledError:
                if tts_task is not None and not tts_task.done():
                    tts_task.cancel()
                raise
            except Exception as e:
                logger.error("Delivery worker error (%s): %s", self.session.id, type(e).__name__)
            finally:
                self._delivery_queue.task_done()

    async def _send_host(self, payload: dict) -> None:
        host_ws = self.session.host_ws
        if host_ws is not None:
            try:
                await host_ws.send_json(payload)
            except Exception:
                pass

    async def _notify_warning(self, message: str) -> None:
        await self._send_host({"type": "warning", "message": message})

    def reset_faults(self) -> None:
        """Forget failure state when a host (re)connects, which may bring new keys. A stage that is
        still down is reported again on its next failure. The new connection's speech never continues
        an earlier sentence; the context ([PREVIOUS_SOURCE], [PREVIOUS_TRANSLATION]) stays unless the
        languages changed (forget_context)."""
        self._faults.clear()
        self._carry = None
        self._open_speaker = None

    def forget_context(self) -> None:
        """Drop the earlier sources and translations: a host reconnect changed the languages."""
        self._sources = []
        self.session.translation_context.clear()

    def fault_notices(self) -> List[dict]:
        """Listener notices for the stages that are down now, for a listener joining mid-outage."""
        return [_service_status(stage, LISTENER_FAULT_MESSAGES[stage]) for stage in self._faults]

    async def resend_faults(self) -> None:
        """Send the stages that are down now again, after the room's "live" status message (which
        clears listeners' notices). Covers a fault an older task reported during the host connect."""
        for stage, message in list(self._faults.items()):
            await self._send_host(_service_status(stage, message))
            await broadcast_to_listeners(self.session, _service_status(stage, LISTENER_FAULT_MESSAGES[stage]))

    async def _report_fault(self, stage: str, failure: providers.ProviderFailure) -> None:
        """Tell the host (sticky error) and listeners (status) once that a stage stopped."""
        if stage in self._faults:
            return
        self._faults[stage] = _host_fault_message(stage, failure)
        logger.warning("Session %s: %s stopped (%s %s failure%s)", self.session.id, stage, failure.provider,
                       failure.kind, f", model {failure.model}" if failure.kind == "model" and failure.model else "")
        await self._send_host(_service_status(stage, self._faults[stage]))
        await broadcast_to_listeners(self.session, _service_status(stage, LISTENER_FAULT_MESSAGES[stage]))

    async def _report_recovered(self, stage: str) -> None:
        if self._faults.pop(stage, None) is None:
            return
        logger.info("Session %s: %s works again", self.session.id, stage)
        await self._send_host(_service_status(stage, None))
        await broadcast_to_listeners(self.session, _service_status(stage, None))

    def _next_item_seq(self, task: ProcessingTask) -> int:
        """The number of the next item sent to listeners (audio or captions-only): per room, increasing,
        kept across host reconnects and takeovers (this processor lives as long as the room). Items get
        them in delivery order. The listener's player plays an item right after the one before it,
        without waiting for its slot, only when that one left its sentence open and this item's number
        is the next one (audio-utils.js); so a number is skipped wherever listeners miss speech: a chunk
        sent to nobody (_skip_item_seq), an item dropped from the delivery queue (its number is never
        sent), and the first item of another host connection (speech is lost while the host reconnects,
        and it never continues the old connection's sentence)."""
        if self._item_seq_conn is not None and task.host_conn_id != self._item_seq_conn:
            self._item_seq += 1
        self._item_seq_conn = task.host_conn_id
        self._item_seq += 1
        return self._item_seq

    def _skip_item_seq(self) -> None:
        """A chunk listeners will never get: dropped untranslated, a lone filler, an answer with nothing to
        say, or no listener connected. It may have ended the sentence the last item left open, so the
        next item's number skips one: the player then waits for that item's slot instead of playing it
        as the continuation (a new sentence would start early; a real continuation pauses where the
        speaker hesitated)."""
        self._item_seq += 1

    def break_continuity(self) -> None:
        """Speech starts again after a gap no listener heard (the host resumed an auto-paused room): the
        next chunk never continues the sentence the last one left open, and its listener item never plays
        as that item's continuation (it waits for its own slot)."""
        self._open_speaker = None
        self._skip_item_seq()

    def _drop_untranslated(self, task: ProcessingTask, reason: str) -> None:
        # Nobody heard this chunk, so the next one can't continue a sentence across it.
        self._open_speaker = None
        self._skip_item_seq()
        logger.info(
            "Session %s: dropped an untranslated chunk (%d words, %.1f s): %s",
            self.session.id, _effective_word_units(task.text), task.source_span_s, reason,
        )

    def _keep_carry(self, task: ProcessingTask) -> None:
        """Remember a chunk whose translation failed transiently, if it is short enough to carry."""
        if _effective_word_units(task.text) > CARRY_MAX_WORDS or task.source_span_s > CARRY_MAX_SPEECH_S:
            self._drop_untranslated(task, "too long to carry")
            return
        self._carry = task
        self._carry_failed_at = time.monotonic()

    def _take_carry(self, task: ProcessingTask) -> ProcessingTask:
        """Put the recently failed chunk in front of this one, keeping its earlier spoken_at. After
        several failures in a row the carry already holds all of them, in order. None of it was
        translated, so none of it is in [PREVIOUS_SOURCE]: it is translated once, in [TARGET_BATCH], and
        continues still comes from the chunk before the first failure."""
        carry, self._carry = self._carry, None
        if carry is None:
            return task
        if time.monotonic() - self._carry_failed_at > CARRY_MAX_AGE_S:
            self._drop_untranslated(carry, "the next chunk came too late")
            return task
        if carry.speaker_id != task.speaker_id:
            self._drop_untranslated(carry, "the next chunk is another speaker")
            return task
        return replace(
            task,
            text=f"{carry.text} {task.text}".strip(),
            source_span_s=carry.source_span_s + task.source_span_s,
            src_start_s=carry.src_start_s if carry.src_start_s is not None else task.src_start_s,
            speaker_gap_s=carry.speaker_gap_s,
            spoken_at=carry.spoken_at if carry.spoken_at is not None else task.spoken_at,
            merged=True,
        )

    async def _process_task(self, task: ProcessingTask) -> None:
        session = self.session
        if not session:
            return
        if self._queue_dropped:  # a chunk between the last one and this one was never translated
            self._queue_dropped = False
            self._open_speaker = None
            self._skip_item_seq()
        task = self._take_carry(task)
        text = task.text
        speaker_id = task.speaker_id

        if not has_minimum_content(text):
            self._skip_item_seq()
            return

        speaker_name = get_speaker_name(speaker_id, session=session)
        if LOG_TRANSCRIPTS:
            logger.info("[%s/%s] SRC: %s", session.id, speaker_name, text)

        # Capture previous translation before updating context (for ElevenLabs prosody stitching)
        prev_translation = session.translation_context[-1][1] if session.translation_context else None

        try:
            # After _take_carry: a merged task's text and ends_sentence. The context is what this lane
            # translated; continues only if that left this speaker's sentence open (see _sources).
            translation = await translate_text(
                text, session, history=list(self._sources), ends_sentence=task.ends_sentence,
                continues=self._open_speaker == speaker_id,
            )
        except providers.ProviderFailure as failure:
            self._drop_untranslated(task, "translation stopped")
            await self._report_fault("translation", failure)
            return
        if translation is None:
            self._keep_carry(task)
            await self._notify_warning(TRANSIENT_TRANSLATION_WARNING)
            return
        await self._report_recovered("translation")
        if not translation:
            # The answer had nothing to say (a batch of fillers only, see translate_text). Not a failure,
            # and not a translated chunk: like a lone filler, it leaves the continuity as it was.
            logger.info("Session %s: nothing to translate in a %d-word chunk", session.id, _effective_word_units(text))
            self._skip_item_seq()
            return
        self._sources = (self._sources + [text])[-6:]  # the buffer's history kept 6; the payload uses 5
        # A replaced connection's last chunk, translated after the new one connected (reset_faults),
        # leaves no sentence open: the new connection's speech never continues it.
        current = task.host_conn_id == session.host_conn_id
        self._open_speaker = None if task.ends_sentence or not current else speaker_id

        if LOG_TRANSCRIPTS:
            logger.info("[%s/%s] TGT: %s", session.id, speaker_name, translation)

        # Host Mode: send finalized translation (including original source) to the host UI immediately
        host_ws = session.host_ws
        if host_ws is not None:
            try:
                await host_ws.send_json({
                    "type": "translation",
                    "text": translation,
                    "original": text,
                    "speaker": speaker_name,
                    "spoken_age_ms": _compute_spoken_age_ms(task.spoken_at),
                })
            except Exception:
                pass

        # Skip TTS when no listeners are connected
        if not session.listener_ws_set:
            self._skip_item_seq()
            return

        # Launch concurrent per-sentence TTS when chunk contains >= 2 substantial sentences
        tts_parts = _split_tts_sentences(translation, min_words=7)
        pending_items: List[Tuple[ProcessingTask, str, str, asyncio.Task, float]] = []

        if len(tts_parts) >= 2:
            weights = [max(1, _effective_word_units(p)) for p in tts_parts]
            total_w = sum(weights)
            cum_w = 0
            running_prev = prev_translation
            for idx, sub_text in enumerate(tts_parts):
                is_first = idx == 0
                is_last = idx == len(tts_parts) - 1
                w = weights[idx]
                frac_start = cum_w / total_w
                cum_w += w
                frac_end = cum_w / total_w
                share = w / total_w

                if task.src_start_s is not None and task.src_end_s is not None:
                    span_total = max(0.0, task.src_end_s - task.src_start_s)
                    sub_start = round(task.src_start_s + span_total * frac_start, 3)
                    sub_end = round(task.src_start_s + span_total * frac_end, 3)
                else:
                    span_total = max(0.0, task.source_span_s)
                    sub_start = task.src_start_s if is_first else None
                    sub_end = task.src_end_s if is_last else None

                sub_spoken_at = (
                    round(task.spoken_at + span_total * frac_start, 6)
                    if task.spoken_at is not None
                    else None
                )
                sub_ends = task.ends_sentence if is_last else True
                # A copy of the chunk with this part's text and timing: the rest (session, speaker,
                # merged, host_conn_id) is the chunk's own.
                sub_task = replace(
                    task,
                    text=task.text if is_first else "",
                    source_span_s=max(0.5, task.source_span_s * share),
                    ends_sentence=sub_ends,
                    src_start_s=sub_start,
                    src_end_s=sub_end,
                    speaker_gap_s=task.speaker_gap_s if is_first else 0.0,
                    spoken_at=sub_spoken_at,
                    seq=self._next_item_seq(task),
                )
                sub_tts = asyncio.create_task(
                    generate_speech(
                        sub_text,
                        session,
                        speaker_id,
                        previous_text=running_prev,
                        ends_sentence=sub_ends,
                    )
                )
                sub_deadline = time.monotonic() + self.tts_deadline_s
                running_prev = sub_text
                self._in_flight_tts.add(sub_tts)
                sub_tts.add_done_callback(self._in_flight_tts.discard)
                pending_items.append((sub_task, sub_text, speaker_name, sub_tts, sub_deadline))
        else:
            task = replace(task, seq=self._next_item_seq(task))
            tts_task = asyncio.create_task(
                generate_speech(
                    translation,
                    session,
                    speaker_id,
                    previous_text=prev_translation,
                    ends_sentence=task.ends_sentence,
                )
            )
            tts_deadline = time.monotonic() + self.tts_deadline_s
            self._in_flight_tts.add(tts_task)
            tts_task.add_done_callback(self._in_flight_tts.discard)
            pending_items.append((task, translation, speaker_name, tts_task, tts_deadline))

        for item in pending_items:
            if self._delivery_queue.full():
                try:
                    old_item = self._delivery_queue.get_nowait()
                    if old_item and len(old_item) >= 4 and not old_item[3].done():
                        old_item[3].cancel()
                    self._delivery_queue.task_done()
                    logger.warning("Session %s delivery queue full; dropped oldest audio segment", session.id)
                except asyncio.QueueEmpty:
                    pass
            await self._delivery_queue.put(item)

    async def _deliver_audio(
        self,
        task: ProcessingTask,
        translation: str,
        speaker_name: str,
        audio_data: Optional[bytes],
        voice_failure: Optional[providers.ProviderFailure] = None,
    ) -> None:
        session = self.session
        if not session:
            return

        if audio_data is None:
            if voice_failure is not None:
                await self._report_fault("voice", voice_failure)
            else:
                await self._notify_warning("Voice synthesis unavailable for a segment; captions were still delivered.")
        else:
            await self._report_recovered("voice")
            # Not a merged (carried) chunk: its span is two chunks' speech, which observe() clamps at
            # 14 s while the voice covers all of it, so it would read as a slow voice and speed it up.
            if not task.merged:
                session.rate_controller.observe(task.source_span_s, _estimate_mp3_duration_s(audio_data))

        await broadcast_audio_to_listeners(
            session,
            {
                "text": translation,
                "original": task.text,
                "speaker_id": task.speaker_id,
                "speaker_name": speaker_name,
                "ends_sentence": task.ends_sentence,
                "src_start_s": task.src_start_s,
                "src_end_s": task.src_end_s,
                "speaker_gap_s": task.speaker_gap_s,
                "seq": task.seq,
            },
            audio_data,
            spoken_at=task.spoken_at,
        )


# Listener lag (review round 7 T0): while its audio plays, each listener page reports about every 30 s
# how far behind the speech its player is: {"type": "lag", "behind_s": how far past its slot the item
# now playing started, "queued_s": audio still queued, "dropped": clips its queue has dropped}. The
# server logs each room's median and maximum about once a minute, and the room's maximum on its usage
# line. Counts and seconds only.
LAG_REPORT_MAX_CHARS = 200        # a longer message is ignored unread
LAG_REPORT_MIN_INTERVAL_S = 10.0  # per socket: a message sooner than this after the last one is ignored unread
LAG_REPORT_MAX_S = 3600.0         # behind_s or queued_s outside 0..this: malformed
LAG_REPORT_MAX_DROPPED = 1_000_000
LAG_LOG_INTERVAL_S = 60.0
_listener_lag_ids = itertools.count(1)  # a key per listener connection (never the socket: no reference kept)


@dataclass(frozen=True)
class LagReport:
    behind_s: float
    queued_s: float
    dropped: int


def parse_lag_report(text: Any) -> Optional[LagReport]:
    """A listener's lag report, or None for anything else: too long, not JSON, not a "lag" object, or a
    value that isn't a finite number of seconds in 0..LAG_REPORT_MAX_S (dropped: a count, default 0)."""
    if not isinstance(text, str) or len(text) > LAG_REPORT_MAX_CHARS:
        return None
    try:
        data = json.loads(text)
    except ValueError:
        return None
    if not isinstance(data, dict) or data.get("type") != "lag":
        return None

    def seconds(value: Any) -> Optional[float]:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return None
        if not (0 <= value <= LAG_REPORT_MAX_S):  # also False for NaN
            return None
        return float(value)

    behind_s, queued_s = seconds(data.get("behind_s")), seconds(data.get("queued_s"))
    dropped = data.get("dropped", 0)
    if behind_s is None or queued_s is None:
        return None
    if isinstance(dropped, bool) or not isinstance(dropped, int) or not (0 <= dropped <= LAG_REPORT_MAX_DROPPED):
        return None
    return LagReport(behind_s, queued_s, dropped)


class ListenerLagLog:
    """A room's lag reports: each listener's latest one since the room's last lag line, and the largest
    behind_s reported (over the room's life, and since its last usage line)."""

    def __init__(self) -> None:
        self.latest: Dict[int, Tuple[float, LagReport]] = {}  # listener -> (when, its latest report)
        self.line_at: Optional[float] = None  # when the last lag line was logged (or the first report came)
        self.max_behind_s: Optional[float] = None
        self.max_behind_since_usage_s: Optional[float] = None

    def add(self, listener: int, report: LagReport, now: float) -> Optional[List[LagReport]]:
        """Records a report. Returns the reports for a lag line when one is due: LAG_LOG_INTERVAL_S after
        the last line (the first, after the first report), each listener's latest report from that
        interval (an older one, from before a quiet spell, is left out)."""
        self.latest[listener] = (now, report)
        behind_s = report.behind_s
        self.max_behind_s = behind_s if self.max_behind_s is None else max(self.max_behind_s, behind_s)
        self.max_behind_since_usage_s = (behind_s if self.max_behind_since_usage_s is None
                                         else max(self.max_behind_since_usage_s, behind_s))
        if self.line_at is None:
            self.line_at = now
            return None
        if now - self.line_at < LAG_LOG_INTERVAL_S:
            return None
        fresh = [r for at, r in self.latest.values() if now - at <= LAG_LOG_INTERVAL_S]
        self.latest.clear()
        self.line_at = now
        return fresh


def record_listener_lag(session: "Session", listener: int, report: LagReport, now: float) -> None:
    """Adds a listener's lag report to its room; logs the room's lag line when one is due. lag_s is the
    room's target delay D plus behind_s: about how far behind the speech the listener hears."""
    reports = session.listener_lag.add(listener, report, now)
    if not reports:
        return
    target_delay_s = session.to_dict()["target_delay_s"]
    behind = [r.behind_s for r in reports]
    queued = [r.queued_s for r in reports]
    logger.info(
        "Listener lag for room %s: listeners=%d lag_s median=%.1f max=%.1f behind_slot_s median=%.1f max=%.1f "
        "queued_s median=%.1f max=%.1f dropped=%d",
        session.id, len(reports), target_delay_s + statistics.median(behind), target_delay_s + max(behind),
        statistics.median(behind), max(behind), statistics.median(queued), max(queued),
        sum(r.dropped for r in reports),
    )


@dataclass
class Session:
    """Represents a translation session."""
    id: str
    name: str = ""
    source_lang: str = "tr"
    target_lang: str = "en"
    source_lang_name: str = "Turkish"
    target_lang_name: str = "English"
    is_live: bool = False
    created_at: datetime = field(default_factory=datetime.now)
    listener_ws_set: Set[WebSocket] = field(default_factory=set)
    # Per-listener outbound queues, created on a listener's first broadcast (see ListenerOutbox)
    listener_outboxes: Dict[WebSocket, "ListenerOutbox"] = field(default_factory=dict, repr=False)
    # A listener count update for the host is due / being sent (see _schedule_host_status)
    host_status_due: bool = field(default=False, repr=False)
    host_status_task: Optional[asyncio.Task] = field(default=None, repr=False)
    speaker_map: Dict[int, str] = field(default_factory=dict)

    # repr=False on every field that holds the user's keys, their context/profile text, what was said,
    # or who owns the room: repr(session) and str(session) can end up in a log or a traceback.

    # Session-specific API keys (strict BYOK) and config (with the host's context text)
    api_keys: Dict[str, str] = field(default_factory=dict, repr=False)
    config: Dict[str, Any] = field(default_factory=dict, repr=False)

    # Context buffer & adaptive pacing (per session)
    translation_context: list = field(default_factory=list, repr=False)
    context_buffer_size: int = 6
    rate_controller: ClosedLoopRateController = field(default_factory=ClosedLoopRateController)
    # The OpenAI voice runs on its fallback model (set, logged and told to the host once; see
    # generate_openai_audio)
    openai_tts_fallback: bool = False
    # Translation token totals for the room, logged once when it ends (see log_session_usage)
    token_usage: providers.TokenUsage = field(default_factory=providers.TokenUsage, repr=False)
    # Voice clips made per model, for the same log line
    voice_models: Dict[str, int] = field(default_factory=dict, repr=False)
    usage_logged: bool = field(default=False, repr=False)
    # Both as of the room's last usage line, for the next one's counts (see log_usage_since_last_line)
    usage_mark: providers.TokenUsage = field(default_factory=providers.TokenUsage, repr=False)
    voice_models_mark: Dict[str, int] = field(default_factory=dict, repr=False)
    # The listeners' lag reports (see record_listener_lag)
    listener_lag: ListenerLagLog = field(default_factory=ListenerLagLog, repr=False)

    # Ownership, reservation lifecycle & concurrency
    host_ws: Optional[WebSocket] = None
    # Arrival number of the newest host connection that owned the room (see host_broadcast_ws)
    host_conn_id: int = 0
    owner_uid: Optional[str] = field(default=None, repr=False)
    owner_ip: Optional[str] = field(default=None, repr=False)
    host_secret: str = field(default_factory=lambda: secrets.token_urlsafe(24), repr=False)
    reserved_until: float = field(default_factory=lambda: time.monotonic() + SESSION_IDLE_TTL_SECONDS)
    had_activity: bool = False

    # The broadcast's limits (see host_broadcast_ws), on _broadcast_now's clock. A Start begins a broadcast;
    # the host page's automatic reconnects and a takeover continue it (its cap, its pause).
    broadcast_started_at: Optional[float] = None
    last_speech_at: float = 0.0  # the last final transcript with recognised speech (or the Start, a Resume)
    auto_paused: bool = False    # no speech for AUTO_PAUSE_SILENCE_S: speech recognition closed until Resume
    broadcast_ended: bool = False  # ended at MAX_BROADCAST_S: only a new Start begins another
    openai_client: Optional[AsyncOpenAI] = field(default=None, repr=False)
    _openai_client_key: Optional[str] = field(default=None, repr=False)
    connect_lock: asyncio.Lock = field(default_factory=asyncio.Lock)

    processor: TranslationProcessor = field(init=False)

    def __post_init__(self):
        self.processor = TranslationProcessor(self)
        self.processor.start()

    def touch(self) -> None:
        self.reserved_until = time.monotonic() + SESSION_IDLE_TTL_SECONDS

    def get_openai_client(self) -> Optional[AsyncOpenAI]:
        key = providers.session_key(self.api_keys, "openai")
        if not key:
            return None  # never AsyncOpenAI(api_key=None): the SDK would read OPENAI_API_KEY
        if self.openai_client is not None and self._openai_client_key == key:
            return self.openai_client
        # Key changed or not initialized yet: a client with this key on the shared connection pool
        # (providers.openai_http_client), with an explicit timeout (a translation's; translate_text also
        # limits its total time, and voice requests set their own with with_options).
        # No SDK retry: it would repeat a request that failed for good (e.g. 429 insufficient_quota);
        # providers._chat_once and the voice loop retry only what providers.classify_failure allows.
        # The old client is just dropped, never closed: closing it would close the shared pool, and the
        # requests it still has in flight (a voice clip) finish normally on that pool.
        self.openai_client = AsyncOpenAI(api_key=key, timeout=TRANSLATION_TIMEOUT_S, max_retries=0,
                                         http_client=providers.openai_http_client())
        self._openai_client_key = key
        return self.openai_client

    async def close_openai_client(self) -> None:
        """Let go of the room's OpenAI client. It is not closed: AsyncOpenAI.close() would close the
        connection pool every room shares, which only the app's shutdown closes (providers.close_http_client)."""
        self.openai_client = None
        self._openai_client_key = None

    def to_dict(self) -> dict:
        raw_ceiling = self.config.get("buffer_ceiling_s") if isinstance(self.config, dict) else None
        try:
            ceiling_s = float(raw_ceiling) if raw_ceiling is not None else DEFAULT_BUFFER_CEILING_S
        except (TypeError, ValueError):
            ceiling_s = DEFAULT_BUFFER_CEILING_S
        if not math.isfinite(ceiling_s) or ceiling_s < 0:
            ceiling_s = DEFAULT_BUFFER_CEILING_S
        return {
            "id": self.id,
            "name": self.name,
            "source_lang": self.source_lang,
            "target_lang": self.target_lang,
            "source_lang_name": self.source_lang_name,
            "target_lang_name": self.target_lang_name,
            "is_live": self.is_live,
            "listener_count": len(self.listener_ws_set),
            "buffer_ceiling_s": ceiling_s,
            "processing_allowance_s": PROCESSING_ALLOWANCE_S,
            "target_delay_s": compute_target_delay_s(ceiling_s),
            "created_at": self.created_at.isoformat(),
        }


# Active host sessions: 6-digit join code -> Session
sessions: Dict[str, Session] = {}
# Recently retired 6-digit codes kept on cooldown: code -> monotonic expiry timestamp
_recently_ended_codes: Dict[str, float] = {}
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


def validate_session_id(session_id: str) -> str:
    """Strictly validate a server-issued 6-digit numeric room code."""
    if not isinstance(session_id, str) or not session_id.strip():
        raise HTTPException(status_code=400, detail="Room code required")

    cleaned = session_id.strip()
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


HOST_LOGIN_FAILURES_MESSAGE = "Too many failed login attempts. Wait a minute and try again."


async def _verify_host_login(ip: str, token: Any) -> Tuple[Optional[str], bool, bool]:
    """Check a host's sign-in token: (uid or None, too many failures from this IP, refused only because
    its email isn't verified (HostEmailNotVerified)).

    The token is always verified first, and only a failing token is counted and refused, so a valid
    token is never refused because other devices on the same network (a venue's Wi-Fi) sent bad ones.
    The failure count only picks the refusal of a failing token (429/4429 instead of 401/4001).
    An unverified email is a failing token like any other; only the message differs. A check that
    couldn't run (Google's certificates unreachable) raises HostLoginUnavailable and is never counted.

    No cap runs before the check, because none is needed: a token that isn't a well-formed RS256 JWT is
    refused without any crypto; a well-formed one costs one signature check against Google's cached
    certificates (an unknown key id refetches them at most once a minute, _CachedCertRequest).
    """
    email_not_verified = False
    try:
        uid = await verify_host_token(token)
    except HostEmailNotVerified:
        uid, email_not_verified = None, True
    if uid:
        return uid, False, False
    return None, not _host_auth_fail_limiter.allow(ip), email_not_verified


async def _authenticate_host_http(request: Request, authorization: Optional[str]) -> Optional[str]:
    """Verify Firebase host token on HTTP endpoints when HOST_LOGIN_REQUIRED is enabled."""
    if not HOST_LOGIN_REQUIRED:
        return None
    try:
        host_uid, too_many_failures, email_not_verified = await _verify_host_login(
            _client_key(request), _extract_bearer_token(authorization))
    except HostLoginUnavailable:
        raise HTTPException(status_code=503, detail=HOST_LOGIN_UNAVAILABLE_MESSAGE) from None
    if host_uid:
        return host_uid
    if too_many_failures:
        raise HTTPException(status_code=429, detail=HOST_LOGIN_FAILURES_MESSAGE)
    raise HTTPException(status_code=401, detail=HOST_EMAIL_NOT_VERIFIED_MESSAGE if email_not_verified
                        else "Sign in required to host a session.")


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
    service = cfg.get("tts_service", providers.TTS_PROVIDER)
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


PROVIDER_NAMES = {
    "deepgram": "Deepgram", "soniox": "Soniox", "openai": "OpenAI",
    "elevenlabs": "ElevenLabs", "inworld": "Inworld", "gemini": "Gemini",
}
# Provider key variables the server ignores (strict BYOK). Only their names are ever logged.
PROVIDER_KEY_ENV_VARS = (
    "DEEPGRAM_API_KEY", "OPENAI_API_KEY", "ELEVENLABS_API_KEY",
    "SONIOX_API_KEY", "INWORLD_API_KEY", "GEMINI_API_KEY",
)


def provider_key_env_vars() -> List[str]:
    """Names (never values) of the provider key variables set in the environment. All are ignored."""
    return [name for name in PROVIDER_KEY_ENV_VARS if (os.getenv(name) or "").strip()]


def requested_tts_service(requested: Any) -> str:
    """The voice service a host asked for, or the tier default when it asked for none or an unknown one."""
    service = requested.strip().lower() if isinstance(requested, str) else ""
    return service if service in ALLOWED_TTS_SERVICES else providers.TTS_PROVIDER


def resolve_tts_service(requested: Any, user_keys: dict) -> str:
    """The voice service a host session uses.

    The requested one (or the tier default) when the session has its own key for it; otherwise
    OpenAI, paid by the session's own OpenAI key, which hosting always requires. Never a service
    only the server's keys could pay for: the server has none (strict BYOK).
    """
    service = requested_tts_service(requested)
    return service if providers.session_key(user_keys, service) else "openai"


def missing_api_keys(user_keys: dict, tts_service: Optional[str] = None) -> List[str]:
    """Providers a host session needs but has no key of its own for, in the order the pipeline uses them.

    Speech-to-text (Deepgram, or Soniox when it is the STT provider), OpenAI for translation, and the
    session's voice service. There is no server-key fallback for any of them.
    """
    needed = [providers.STT_PROVIDER, "openai"]
    if tts_service and tts_service not in needed:
        needed.append(tts_service)
    return [name for name in needed if not providers.session_key(user_keys, name)]


def check_api_keys(user_keys: dict, tts_service: Optional[str] = None) -> bool:
    """True when the session brings its own key for every provider it will use (see missing_api_keys)."""
    return not missing_api_keys(user_keys, tts_service)


def missing_keys_message(missing: List[str]) -> str:
    """The host's refusal message: names the missing keys and points to Settings."""
    names = [PROVIDER_NAMES.get(name, name) for name in missing]
    listed = names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]
    noun = "key" if len(names) == 1 else "keys"
    return (f"Missing API Keys: add your own {listed} API {noun} in Settings to host. "
            "This server never uses its own provider keys.")


def voice_fallback_message(requested: str) -> str:
    """Told to the host when its voice service has no key of its own and OpenAI voices are used instead."""
    name = PROVIDER_NAMES.get(requested, requested)
    return f"No {name} key in Settings, so this broadcast uses OpenAI voices (paid by your OpenAI key)."


# ============== Translation Buffer ==============

# Dating a final's speech (spoken_at) when its segment had no interim to measure the recogniser's delay:
STT_LATENCY_S = 0.6  # a final arrives this long after its speech ends
NO_TIMESTAMP_WORDS_PER_S = 2.2  # without timestamps, its speech lasted its words at this rate
SEGMENT_START_MATCH_S = 0.001  # results of one segment (its interims and its final) share its start


def _arrival_offset(window_start_s: Any, window_end_s: Any, now: float) -> Optional[float]:
    """now - window end for a recognition result covering the audio [window_start_s, window_end_s] (stream
    seconds; Deepgram's `start` and `start + duration`), or None without a usable window. It is how late
    the result came, plus the constant offset from stream time to the clock."""
    for value in (window_start_s, window_end_s):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            return None
    if window_end_s < window_start_s:
        return None
    return now - float(window_end_s)

_CLAUSE_PUNCT_RE = re.compile(r"[,;:،；：](?=\s|$)")
_CLAUSE_CONJ_RE = re.compile(
    r"\s+(?=(?:ama\s|fakat\s|ancak\s|lakin\s|çünkü\s|zira\s|halbuki\s|but\s|because\s|however\s|therefore\s))",
    re.IGNORECASE,
)
_ENDS_SENTENCE_RE = re.compile(r"[.!?。？！؟।][\"'”’)\]]*$")


class FlushResult(tuple):
    """5-tuple (content, speaker_id, history, source_span_s, ends_sentence) carrying timing metadata."""

    def __new__(
        cls,
        content: str,
        speaker_id: int,
        history: list,
        source_span_s: float,
        ends_sentence: bool,
        *,
        src_start_s: Optional[float] = None,
        src_end_s: Optional[float] = None,
        speaker_gap_s: float = 0.0,
        speech_dur_s: Optional[float] = None,
        spoken_at: Optional[float] = None,
    ) -> "FlushResult":
        obj = super().__new__(cls, (content, speaker_id, history, source_span_s, ends_sentence))
        obj.src_start_s = src_start_s
        obj.src_end_s = src_end_s
        obj.speaker_gap_s = speaker_gap_s
        obj.speech_dur_s = speech_dur_s
        obj.spoken_at = spoken_at
        return obj

    @property
    def content(self) -> str:
        return self[0]

    @property
    def speaker_id(self) -> int:
        return self[1]

    @property
    def history(self) -> list:
        return self[2]

    @property
    def source_span_s(self) -> float:
        return self[3]

    @property
    def ends_sentence(self) -> bool:
        return self[4]

    def __repr__(self) -> str:
        return (
            f"FlushResult(content={self[0]!r}, speaker_id={self[1]!r}, "
            f"source_span_s={self[3]!r}, ends_sentence={self[4]!r}, "
            f"src_start_s={self.src_start_s!r}, src_end_s={self.src_end_s!r}, "
            f"speaker_gap_s={self.speaker_gap_s!r}, speech_dur_s={self.speech_dur_s!r}, "
            f"spoken_at={self.spoken_at!r})"
        )


def _split_at_clause_boundary(text: str, min_left_words: int = 10, min_right_words: int = 4) -> Optional[Tuple[str, str]]:
    """Find a natural clause boundary (comma/conjunction) in long unpunctuated speech."""
    words = text.split()
    if len(words) < min_left_words + min_right_words:
        return None

    best_pos = None
    for m in _CLAUSE_PUNCT_RE.finditer(text):
        left = text[: m.end()].strip()
        right = text[m.end():].strip()
        if len(left.split()) >= min_left_words and len(right.split()) >= min_right_words:
            best_pos = m.end()
    if best_pos is not None:
        return text[:best_pos].strip(), text[best_pos:].strip()

    for m in _CLAUSE_CONJ_RE.finditer(text):
        left = text[: m.start()].strip()
        right = text[m.end():].strip()
        if len(left.split()) >= min_left_words and len(right.split()) >= min_right_words:
            best_pos = m.start()
    if best_pos is not None:
        return text[:best_pos].strip(), text[best_pos:].strip()

    return None


class TranslationBuffer:
    """Interim-aware, sentence-preserving translation buffer with true-silence, clause-split & timestamp support."""

    def __init__(
        self,
        timeout_seconds: float = DEFAULT_BUFFER_CEILING_S,
        batch_threshold: int = 12,
        *,
        min_sentence_flush_words: int = 6,
        sentence_age_flush_s: float = 4.2,
        sentence_silence_flush_s: float = 1.5,
        sentence_clean_flush_s: float = 4.8,
        pending_true_silence_s: float = 2.6,
        clause_split_words: int = 26,
        clause_split_age_s: float = 10.5,
        hard_max_words: int = 42,
    ):
        self.pending_text = ""
        self.sentence_queue: List[str] = []
        self._sentence_spans: List[Tuple[Optional[float], Optional[float], float, Optional[float]]] = []
        self._pending_start_s: Optional[float] = None
        self._pending_end_s: Optional[float] = None
        self._pending_speech_dur_s: float = 0.0
        self._pending_spoken_at: Optional[float] = None
        self._pending_spoken_end: Optional[float] = None
        self._last_emitted_src_end_s: Optional[float] = None
        self.last_flush_time: Optional[float] = None
        self.last_activity_time: Optional[float] = None
        self._last_emitted_at: Optional[float] = None
        self._session_started_at: float = time.monotonic()
        self.history: List[str] = []
        self.timeout_seconds = timeout_seconds
        self.batch_threshold = batch_threshold
        self.min_sentence_flush_words = min_sentence_flush_words
        self.sentence_age_flush_s = sentence_age_flush_s
        self.sentence_silence_flush_s = sentence_silence_flush_s
        self.sentence_clean_flush_s = sentence_clean_flush_s
        self.pending_true_silence_s = pending_true_silence_s
        self.clause_split_words = clause_split_words
        self.clause_split_age_s = clause_split_age_s
        self.hard_max_words = hard_max_words
        self.current_speaker = 0
        # The segment the interims so far belong to (their window start) and its smallest arrival offset
        self._window_start_s: Optional[float] = None
        self._window_offset_s: Optional[float] = None

    def mark_activity(self, window_start_s: Optional[float] = None, window_end_s: Optional[float] = None) -> None:
        """Record active speech (interim or final) so normal mid-sentence speech isn't mistaken for silence.

        An interim result also passes its audio window (Deepgram's `start` and `start + duration`; the
        interims of a segment share its `start`). The smallest arrival offset seen for the segment dates
        its speech when its final comes (add_segment). Soniox interims have no window."""
        now = time.monotonic()
        self.last_activity_time = now
        offset = _arrival_offset(window_start_s, window_end_s, now)
        if offset is None:
            return
        if self._window_start_s is not None and abs(window_start_s - self._window_start_s) <= SEGMENT_START_MATCH_S:
            self._window_offset_s = min(self._window_offset_s, offset)
        else:
            self._window_start_s, self._window_offset_s = float(window_start_s), offset

    def add_segment(
        self,
        text: str,
        speaker_id: int = 0,
        start_s: Optional[float] = None,
        end_s: Optional[float] = None,
        window_start_s: Optional[float] = None,
        window_end_s: Optional[float] = None,
    ) -> None:
        """Add incoming final ASR text with optional speech timestamps (its first word's start and last
        word's end) and the final's audio window (see mark_activity), extracting complete sentences."""
        text = (text or "").strip()
        if not text:
            return
        now = time.monotonic()
        self.pending_text = f"{self.pending_text} {text}".strip() if self.pending_text else text
        self.current_speaker = speaker_id
        has_start = (
            isinstance(start_s, (int, float))
            and not isinstance(start_s, bool)
            and math.isfinite(start_s)
        )
        has_end = (
            isinstance(end_s, (int, float))
            and not isinstance(end_s, bool)
            and math.isfinite(end_s)
        )
        speech: Optional[Tuple[float, float]] = None
        if has_start:
            s_val = float(start_s)
            e_val = float(end_s) if (has_end and float(end_s) >= s_val) else s_val
            speech = (s_val, e_val)
            if self._pending_start_s is None or s_val < self._pending_start_s:
                self._pending_start_s = s_val
            if self._pending_end_s is None or e_val > self._pending_end_s:
                self._pending_end_s = e_val
            self._pending_speech_dur_s += e_val - s_val

        seg_spoken_at, seg_spoken_end = self._spoken_times(text, speech, window_start_s, window_end_s, now)
        if self._pending_spoken_at is None or seg_spoken_at < self._pending_spoken_at:
            self._pending_spoken_at = seg_spoken_at
        if self._pending_spoken_end is None or seg_spoken_end > self._pending_spoken_end:
            self._pending_spoken_end = seg_spoken_end

        self.last_activity_time = now
        self._extract_sentences()
        self.last_flush_time = self._oldest_spoken_at()

    def _spoken_times(
        self,
        text: str,
        speech: Optional[Tuple[float, float]],
        window_start_s: Optional[float],
        window_end_s: Optional[float],
        now: float,
    ) -> Tuple[float, float]:
        """(spoken_at, spoken_end) of a final segment on the buffer's clock; the segment ends here.

        After an interim of this segment (same window start): its speech (start, end) in stream time plus
        the smallest arrival offset across those interims and this final: the least late of them (finals
        that end on a pause come late). Only results of one segment are compared, so a mute or reconnect
        between segments can't skew it.
        Otherwise (no interims, no window, Soniox): the final's arrival minus its speech and
        STT_LATENCY_S; without timestamps the speech is estimated from its words."""
        offset = _arrival_offset(window_start_s, window_end_s, now)
        seen = None
        if offset is not None and self._window_start_s is not None:
            if abs(window_start_s - self._window_start_s) <= SEGMENT_START_MATCH_S:
                seen = self._window_offset_s
        self._window_start_s = self._window_offset_s = None
        if speech is not None and seen is not None:
            best = min(seen, offset)
            return speech[0] + best, speech[1] + best
        if speech is not None:
            seg_dur = speech[1] - speech[0]
        else:
            seg_dur = _effective_word_units(text) / NO_TIMESTAMP_WORDS_PER_S
        # Do NOT clamp spoken_at to >= 0 (mocked clocks start at 0.0)
        return now - seg_dur - STT_LATENCY_S, now - STT_LATENCY_S

    def _split_pending_span(
        self, left_text: str, right_text: str
    ) -> Tuple[Optional[float], Optional[float], float, Optional[float]]:
        """Split current pending speech timestamps & spoken_at proportionally between left_text and right_text."""
        if not right_text:
            span = (
                self._pending_start_s,
                self._pending_end_s,
                self._pending_speech_dur_s,
                self._pending_spoken_at,
            )
            self._pending_start_s = None
            self._pending_end_s = None
            self._pending_speech_dur_s = 0.0
            self._pending_spoken_at = None
            self._pending_spoken_end = None
            return span

        w_left = max(1, _effective_word_units(left_text))
        w_right = max(1, _effective_word_units(right_text))
        share = w_left / (w_left + w_right)

        if self._pending_start_s is not None and self._pending_end_s is not None:
            split_t = self._pending_start_s + (self._pending_end_s - self._pending_start_s) * share
            left_speech = self._pending_speech_dur_s * share
            rem_speech = max(0.0, self._pending_speech_dur_s - left_speech)
            out_start: Optional[float] = self._pending_start_s
            out_end: Optional[float] = split_t
            out_speech = left_speech
            self._pending_start_s = split_t
            self._pending_speech_dur_s = rem_speech
        else:
            out_start, out_end, out_speech = None, None, 0.0

        if self._pending_spoken_at is not None:
            end_ref = (
                self._pending_spoken_end
                if self._pending_spoken_end is not None
                else self._pending_spoken_at
            )
            split_spoken = self._pending_spoken_at + max(0.0, end_ref - self._pending_spoken_at) * share
            out_spoken: Optional[float] = self._pending_spoken_at
            self._pending_spoken_at = split_spoken
        else:
            out_spoken = None

        return (out_start, out_end, out_speech, out_spoken)

    @staticmethod
    def _combine_spans(
        spans: List[Tuple[Optional[float], Optional[float], float, Optional[float]]]
    ) -> Tuple[Optional[float], Optional[float], Optional[float], Optional[float]]:
        starts = [s for s, _, _, _ in spans if s is not None]
        ends = [e for _, e, _, _ in spans if e is not None]
        spoken_times = [sa for _, _, _, sa in spans if sa is not None]
        spoken_at = min(spoken_times) if spoken_times else None
        if not starts or not ends:
            return None, None, None, spoken_at
        return min(starts), max(ends), sum(d for _, _, d, _ in spans), spoken_at

    def _oldest_spoken_at(self) -> Optional[float]:
        """Return the spoken_at timestamp of the oldest unsent word across sentence_queue and pending_text."""
        candidates = [sa for _, _, _, sa in self._sentence_spans if sa is not None]
        if self.pending_text.strip() and self._pending_spoken_at is not None:
            candidates.append(self._pending_spoken_at)
        if candidates:
            return min(candidates)
        return self.last_flush_time

    def _extract_sentences(self) -> None:
        while self.pending_text:
            split = _split_next_sentence(self.pending_text)
            if split is None:
                break
            sentence, remainder = split
            span = self._split_pending_span(sentence, remainder)
            if sentence:
                self.sentence_queue.append(sentence)
                self._sentence_spans.append(span)
            self.pending_text = remainder

    def _age(self, now: Optional[float] = None) -> float:
        if not self.has_pending():
            return 0.0
        oldest = self._oldest_spoken_at()
        if oldest is None:
            return 0.0
        t = time.monotonic() if now is None else now
        return max(0.0, t - oldest)

    def _silence(self, now: Optional[float] = None) -> float:
        if not self.has_pending() or self.last_activity_time is None:
            return 0.0
        t = time.monotonic() if now is None else now
        return max(0.0, t - self.last_activity_time)

    def is_timed_out(self) -> bool:
        if not self.has_pending():
            return False
        return self._age() >= self.timeout_seconds

    def _decide_flush_mode(self) -> Optional[str]:
        """Return 'sentences', 'sentences_plus_clause', 'clause', 'all', or None."""
        if not self.has_pending():
            return None
        now = time.monotonic()
        age = self._age(now)
        silence = self._silence(now)
        sent_words = sum(_effective_word_units(s) for s in self.sentence_queue)
        pend_words = _effective_word_units(self.pending_text) if self.pending_text.strip() else 0

        # 1. Complete sentence(s) available
        if self.sentence_queue:
            # Keep tiny 1-2 word sentences in sentence_queue to merge with the next sentence/clause.
            if sent_words < 3:
                if pend_words == 0:
                    if silence >= self.pending_true_silence_s or age >= self.timeout_seconds:
                        return "sentences"
                    return None
                # Treat held short sentence(s) + pending_text as ONE combined block
                total_words = sent_words + pend_words
                if silence >= self.pending_true_silence_s and total_words >= 4:
                    return "all"
                if total_words >= self.clause_split_words or age >= self.clause_split_age_s:
                    min_left = max(1, 10 - sent_words)
                    if _split_at_clause_boundary(self.pending_text, min_left_words=min_left) is not None:
                        return "sentences_plus_clause"
                if total_words >= self.hard_max_words or age >= self.timeout_seconds:
                    return "all"
                return None

            if sent_words >= self.batch_threshold or (len(self.sentence_queue) >= 2 and sent_words >= 6):
                return "sentences"
            if sent_words >= self.min_sentence_flush_words and (
                age >= self.sentence_age_flush_s
                or (pend_words == 0 and silence >= self.sentence_silence_flush_s)
            ):
                return "sentences"
            if age >= self.sentence_clean_flush_s or (pend_words == 0 and silence >= self.pending_true_silence_s):
                return "sentences"
            return None

        # 2. Only unpunctuated pending_text
        if pend_words == 0:
            return None

        # True speaker silence (no interims AND no finals)
        if silence >= self.pending_true_silence_s and pend_words >= 4:
            return "all"

        # Long unpunctuated run-on: prefer a clean comma/conjunction split over mid-phrase timeout
        if pend_words >= self.clause_split_words or age >= self.clause_split_age_s:
            if _split_at_clause_boundary(self.pending_text) is not None:
                return "clause"

        # Hard ceiling so listener never starves on truly unpunctuated speech
        if pend_words >= self.hard_max_words or age >= self.timeout_seconds:
            return "all"

        return None

    def should_flush(self) -> bool:
        return self._decide_flush_mode() is not None

    def get_buffer_content(self) -> str:
        queued = " ".join(self.sentence_queue)
        if self.pending_text:
            return f"{queued} {self.pending_text}".strip()
        return queued

    def get_time_elapsed(self) -> float:
        return self._age()

    def _finalize_emit(
        self,
        content: str,
        src_start_s: Optional[float] = None,
        src_end_s: Optional[float] = None,
        speech_dur_s: Optional[float] = None,
        spoken_at: Optional[float] = None,
    ) -> FlushResult:
        now = time.monotonic()
        history = self.history.copy()
        speaker_id = self.current_speaker

        if content:
            self.history.append(content)
            if len(self.history) > 6:
                self.history.pop(0)

        if content and src_start_s is not None and self._last_emitted_src_end_s is not None:
            speaker_gap_s = max(0.0, src_start_s - self._last_emitted_src_end_s)
        else:
            speaker_gap_s = 0.0

        if content and src_end_s is not None:
            self._last_emitted_src_end_s = src_end_s

        if speech_dur_s is not None and speech_dur_s > 0.05:
            source_span_s = max(0.5, speech_dur_s)
        else:
            fallback_start = (
                spoken_at
                if spoken_at is not None
                else (self.last_flush_time if self.last_flush_time is not None else now)
            )
            anchor = self._last_emitted_at if self._last_emitted_at is not None else max(
                self._session_started_at, fallback_start - 1.5
            )
            source_span_s = max(1.0, now - anchor)

        if content:
            self._last_emitted_at = now

        ends_sentence = bool(_ENDS_SENTENCE_RE.search(content)) if content else True
        if self.has_pending():
            # Carry remaining text's true spoken_at forward — never reset to now
            self.last_flush_time = self._oldest_spoken_at()
        else:
            self.last_flush_time = None
            self.last_activity_time = None
        return FlushResult(
            content,
            speaker_id,
            history,
            source_span_s,
            ends_sentence,
            src_start_s=round(src_start_s, 3) if src_start_s is not None else None,
            src_end_s=round(src_end_s, 3) if src_end_s is not None else None,
            speaker_gap_s=round(speaker_gap_s, 3),
            speech_dur_s=round(speech_dur_s, 3) if speech_dur_s is not None else None,
            spoken_at=round(spoken_at, 6) if spoken_at is not None else None,
        )

    def poll_flush(self) -> Optional[FlushResult]:
        """Evaluate flush criteria and emit cleanly if ready; returns None when buffer should keep accumulating."""
        mode = self._decide_flush_mode()
        if mode is None:
            return None
        if mode == "sentences":
            content = " ".join(self.sentence_queue).strip()
            spans = self._sentence_spans
            self.sentence_queue = []
            self._sentence_spans = []
            src_start_s, src_end_s, speech_dur_s, spoken_at = self._combine_spans(spans)
            return self._finalize_emit(content, src_start_s, src_end_s, speech_dur_s, spoken_at)
        if mode == "sentences_plus_clause":
            sent_words = sum(_effective_word_units(s) for s in self.sentence_queue)
            min_left = max(1, 10 - sent_words)
            split = _split_at_clause_boundary(self.pending_text, min_left_words=min_left)
            if split is not None:
                left, right = split
                left_span = self._split_pending_span(left, right)
                parts = list(self.sentence_queue)
                parts.append(left)
                spans = list(self._sentence_spans)
                spans.append(left_span)
                self.sentence_queue = []
                self._sentence_spans = []
                self.pending_text = right
                content = " ".join(parts).strip()
                src_start_s, src_end_s, speech_dur_s, spoken_at = self._combine_spans(spans)
                return self._finalize_emit(content, src_start_s, src_end_s, speech_dur_s, spoken_at)
        if mode == "clause":
            split = _split_at_clause_boundary(self.pending_text)
            if split is not None:
                left, right = split
                src_start_s, src_end_s, speech_dur_s, spoken_at = self._split_pending_span(left, right)
                self.pending_text = right
                effective_dur = speech_dur_s if (src_start_s is not None and src_end_s is not None) else None
                return self._finalize_emit(left, src_start_s, src_end_s, effective_dur, spoken_at)
        return self.flush_with_meta(force_all=True)

    def flush_with_meta(self, force_all: bool = False) -> FlushResult:
        """Flush buffered text along with elapsed source_span_s, ends_sentence, and timing metadata."""
        spans: List[Tuple[Optional[float], Optional[float], float, Optional[float]]] = []
        if force_all:
            parts = list(self.sentence_queue)
            spans.extend(self._sentence_spans)
            if self.pending_text.strip():
                parts.append(self.pending_text.strip())
                spans.append((
                    self._pending_start_s,
                    self._pending_end_s,
                    self._pending_speech_dur_s,
                    self._pending_spoken_at,
                ))
            content = " ".join(parts).strip()
            self.sentence_queue = []
            self._sentence_spans = []
            self.pending_text = ""
            self._pending_start_s = None
            self._pending_end_s = None
            self._pending_speech_dur_s = 0.0
            self._pending_spoken_at = None
            self._pending_spoken_end = None
        elif self.sentence_queue:
            content = " ".join(self.sentence_queue).strip()
            spans.extend(self._sentence_spans)
            self.sentence_queue = []
            self._sentence_spans = []
        elif self.pending_text.strip():
            content = self.pending_text.strip()
            spans.append((
                self._pending_start_s,
                self._pending_end_s,
                self._pending_speech_dur_s,
                self._pending_spoken_at,
            ))
            self.pending_text = ""
            self._pending_start_s = None
            self._pending_end_s = None
            self._pending_speech_dur_s = 0.0
            self._pending_spoken_at = None
            self._pending_spoken_end = None
        else:
            content = ""
        src_start_s, src_end_s, speech_dur_s, spoken_at = self._combine_spans(spans)
        return self._finalize_emit(content, src_start_s, src_end_s, speech_dur_s, spoken_at)

    def flush(self, force_all: bool = False) -> Tuple[str, int, list]:
        """Backward-compatible flush returning (content, speaker_id, history)."""
        content, speaker_id, history, _, _ = self.flush_with_meta(force_all=force_all)
        return content, speaker_id, history

    def has_pending(self) -> bool:
        return bool(self.sentence_queue) or bool(self.pending_text.strip())


# ============== Translation & TTS Pipeline ==============


def batch_flags(
    current: str,
    history: Optional[list],
    ends_sentence: Optional[bool] = None,
    continues: Optional[bool] = None,
) -> Tuple[bool, bool]:
    """(continues, unfinished) for a [TARGET_BATCH]. continues: this batch picks up a sentence the previous
    batch left open; the translation lane's `continues` decides when given (see TranslationProcessor
    _sources), else the sentence-end check on the newest [PREVIOUS_SOURCE] item. unfinished: this batch
    stops mid-sentence; the buffer's `ends_sentence` decides when given, else the same check on `current`."""
    if continues is None:
        last = str(history[-1]).strip() if history else ""
        continues = bool(last) and not _ENDS_SENTENCE_RE.search(last)
    if ends_sentence is None:
        text = (current or "").strip()
        ends_sentence = bool(_ENDS_SENTENCE_RE.search(text)) if text else True
    return bool(continues), not ends_sentence


def construct_payload(
    history: list,
    current: str,
    target_history: Optional[list] = None,
    *,
    continues: bool = False,
    unfinished: bool = False,
) -> str:
    """Construct a structured payload with prior source and prior spoken translation for seamless continuity.

    The [TARGET_BATCH] tag carries the batch_flags() result (see rule 5 of build_system_prompt)."""
    payload_parts = []
    if history:
        payload_parts.append("[PREVIOUS_SOURCE]")
        for segment in history[-5:]:
            payload_parts.append(segment)
        payload_parts.append("[/PREVIOUS_SOURCE]")
        payload_parts.append("")
    if target_history:
        payload_parts.append("[PREVIOUS_TRANSLATION]")
        for segment in target_history[-4:]:
            payload_parts.append(segment)
        payload_parts.append("[/PREVIOUS_TRANSLATION]")
        payload_parts.append("")

    payload_parts.append(
        f"[TARGET_BATCH continues={'yes' if continues else 'no'} unfinished={'yes' if unfinished else 'no'}]"
    )
    payload_parts.append(current)
    payload_parts.append("[/TARGET_BATCH]")
    return "\n".join(payload_parts)


async def translate_text(
    text: str,
    session: Session,
    history: Optional[list] = None,
    ends_sentence: Optional[bool] = None,
    continues: Optional[bool] = None,
) -> Optional[str]:
    """Translate text using OpenAI with source+target continuity prompting.

    `ends_sentence` is the buffer's verdict for this batch and `continues` the translation lane's
    (None: judged from the text and the history; see batch_flags).
    Returns "" when the answer has nothing to say (no text, or only punctuation or a lone filler, as for a
    batch of fillers), and None on a transient failure: an error (a 400 included), or no answer within
    TRANSLATION_TIMEOUT_S (retry included). Raises providers.ProviderFailure when retrying can't help: the
    key was refused, the account is out of credit, or it can't use the translation model (no other
    model is tried; the host is told which model).
    """
    client = session.get_openai_client()
    if client is None:
        logger.warning("Translation skipped (%s): missing OpenAI key", session.id)
        return None

    model = session.config.get("translation_model") or providers.TRANSLATION_MODEL
    try:
        source_lang = session.config.get("source_lang_name", "English")
        target_lang = session.config.get("target_lang_name", "Turkish")
        user_instructions = session.config.get("user_context", "")

        system_prompt = build_system_prompt(source_lang, target_lang, user_instructions)
        target_history = [tgt for _, tgt in session.translation_context[-4:] if tgt]
        continues, unfinished = batch_flags(text, history, ends_sentence, continues)
        user_content = construct_payload(
            history=history or [], current=text, target_history=target_history,
            continues=continues, unfinished=unfinished,
        )

        translation = await asyncio.wait_for(
            providers.chat_complete(
                client,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_content},
                ],
                temperature=0.2,
                max_tokens=500,
                model=model,
                usage=session.token_usage,
            ),
            timeout=TRANSLATION_TIMEOUT_S,
        )

        if not has_minimum_content(translation):
            return ""  # no text, or only punctuation or a lone filler (the model may answer ","): nothing to say

        session.translation_context.append((text, translation))
        if len(session.translation_context) > session.context_buffer_size:
            session.translation_context.pop(0)

        return translation
    except asyncio.CancelledError:
        raise
    except Exception as e:
        status = getattr(e, "status_code", None)
        logger.warning("Translation error (%s): %s (HTTP %s)", session.id, type(e).__name__, status)
        kind = providers.classify_exception(e).kind
        if kind:
            raise providers.ProviderFailure("OpenAI", kind, model=model) from None
        return None


def format_text_for_tts(text: str) -> str:
    """Format translation text cleanly for ElevenLabs without artificial pause inflation."""
    text = re.sub(r"\s*\|\|\s*", ' <break time="0.5s"/> ', text)
    return re.sub(r"\s+", " ", text).strip()


def _clean_plain_tts_text(text: str) -> str:
    """Strip legacy section markers and collapse whitespace for plain-text TTS engines."""
    text = re.sub(r"\s*\|\|\s*", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


_rejected_openai_tts_models: Dict[Tuple[str, str], float] = {}
_OPENAI_CONTINUATION_CUE = (
    "\nProsody: This excerpt continues into the next phrase—keep a smooth, level, "
    "slightly open cadence at the end rather than a full concluding drop."
)


def openai_voice_for_model(voice_id: str, model_name: str) -> str:
    """The voice to send with model_name: on tts-1 (and tts-1-hd) a voice it lacks becomes its stand-in."""
    if model_name.startswith("tts-1") and voice_id not in OPENAI_TTS1_VOICE_IDS:
        return OPENAI_TTS1_STAND_IN.get(voice_id, "onyx")
    return voice_id


async def generate_openai_audio(
    text: str,
    voice_id: str,
    client: AsyncOpenAI,
    *,
    speed: float = 1.0,
    session: Optional[Session] = None,
    ends_sentence: bool = True,
) -> Optional[bytes]:
    """Generate speech using OpenAI TTS: gpt-4o-mini-tts with interpreter instructions, or tts-1 once the
    account turned the first down (a "model" failure). The switch is sticky for the room (and for the key,
    for an hour), logged with the room and both models, and told to the host once (_note_voice_fallback)."""
    clean_text = _clean_plain_tts_text(text)
    if not clean_text:
        return None

    clamped_speed = max(0.75, min(1.25, float(speed)))
    primary = providers.OPENAI_TTS_MODEL
    fallback = providers.OPENAI_TTS_FALLBACK_MODEL
    key_hash = hashlib.sha256(str(getattr(client, "api_key", "") or "").encode()).hexdigest()[:12]
    rej_key = (primary, key_hash)
    now = time.monotonic()
    skip_primary = primary != fallback and (
        (session is not None and session.openai_tts_fallback)
        or _rejected_openai_tts_models.get(rej_key, 0.0) > now
    )
    # A voice-only copy with its own timeout; no SDK retry (the client has none, see get_openai_client):
    # speech uses only the retry loop below.
    tts_client = (
        client.with_options(max_retries=0, timeout=TTS_ITEM_DEADLINE_S)
        if hasattr(client, "with_options") and callable(client.with_options)
        else client
    )

    async def _call_with_retry(model_name: str) -> bytes:
        # gpt-4o-mini-tts runs a post-hoc DSP time-stretcher whenever speed != 1.0, adding
        # metallic buzz/artifacts. Keep it at native 1.0 and steer cadence cleanly via instructions.
        effective_speed = 1.0 if model_name == "gpt-4o-mini-tts" else clamped_speed
        kwargs: Dict[str, Any] = {
            "model": model_name,
            "voice": openai_voice_for_model(voice_id, model_name),
            "input": clean_text,
            "response_format": "mp3",
            "speed": effective_speed,
        }
        if model_name == "gpt-4o-mini-tts" and providers.OPENAI_TTS_INSTRUCTIONS:
            instructions = providers.OPENAI_TTS_INSTRUCTIONS
            if not ends_sentence:
                instructions = instructions + _OPENAI_CONTINUATION_CUE
            kwargs["instructions"] = instructions

        for attempt in range(len(providers._TTS_RETRY_BACKOFFS) + 1):
            try:
                response = await tts_client.audio.speech.create(**kwargs)
                _count_voice_model(session, model_name)
                return response.content
            except asyncio.CancelledError:
                raise
            except Exception as e:
                if attempt < len(providers._TTS_RETRY_BACKOFFS) and providers.classify_exception(e).retryable:
                    await asyncio.sleep(providers._TTS_RETRY_BACKOFFS[attempt])
                    continue
                raise
        raise RuntimeError("OpenAI TTS retries exhausted")

    model = primary
    try:
        if skip_primary:
            model = fallback
            await _note_voice_fallback(session, primary, fallback)
            return await _call_with_retry(fallback)
        try:
            return await _call_with_retry(primary)
        except asyncio.CancelledError:
            raise
        except Exception as e:
            if primary != fallback and providers.classify_exception(e).kind == "model":
                _rejected_openai_tts_models[rej_key] = now + 3600.0
                model = fallback
                await _note_voice_fallback(session, primary, fallback)
                return await _call_with_retry(fallback)
            raise
    except asyncio.CancelledError:
        raise
    except Exception as e:
        status = getattr(e, "status_code", None)
        logger.warning("OpenAI TTS error (%s, %s): %s (HTTP %s)",
                       session.id if session is not None else "no room", model, type(e).__name__, status)
        kind = providers.classify_exception(e).kind
        if kind:
            raise providers.ProviderFailure("OpenAI", kind, model=model) from None
        return None


def _count_voice_model(session: Optional[Session], model: str) -> None:
    """Count one voice clip made with `model`, for the room's usage line (log_session_usage)."""
    if session is not None and model:
        session.voice_models[model] = session.voice_models.get(model, 0) + 1


async def _note_voice_fallback(session: Optional[Session], primary: str, fallback: str) -> None:
    """The OpenAI voice runs on `fallback` because the account can't use `primary`: log it with the room
    and both models, and warn the host once per room (a toast; the voice keeps working)."""
    if session is None:
        logger.warning("The OpenAI account can't use voice model '%s'; using '%s'", primary, fallback)
        return
    if session.openai_tts_fallback:
        return
    session.openai_tts_fallback = True
    logger.warning("Room %s: the OpenAI account can't use voice model '%s'; the voice uses '%s' from now on",
                   session.id, primary, fallback)
    await session.processor._notify_warning(voice_model_fallback_message(primary, fallback))


async def generate_deepgram_audio(text: str, voice_id: str, api_key: str) -> Optional[bytes]:
    """Generate speech using Deepgram TTS (Aura-2) asynchronously via shared httpx pool with transient retries."""
    clean_text = _clean_plain_tts_text(text)
    if not clean_text or not api_key:
        return None
    client = providers.get_http_client()
    for attempt in range(len(providers._TTS_RETRY_BACKOFFS) + 1):
        try:
            r = await client.post(
                f"{providers.DEEPGRAM_BASE_URL}/v1/speak",
                params={"model": voice_id, "encoding": "mp3"},
                headers={"Authorization": f"Token {api_key}", "Content-Type": "application/json"},
                json={"text": clean_text},
                timeout=TTS_ITEM_DEADLINE_S,
            )
            if r.status_code == 200:
                return r.content
            if attempt < len(providers._TTS_RETRY_BACKOFFS) and providers.classify_failure(r.status_code, r.text).retryable:
                await asyncio.sleep(providers._TTS_RETRY_BACKOFFS[attempt])
                continue
            logger.warning("Deepgram TTS error (%s): HTTP %s", voice_id, r.status_code)
            providers.raise_if_fatal("Deepgram", r.status_code, r.text, model=voice_id)
            return None
        except (asyncio.CancelledError, providers.ProviderFailure):
            raise
        except Exception as e:
            if attempt < len(providers._TTS_RETRY_BACKOFFS) and providers.classify_exception(e).retryable:
                await asyncio.sleep(providers._TTS_RETRY_BACKOFFS[attempt])
                continue
            logger.warning("Deepgram TTS error: %s", type(e).__name__)
            return None
    return None


async def generate_speech(
    text: str,
    session: Session,
    speaker_id: int = 0,
    *,
    previous_text: Optional[str] = None,
    ends_sentence: bool = True,
) -> Optional[bytes]:
    """Generate speech using the configured service with closed-loop adaptive pacing.

    Returns None on a transient failure; raises providers.ProviderFailure when the voice provider
    rejected the key, the account is out of credit or it can't use the voice model.
    """
    service = session.config.get("tts_service", providers.TTS_PROVIDER)
    target_lang = session.config.get("target_lang", "en")

    # Fallback: if Deepgram does not support target_lang, use OpenAI TTS
    if service == "deepgram" and target_lang not in DEEPGRAM_VOICE_MAP:
        logger.info("Deepgram TTS unsupported for '%s'; falling back to OpenAI", target_lang)
        service = "openai"
        voice_id = "onyx"
    else:
        voice_id = get_speaker_voice(speaker_id, session=session)

    base_speed = float(session.config.get("tts_speed", 1.0))
    adaptive_speed = session.rate_controller.get_speed(base_multiplier=base_speed)

    try:
        if service == "elevenlabs":
            el_key = providers.session_key(session.api_keys, "elevenlabs")
            if not el_key:
                logger.warning("TTS error (elevenlabs): missing ElevenLabs API key for session %s", session.id)
                return None
            formatted_text = format_text_for_tts(text)
            audio = await providers.elevenlabs_tts(
                el_key,
                voice_id,
                formatted_text,
                speed=adaptive_speed,
                language_code=target_lang,
                previous_text=previous_text,
                room=session.id,
            )
            if audio:
                _count_voice_model(session, providers.ELEVENLABS_MODEL)
            return audio

        if service == "inworld":
            iw_key = providers.session_key(session.api_keys, "inworld")
            if not iw_key:
                logger.warning("TTS error (inworld): missing Inworld API key for session %s", session.id)
                return None
            audio = await providers.inworld_tts(
                iw_key, voice_id, text, language=target_lang,
                speaking_rate=adaptive_speed, room=session.id,
            )
            if audio:
                _count_voice_model(session, providers.INWORLD_MODEL)
            return audio

        if service == "openai":
            oai_client = session.get_openai_client()
            if oai_client is None:
                return None
            return await generate_openai_audio(
                text, voice_id, oai_client, speed=adaptive_speed, session=session, ends_sentence=ends_sentence
            )

        if service == "deepgram":
            dg_key = providers.session_key(session.api_keys, "deepgram")
            if not dg_key:
                return None
            dg_failure: Optional[providers.ProviderFailure] = None
            try:
                audio = await generate_deepgram_audio(text, voice_id, dg_key)
            except providers.ProviderFailure as e:
                audio, dg_failure = None, e
            if audio is None and target_lang != "en":
                oai_client = session.get_openai_client()
                if oai_client is not None:
                    logger.info("Deepgram TTS failed for '%s'; falling back to OpenAI", target_lang)
                    return await generate_openai_audio(
                        text, "onyx", oai_client, speed=adaptive_speed, session=session, ends_sentence=ends_sentence
                    )
            if dg_failure is not None:
                raise dg_failure
            if audio:
                _count_voice_model(session, voice_id)  # a Deepgram Aura voice id is its model id
            return audio

        logger.warning("Unknown TTS service: %s", service)
        return None
    except (asyncio.CancelledError, providers.ProviderFailure):
        raise
    except Exception as e:
        logger.warning("TTS error (%s): %s", service, type(e).__name__)
        return None


def pack_audio_frame(metadata: dict, audio_data: bytes) -> bytes:
    """Pack JSON metadata and raw audio bytes into a single atomic binary WS frame.

    Layout: [4-byte big-endian uint32 header_len][UTF-8 JSON header][raw audio bytes]
    """
    header_bytes = json.dumps(metadata, separators=(",", ":")).encode("utf-8")
    return struct.pack(">I", len(header_bytes)) + header_bytes + audio_data


# Each listener has its own bounded outbound queue drained by its own sender task, so one slow
# phone never delays the room. A listener is removed and its socket closed with 1013 ("try again
# later"; listener.js treats that as a transient drop and reconnects fresh) when:
# - a send fails or takes longer than LISTENER_SEND_TIMEOUT_S;
# - its queue is full: LISTENER_QUEUE_MAX_FRAMES, more than a delivery burst (SESSION_QUEUE_MAXSIZE);
# - its oldest queued frame has waited longer than LISTENER_MAX_QUEUE_WAIT_S. Without this a phone
#   that needs just under the send timeout for each clip drifts minutes behind before its queue fills.
#   The check runs when the sender takes the frame, at most one send (LISTENER_SEND_TIMEOUT_S) later.
# A frame's spoken_age_ms is stamped when it is queued: the frame is packed once and shared by every
# listener, and a per-listener age would mean a copy of each clip per listener. So the age leaves out
# the frame's wait in this queue and its send, which these bounds cap (see _compute_spoken_age_ms).
LISTENER_SEND_TIMEOUT_S = 5.0
LISTENER_QUEUE_MAX_FRAMES = 32
LISTENER_MAX_QUEUE_WAIT_S = 10.0
LISTENER_SLOW_CLOSE_CODE = 1013
# Asked of every close, but not a real bound: on a half-open socket uvicorn's websockets 12 ignores the
# cancel and finishes its own closing handshake, about 13 s in all, and ASGI gives no way to abort it
# sooner. So no broadcast, lock holder or limiter check ever awaits a listener's close: it runs in a
# background task (_drop_listener). The listener's per-IP slot is released when its handler ends, i.e.
# once that socket is really closed.
LISTENER_CLOSE_TIMEOUT_S = 3.0
# Strong refs to fire-and-forget tasks: listener senders, closes of dropped listeners, of replaced host
# sockets and of ended broadcasts, host status updates, speech-recognition stream closes and broadcast-limit
# watchers. At shutdown they are cancelled and awaited for at most BACKGROUND_TASKS_SHUTDOWN_TIMEOUT_S
# (a close that ignores the cancel is left behind).
_background_tasks: Set[asyncio.Task] = set()
BACKGROUND_TASKS_SHUTDOWN_TIMEOUT_S = 3.0


def _track_background_task(coro: Coroutine[Any, Any, None]) -> asyncio.Task:
    task = asyncio.create_task(coro)
    _background_tasks.add(task)
    task.add_done_callback(_background_tasks.discard)
    return task


async def _cancel_background_tasks() -> None:
    """At shutdown: cancel every tracked background task and wait for them, but not for longer than
    BACKGROUND_TASKS_SHUTDOWN_TIMEOUT_S."""
    tasks = [t for t in _background_tasks if not t.done()]
    for t in tasks:
        t.cancel()
    if tasks:
        _, pending = await asyncio.wait(tasks, timeout=BACKGROUND_TASKS_SHUTDOWN_TIMEOUT_S)
        if pending:
            logger.info("Shutdown: %d background task(s) still closing sockets", len(pending))


# What a send or close raises on a socket that is closing or already gone: the timeout, a connection
# error or uvicorn's ClientDisconnected (OSError), Starlette's RuntimeError (a close was already sent)
# or uvicorn's (the handler already returned), and WebSocketDisconnect.
_SOCKET_GONE_ERRORS = (asyncio.TimeoutError, OSError, RuntimeError, WebSocketDisconnect)


def _log_socket_error(what: str, e: Exception) -> None:
    """Log a failed send or close by exception type only (never a body or a key): at debug level when
    the socket was closing or gone, as a warning otherwise (a bug, e.g. a socket without close())."""
    if isinstance(e, _SOCKET_GONE_ERRORS):
        logger.debug("%s: %s", what, type(e).__name__)
    else:
        logger.warning("%s: unexpected %s", what, type(e).__name__)


async def _close_socket(ws: WebSocket, code: int, reason: str, timeout_s: float) -> None:
    """Close a socket that may already be closing or gone. Never raises (see _log_socket_error)."""
    try:
        await asyncio.wait_for(ws.close(code=code, reason=reason), timeout=timeout_s)
    except Exception as e:
        _log_socket_error(f"Closing a socket with {code}", e)


async def _close_dropped_listener(ws: WebSocket) -> None:
    """Close a dropped listener's socket with 1013 so the phone reconnects. On a half-open socket this
    takes about 13 s, not LISTENER_CLOSE_TIMEOUT_S (see there), so only a background task awaits it."""
    await _close_socket(ws, LISTENER_SLOW_CLOSE_CODE, "Connection too slow", LISTENER_CLOSE_TIMEOUT_S)


def _detach_listener(session: Session, ws: WebSocket) -> bool:
    """Remove a listener from the room and stop its sender. Returns whether it was still in the room."""
    present = ws in session.listener_ws_set
    session.listener_ws_set.discard(ws)
    outbox = session.listener_outboxes.pop(ws, None)
    if outbox is not None and outbox.task is not asyncio.current_task():
        outbox.task.cancel()
    return present


def _drop_listener(session: Session, ws: WebSocket) -> bool:
    """Detach a listener that can't keep up, close its socket and tell the host, without waiting for
    either: both run in background tasks. Returns whether it was still in the room.

    The close is sent while the listener's own handler is still running: listener_websocket stays in
    receive() until the socket reports the disconnect, which comes only after this close (or the phone's
    own). Keep it that way: uvicorn discards a close sent after the handler has returned (it raises
    RuntimeError and the socket stays open), so the phone would never get 1013.
    """
    if not _detach_listener(session, ws):
        return False
    _track_background_task(_close_dropped_listener(ws))
    _schedule_host_status(session)
    return True


class ListenerOutbox:
    """One listener's bounded outbound queue of (queued_at, send_fn), sent in order by a single sender task."""

    def __init__(self, session: Session, ws: WebSocket) -> None:
        self.queue: asyncio.Queue = asyncio.Queue(maxsize=LISTENER_QUEUE_MAX_FRAMES)
        self.task = _track_background_task(self._run(session, ws))

    def put(self, send_fn: Callable[[WebSocket], Coroutine[Any, Any, None]]) -> None:
        """Queue a frame without waiting. Raises asyncio.QueueFull."""
        self.queue.put_nowait((time.monotonic(), send_fn))

    async def _run(self, session: Session, ws: WebSocket) -> None:
        while True:
            queued_at, send_fn = await self.queue.get()
            waited = time.monotonic() - queued_at
            if waited > LISTENER_MAX_QUEUE_WAIT_S:
                if _drop_listener(session, ws):
                    logger.info("Dropped a listener from %s whose next frame had waited %.1f s", session.id, waited)
                return
            try:
                await asyncio.wait_for(send_fn(ws), timeout=LISTENER_SEND_TIMEOUT_S)
            except Exception as e:
                if _drop_listener(session, ws):
                    logger.log(logging.INFO if isinstance(e, _SOCKET_GONE_ERRORS) else logging.WARNING,
                               "Dropped a slow or disconnected listener from %s (%s)", session.id,
                               "send timed out" if isinstance(e, asyncio.TimeoutError) else type(e).__name__)
                return
            # Detached (the listener left or was dropped) while this send ran. _detach_listener cancels
            # this task, but on Python 3.11 wait_for drops a cancel that arrives just as the send
            # finishes; the task would then wait on an empty queue for good, holding the session and its keys.
            if session.listener_outboxes.get(ws) is not self:
                return


async def _broadcast_raw_to_listeners(
    session: Session,
    send_fn: Callable[[WebSocket], Coroutine[Any, Any, None]],
) -> None:
    """Queue a pre-serialized payload for every listener without waiting for slow ones."""
    if not session or not session.listener_ws_set:
        return

    dropped = 0
    # No await inside this loop, so a listener can't leave between the snapshot and its queue.
    for ws in list(session.listener_ws_set):
        outbox = session.listener_outboxes.get(ws)
        if outbox is None:
            outbox = session.listener_outboxes[ws] = ListenerOutbox(session, ws)
        try:
            outbox.put(send_fn)
        except asyncio.QueueFull:
            dropped += _drop_listener(session, ws)

    if dropped:  # the host hears of it from a background task (_drop_listener): this never waits on it
        logger.info("Dropped %d listener(s) whose send queue was full from %s", dropped, session.id)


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
    *,
    spoken_at: Optional[float] = None,
) -> None:
    """Broadcast audio as an atomic binary WS frame (or JSON captions fallback when audio is absent)."""
    if not session or not session.listener_ws_set:
        return
    meta = dict(metadata)
    if spoken_at is not None:
        meta["spoken_age_ms"] = _compute_spoken_age_ms(spoken_at)
    elif "spoken_age_ms" not in meta:
        meta["spoken_age_ms"] = None
    if audio_data:
        frame = pack_audio_frame({**meta, "type": "audio", "mime": mime_type}, audio_data)
        await _broadcast_raw_to_listeners(session, lambda ws: ws.send_bytes(frame))
    else:
        await broadcast_to_listeners(session, {**meta, "type": "audio", "data": None})


async def notify_host_status(session: Session) -> None:
    """Tell the host how many listeners are connected. Can take up to 5 s on a slow host socket; code
    that must not wait for that (a broadcast, a listener's sender) uses _schedule_host_status."""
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
    except Exception as e:
        _log_socket_error(f"Listener count not sent to the host of {session.id}", e)


def _schedule_host_status(session: Session) -> None:
    """Send the host the listener count from a tracked background task. Coalesced: the update reads
    the count when it is sent, so a burst of drops sends one, and a change while one is being sent is
    followed by one more."""
    session.host_status_due = True
    if session.host_status_task is None or session.host_status_task.done():
        session.host_status_task = _track_background_task(_send_host_status_while_due(session))


async def _send_host_status_while_due(session: Session) -> None:
    while session.host_status_due:
        session.host_status_due = False
        await notify_host_status(session)


def _model_counts(counts: Dict[str, int]) -> str:
    return ",".join(f"{model}({n})" for model, n in counts.items()) or "none"


def _log_usage_line(session: Session, which: str, usage: providers.TokenUsage, voice_models: Dict[str, int],
                    max_behind_s: Optional[float]) -> None:
    # Counts only: answered and failed translations, tokens, the models actually used (answered
    # translations and voice clips per model, e.g. tts-1 after a voice fallback), and the largest
    # listener lag reported (the room's D plus the largest behind_s; see record_listener_lag).
    max_lag = "none" if max_behind_s is None else f"{session.to_dict()['target_delay_s'] + max_behind_s:.1f}"
    logger.info("Translation usage for room %s %s: %s failed=%d translation_models=%s voice_models=%s "
                "max_listener_lag_s=%s",
                session.id, which, usage.summary(), usage.failed, _model_counts(usage.models),
                _model_counts(voice_models), max_lag)


def log_usage_since_last_line(session: Session) -> None:
    """At the end of every host connection: log what the room used since its last usage line, so the
    counts show up within minutes, not only when the room ends (an open tab keeps it for hours) or
    never (a crash). Nothing is logged when nothing was used."""
    usage = session.token_usage.since(session.usage_mark)
    voice = {m: n - session.voice_models_mark.get(m, 0) for m, n in session.voice_models.items()
             if n > session.voice_models_mark.get(m, 0)}
    session.usage_mark = session.token_usage.copy()
    session.voice_models_mark = dict(session.voice_models)
    if usage.requests or usage.failed or voice:
        _log_usage_line(session, "since its last usage line (a host connection ended)", usage, voice,
                        session.listener_lag.max_behind_since_usage_s)
        session.listener_lag.max_behind_since_usage_s = None


def log_session_usage(session: Session) -> None:
    """Log the room's totals once, when the room ends (discarded, or at shutdown); never from a host
    connection's cleanup, which logs only what was used since the last line (log_usage_since_last_line)."""
    if session.usage_logged:
        return
    session.usage_logged = True
    usage = session.token_usage
    if usage.requests or usage.failed:
        _log_usage_line(session, "in total (room ended)", usage, session.voice_models,
                        session.listener_lag.max_behind_s)


def _room_is_idle(session: Session) -> bool:
    """No host, no listeners, and no host connection being set up: that one holds the room's connect
    lock while speech recognition starts (seconds), and then takes the room."""
    return session.host_ws is None and not session.listener_ws_set and not session.connect_lock.locked()


async def discard_session_if_idle(session: Optional[Session], *, force: bool = False) -> bool:
    """Remove a host session that has neither a host nor listeners once its reservation expires (or when forced).
    Never while a host connection is starting up (see _room_is_idle)."""
    if session is None:
        return False
    if not _room_is_idle(session):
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
    log_session_usage(session)
    await session.close_openai_client()
    return True


def _host_gone_too_long(session: Session, now: float) -> bool:
    """Listeners in a room with no host connected or connecting, and no host activity (a connection, or the
    host page checking on its room) for SESSION_IDLE_TTL_SECONDS: one idle phone would keep it forever."""
    return (bool(session.listener_ws_set) and session.host_ws is None and not session.connect_lock.locked()
            and now >= session.reserved_until)


async def end_room_without_host(session: Session) -> bool:
    """End a room whose host is gone (_host_gone_too_long) though listeners remain. Each listener's socket
    is closed with BROADCAST_ENDED_CLOSE_CODE (listener.js shows "Broadcast ended" and doesn't retry) from a
    background task, while its handler still runs (uvicorn drops a close sent after the handler returned);
    then the room ends the normal way. Returns whether it ended."""
    listeners = [ws for ws in list(session.listener_ws_set) if _detach_listener(session, ws)]
    for ws in listeners:
        _track_background_task(_close_socket(ws, BROADCAST_ENDED_CLOSE_CODE, "Broadcast ended",
                                             LISTENER_CLOSE_TIMEOUT_S))
    logger.info("Room %s ended: no host for %d s; %d listener(s) told the broadcast ended",
                session.id, SESSION_IDLE_TTL_SECONDS, len(listeners))
    return await discard_session_if_idle(session, force=True)


async def _cleanup_expired_sessions(now: Optional[float] = None) -> int:
    """Reap idle sessions whose reservation TTL has expired, and end rooms whose host has been gone that
    long while listeners stayed. `now` (time.monotonic's clock) is for tests."""
    now = time.monotonic() if now is None else now
    _prune_recently_ended_codes(now)
    candidates = [s for s in list(sessions.values()) if _room_is_idle(s) and now >= s.reserved_until]
    removed = 0
    for sess in candidates:
        if await discard_session_if_idle(sess, force=True):
            removed += 1
    for sess in list(sessions.values()):
        # Checked right before ending it: a host may have connected while an earlier room was reaped.
        if _host_gone_too_long(sess, now) and await end_room_without_host(sess):
            removed += 1
    return removed


async def _session_sweeper_loop(interval: float = 60.0) -> None:
    """Periodically reap expired idle room reservations and rooms whose host is gone (which also logs their
    usage). A sweep that fails is logged and the next one runs as usual; only a cancel (shutdown) ends the loop."""
    while True:
        await asyncio.sleep(interval)
        try:
            removed = await _cleanup_expired_sessions()
            if removed:
                logger.info("Reaped %d expired idle room(s)", removed)
        except Exception as e:  # not asyncio.CancelledError, a BaseException: shutdown still ends the loop
            logger.error("Session sweeper error (the next sweep runs as usual): %s", type(e).__name__)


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


def extract_speech_timestamps(result: Any, alt: Any) -> Tuple[Optional[float], Optional[float]]:
    """Extract (start_s, end_s) speech timestamps from Deepgram words/result or Soniox result."""
    start_s: Optional[float] = None
    end_s: Optional[float] = None

    words = getattr(alt, "words", None)
    if words:
        for w in words:
            w_start = getattr(w, "start", None)
            if isinstance(w_start, (int, float)):
                start_s = float(w_start)
                break
        for w in reversed(words):
            w_end = getattr(w, "end", None)
            if isinstance(w_end, (int, float)):
                end_s = float(w_end)
                break

    if start_s is None:
        r_start = getattr(result, "start", None)
        if isinstance(r_start, (int, float)):
            start_s = float(r_start)
    if end_s is None and start_s is not None:
        r_dur = getattr(result, "duration", None)
        if isinstance(r_dur, (int, float)) and r_dur >= 0:
            end_s = start_s + float(r_dur)

    if start_s is not None and end_s is not None and end_s < start_s:
        end_s = start_s
    return start_s, end_s


def extract_result_window(result: Any) -> Tuple[Optional[float], Optional[float]]:
    """(start, end) of the audio a recognition result covers: Deepgram's `start` and `start + duration`
    (interim results of one segment share its start), or (None, None). Soniox interims have neither."""
    start = getattr(result, "start", None)
    duration = getattr(result, "duration", None)
    for value in (start, duration):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            return None, None
    if duration < 0:
        return None, None
    return float(start), float(start) + float(duration)


_STT_WEIGHT_SUFFIX_RE = re.compile(r":[-+]?\d+(?:\.\d+)?$")
_KEYTERM_SEP_RE = re.compile(r"[\s\-''’.,/]+")
# A pasted "Token <key>" / "Bearer <key>" header value; the word alone is no key (as providers.test_key).
_KEY_PREFIX_RE = re.compile(r"^(?:Token|Bearer)(?:\s+|$)", re.IGNORECASE)


def clean_api_key(val: Any) -> str:
    """Normalize a user-supplied API key (trim whitespace, matching quotes, and Token/Bearer prefix)."""
    if not isinstance(val, str):
        return ""
    cleaned = val.strip()
    if len(cleaned) >= 2 and cleaned[0] == cleaned[-1] and cleaned[0] in ("'", '"'):
        cleaned = cleaned[1:-1].strip()
    cleaned = _KEY_PREFIX_RE.sub("", cleaned).strip()
    return "" if cleaned == "dummy_key" else cleaned


def _estimate_keyterm_tokens(term: str) -> int:
    """Conservative token estimate for multilingual/hyphenated terms under Nova-3's 500-token cap."""
    separators = len(_KEYTERM_SEP_RE.findall(term))
    return max(1, (len(term) + 2) // 3) + separators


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


def sanitize_deepgram_keyterms(raw: Any) -> List[str]:
    """Select priority-ordered keyterms within Deepgram Nova-3's count, token, and URL-length budgets."""
    candidates = sanitize_stt_keywords(raw, limit=MAX_STT_KEYWORDS)
    out: List[str] = []
    est_tokens = 0
    query_chars = 0
    for term in candidates:
        term_tokens = _estimate_keyterm_tokens(term)
        term_query_chars = len(quote(term, safe="")) + 9  # '&keyterm='
        if (
            len(out) >= MAX_DEEPGRAM_KEYTERMS
            or (est_tokens + term_tokens) > MAX_DEEPGRAM_KEYTERM_EST_TOKENS
            or (query_chars + term_query_chars) > MAX_DEEPGRAM_KEYTERM_QUERY_CHARS
        ):
            break
        out.append(term)
        est_tokens += term_tokens
        query_chars += term_query_chars
    return out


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
    api_keys: Dict[str, str] = {}
    for k, v in raw_keys.items():
        if isinstance(k, str):
            cleaned_key = clean_api_key(v)
            if cleaned_key:
                api_keys[k] = cleaned_key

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
            # "stt_failed": host.html reconnects by itself (a new connection gets a new STT stream)
            await websocket.send_json({"type": "error", "code": "stt_failed", "message": message})
        except Exception:
            pass
    return _send


class _DeepgramFinishNoise(logging.Filter):
    """Drops the one false ERROR the Deepgram SDK (3.x) logs at every normal end of a stream: finish()
    cancels its own listening task, then reports the resulting CancelledError as "tasks cancelled error".
    Every other SDK record (connection closed with an error code, send failures, ...) passes."""

    def filter(self, record: logging.LogRecord) -> bool:
        return not (record.levelno == logging.ERROR and str(record.msg).startswith("tasks cancelled error"))


_DEEPGRAM_FINISH_NOISE = _DeepgramFinishNoise()


def _quiet_deepgram_finish_noise(connection: Any) -> None:
    # The SDK gives each client a logger of its own (not reachable through logging.getLogger), with its
    # own stderr handler, so the filter goes on that logger: it stops the record before both outputs.
    sdk_logger = getattr(connection, "_logger", None)
    if isinstance(sdk_logger, logging.Logger):
        sdk_logger.addFilter(_DEEPGRAM_FINISH_NOISE)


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
    room: str = "",
):
    """Create the configured STT streaming connection (Soniox or Deepgram) with the session's own key.

    Raises ValueError without that key (missing_api_keys refuses such a host first). DeepgramClient("")
    would read DEEPGRAM_API_KEY from the environment, so it is never built without one.
    `room` only labels log lines.
    """
    stt_key = providers.session_key(user_keys, providers.STT_PROVIDER)
    if not stt_key:
        raise ValueError(f"No {providers.STT_PROVIDER} key in the session")
    if providers.STT_PROVIDER == "soniox":
        return providers.SonioxConnection(
            api_key=stt_key,
            language=source_lang_code,
            diarize=diarize,
            interim=interim,
            on_error=on_error,
            stt_keywords=stt_keywords,
            stt_context_text=stt_context_text,
            stt_topic=stt_topic,
            room=room,
        )
    dg_config = DeepgramClientOptions(
        api_key=stt_key,
        verbose=DEEPGRAM_SDK_LOG_LEVEL,  # at DEBUG its loggers log the stream's headers, the key included
        options={"termination_exception_connect": True},
    )
    dg_client = DeepgramClient(stt_key, dg_config)
    connection = dg_client.listen.asyncwebsocket.v("1")
    _quiet_deepgram_finish_noise(connection)
    return connection


def stt_options(dg_lang_code: str, *, diarize: bool, interim: bool) -> LiveOptions:
    return LiveOptions(
        model="nova-3",
        language=dg_lang_code,
        smart_format=True,
        punctuate=True,
        diarize=diarize,
        interim_results=interim,
        endpointing=500,
    )


def stt_addons(stt_keywords: Optional[List[str]]) -> Optional[Dict[str, Any]]:
    """Build Deepgram Nova-3 addons dict for keyterm prompting."""
    if providers.STT_PROVIDER != "deepgram" or not stt_keywords:
        return None
    terms = sanitize_deepgram_keyterms(stt_keywords)
    return {"keyterm": terms} if terms else None


def _extract_ws_handshake_error(exc: Exception) -> Tuple[Optional[int], str]:
    """Extract safe HTTP status code and dg-error header from a WebSocket handshake exception."""
    resp = getattr(exc, "response", None)
    status = getattr(exc, "status_code", None)
    if status is None and resp is not None:
        status = getattr(resp, "status_code", None)
    headers = getattr(resp, "headers", None) or getattr(exc, "headers", None) or {}
    dg_error = ""
    if hasattr(headers, "get"):
        raw_err = headers.get("dg-error") or headers.get("DG-Error") or ""
        if isinstance(raw_err, str):
            dg_error = re.sub(r"\s+", " ", raw_err).strip()[:160]
    return status, dg_error


def _format_deepgram_start_error(status: Optional[int], dg_error: str, exc_name: str) -> str:
    if status == 401:
        return "Deepgram rejected the API key (HTTP 401). Please verify your Deepgram API key in Settings or Guided setup."
    if status in (402, 403):
        return f"Deepgram rejected the API key or account access (HTTP {status}). Check your Deepgram billing and API key permissions."
    if status == 429:
        return "Deepgram rate-limited this connection (HTTP 429). Please wait a moment and try again."
    if status == 400:
        detail = f": {dg_error}" if dg_error else ""
        return f"Deepgram rejected the speech recognition settings (HTTP 400{detail})."
    if isinstance(status, int):
        return f"Deepgram speech recognition failed to connect (HTTP {status}). Please try again in a moment."
    return f"Could not reach Deepgram speech recognition ({exc_name}). Please check your connection and try again."


async def start_stt_connection(
    stt_connection: Any,
    options: LiveOptions,
    addons: Optional[Dict[str, Any]],
) -> Tuple[bool, Optional[str]]:
    """Start STT streaming with safe diagnostics and one Deepgram retry without keyterms on HTTP 400."""
    if providers.STT_PROVIDER != "deepgram":
        connected = await stt_connection.start(options, addons=addons)
        if connected:
            return True, None
        return False, f"Failed to connect to speech recognition ({providers.STT_PROVIDER}). Check the API key."

    try:
        connected = await stt_connection.start(options, addons=addons)
        if connected:
            return True, None
        status, dg_error, exc_name = None, "", "ConnectFailed"
    except Exception as e:
        status, dg_error = _extract_ws_handshake_error(e)
        exc_name = type(e).__name__
        logger.warning(
            "Deepgram STT handshake failed (%s, status=%s, keyterms=%d, dg_error=%s)",
            exc_name,
            status,
            len((addons or {}).get("keyterm") or []),
            dg_error or "none",
        )

    if status in (401, 402, 403, 429):
        return False, _format_deepgram_start_error(status, dg_error, exc_name)

    if addons:
        logger.info("Retrying Deepgram STT handshake without keyterms")
        try:
            connected = await stt_connection.start(options, addons=None)
            if connected:
                return True, None
            status, dg_error, exc_name = None, "", "ConnectFailed"
        except Exception as e:
            status, dg_error = _extract_ws_handshake_error(e)
            exc_name = type(e).__name__
            logger.warning(
                "Deepgram STT retry without keyterms failed (%s, status=%s, dg_error=%s)",
                exc_name,
                status,
                dg_error or "none",
            )

    return False, _format_deepgram_start_error(status, dg_error, exc_name)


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
    on_flush: Callable[[FlushResult], Coroutine[Any, Any, None]],
    interval: float = 0.25,
) -> None:
    """Periodically poll the buffer for clean sentence, true-silence, clause-split, or ceiling flushes."""
    while True:
        try:
            await asyncio.sleep(interval)
            flushed = transcript_buffer.poll_flush()
            if flushed and flushed.content:
                await on_flush(flushed)
        except asyncio.CancelledError:
            raise
        except Exception as e:
            logger.warning("Buffer watchdog error: %s", type(e).__name__)


async def pump_audio(
    websocket: WebSocket,
    on_audio: Callable[[bytes], Coroutine[Any, Any, None]],
    on_message: Callable[[dict], Coroutine[Any, Any, None]],
) -> None:
    """Hand binary audio frames to on_audio and JSON object messages (ping, resume) to on_message, in the
    order they arrive, until the socket closes."""
    while True:
        message = await websocket.receive()
        if message["type"] == "websocket.disconnect":
            break
        raw_bytes = message.get("bytes")
        if raw_bytes is not None:
            await on_audio(raw_bytes)
            continue
        raw_text = message.get("text")
        if raw_text is not None:
            try:
                data = json.loads(raw_text)
                if isinstance(data, dict):
                    await on_message(data)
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
    print("API keys: strict BYOK - every provider key comes from the user's session; the server never uses its own")
    ignored_env_keys = provider_key_env_vars()
    if ignored_env_keys:
        logger.warning(
            "Ignoring provider keys set in the environment: %s. The server never uses its own provider "
            "keys (strict BYOK); these variables can be deleted.",
            ", ".join(ignored_env_keys),
        )
    print(
        f"Tier: {d['tier'].upper()}  |  speech-to-text: {d['stt_provider']}  |  "
        f"translation: {d['translation_model']}  |  default voice service: {d['tts_provider']}"
    )
    providers.openai_http_client()  # build the shared pool now, so no room's first request waits for it
    sweeper_task = asyncio.create_task(_session_sweeper_loop())
    try:
        yield
    finally:
        sweeper_task.cancel()
        await asyncio.gather(sweeper_task, return_exceptions=True)
        # Stop all active session processors and close clients
        all_sessions = list(sessions.values())
        sessions.clear()
        _recently_ended_codes.clear()
        for sess in all_sessions:
            sess.processor.stop()
            log_session_usage(sess)
            await sess.close_openai_client()
        await _cancel_background_tasks()  # listener senders, socket and stream closes, status updates, limit watchers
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


def rooms_per_host_message() -> str:
    """POST /api/sessions's refusal past MAX_ROOMS_PER_HOST (host.html shows it)."""
    rooms = "room" if MAX_ROOMS_PER_HOST == 1 else "rooms"
    return (f"You already have {MAX_ROOMS_PER_HOST} {rooms} in use (a broadcast or listeners in each), the "
            "most one account can hold. Keep using one of them, or wait until its listeners leave, then try again.")


@app.post("/api/sessions")
async def create_or_resume_session(
    request: Request,
    authorization: Optional[str] = Header(default=None),
    x_host_secret: Optional[str] = Header(default=None),
):
    """Allocate a server-generated 6-digit room code (or resume an owned pending room)."""
    ip = _client_key(request)
    host_uid = await _authenticate_host_http(request, authorization)
    # Counted only after the sign-in check, so other devices' failing requests can't use up the budget.
    if not _session_create_limiter.allow(ip):
        raise HTTPException(status_code=429, detail="Too many room requests. Please wait a minute.")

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
            if old is not None and _room_is_idle(old) and _is_session_owner(old, host_uid, provided_secret):
                await discard_session_if_idle(old, force=True)

        # 4. Cap the owner's rooms: idle pending ones (MAX_PENDING_SESSIONS_PER_HOST) and all of them, live
        # or not (MAX_ROOMS_PER_HOST). The oldest idle ones (no host, no listeners; a room whose host is
        # connecting is not idle) are evicted to make room; past that, rooms in use are refused.
        owner_key = host_uid or ip
        owned = [
            s for s in sessions.values()
            if ((s.owner_uid == owner_key) if host_uid else (s.owner_uid is None and s.owner_ip == owner_key))
        ]
        owned_idle = sorted((s for s in owned if _room_is_idle(s)), key=lambda s: s.created_at)
        evict = max(len(owned_idle) - MAX_PENDING_SESSIONS_PER_HOST + 1, len(owned) - MAX_ROOMS_PER_HOST + 1, 0)
        evicted = 0
        for stale in owned_idle[:evict]:
            if await discard_session_if_idle(stale, force=True):
                evicted += 1
        if len(owned) - evicted >= MAX_ROOMS_PER_HOST:
            raise HTTPException(status_code=429, detail=rooms_per_host_message())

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


@app.delete("/api/sessions/{session_id}")
async def end_owned_session(
    request: Request,
    session_id: str,
    authorization: Optional[str] = Header(default=None),
    x_host_secret: Optional[str] = Header(default=None),
):
    """End an owned room nobody is using (no host connected, no listeners) now, instead of when its
    reservation runs out (verify_security.py cleans up with it). 409 while it's in use; 404 unless owned."""
    host_uid = await _authenticate_host_http(request, authorization)
    validated = validate_session_id(session_id)
    session = get_session(validated)
    if not session or not _is_session_owner(session, host_uid, (x_host_secret or "").strip()):
        raise HTTPException(status_code=404, detail="Room not found")
    if not await discard_session_if_idle(session, force=True):
        raise HTTPException(status_code=409, detail="The room is in use (a broadcast or listeners).")
    logger.info("Host Mode: Room %s ended by its owner", validated)
    return {"ended": True}


@app.get("/api/session/{session_id}")
async def get_session_info(request: Request, session_id: str):
    """Minimal public session existence/liveness probe with strict failed-lookup throttling."""
    ip = _client_key(request)
    if not _session_info_limiter.allow(ip):
        raise HTTPException(status_code=429, detail="Too many requests")
    validated = validate_session_id(session_id)
    if _listener_lookup_blocked(ip, validated):
        raise HTTPException(status_code=429, detail="Too many requests")
    session = get_session(validated)
    if not session:
        _record_listener_miss(ip)
        raise HTTPException(status_code=404, detail="Session not found")
    return {"exists": True, "is_live": session.is_live}


@app.get("/api/config")
async def get_public_config():
    """Public, non-secret settings the web pages need."""
    return {
        "host_login_required": HOST_LOGIN_REQUIRED,
        "buffer_ceiling_s": DEFAULT_BUFFER_CEILING_S,
        "processing_allowance_s": PROCESSING_ALLOWANCE_S,
        "target_delay_s": compute_target_delay_s(),
        **providers.describe(),
    }


@app.post("/api/keys/test")
async def test_api_key(
    request: Request,
    service: str,
    x_api_key: Optional[str] = Header(default=None),
):
    """Check that an API key works (used by the guided setup page)."""
    if service not in ("deepgram", "openai", "elevenlabs", "gemini"):
        raise HTTPException(status_code=400, detail="Unknown service")

    if not _key_test_limiter.allow(_client_key(request)):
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
    service: str = providers.TTS_PROVIDER,
    refresh: bool = False,
    x_api_key: Optional[str] = Header(default=None),
):
    """Get available voices for a specific TTS service, using only the caller's own key (X-API-Key)."""
    if not _voices_limiter.allow(_client_key(request)):
        raise HTTPException(status_code=429, detail="Too many requests")

    service = (service or "").strip().lower()
    if service not in ALLOWED_TTS_SERVICES:
        raise HTTPException(status_code=400, detail="Unknown service")

    api_key = clean_api_key(x_api_key) or None
    if not api_key:
        # Strict BYOK, for every service: no key of the caller's own, no voices.
        return {"voices": [], "error": "API key required"}

    if service == "elevenlabs":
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
        voices = None if refresh else get_cached_voices("inworld", api_key)
        if voices is None:
            voices = _voices_to_dicts(await providers.inworld_voices(api_key))
            set_cached_voices("inworld", api_key, voices)
        return {"voices": voices}

    return {"voices": []}


# ============== WebSocket Routes ==============


@app.websocket("/ws/listener/{session_id}")
async def listener_websocket(websocket: WebSocket, session_id: str):
    """WebSocket endpoint for listeners."""
    if not is_ws_origin_allowed(websocket):
        await websocket.accept()
        await websocket.close(code=4403, reason="Origin not allowed")
        return

    ip = _client_key(websocket)
    if not _acquire_ip_ws_slot(ip, listener=True):
        await websocket.accept()
        await websocket.close(code=4029, reason="Too many connections")
        return

    session: Optional[Session] = None
    added = False
    admitted = False  # counted by _listener_join_rate
    try:
        try:
            session_id = validate_session_id(session_id)
        except HTTPException:
            await websocket.accept()
            await websocket.close(code=4000, reason="Invalid room code")
            return

        if _listener_lookup_blocked(ip, session_id):
            await websocket.accept()
            await websocket.close(code=4029, reason="Too many invalid attempts. Please wait a minute.")
            return

        session = get_session(session_id)
        if not session:
            _record_listener_miss(ip)
            await websocket.accept()
            await websocket.close(code=4004, reason="Session not found")
            return

        # 4029 for each: listener.js retries it after 15 s, 30 s, then every minute.
        if len(session.listener_ws_set) >= MAX_LISTENERS_PER_SESSION:
            await websocket.accept()
            await websocket.close(code=4029, reason="Session is full")
            return
        if _listener_total() >= MAX_LISTENERS_TOTAL:
            await websocket.accept()
            await websocket.close(code=4029, reason="Server is full")
            return
        if not _listener_join_rate.admit(ip):
            await websocket.accept()
            await websocket.close(code=4029, reason="Too many new connections from this network")
            return
        admitted = True

        await websocket.accept()
        session.listener_ws_set.add(websocket)
        session.had_activity = True
        added = True
        _recent_listener_joins.record(ip, session_id)

        _schedule_host_status(session)  # never waits on a slow host socket: session_info goes out now
        logger.info("Listener connected to %s (%d total)", session_id, len(session.listener_ws_set))

        await websocket.send_json({
            "type": "session_info",
            "session": session.to_dict(),
        })
        for notice in session.processor.fault_notices():
            await websocket.send_json(notice)
        if session.broadcast_ended:
            await websocket.send_json(BROADCAST_ENDED_LISTENER_STATUS)
        elif session.auto_paused and session.host_ws is not None:
            await websocket.send_json(AUTO_PAUSED_LISTENER_STATUS)

        # Return only once the socket reports the disconnect (or a send on it fails). The server may
        # drop this listener and close its socket from a background task (_drop_listener); uvicorn
        # discards a close sent after this handler has returned, so the phone would never get 1013.
        listener_id = next(_listener_lag_ids)
        lag_message_at: Optional[float] = None
        while True:
            try:
                message = await asyncio.wait_for(websocket.receive(), timeout=30.0)
                if message["type"] == "websocket.disconnect":
                    break
                text = message.get("text") if message.get("type") == "websocket.receive" else None
                if text == "ping":
                    try:
                        await websocket.send_text("pong")
                    except Exception:
                        break  # closing, e.g. the server dropped this listener as too slow
                elif isinstance(text, str) and len(text) <= LAG_REPORT_MAX_CHARS:
                    # A lag report. Any other short text counts against the same limit, so this socket
                    # gets at most one message read every LAG_REPORT_MIN_INTERVAL_S; the rest is ignored.
                    now = time.monotonic()
                    if lag_message_at is None or now - lag_message_at >= LAG_REPORT_MIN_INTERVAL_S:
                        lag_message_at = now
                        report = parse_lag_report(text)
                        if report is not None:
                            record_listener_lag(session, listener_id, report, now)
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
            _detach_listener(session, websocket)  # no-op for the set if the server already dropped it
            logger.info("Listener disconnected from %s (%d remaining)", session.id, len(session.listener_ws_set))
            _schedule_host_status(session)
            if sessions.get(session.id) is session:  # not after the room ended (end_room_without_host)
                await discard_session_if_idle(session)
        if admitted:
            _listener_join_rate.leave(ip)
        _release_ip_ws_slot(ip, listener=True)


# The newest host connection from the room's owner takes the room over: a reconnect after a drop
# (the old socket may be half-open for up to about 90 s: uvicorn pings every 30 s and waits 60 s),
# or the host moving to another tab or device. The replaced connection is closed with
# HOST_TAKEOVER_CLOSE_CODE, and so is an older connection that reaches the room after a newer one
# took it. The host page shows "continued in another tab or device" for that code and doesn't
# reconnect, so two tabs never fight over a room.
HOST_TAKEOVER_CLOSE_CODE = 4010
HOST_TAKEOVER_CLOSE_REASON = "Taken over by a new connection"
HOST_CLOSE_TIMEOUT_S = 3.0
_host_connection_ids = itertools.count(1)  # arrival order of host connections
ROOM_UNAVAILABLE_ERROR = {
    "type": "error",
    "code": "session_not_found",
    "message": "This room code has expired or is unavailable. Please generate a new room code.",
}


async def _close_host_socket(ws: WebSocket, code: int = HOST_TAKEOVER_CLOSE_CODE,
                             reason: str = HOST_TAKEOVER_CLOSE_REASON) -> None:
    """Close a host socket that can't have the room (taken over, superseded or refused). Never raises
    (the socket may already be closed).

    Not really bounded by HOST_CLOSE_TIMEOUT_S: with uvicorn's websockets 12, a half-open socket's
    close ignores the cancel and finishes its own closing handshake, about 13 s in all, and the ASGI
    layer gives no way to abort the connection sooner. So it is never awaited under the room's connect
    lock: a replaced socket is closed in a tracked background task, and a refused connection's own
    handler closes it after leaving the lock (the server drops a close sent after the handler returned).
    """
    await _close_socket(ws, code, reason, HOST_CLOSE_TIMEOUT_S)


def _broadcast_now() -> float:
    """The clock of a broadcast's limits (Session.broadcast_started_at, last_speech_at); tests replace it."""
    return time.monotonic()


def broadcast_limit_due(session: Session, now: float) -> Optional[str]:
    """What the room's host connection must do now: "end" (MAX_BROADCAST_S since the broadcast's Start,
    paused or not), "pause" (AUTO_PAUSE_SILENCE_S since the last recognised speech), or None."""
    if session.broadcast_started_at is None or session.broadcast_ended:
        return None
    if now - session.broadcast_started_at >= MAX_BROADCAST_S:
        return "end"
    if not session.auto_paused and now - session.last_speech_at >= AUTO_PAUSE_SILENCE_S:
        return "pause"
    return None


def _duration_text(seconds: int) -> str:
    """6 hours, 15 minutes, 20 seconds (host-page.js formatDuration says it the same way)."""
    for size, unit in ((3600, "hour"), (60, "minute")):
        if seconds >= size and seconds % size == 0:
            n = seconds // size
            return f"{n} {unit}{'' if n == 1 else 's'}"
    return f"{seconds} second{'' if seconds == 1 else 's'}"


def auto_paused_message() -> dict:
    """To the host when its room auto-pauses, and after "ready" when it connects to a paused room."""
    return {"type": "auto_paused", "reason": "no_speech", "after_s": AUTO_PAUSE_SILENCE_S}


def broadcast_ended_message() -> dict:
    """To the host at MAX_BROADCAST_S (then its socket is closed with BROADCAST_ENDED_CLOSE_CODE)."""
    return {
        "type": "broadcast_ended",
        "reason": "max_duration",
        "after_s": MAX_BROADCAST_S,
        "message": (f"The broadcast ended after {_duration_text(MAX_BROADCAST_S)}, the longest one broadcast can "
                    "run. Press Start broadcast to begin a new one."),
    }


# To listeners: the room auto-paused (listener.js shows the text), or the broadcast ended at its cap
# (`ended`: "Broadcast ended"; the socket stays open, and a new Start in the room goes live for them).
AUTO_PAUSED_LISTENER_STATUS = {"type": "status", "is_live": False, "message": "Host paused — waiting"}
BROADCAST_ENDED_LISTENER_STATUS = {"type": "status", "is_live": False, "ended": True,
                                   "message": "The broadcast has ended."}


async def _finish_stt_stream(stream: Any) -> None:
    """Close a speech-recognition stream nobody sends audio to any more (an auto-pause, a failed Resume)."""
    try:
        await stream.finish()
    except Exception as e:
        logger.debug("Closing a speech-recognition stream: %s", type(e).__name__)


@app.websocket("/ws/host/{session_id}")
async def host_broadcast_ws(websocket: WebSocket, session_id: str):
    """WebSocket endpoint for Host Mode broadcasting from browser."""
    conn_id = next(_host_connection_ids)
    if not is_ws_origin_allowed(websocket):
        await websocket.accept()
        await websocket.close(code=4403, reason="Origin not allowed")
        return

    ip = _client_key(websocket)
    if not _acquire_ip_ws_slot(ip):
        await websocket.accept()
        await websocket.close(code=4029, reason="Too many connections")
        return

    # The current speech-recognition stream: None while the room is auto-paused (audio is dropped then)
    stt_connection = None
    session: Optional[Session] = None
    transcript_buffer: Optional[TranslationBuffer] = None
    watchdog_task: Optional[asyncio.Task] = None
    keepalive_task: Optional[asyncio.Task] = None
    limits_task: Optional[asyncio.Task] = None
    stt_closing = False
    stt_error_sent = False
    stt_dead_event = asyncio.Event()
    # (close code, reason) for a connection refused under the connect lock; closed in `finally`,
    # after the lock is released, so the owner's next connection never waits on that close.
    refused_close: Optional[Tuple[int, str]] = None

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

        # Host authentication: the token is checked first, so only a failing one is ever refused
        host_uid: Optional[str] = None
        if HOST_LOGIN_REQUIRED:
            try:
                host_uid, too_many_failures, email_not_verified = await _verify_host_login(ip, config_msg.get("id_token"))
            except HostLoginUnavailable:
                # Not a refusal: the page tries again (a live broadcast reconnects by itself).
                await websocket.send_json({
                    "type": "error",
                    "code": "login_unavailable",
                    "message": HOST_LOGIN_UNAVAILABLE_MESSAGE,
                })
                await websocket.close(code=1013, reason="Sign-in check unavailable")
                return
            if too_many_failures:
                await websocket.send_json({
                    "type": "error",
                    "code": "login_required",
                    "message": HOST_LOGIN_FAILURES_MESSAGE,
                })
                await websocket.close(code=4429, reason="Too many auth failures")
                return
            if not host_uid:
                logger.warning("Host Mode: Rejected unauthenticated host for session %s", session_id)
                await websocket.send_json({
                    "type": "error",
                    "code": "login_required",
                    "message": HOST_EMAIL_NOT_VERIFIED_MESSAGE if email_not_verified else
                    "Please sign in to host a session. If you are signed in, sign out and back in, then try again.",
                })
                await websocket.close(code=4001, reason="Login required")
                return

        # Strict BYOK: the session's own key for every provider it uses, never one of the server's.
        user_keys = parsed["api_keys"]
        wanted_tts_service = requested_tts_service(config_msg.get("tts_service"))
        tts_service = resolve_tts_service(wanted_tts_service, user_keys)
        missing_keys = missing_api_keys(user_keys, tts_service)
        if missing_keys:
            await websocket.send_json({"type": "error", "message": missing_keys_message(missing_keys)})
            await websocket.close(code=4003, reason="Missing API Keys")
            return

        user_context = parsed["context"]
        profile_name = parsed["profile_name"]
        stt_keywords = parsed["stt_keywords"]
        source_lang_code, target_lang_code, source_lang_name, target_lang_name, dg_lang_code = resolve_langs(config_msg)

        raw_speed = config_msg.get("tts_speed", 1.0)
        try:
            tts_speed = max(0.7, min(1.3, float(raw_speed)))
        except (TypeError, ValueError):
            tts_speed = 1.0

        transcript_buffer = TranslationBuffer()
        current_speaker = 0
        pending_speaker_candidate: Optional[int] = None

        send_stt_error = make_stt_error_sender(websocket)

        async def _report_stt_failure(message: str) -> None:
            nonlocal stt_error_sent
            if stt_closing or stt_error_sent or stt_connection is None:  # None: closed by an auto-pause
                return
            stt_error_sent = True
            stt_dead_event.set()
            await send_stt_error(message)

        async def enqueue_segment(flushed: FlushResult) -> None:
            if session is not None and flushed.content:
                await session.processor.enqueue(
                    flushed.content,
                    flushed.speaker_id,
                    source_span_s=flushed.source_span_s,
                    ends_sentence=flushed.ends_sentence,
                    src_start_s=flushed.src_start_s,
                    src_end_s=flushed.src_end_s,
                    speaker_gap_s=flushed.speaker_gap_s,
                    spoken_at=flushed.spoken_at,
                    host_conn_id=conn_id,
                )

        async def on_transcript(self, result, **kwargs):
            nonlocal current_speaker, pending_speaker_candidate
            if session is None or transcript_buffer is None:
                return
            alt = result.channel.alternatives[0]
            transcript = alt.transcript
            if not transcript:
                return

            # Mark active speech on EVERY interim or final so active phrases never trigger false silence
            # flushes. An interim's audio window also dates its segment's speech (the final's goes to add_segment).
            is_final = bool(getattr(result, "is_final", True))
            window_start_s, window_end_s = extract_result_window(result)

            if not is_final:
                transcript_buffer.mark_activity(window_start_s, window_end_s)
                buffer_content = transcript_buffer.get_buffer_content()
                draft_text = f"{buffer_content} {transcript}" if buffer_content else transcript
                try:
                    await websocket.send_json({
                        "type": "transcript",
                        "text": draft_text,
                        "speaker": get_speaker_name(current_speaker, session=session),
                        "interim": True,
                    })
                except Exception:
                    pass
                return

            transcript_buffer.mark_activity()
            if is_recognised_speech(transcript):
                session.last_speech_at = _broadcast_now()  # the auto-pause counts from here
            speaker_id = extract_speaker_id(alt, default=current_speaker)
            # Diarization flicker guard: require >= 8 words or 2 consecutive final segments from the candidate speaker
            if speaker_id != current_speaker:
                seg_words = _effective_word_units(transcript)
                confirmed = seg_words >= 8 or speaker_id == pending_speaker_candidate
                if confirmed:
                    pending_speaker_candidate = None
                    if transcript_buffer.has_pending():
                        prev_flushed = transcript_buffer.flush_with_meta(force_all=True)
                        if prev_flushed.content:
                            await enqueue_segment(prev_flushed)
                    current_speaker = speaker_id
                else:
                    pending_speaker_candidate = speaker_id
                    speaker_id = current_speaker
            else:
                pending_speaker_candidate = None

            speaker_name = get_speaker_name(speaker_id, session=session)

            src_start_s, src_end_s = extract_speech_timestamps(result, alt)
            transcript_buffer.add_segment(transcript, speaker_id, start_s=src_start_s, end_s=src_end_s,
                                          window_start_s=window_start_s, window_end_s=window_end_s)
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

            flushed = transcript_buffer.poll_flush()
            if flushed and flushed.content:
                await enqueue_segment(flushed)

        # Both SDKs pass the stream first: a stream that is no longer the current one (closed by an
        # auto-pause, also after a Resume opened the next) failing or closing is not a failure.
        async def on_stt_error(conn=None, *args, **kwargs):
            if conn is None or conn is stt_connection:
                await _report_stt_failure(f"Speech recognition error ({providers.STT_PROVIDER}).")

        async def on_stt_close(conn=None, *args, **kwargs):
            if conn is None or conn is stt_connection:
                await _report_stt_failure(f"Speech recognition disconnected ({providers.STT_PROVIDER}).")

        async def open_stt() -> Optional[str]:
            """Open a speech-recognition stream with this connection's settings (at connect, and again on
            Resume) and make it the current one. Returns None, or the error for the host."""
            nonlocal stt_connection, stt_error_sent
            stt_error_sent = False
            stt_dead_event.clear()
            conn = make_stt(
                user_keys,
                source_lang_code,
                diarize=True,
                interim=True,
                on_error=_report_stt_failure,
                stt_keywords=stt_keywords,
                stt_context_text=user_context,
                stt_topic=profile_name,
                room=session_id,
            )
            conn.on(LiveTranscriptionEvents.Transcript, on_transcript)
            conn.on(LiveTranscriptionEvents.Error, on_stt_error)
            conn.on(LiveTranscriptionEvents.Close, on_stt_close)
            stt_connection = conn  # before the handshake, so a failure it reports counts
            options = stt_options(dg_lang_code, diarize=True, interim=True)
            connected, stt_err = await start_stt_connection(conn, options, stt_addons(stt_keywords))
            if connected:
                return None
            return stt_err or f"Failed to connect to speech recognition ({providers.STT_PROVIDER}). Check the API key."

        def start_keepalive() -> None:
            nonlocal keepalive_task
            if providers.STT_PROVIDER == "deepgram" and stt_connection is not None:
                keepalive_task = asyncio.create_task(_deepgram_keepalive_loop(stt_connection))

        def detach_stt() -> Any:
            """Stop using the current stream (audio is dropped from now on) and return it, to be closed."""
            nonlocal stt_connection, keepalive_task
            conn, stt_connection = stt_connection, None
            if keepalive_task is not None and not keepalive_task.done():
                keepalive_task.cancel()
            keepalive_task = None
            return conn

        async def forward_audio(data: bytes) -> None:
            conn = stt_connection
            if conn is None or stt_dead_event.is_set():
                return  # auto-paused, or the stream failed (the page is reconnecting)
            try:
                await conn.send(data)
            except Exception:
                if conn is stt_connection:
                    raise
                # an auto-pause closed the stream while this frame was on its way

        async def resume_broadcast() -> None:
            """The host pressed Resume: a new speech-recognition stream with the same settings, then live.
            If it can't start (key, credit, network), the host gets the start error the way a connect
            does (stt_unavailable), and the room stays paused."""
            failed = None
            async with connect_lock:  # not while a takeover or an auto-pause is under way
                if session.host_ws is not websocket or not session.auto_paused or session.broadcast_ended:
                    return
                try:
                    err = await open_stt()
                except Exception as e:
                    logger.warning("Host Mode: Room %s: speech recognition did not reopen (%s)", session_id, type(e).__name__)
                    err = f"Failed to connect to speech recognition ({providers.STT_PROVIDER}). Please try again."
                if err is None:
                    session.auto_paused = False
                    session.is_live = True
                    session.last_speech_at = _broadcast_now()
                    session.touch()
                    session.processor.break_continuity()
                    start_keepalive()
                else:
                    failed = detach_stt()
            if err is not None:
                if failed is not None:
                    _track_background_task(_finish_stt_stream(failed))
                logger.info("Host Mode: Room %s stays paused: speech recognition could not reopen", session_id)
                await websocket.send_json({"type": "error", "code": "stt_unavailable", "message": err})
                return
            logger.info("Host Mode: Room %s resumed by the host", session_id)
            await websocket.send_json({"type": "resumed"})
            await broadcast_to_listeners(session, {"type": "status", "is_live": True})
            await session.processor.resend_faults()

        async def watch_broadcast_limits() -> None:
            """The auto-pause and the cap, checked every BROADCAST_LIMITS_TICK_S while this connection owns
            the room (after a takeover the newer connection's own watcher does it)."""
            while True:
                await asyncio.sleep(BROADCAST_LIMITS_TICK_S)
                if session.host_ws is not websocket:
                    return
                if broadcast_limit_due(session, _broadcast_now()) is None:
                    continue
                async with connect_lock:  # not while a takeover or a Resume is under way
                    if session.host_ws is not websocket:
                        return
                    action = broadcast_limit_due(session, _broadcast_now())  # a Resume may have come first
                    if action is None:
                        continue
                    stream = detach_stt()
                    if stream is not None:
                        _track_background_task(_finish_stt_stream(stream))
                    session.is_live = False
                    if action == "end":
                        session.broadcast_ended = True
                        session.auto_paused = False
                    else:
                        session.auto_paused = True
                if action == "pause":
                    logger.info("Host Mode: Room %s auto-paused after %d s without speech; speech recognition "
                                "closed until the host resumes", session_id, AUTO_PAUSE_SILENCE_S)
                    try:
                        await websocket.send_json(auto_paused_message())
                    except Exception as e:
                        _log_socket_error(f"Auto-pause not sent to the host of {session_id}", e)
                    await broadcast_to_listeners(session, AUTO_PAUSED_LISTENER_STATUS)
                    continue
                logger.info("Host Mode: Room %s's broadcast ended at its %d s limit", session_id, MAX_BROADCAST_S)
                try:
                    await websocket.send_json(broadcast_ended_message())
                except Exception as e:
                    _log_socket_error(f"Broadcast end not sent to the host of {session_id}", e)
                await broadcast_to_listeners(session, BROADCAST_ENDED_LISTENER_STATUS)
                # Sent while this connection's handler still waits in receive(), which then returns. Its own
                # task, so the handler's cleanup never waits on a slow close (see _close_host_socket).
                _track_background_task(_close_host_socket(websocket, BROADCAST_ENDED_CLOSE_CODE, "Broadcast ended"))
                return

        async def handle_message(data: dict) -> None:
            kind = data.get("type")
            if kind == "ping":
                await websocket.send_json({
                    "type": "pong",
                    "listener_count": len(session.listener_ws_set) if session else 0,
                })
            elif kind == "resume":
                await resume_broadcast()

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
                refused_close = (4004, "Room unavailable")
                await websocket.send_json(ROOM_UNAVAILABLE_ERROR)
                return

            if conn_id < existing.host_conn_id:
                # A newer connection from this owner took the room while this one was still being
                # set up (e.g. a slow sign-in check). This one is stale: it must not take the room back.
                logger.info("Host Mode: Refused a superseded host connection for room %s", session_id)
                refused_close = (HOST_TAKEOVER_CLOSE_CODE, HOST_TAKEOVER_CLOSE_REASON)
                return

            # A Start begins a broadcast. The host page's automatic reconnects (config "reconnect") and a
            # takeover of a connected host continue it: its cap keeps counting and an auto-pause stays.
            reconnecting = config_msg.get("reconnect") is True
            if existing.broadcast_ended and reconnecting:
                # The page missed the end at the cap and reconnects by itself: tell it again, never restart.
                logger.info("Host Mode: Refused a reconnect to room %s: its broadcast ended at the limit", session_id)
                refused_close = (BROADCAST_ENDED_CLOSE_CODE, "Broadcast ended")
                await websocket.send_json(broadcast_ended_message())
                return
            new_broadcast = existing.broadcast_ended or existing.broadcast_started_at is None or (
                existing.host_ws is None and not reconnecting)
            paused = existing.auto_paused and not new_broadcast

            # A paused room's connection opens no speech-recognition stream until the host presses Resume.
            if not paused:
                stt_err = await open_stt()
                if stt_err is not None:
                    await websocket.send_json({"type": "error", "code": "stt_unavailable", "message": stt_err})
                    return

            if sessions.get(session_id) is not existing:
                # The room ended during the handshake (e.g. at shutdown; a room isn't discarded while
                # its connect lock is held). Never go live on a room listeners can't reach.
                logger.warning("Host Mode: Room %s ended while speech recognition was starting", session_id)
                refused_close = (4004, "Room unavailable")
                await websocket.send_json(ROOM_UNAVAILABLE_ERROR)
                return

            # Same owner, newer connection: take the room over. The old connection keeps its own
            # cleanup (STT, pending text), but no longer touches the room's ownership (see finally).
            replaced_ws = existing.host_ws
            session = existing
            if "name" in config_msg:
                session.name = sanitize_session_name(config_msg.get("name", ""))
            session.source_lang = source_lang_code
            session.target_lang = target_lang_code
            session.source_lang_name = source_lang_name
            session.target_lang_name = target_lang_name
            if new_broadcast:
                started = _broadcast_now()
                session.broadcast_started_at = started
                session.last_speech_at = started
                session.auto_paused = False
                session.broadcast_ended = False
            session.is_live = not paused
            session.had_activity = True
            session.touch()

            session.host_ws = websocket
            session.host_conn_id = conn_id
            if replaced_ws is not None:
                logger.info("Host Mode: A new connection took over room %s", session_id)
                _track_background_task(_close_host_socket(replaced_ws))
            if host_uid:
                session.owner_uid = host_uid

            session.api_keys = user_keys
            # The earlier translations are context only in the same languages (kept across a plain reconnect)
            previous_langs = (session.config.get("source_lang"), session.config.get("target_lang"))
            if previous_langs != (source_lang_code, target_lang_code):
                session.processor.forget_context()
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
                "buffer_ceiling_s": transcript_buffer.timeout_seconds,
            }
            if user_context:
                session.config["user_context"] = user_context

            # A new connection may bring new keys: forget earlier failures (re-detected on the next one)
            session.processor.reset_faults()

            # Reset speaker_map cleanly so prior voice engines never leak across reconnects
            session.speaker_map.clear()
            if parsed["speakers"]:
                session.speaker_map.update(parsed["speakers"])
            elif parsed["voice_id"]:
                session.speaker_map[0] = parsed["voice_id"]

        logger.info("Host Mode: Broadcasting room %s (%s -> %s)%s", session_id, source_lang_code, target_lang_code,
                    ", auto-paused until the host resumes" if paused else "")
        await websocket.send_json({
            "type": "ready",
            "session_id": session_id,
            "name": session.name,
            "listener_count": len(session.listener_ws_set),
            "paused": paused,  # host-page.js starts no recorder then; Resume does
        })
        if paused:
            await websocket.send_json(auto_paused_message())
        if tts_service != wanted_tts_service:
            await websocket.send_json({"type": "warning", "message": voice_fallback_message(wanted_tts_service)})
        await notify_host_status(session)
        if session.listener_ws_set:
            await broadcast_to_listeners(session, {"type": "session_info", "session": session.to_dict()})
        await broadcast_to_listeners(session, AUTO_PAUSED_LISTENER_STATUS if paused else {"type": "status", "is_live": True})
        await session.processor.resend_faults()

        watchdog_task = asyncio.create_task(_buffer_watchdog_loop(transcript_buffer, enqueue_segment))
        start_keepalive()
        limits_task = _track_background_task(watch_broadcast_limits())

        await pump_audio(websocket, forward_audio, handle_message)

    except WebSocketDisconnect:
        logger.info("Host Mode: Client disconnected from session %s", session_id)
    except Exception as e:
        if session is not None and session.host_ws is not websocket:
            # Taken over while still starting up: sending on the closed socket failed.
            logger.info("Host Mode: Replaced connection for %s ended (%s)", session_id, type(e).__name__)
        else:
            logger.error("Host Mode error (%s): %s", session_id, type(e).__name__)
            try:
                await websocket.send_json({
                    "type": "error",
                    "code": "server_error",
                    "message": "Something went wrong on the server. Please try again.",
                })
            except Exception:
                pass
    finally:
        # Release session ownership immediately BEFORE slow STT finish() so the host can reconnect.
        # After a takeover the room belongs to the newer connection: leave its state alone.
        was_owner = session is not None and session.host_ws is websocket
        if was_owner:
            session.is_live = False
            session.host_ws = None
            session.touch()

        stt_closing = True
        own_tasks = [t for t in (watchdog_task, keepalive_task, limits_task) if t is not None]
        for t in own_tasks:
            if not t.done():
                t.cancel()
        if own_tasks:
            await asyncio.gather(*own_tasks, return_exceptions=True)

        if stt_connection is not None:
            try:
                await stt_connection.finish()
            except Exception:
                pass

        # Flush any trailing buffered text, so the last sentence is translated (also after a takeover:
        # session is set only once this connection owned the room, and it's its speech). Also with no
        # listener connected: the host page (a takeover's, or a reconnect's) shows it, and it is the
        # next chunk's context. It costs only this text; with nobody listening, no voice is made.
        if session is not None and transcript_buffer is not None and transcript_buffer.has_pending():
            trailing = transcript_buffer.flush_with_meta(force_all=True)
            if trailing.content:
                await session.processor.enqueue(
                    trailing.content,
                    trailing.speaker_id,
                    source_span_s=trailing.source_span_s,
                    ends_sentence=trailing.ends_sentence,
                    src_start_s=trailing.src_start_s,
                    src_end_s=trailing.src_end_s,
                    speaker_gap_s=trailing.speaker_gap_s,
                    spoken_at=trailing.spoken_at,
                    host_conn_id=conn_id,
                )

        if session is not None:
            log_usage_since_last_line(session)

        # "Paused" only if no connection owns the room by now. After a takeover, or a reconnect that
        # finished while this one was closing, listeners are hearing the newer connection. After the
        # broadcast cap they were already told it ended.
        if session is not None and session.host_ws is None:
            if not session.broadcast_ended:
                await broadcast_to_listeners(session, {
                    "type": "status",
                    "is_live": False,
                    "message": "The speaker has paused or ended the session.",
                })
            await discard_session_if_idle(session)

        if refused_close is not None:
            await _close_host_socket(websocket, *refused_close)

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

    # Same security-relevant settings as render.yaml's start command: one worker (rooms live in
    # process memory; uvicorn would otherwise read WEB_CONCURRENCY), no proxy-header rewrite
    # (_client_ip picks the client IP), and no per-message deflate.
    uvicorn.run(
        app,
        host=args.host,
        port=args.port,
        workers=1,
        proxy_headers=False,
        ws_ping_interval=30,
        ws_ping_timeout=60,
        ws_max_size=1048576,
        ws_per_message_deflate=False,
    )
