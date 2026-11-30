"""
Realtime Translator Server

Web-based translation server that:
1. Receives audio from browser via WebSocket
2. Transcribes via Deepgram
3. Translates via OpenAI
4. Generates TTS via ElevenLabs/OpenAI/Deepgram
5. Broadcasts to listeners via WebSocket
"""

import os
import json
import asyncio
import time
import base64
import uuid
import re
from collections import deque
from datetime import datetime
from typing import Dict, Optional, Set
from dataclasses import dataclass, field

from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException, Header, Request
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, FileResponse
from dotenv import load_dotenv
import httpx

from deepgram import DeepgramClient, LiveTranscriptionEvents, LiveOptions
from openai import AsyncOpenAI
from elevenlabs.client import ElevenLabs
# Fish audio removed


# Load environment variables (for server config only, NOT for default API keys in strict BYOK mode)
load_dotenv(override=True)

# Provider tiers (TRANSLATOR_TIER=premium|budget) - must be imported after load_dotenv()
import providers

# ============== Host Authentication ==============

# Firebase project whose sign-in tokens are accepted for hosting (same project as static/js/auth.js)
FIREBASE_PROJECT_ID = os.getenv("FIREBASE_PROJECT_ID", "realtimetranslator-b89fe")

# Hosting requires a signed-in user. Set HOST_LOGIN_REQUIRED=false only for local development.
HOST_LOGIN_REQUIRED = os.getenv("HOST_LOGIN_REQUIRED", "true").strip().lower() not in ("0", "false", "no", "off")


def _verify_firebase_token_sync(token: str) -> Optional[str]:
    """Verify a Firebase ID token and return the user's uid (blocking - fetches Google's public certs)."""
    from google.oauth2 import id_token as google_id_token
    from google.auth.transport import requests as google_requests

    # Checks signature (Google's securetoken certs), expiry and audience (= our project ID)
    claims = google_id_token.verify_firebase_token(
        token, google_requests.Request(), audience=FIREBASE_PROJECT_ID
    )
    if not claims:
        return None
    if claims.get("iss") != f"https://securetoken.google.com/{FIREBASE_PROJECT_ID}":
        return None
    uid = claims.get("sub") or claims.get("user_id")
    return uid if isinstance(uid, str) and uid else None


async def verify_host_token(token) -> Optional[str]:
    """Return the signed-in user's uid for a valid Firebase ID token, otherwise None."""
    if not token or not isinstance(token, str) or len(token) > 8192:
        return None
    try:
        return await asyncio.to_thread(_verify_firebase_token_sync, token)
    except Exception as e:
        # Invalid/expired/forged token, or Google's certs unreachable. Never log the token itself.
        print(f"Host login check failed: {type(e).__name__}")
        return None


async def server_keys_allowed(token) -> bool:
    """May this visitor use the server's own SONIOX/INWORLD keys from .env?

    Only signed-in users may. With HOST_LOGIN_REQUIRED=false (local development) everyone may.
    """
    if not HOST_LOGIN_REQUIRED:
        return True
    return bool(await verify_host_token(token))


def bearer_token(authorization: Optional[str]) -> Optional[str]:
    """Extract the token from an 'Authorization: Bearer <token>' header."""
    if authorization and authorization.lower().startswith("bearer "):
        return authorization[7:].strip() or None
    return None

# ============== Configuration ==============

# Available languages (code, name, deepgram_code)
LANGUAGES = [
    ("en", "English", "en"),
    ("es", "Spanish", "es"),
    ("fr", "French", "fr"),
    ("de", "German", "de"),
    ("it", "Italian", "it"),
    ("pt", "Portuguese", "pt"),
    ("ru", "Russian", "ru"),
    ("zh", "Chinese", "zh"),
    ("ja", "Japanese", "ja"),
    ("ko", "Korean", "ko"),
    ("ar", "Arabic", "ar"),
    ("tr", "Turkish", "tr"),
    ("nl", "Dutch", "nl"),
    ("pl", "Polish", "pl"),
    ("hi", "Hindi", "hi"),
]



# Available OpenAI voices (male first, female at end)
OPENAI_VOICES = [
    ("onyx", "Onyx", "Male - Deep, Authoritative"),
    ("echo", "Echo", "Male - Warm, Soft"),
    ("fable", "Fable", "Male - British, Expressive"),
    ("alloy", "Alloy", "Neutral, Versatile"),
    ("nova", "Nova", "Female - Energetic"),
    ("shimmer", "Shimmer", "Female - Clear"),
]

# Available Fish Audio voices (Reference IDs)
# Users can add more via custom_voices.json
# Available Deepgram TTS voices (Aura-2 models, male first)
DEEPGRAM_VOICES = [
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

# Deepgram Voice Map: Maps Target Language -> Default Voice ID
# Used when translating TO these languages with Deepgram TTS
DEEPGRAM_VOICE_MAP = {
    # Spanish
    "es": "aura-2-luna-es",  # Female default
    # French
    "fr": "aura-2-luna-fr",  # Female default (verifying exact ID, usually aura-luna-fr or similar)
    # German
    "de": "aura-2-luna-de",  # Female default
    # Fallback to English or other languages as needed
}

# Note: Ideally we would map (VoiceName, TargetLang) -> SpecificVoiceID
# But simpler is just ensuring we don't send English voice to Spanish TTS endpoint


# Merge custom voices (at top) with fetched (logic handled in get_voices)
# VOICES is now just custom voices as base
def load_custom_voices():
    """Load custom voices from custom_voices.json if it exists."""
    custom_file = os.path.join(os.path.dirname(__file__), "custom_voices.json")
    try:
        with open(custom_file, "r", encoding="utf-8") as f:
            data = json.load(f)
            custom = data.get("custom_voices", [])
            return [(v["id"], v["name"], v.get("description", "Custom")) for v in custom]
    except FileNotFoundError:
        return []
    except (json.JSONDecodeError, KeyError) as e:
        print(f"Warning: Error loading custom_voices.json: {e}")
        return []

VOICES = load_custom_voices()

# Voice Cache
# { "service_name": [voices], "timestamp": time.time() }
VOICE_CACHE = {}

async def cache_voices(api_keys: dict = None):
    """Fetch and cache voices from all services.
    
    Args:
        api_keys: Dict of API keys to use for fetching
    """
    if not api_keys:
        return

    print("🔄 Pre-fetching voices...")
    
    # ElevenLabs
    if api_keys.get("elevenlabs"):
        el_voices = await fetch_elevenlabs_voices_api(api_keys["elevenlabs"])
        VOICE_CACHE["elevenlabs"] = el_voices
        print(f"✅ ElevenLabs voices cached: {len(el_voices)}")
    
    # Deepgram
    if api_keys.get("deepgram"):
        dg_voices = await fetch_deepgram_voices_api(api_keys["deepgram"])
        VOICE_CACHE["deepgram"] = dg_voices
        print(f"✅ Deepgram voices cached: {len(dg_voices)}")

# API-Key based cache for BYOK scenarios
# Key: "service:api_key_last_4_chars" (simple) or full key hash
# Value: (timestamp, [voices])
API_VOICE_CACHE = {}

async def get_cached_voices(service: str, api_key: str):
    """Get voices from cache if available and fresh (1 hour)."""
    if not api_key: return None
    
    # Use full key for cache key to be safe, but obscured in logs
    cache_key = f"{service}:{api_key}"
    
    if cache_key in API_VOICE_CACHE:
        ts, voices = API_VOICE_CACHE[cache_key]
        if time.time() - ts < 3600: # 1 hour TTL
            return voices
    return None

async def set_cached_voices(service: str, api_key: str, voices: list):
    """Cache voices for 1 hour."""
    if not api_key: return
    cache_key = f"{service}:{api_key}"
    API_VOICE_CACHE[cache_key] = (time.time(), voices)



async def fetch_elevenlabs_voices_api(api_key: str):
    """Fetch voices from ElevenLabs API."""
    if not api_key or api_key == "dummy_key":
        return []
        
    # Check cache
    cached = await get_cached_voices("elevenlabs", api_key)
    if cached:
        return cached
        
    try:
        async with httpx.AsyncClient() as client:
            response = await client.get(
                "https://api.elevenlabs.io/v1/voices", 
                headers={"xi-api-key": api_key},
                timeout=10.0
            )
            if response.status_code == 200:
                data = response.json()
                # Format: (id, name, description)
                voices = []
                for v in data.get("voices", []):
                    # Use labels or description if available
                    desc = v.get("labels", {}).get("description") or v.get("category", "generated")
                    gender = v.get("labels", {}).get("gender", "")
                    accent = v.get("labels", {}).get("accent", "")
                    if gender or accent:
                        desc = f"{gender} {accent} - {desc}"
                    
                    voices.append((v["voice_id"], v["name"], desc))
                
                # Update cache
                await set_cached_voices("elevenlabs", api_key, voices)
                return voices
    except Exception as e:
        print(f"Error fetching ElevenLabs voices: {e}")
    
    return []

async def fetch_deepgram_voices_api(api_key: str):
    """Fetch voices from Deepgram API (Aura models)."""
    # Use hardcoded list as fallback/base
    base_voices = DEEPGRAM_VOICES
    
    if not api_key or api_key == "dummy_key":
        return base_voices
        
    # Check cache
    cached = await get_cached_voices("deepgram", api_key)
    if cached:
        return cached
        
    try:
        async with httpx.AsyncClient() as client:
            response = await client.get(
                "https://api.deepgram.com/v1/models?tier=aura", 
                headers={"Authorization": f"Token {api_key}"},
                timeout=10.0
            )
            if response.status_code == 200:
                data = response.json()
                models = data.get("models", [])
                
                voices = []
                # Map ID suffix to description from our hardcoded list for better UX
                # e.g. "aura-2-orion-en" -> "Male - Strong, Confident"
                desc_map = {v[0]: v[2] for v in base_voices}
                seen_ids = set()
                
                for m in models:
                    mid = m.get("model_id") or m.get("canonical_name")
                    if not mid or mid in seen_ids:
                        continue
                    
                    name = m.get("name", mid).replace("Aura ", "").replace(" English", "")
                    seen_ids.add(mid)
                    
                    # Try to find a nice description, otherwise default
                    desc = desc_map.get(mid, "Deepgram Aura")
                    
                    voices.append((mid, name, desc))
                
                if voices:
                    # Update cache
                    await set_cached_voices("deepgram", api_key, voices)
                    return voices
    except Exception as e:
        print(f"Error fetching Deepgram voices: {e}")
        
    return base_voices


# ============== Translation Prompts ==============

# Default prompt (always available, embedded in code)
DEFAULT_PROMPT = {
    "name": "Default Translator",
    "description": "General-purpose translation with natural speech formatting",
    "prompt": """You are an expert simultaneous interpreter. Your goal is to produce natural, fluent speech while preserving the speaker's meaning accurately.

**INPUT FORMAT:**
You will receive:
- [CONTEXT]: Previous translated sentences (for continuity - read only)
- [TARGET_BATCH]: The current text to translate
- Additional user-provided context may be included below with domain-specific terminology or style guidance.

**TRANSLATION APPROACH:**
- Preserve the speaker's meaning and intent accurately.
- Favor idiomatic expressions in the target language when they fit naturally.
- Restructure sentences when needed for clarity, but stay close to the original when it works well.
- If a phrase sounds awkward literally, find a natural equivalent that keeps the meaning.

**INSTRUCTIONS:**
1. Translate accurately but naturally - balance faithfulness with fluency.
2. Remove stuttering, false starts, and filler words.
3. Output each sentence on a NEW LINE for natural pauses.
4. Use "||" on its own line for major topic shifts or speaker transitions.

**Output:** Provide ONLY the translation with line breaks."""
}

def load_custom_prompts():
    """Load custom translation prompts from prompts.json if it exists."""
    prompts_file = os.path.join(os.path.dirname(__file__), "prompts.json")
    try:
        with open(prompts_file, "r", encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        return {}
    except json.JSONDecodeError as e:
        print(f"Warning: Error parsing prompts.json: {e}")
        return {}

# Build prompts dict: default (always available) + custom prompts from file
TRANSLATION_PROMPTS = {"default": DEFAULT_PROMPT}
TRANSLATION_PROMPTS.update(load_custom_prompts())

def get_prompt(prompt_key: str) -> str:
    """Get a translation prompt by key."""
    if prompt_key in TRANSLATION_PROMPTS:
        return TRANSLATION_PROMPTS[prompt_key]["prompt"]
    return TRANSLATION_PROMPTS.get("default", {}).get("prompt", DEFAULT_PROMPT["prompt"])

# Prompt Host Mode uses when the page doesn't pick one (from prompts.json; falls back to "default")
HOST_PROMPT_KEY = os.getenv("HOST_PROMPT_KEY", "risale_i_nur").strip()

# Host Session IDs shorter than this are rejected - short codes are easy to guess
MIN_SESSION_ID_LENGTH = 6


def pick_prompt_key(requested, fallback: str) -> str:
    """The requested prompt if it exists, else the fallback if it exists, else 'default'."""
    for key in (requested, fallback):
        if isinstance(key, str) and key in TRANSLATION_PROMPTS:
            return key
    return "default"


def clamp_tts_speed(value, default: float = 1.0) -> float:
    """Speech speed from the page, limited to the range the voice services accept (0.7-1.2)."""
    try:
        speed = float(value)
    except (TypeError, ValueError):
        return default
    if speed != speed:  # NaN
        return default
    return max(0.7, min(1.2, speed))


def speaker_from_result(alternative) -> int:
    """Speaker number of a transcript result (Deepgram puts it on each word)."""
    words = getattr(alternative, "words", None) or []
    for word in words:
        spk = getattr(word, "speaker", None)
        if spk is not None:
            try:
                return max(0, int(spk))
            except (TypeError, ValueError):
                break
    spk = getattr(alternative, "speaker", None)
    try:
        return max(0, int(spk)) if spk is not None else 0
    except (TypeError, ValueError):
        return 0

# Runtime config (set by interactive menu)
@dataclass
class Session:
    """Represents a translation session"""
    id: str
    source_lang: str = "tr"
    target_lang: str = "en"
    source_lang_name: str = "Turkish"
    target_lang_name: str = "English"
    voice_id: str = "29vD33N1CtxCmqQRPOHJ"
    is_live: bool = False
    created_at: datetime = field(default_factory=datetime.now)
    listener_ws_set: Set[WebSocket] = field(default_factory=set)
    speaker_map: Dict[int, str] = field(default_factory=dict)  # speaker_id -> voice_id mapping
    
    # Session-specific API keys (Straight BYOK - No fallback)
    api_keys: Dict[str, str] = field(default_factory=dict)
    
    # Session-specific config
    config: Dict[str, any] = field(default_factory=dict)
    
    # Context buffer (per session)
    translation_context: list = field(default_factory=list)
    context_buffer_size: int = 5

    def to_dict(self):
        return {
            "id": self.id,
            "source_lang": self.source_lang,
            "target_lang": self.target_lang,
            "source_lang_name": self.source_lang_name,
            "target_lang_name": self.target_lang_name,
            "is_live": self.is_live,
            "listener_count": len(self.listener_ws_set),
            "created_at": self.created_at.isoformat()
        }

# Active sessions: session_id -> Session
sessions: Dict[str, Session] = {}


def validate_session_id(session_id: str) -> str:
    """Validate and sanitize session ID to prevent path traversal.
    
    Args:
        session_id: The session ID to validate
        
    Returns:
        Sanitized session ID
        
    Raises:
        HTTPException: If session ID is invalid
    """
    if not session_id:
        raise HTTPException(status_code=400, detail="Session ID required")
    
    # Allow only alphanumeric, underscores, and hyphens
    sanitized = re.sub(r'[^a-zA-Z0-9_-]', '', session_id)
    
    if not sanitized:
         raise HTTPException(status_code=400, detail="Invalid Session ID")
         
    return sanitized.upper()


def get_session(session_id: str) -> Optional[Session]:
    """Get session by ID."""
    return sessions.get(session_id.upper())

def get_speaker_name(speaker_id: int, session: Session = None, config_dict: dict = None) -> str:
    """Get display name for a speaker based on ID."""
    cfg = config_dict or (session.config if session else {})
    if speaker_id == 0:
        return cfg.get("main_speaker_name", "Speaker")
    else:
        return f"Contributor {speaker_id}"

def get_speaker_voice(speaker_id: int, session: Session = None, config_dict: dict = None) -> str:
    """Get voice ID for a speaker based on session configuration."""
    
    # Priority: Session map -> Config fallback -> Service Default
    
    # Check active session for dynamic mapping
    if session and speaker_id in session.speaker_map:
        return session.speaker_map[speaker_id]
    
    # Use provided config or session config
    cfg = config_dict or (session.config if session else {})
    
    # Checking personal mode config fallback
    if speaker_id == 0 and cfg.get("voice_id"):
        vid = cfg.get("voice_id")
        service = cfg.get("tts_service", "elevenlabs")
        
        # Validate OpenAI voices
        if service == "openai":
            valid_voices = {"alloy", "echo", "fable", "onyx", "nova", "shimmer", "ash", "sage", "coral"}
            if vid not in valid_voices:
                return "onyx" # Fallback to valid voice if mismatched
        
        return vid
        
    # Service defaults if no specific mapping found
    service = cfg.get("tts_service", "elevenlabs")
    target_lang = cfg.get("target_lang", "en")
    
    if service == "deepgram":
        # Check for language-specific mapping
        if target_lang in DEEPGRAM_VOICE_MAP:
             return DEEPGRAM_VOICE_MAP[target_lang]
             
        return "aura-2-orion-en" # Orion default
    
    elif service == "openai":
        return "onyx" # Default fallback
        
    if service == "inworld":
        return cfg.get("voice_id") or providers.INWORLD_DEFAULT_VOICE
        
    # ElevenLabs - use config voice for main speaker as last resort
    return cfg.get("voice_id") or "29vD33N1CtxCmqQRPOHJ" # Drew default (also when no voice was chosen)

# Removed global config and active_session
# Removed global API clients



def check_api_keys(user_keys: dict, allow_server_keys: bool = False) -> bool:
    """Validate that required API keys are present in the provided dictionary.

    Args:
        user_keys: Dict of user-provided keys to validate
        allow_server_keys: Whether the server's own SONIOX key may fill in (signed-in users only)

    Returns:
        bool: True if valid, False if missing required keys
    """
    if not user_keys:
        return False

    dg = user_keys.get("deepgram")
    oai = user_keys.get("openai")

    missing = []
    if providers.STT_PROVIDER == "soniox":
        # Budget tier: Soniox key comes from the session, or SONIOX_API_KEY for signed-in users
        if not providers.resolve_key(user_keys, "soniox", allow_server_keys):
            print("Missing Soniox API key (visitor not signed in, or SONIOX_API_KEY not set in .env)")
            missing.append("soniox")
    elif not dg or dg == "dummy_key":
        missing.append("deepgram")
    if not oai or oai == "dummy_key":
        missing.append("openai")
    
    # ElevenLabs is optional if using other TTS, but we check if it's selected?
    # For simplicity, we just check core ones or warn. 
    # Strict BYOK: We need at least STT (Deepgram) and LLM (OpenAI)
    
    if missing:
        return False
    return True

# ============== Background Processing ==============

# Minimum words required to process (filters out breathing, "um", etc.)
MIN_WORDS_TO_PROCESS = 3

# When translation falls behind, waiting segments are merged up to this many words
# (keeps each request well inside the model's 500-token answer limit)
MAX_MERGED_WORDS = 150
# Tell the speaker when this many segments are waiting
LAG_WARNING_SEGMENTS = 3

@dataclass
class ProcessingTask:
    """Task for the translation queue."""
    text: str
    session_id: str # Store ID instead of session object to avoid circular dep issues in some contexts
    speaker_id: int
    history: list = field(default_factory=list)

class TranslationProcessor:
    """Background processor for translation and TTS tasks.
    
    Decouples the 'listen' loop from the 'process' loop.
    Now designed to be instantiated PER SESSION or PER USER.
    """
    def __init__(self, session_obj):
        # Segments waiting to be translated (the one being processed is not in here)
        self.pending: deque = deque()
        self._wakeup = asyncio.Event()
        self.is_running = False
        self.session = session_obj # Reference to the owner session
        self._last_lag_notice = 0.0

    def start(self):
        """Start the background worker."""
        if not self.is_running:
            self.is_running = True
            asyncio.create_task(self._worker())
            print(f"✅ Translation Processor started for Session {self.session.id}")

    def stop(self):
        """Stop the background worker and drop anything still waiting."""
        self.is_running = False
        self.pending.clear()
        self._wakeup.set()
        print(f"🛑 Translation Processor stopped for Session {self.session.id}")

    async def enqueue(self, text: str, speaker_id: int = 0, history: list = None):
        """Add a segment to the queue.

        If segments are already waiting (translation is slower than the speaker), the new text
        is merged into the last waiting segment of the same speaker. One bigger request is
        faster than several small ones, so the delay stops growing instead of piling up.
        """
        last = self.pending[-1] if self.pending else None
        if (last is not None and last.speaker_id == speaker_id
                and len(last.text.split()) + len(text.split()) <= MAX_MERGED_WORDS):
            last.text = f"{last.text} {text}"
        else:
            self.pending.append(ProcessingTask(text, self.session.id, speaker_id, history or []))
        self._wakeup.set()

        if len(self.pending) >= LAG_WARNING_SEGMENTS:
            now = time.time()
            if now - self._last_lag_notice > 30:
                self._last_lag_notice = now
                print(f"⚠️  [{self.session.id}] Translation is falling behind ({len(self.pending)} segments waiting)")
                await notify_speaker_problem(
                    self.session, "Translation is falling behind the speaker. Pausing briefly between sentences helps it catch up."
                )

    async def _worker(self):
        """Main worker loop."""
        while self.is_running:
            try:
                if not self.pending:
                    self._wakeup.clear()
                    try:
                        # Timeout so is_running is re-checked regularly
                        await asyncio.wait_for(self._wakeup.wait(), timeout=1.0)
                    except asyncio.TimeoutError:
                        pass
                    continue

                task = self.pending.popleft()
                await self._process_task(task)
            except Exception as e:
                print(f"❌ Worker Error ({self.session.id}): {e}")
                await asyncio.sleep(0.1)
                
    async def _process_task(self, task: ProcessingTask):
        """Process a single task."""
        text = task.text
        speaker_id = task.speaker_id
        history = task.history
        
        # Access session from self
        session = self.session
        
        if not session:
            return
        
        # Filter out very short fragments
        words = text.strip().split()
        if len(words) < MIN_WORDS_TO_PROCESS:
            print(f"  (skipped short fragment: '{text}')")
            return
        
        # Get speaker name for display
        speaker_name = get_speaker_name(speaker_id, session=session)
        source_lang_name = session.config.get("source_lang_name", "Unknown")
        target_lang_name = session.config.get("target_lang_name", "Unknown")
        
        # Clear the buffering line and show the translation
        print(" " * 120, end="\r")  # Clear buffering line
        print(f"\n{'─'*60}")
        print(f"🎤 [{session.id}/{speaker_name}] [{source_lang_name}]")
        print(f"   {text}")
        
        # Translate with context
        translation = await translate_text(text, session, history=history)
        if not translation:
            # Never speak or broadcast an error message - tell only the person speaking
            print(f"⚠️  [{session.id}] Translation failed - skipped this segment")
            await notify_speaker_problem(
                session, "A sentence could not be translated and was skipped. Check your OpenAI key and credit."
            )
            return
        print(f"🔊 [{session.id}/{speaker_name}] [{target_lang_name}]")
        print(f"   {translation}")
        print(f"{'─'*60}")
        
        # Show the translation in the host's transcript (Host Mode only)
        host_ws = getattr(session, "host_ws", None)
        if host_ws is not None:
            try:
                await host_ws.send_json({
                    "type": "translation",
                    "text": translation,
                    "speaker": speaker_name
                })
            except Exception:
                pass
        
        # Generate TTS with speaker-specific voice
        audio_data = await generate_speech(translation, session, speaker_id)

        if not audio_data:
            await notify_speaker_problem(
                session, "Speech could not be generated for a sentence. Check your voice service key and credit."
            )

        if audio_data:
            # Save to this session's own recording (Host Mode only). File writes run in a
            # worker thread so they never pause other sessions.
            if session.id != "PERSONAL" and session.recording.is_recording:
                await asyncio.to_thread(
                    session.recording.save_segment, audio_data, text, translation, speaker_name
                )
            
            # Broadcast logic depends on session type
            # Host Mode: uses broadcast_to_listeners (WebSocket JSON 'data' field)
            # Personal Mode: uses direct socket send (WebSocket JSON 'audio' field)
            
            audio_base64 = base64.b64encode(audio_data).decode('utf-8')
            
            if session.id == "PERSONAL":
                # Personal Mode Handling (Direct Send)
                # We expect session.listener_ws_set to contain the ONE user socket
                for ws in session.listener_ws_set:
                    try:
                         # Send single message with both audio and text for strict sync
                         await ws.send_json({
                            "type": "audio", 
                            "audio": audio_base64,
                            "text": translation,
                            "original": text,
                            "speaker": speaker_name
                        })
                    except Exception as e:
                        print(f"Error sending to personal user: {e}")
            else:
                # Host Mode Handling (Broadcast)
                await broadcast_to_listeners(session, {
                    "type": "audio",
                    "data": audio_base64,
                    "text": translation,
                    "original": text,
                    "speaker_id": speaker_id,
                    "speaker_name": speaker_name
                })
            # No fixed pause here: the listener and Personal pages queue audio themselves,
            # so waiting only added delay.

# ============== FastAPI App ==============

app = FastAPI(title="Realtime Translator")
app.mount("/static", StaticFiles(directory="static"), name="static")


def content_security_policy(host: str) -> str:
    """Which sources the pages may load from. Limits the damage if a script ever got injected.

    The pages still use inline <script> blocks, so 'unsafe-inline' stays for now; the policy
    mainly stops scripts/frames from unknown sites and sending data to unknown servers.
    """
    safe_host = re.sub(r"[^A-Za-z0-9.:\[\]-]", "", host or "")[:255]
    sockets = f" ws://{safe_host} wss://{safe_host}" if safe_host else ""
    firebase_auth = f"https://{FIREBASE_PROJECT_ID}.firebaseapp.com"
    return "; ".join([
        "default-src 'self'",
        "script-src 'self' 'unsafe-inline' https://www.gstatic.com https://apis.google.com",
        "style-src 'self' 'unsafe-inline' https://fonts.googleapis.com",
        "font-src 'self' https://fonts.gstatic.com",
        "img-src 'self' data: blob: https:",          # Google profile photos
        "media-src 'self' data: blob:",               # translated audio
        f"connect-src 'self'{sockets} https://*.googleapis.com https://apis.google.com https://www.gstatic.com",
        f"frame-src {firebase_auth} https://accounts.google.com https://apis.google.com",
        "object-src 'none'",
        "base-uri 'self'",
        "form-action 'self'",
        "frame-ancestors 'none'",
    ])


@app.middleware("http")
async def security_headers(request: Request, call_next):
    response = await call_next(request)
    response.headers.setdefault("Content-Security-Policy", content_security_policy(request.headers.get("host", "")))
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
    response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault("Permissions-Policy", "microphone=(self), camera=(), geolocation=()")
    return response

@app.on_event("startup")
async def startup_event():
    """Server startup tasks."""
    # Start caching in background to not block startup
    asyncio.create_task(cache_voices())
    
    """Server startup tasks."""
    # Start caching in background to not block startup
    asyncio.create_task(cache_voices())

# ============== Session Management ==============

@dataclass
class Session:
    """Represents a translation session"""
    id: str
    source_lang: str = "tr"
    target_lang: str = "en"
    source_lang_name: str = "Turkish"
    target_lang_name: str = "English"
    voice_id: str = "29vD33N1CtxCmqQRPOHJ"
    is_live: bool = False
    created_at: datetime = field(default_factory=datetime.now)
    listener_ws_set: Set[WebSocket] = field(default_factory=set)
    speaker_map: Dict[int, str] = field(default_factory=dict)  # speaker_id -> voice_id mapping

    # Session-specific API keys (strict BYOK - no fallback) and config
    api_keys: Dict[str, str] = field(default_factory=dict)
    config: Dict[str, object] = field(default_factory=dict)

    # Context buffer (per session)
    translation_context: list = field(default_factory=list)
    context_buffer_size: int = 5

    # The single host connection that owns this session (None when no host is live)
    host_ws: Optional[WebSocket] = None
    # Signed-in user (Firebase uid) who created the session; only they may host it again
    owner_uid: Optional[str] = None
    # True only for signed-in users: lets the server's own SONIOX/INWORLD keys fill in
    server_keys_allowed: bool = False

    processor: 'TranslationProcessor' = field(init=False)
    # Each session records into its own folder, so two hosts never write into each other's files
    recording: 'RecordingManager' = field(init=False)

    def __post_init__(self):
        # Initialize the per-session processor and recorder
        self.processor = TranslationProcessor(self)
        self.recording = RecordingManager()
        self.processor.start()
        
    def to_dict(self):
        return {
            "id": self.id,
            "source_lang": self.source_lang,
            "target_lang": self.target_lang,
            "source_lang_name": self.source_lang_name,
            "target_lang_name": self.target_lang_name,
            "is_live": self.is_live,
            "listener_count": len(self.listener_ws_set),
            "created_at": self.created_at.isoformat()
        }

# Global session (created on startup)
# Removed global active_session




class TranslationBuffer:
    """Sentence-based translation buffer.
    
    Collects complete sentences (ending with . ? !) and batches them for translation.
    Short sentences (< batch_threshold words) are batched together.
    Uses timeout as fallback to prevent stalling.
    """
    
    def __init__(self, timeout_seconds: float = 5.0, batch_threshold: int = 10):
        self.pending_text = ""  # Incomplete text waiting for sentence end
        self.sentence_queue = []  # List of complete sentences ready for batching
        self.last_flush_time = time.time()
        self.history = []  # Last 5 segments for context
        self.timeout_seconds = timeout_seconds
        self.batch_threshold = batch_threshold  # Min words to translate alone
        self.current_speaker = 0
        # When the oldest text still waiting arrived (None = nothing waiting).
        # The timeout counts from here, so a sentence never waits longer than timeout_seconds.
        self.pending_since: Optional[float] = None

    def add_segment(self, text: str, speaker_id: int = 0):
        """Add incoming ASR text, extracting complete sentences."""
        if not self.has_pending():
            self.pending_since = time.time()
        self.pending_text = (self.pending_text + " " + text).strip()
        self.current_speaker = speaker_id
        
        # Extract complete sentences from pending text
        self._extract_sentences()
    
    def _extract_sentences(self):
        """Extract complete sentences from pending_text into sentence_queue."""
        import re
        
        # Pattern: Match sentences ending with . ? ! followed by space or end
        # Keep the punctuation with the sentence
        pattern = r'([^.!?]*[.!?])(?:\s+|$)'
        
        while True:
            match = re.match(pattern, self.pending_text)
            if not match:
                break
            
            sentence = match.group(1).strip()
            if sentence:
                self.sentence_queue.append(sentence)
            
            # Remove matched sentence from pending
            self.pending_text = self.pending_text[match.end():].strip()
    
    def should_flush(self) -> bool:
        """Check if we should flush for translation."""
        if not self.sentence_queue and not self.pending_text.strip():
            return False
        
        # Check if we have enough content in the queue
        if self.sentence_queue:
            total_words = sum(len(s.split()) for s in self.sentence_queue)
            
            # If we have enough words, flush
            if total_words >= self.batch_threshold:
                return True
            
            # If we have multiple sentences, batch them
            if len(self.sentence_queue) >= 2:
                return True
        
        # Timeout fallback - flush whatever we have
        return self.timed_out()

    def timed_out(self) -> bool:
        """True when text has been waiting longer than timeout_seconds."""
        return (self.has_pending() and self.pending_since is not None
                and time.time() - self.pending_since > self.timeout_seconds)
    
    def get_buffer_content(self) -> str:
        """Get current buffer content (for display)."""
        queued = " ".join(self.sentence_queue)
        if self.pending_text:
            return f"{queued} {self.pending_text}".strip()
        return queued
    
    def get_word_count(self) -> int:
        """Get total word count in buffer."""
        content = self.get_buffer_content()
        return len(content.split()) if content else 0
    
    def get_time_elapsed(self) -> float:
        """Get seconds the oldest waiting text has been waiting."""
        if self.pending_since is None:
            return 0.0
        return time.time() - self.pending_since
    
    def get_sentence_count(self) -> int:
        """Get number of complete sentences in queue."""
        return len(self.sentence_queue)
    
    def flush(self) -> tuple:
        """Flush sentences for translation.
        
        Returns:
            tuple: (content, speaker_id, history)
        """
        # Combine queued sentences
        if self.sentence_queue:
            content = " ".join(self.sentence_queue)
            self.sentence_queue = []
        elif self.pending_text.strip():
            # Timeout case: flush incomplete text
            content = self.pending_text.strip()
            self.pending_text = ""
        else:
            content = ""
        
        history = self.history.copy()
        speaker_id = self.current_speaker
        
        # Add to history for context
        if content:
            self.history.append(content)
            if len(self.history) > 5:
                self.history.pop(0)
        
        self.last_flush_time = time.time()
        # Text that stays behind (an unfinished sentence) starts a fresh wait
        self.pending_since = time.time() if self.has_pending() else None
        return content, speaker_id, history
    
    def has_pending(self) -> bool:
        """Check if there is any pending content."""
        return bool(self.sentence_queue) or bool(self.pending_text.strip())
    
    def pending_count(self) -> int:
        """Get count of pending sentences."""
        count = len(self.sentence_queue)
        if self.pending_text.strip():
            count += 1
        return count

async def flush_on_timeout(buffer: TranslationBuffer, on_flush, interval: float = 1.0):
    """Background timer: flush text that has waited too long, even if the speaker went quiet.

    Without this the timeout was only checked when new speech arrived, so the last
    sentence before a pause was stuck until the speaker talked again.
    """
    while True:
        await asyncio.sleep(interval)
        try:
            if buffer.timed_out():
                content, speaker_id, history = buffer.flush()
                if content:
                    await on_flush(content, speaker_id, history)
        except asyncio.CancelledError:
            raise
        except Exception as e:
            print(f"Flush timer error: {e}")


# ============== Recording Manager ==============

class RecordingManager:
    """Manages local recording of translations"""
    def __init__(self):
        self.is_recording = False
        self.session_dir: Optional[str] = None
        self.segment_count = 0
        self.transcript_file = None
        self.audio_segments: list = []  # List of (path, speaker_name) for merging
    
    def start_recording(self, session: Session):
        """Start a new recording session"""
        # Create recordings directory if it doesn't exist
        recordings_base = os.path.join(os.path.dirname(__file__), "recordings")
        os.makedirs(recordings_base, exist_ok=True)
        
        # Create session-specific directory with timestamp
        # Use sanitized session ID and timestamp
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        safe_id = validate_session_id(session.id)
        self.session_dir = os.path.join(recordings_base, f"session_{safe_id}_{timestamp}")
        os.makedirs(self.session_dir, exist_ok=True)
        
        # Initialize transcript file
        transcript_path = os.path.join(self.session_dir, "transcript.txt")
        self.transcript_file = open(transcript_path, "w", encoding="utf-8")
        self.transcript_file.write(f"# Translation Session: {session.id}\n")
        self.transcript_file.write(f"# Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        self.transcript_file.write(f"# Source: {session.config.get('source_lang_name', 'Unknown')} → Target: {session.config.get('target_lang_name', 'Unknown')}\n")
        self.transcript_file.write("=" * 60 + "\n\n")
        self.transcript_file.flush()
        
        self.segment_count = 0
        self.audio_segments = []
        self.is_recording = True
        
        print(f"📹 Recording started: {self.session_dir}")
    
    def save_segment(self, audio_data: bytes, original_text: str, translation: str, speaker_name: str):
        """Save an audio segment and log to transcript"""
        if not self.is_recording or not self.session_dir:
            return
        
        self.segment_count += 1
        timestamp = datetime.now().strftime("%H:%M:%S")
        
        # Save audio segment
        audio_filename = f"segment_{self.segment_count:04d}_{speaker_name.lower()}.mp3"
        audio_path = os.path.join(self.session_dir, audio_filename)
        
        try:
            with open(audio_path, "wb") as f:
                f.write(audio_data)
            self.audio_segments.append((audio_path, speaker_name))
        except Exception as e:
            print(f"Warning: Could not save audio segment: {e}")
        
        # Log to transcript
        if self.transcript_file:
            try:
                self.transcript_file.write(f"[{timestamp}] [{speaker_name}]\n")
                self.transcript_file.write(f"  Original: {original_text}\n")
                self.transcript_file.write(f"  Translation: {translation}\n\n")
                self.transcript_file.flush()
            except Exception as e:
                print(f"Warning: Could not write to transcript: {e}")
    def merge_segments(self) -> Optional[str]:
        """Merge all audio segments into a single continuous file"""
        if not self.audio_segments or not self.session_dir:
            return None
        
        try:
            from pydub import AudioSegment
        except ImportError:
            print("⚠️  pydub not installed. Run: pip install pydub")
            print("   Skipping audio merge. Individual segments are still available.")
            return None
        
        try:
            print("🔄 Merging audio segments...")
            
            # Combine all segments
            combined = AudioSegment.empty()
            for audio_path, speaker_name in self.audio_segments:
                if os.path.exists(audio_path):
                    segment = AudioSegment.from_mp3(audio_path)
                    combined += segment
            
            # Export merged file
            merged_path = os.path.join(self.session_dir, "full_recording.mp3")
            combined.export(merged_path, format="mp3")
            
            duration_sec = len(combined) / 1000
            duration_min = duration_sec / 60
            print(f"✅ Merged recording saved: full_recording.mp3 ({duration_min:.1f} min)")
            
            # Clean up individual segment files after successful merge
            deleted_count = 0
            for audio_path, _ in self.audio_segments:
                try:
                    if os.path.exists(audio_path):
                        os.remove(audio_path)
                        deleted_count += 1
                except Exception as del_err:
                    print(f"   Warning: Could not delete segment {audio_path}: {del_err}")
            
            if deleted_count > 0:
                print(f"🗑️  Cleaned up {deleted_count} segment files")
            
            return merged_path
            
        except Exception as e:
            print(f"⚠️  Could not merge audio segments: {e}")
            return None
    
    def stop_recording(self):
        """Stop recording and finalize files"""
        if not self.is_recording:
            return
        
        self.is_recording = False
        
        # Merge all segments into one file
        session_dir_backup = self.session_dir  # Save before clearing
        segments_backup = self.audio_segments.copy()
        
        if self.audio_segments:
            self.merge_segments()
        
        # Write summary to transcript
        if self.transcript_file:
            try:
                self.transcript_file.write("\n" + "=" * 60 + "\n")
                self.transcript_file.write(f"# Recording ended: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
                self.transcript_file.write(f"# Total segments: {self.segment_count}\n")
                self.transcript_file.close()
            except Exception:
                pass
            self.transcript_file = None
        
        if session_dir_backup:
            print(f"📹 Recording stopped: {self.segment_count} segments saved to {session_dir_backup}")
        
        self.session_dir = None
        self.segment_count = 0
        self.audio_segments = []

# Recording is per session (Session.recording) - there is no shared global recorder.

# ============== Translation Pipeline ==============

# Context buffer for better translation (stores last N sentences)
# Can be set via CONTEXT_BUFFER_SIZE env var, or changed at runtime via API
CONTEXT_BUFFER_SIZE = int(os.getenv("CONTEXT_BUFFER_SIZE", "5"))
translation_context = []  # List of (original, translation) tuples


def construct_payload(history: list, current: str) -> str:
    """Construct a structured payload with context for translation.
    
    Args:
        history: List of previous original Turkish sentences (up to 3)
        current: The current batch of text to translate
    
    Returns:
        Formatted string with XML-style delimiters
    """
    payload_parts = []
    
    # Context (read-only for model reference)
    if history:
        payload_parts.append("[CONTEXT]")
        for segment in history[-3:]:  # Last 3 sentences
            payload_parts.append(segment)
        payload_parts.append("[/CONTEXT]")
        payload_parts.append("")
    
    # Target batch (what to translate)
    payload_parts.append("[TARGET_BATCH]")
    payload_parts.append(current)
    payload_parts.append("[/TARGET_BATCH]")
    
    return "\n".join(payload_parts)


# Common words for language detection (echo prevention)
LANG_INDICATORS = {
    "en": {"the", "is", "are", "was", "were", "have", "has", "been", "being", "this", "that", "with", "from", "they", "will", "would", "could", "should"},
    "tr": {"bir", "bu", "ve", "için", "ile", "olan", "var", "yok", "gibi", "daha", "çok", "ama", "ancak", "için", "olarak"},
    "ar": {"في", "من", "إلى", "على", "هذا", "هذه", "الذي", "التي", "كان", "يكون"},
    "de": {"der", "die", "das", "und", "ist", "sind", "war", "haben", "werden", "nicht"},
    "fr": {"le", "la", "les", "est", "sont", "était", "ont", "avec", "pour", "dans"},
    "es": {"el", "la", "los", "las", "es", "son", "está", "están", "con", "para"},
}

async def is_likely_target_language(text: str, target_lang: str) -> bool:
    """
    Detect if text is likely already in the target language.
    Used to prevent echo/feedback when TTS output is picked up by microphone.
    
    Returns True if we should SKIP this text (it's already in target language).
    """
    if not text or len(text.strip()) < 10:
        return False
    
    words = set(text.lower().split())
    
    # Get indicators for target language
    target_indicators = LANG_INDICATORS.get(target_lang, set())
    if not target_indicators:
        return False  # Can't detect, allow translation
    
    # Count how many target language indicator words are present
    matches = len(words & target_indicators)
    word_count = len(words)
    
    # If more than 30% of words are target language indicators, likely already translated
    if word_count > 0 and matches / word_count > 0.3:
        return True
    
    # If at least 3 common target language words found in short text
    if word_count < 15 and matches >= 3:
        return True
    
    return False


async def translate_text(text: str, session: Session, history: list = None) -> Optional[str]:
    """Translate text using OpenAI with context-aware prompting.

    Args:
        text: The text to translate
        session: The active session containing configuration and keys
        history: Optional list of previous original texts for context

    Returns:
        The translation, or None if it failed (callers must not speak or broadcast anything then)
    """
    # Use session context buffer
    if not hasattr(session, "translation_context"):
        session.translation_context = []
        
    translation_context = session.translation_context
    openai_key = session.api_keys.get("openai")
    
    if not openai_key:
        print("Translation error: missing OpenAI key")
        return None

    try:
        # Get the selected translation prompt
        prompt_key = session.config.get("prompt_key", "default")

        base_prompt = get_prompt(prompt_key)
        
        # CRITICAL: Inject source and target language into the prompt
        source_lang = session.config.get("source_lang_name", "English")
        target_lang = session.config.get("target_lang_name", "Turkish")
        
        # Prepend AND append language direction to ensure it overrides any hardcoded language in custom prompts
        language_prefix = f"""**TRANSLATION DIRECTION:** {source_lang} → {target_lang}
You MUST translate from {source_lang} into {target_lang}. IGNORE any conflicting language instructions below.

"""
        # User-provided context comes AFTER the base prompt (domain-specific additions)
        user_context = session.config.get("user_context", "")
        context_section = ""
        if user_context:
            # Debug: Show that user context is being used
            preview = user_context[:100].replace('\n', ' ')
            print(f"  📝 Using user context: \"{preview}{'...' if len(user_context) > 100 else ''}\"")
            
            context_section = f"""

**ADDITIONAL USER CONTEXT:**
{user_context}
"""
        
        language_suffix = f"""

**CRITICAL OVERRIDE:** Output ONLY in {target_lang}. Do NOT output in English or any other language unless {target_lang} IS English.
"""
        # Structure: language_prefix + base_prompt + user_context + language_suffix
        system_prompt = language_prefix + base_prompt + context_section + language_suffix
        
        # Use structured payload with context delimiters
        user_content = construct_payload(
            history=history or [],
            current=text
        )
        
        client = AsyncOpenAI(api_key=openai_key)
        
        translation = await providers.chat_complete(
            client,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content}
            ],
            temperature=0.3,
            max_tokens=500,
            model=session.config.get("translation_model") or providers.TRANSLATION_MODEL
        )
        translation = (translation or "").strip()
        if not translation:
            print("Translation error: empty response from the model")
            return None

        # Optional: Run translation review/polish pass with context history
        if session.config.get("enable_review_pass", False):
            translation = await polish_translation(text, translation, session, translation_context)
        
        # Add to context buffer (limit size) for backward compatibility
        # Add to context buffer (limit size) for backward compatibility
        # Add to context buffer (limit size) for backward compatibility
        translation_context.append((text, translation))
        buffer_size = getattr(session, "context_buffer_size", 5)
        if len(translation_context) > buffer_size:
            translation_context.pop(0)
        
        return translation
    except Exception as e:
        print(f"Translation error: {type(e).__name__}: {e}")
        return None


# Glossary for the review pass, used only with the "risale_i_nur" prompt
RISALE_REVIEW_CONTEXT = """
**DOMAIN CONTEXT:**
This is a live interpretation of a lecture on Risale-i Nur. Key theological terms that MUST be preserved or correctly rendered:
- "Risale-i Nur" / "Risale" → Keep as-is or "Epistles of Light"
- "Üstad" / "Bediüzzaman" → "Master Nursi" or "Bediuzzaman Said Nursi"
- "iman" → "faith" or "belief" (never "religion")
- "hakikat" → "reality" or "truth" (spiritual sense)
- "marifetullah" → "knowledge of God" or "divine knowledge"
- "tevhid" → "divine unity" or "oneness of God"
- "tefekkür" → "contemplation" or "reflection"
- "tafsilat" → "detailed exposition" or "elaboration"
- "mana-i harfi" → "indicative meaning" (pointing to Creator)
- "mana-i ismi" → "nominative meaning" (thing in itself)
- "nur" → "light" (divine/spiritual light)
- "zulmet" → "darkness" (spiritual darkness)
"""


def get_review_prompt(source_lang: str, target_lang: str, prompt_key: str = "default") -> str:
    """Build the review prompt with dynamic source/target languages.

    The Risale-i Nur glossary is added only when that prompt is in use, so other subjects
    don't get theological wording.
    """
    if prompt_key == "risale_i_nur":
        intro = ("You are a translation quality reviewer specializing in Islamic theological texts, "
                 "particularly Risale-i Nur (Said Nursi's works).")
        domain = RISALE_REVIEW_CONTEXT
        terms_rule = "5. Ensure theological terms are rendered correctly per the domain context above."
    else:
        intro = "You are a translation quality reviewer for live spoken interpretation."
        domain = ""
        terms_rule = "5. Keep names and specialist terms consistent with the previous translations."
    return f"""{intro}

**TRANSLATION DIRECTION:** {source_lang} → {target_lang}
{domain}
**RULES:**
1. If the translation is already natural and accurate, output it UNCHANGED.
2. If the translation sounds awkward, too literal, or has grammar issues, IMPROVE it.
3. PRESERVE all line breaks exactly as they are (they indicate pauses).
4. PRESERVE all "||" markers exactly as they are (they indicate longer pauses).
{terms_rule}
6. Keep the meaning faithful to the source - only improve {target_lang} expression.
7. Use the previous translations for context continuity.
8. Do NOT add explanations - output ONLY the translation in {target_lang}.
{{history_section}}
**Original ({source_lang} source):**
{{original}}

**Translation to review:**
{{translation}}

**Output:** The polished translation in {target_lang} (improved if needed, unchanged if already good). Preserve all line breaks and || markers."""


def construct_history_section(history: list, source_lang: str, target_lang: str) -> str:
    """Build the history section for the review prompt."""
    if not history:
        return ""
    
    lines = ["\n**PREVIOUS TRANSLATIONS (for context continuity):**"]
    for orig, trans in history[-3:]:  # Last 3 for context
        lines.append(f"- {source_lang}: {orig[:100]}{'...' if len(orig) > 100 else ''}")
        lines.append(f"  {target_lang}: {trans[:100]}{'...' if len(trans) > 100 else ''}")
    lines.append("")
    return "\n".join(lines)


async def polish_translation(original: str, translation: str, session: Session, history: list = None) -> str:
    """Optional second pass to review and polish the translation with theological context.
    
    Args:
        original: The original source text
        translation: The first-pass translation
        session: Active session
        history: Optional list of (original, translation) tuples for context
    """
    try:
        openai_key = session.api_keys.get("openai")
        if not openai_key:
            return translation

        # Get languages from config
        source_lang = session.config.get("source_lang_name", "English")
        target_lang = session.config.get("target_lang_name", "Turkish")
        
        history_section = construct_history_section(history or [], source_lang, target_lang)
        
        # Build the review prompt with dynamic languages
        review_prompt = get_review_prompt(source_lang, target_lang, session.config.get("prompt_key", "default"))
        
        client = AsyncOpenAI(api_key=openai_key)
        
        polished = await providers.chat_complete(
            client,
            messages=[
                {"role": "user", "content": review_prompt.format(
                    original=original,
                    translation=translation,
                    history_section=history_section
                )}
            ],
            temperature=0.2,
            max_tokens=500
        )
        
        # If the model returned something, use it; otherwise keep original
        if polished and len(polished) > 5:
            return polished
        return translation
        
    except Exception as e:
        print(f"Review pass error (using original): {e}")
        return translation

def format_text_for_tts(text: str) -> str:
    """Format translation text for natural TTS with SSML breaks.
    
    Converts:
    - '||' markers → 1.5 second pause (major section break)
    - Line breaks → 0.5 second pause (sentence break)
    """
    import re
    
    # Replace || with long pause
    text = re.sub(r'\s*\|\|\s*', ' <break time="1.5s"/> ', text)
    
    # Replace line breaks with short pause (but not multiple)
    text = re.sub(r'\n+', ' <break time="0.5s"/> ', text)
    
    # Clean up multiple spaces
    text = re.sub(r'\s+', ' ', text).strip()
    
    return text



async def generate_openai_audio(text: str, voice_id: str, api_key: str) -> Optional[bytes]:
    """Generate speech using OpenAI TTS."""
    try:
        client = AsyncOpenAI(api_key=api_key)
        # Simple cleanup for OpenAI
        clean_text = text.replace("||", "... ")
        
        response = await client.audio.speech.create(
            model="tts-1",
            voice=voice_id,
            input=clean_text
        )
        return response.content
    except Exception as e:
        print(f"OpenAI TTS Error: {e}")
        return None

async def generate_fish_audio(text: str, voice_id: str) -> Optional[bytes]:
    """Generate speech using Fish Audio."""
    try:
        from fishaudio import FishAudio
        
        key = os.getenv("FISH_AUDIO_API_KEY") or "dummy_key"
        client = FishAudio(api_key=key)
        
        # Use stream and collect for full audio
        audio = client.tts.stream(
            text=text,
            reference_id=voice_id
        ).collect()
        
        return audio
        
    except ImportError:
        # Fall back to old SDK if new one not available
        try:
            key = os.getenv("FISH_AUDIO_API_KEY") or "dummy_key"
            
            # Try synchronous approach with old SDK
            from fish_audio_sdk import Session as FishSession
            
            session = FishSession(key)
            audio_bytes = b""
            for chunk in session.tts(TTSRequest(text=text, reference_id=voice_id)):
                audio_bytes += chunk
            return audio_bytes
        except Exception as e2:
            print(f"Fish Audio TTS Error (fallback): {e2}")
            return None
    except Exception as e:
        print(f"Fish Audio TTS Error: {e}")
        return None

async def generate_deepgram_audio(text: str, voice_id: str, api_key: str) -> Optional[bytes]:
    """Generate speech using Deepgram TTS (Aura-2)."""
    def _speak_sync() -> bytes:
        from deepgram import SpeakOptions
        client = DeepgramClient(api_key)

        # Configure TTS options
        options = SpeakOptions(
            model=voice_id,
            encoding="mp3"
        )

        # Use stream_memory() to get audio as BytesIO (new API, replaces deprecated stream())
        response = client.speak.rest.v("1").stream_memory(
            source={"text": text},
            options=options
        )

        # Get the audio bytes from the BytesIO stream
        return response.stream.getvalue()

    try:
        # The Deepgram SDK call is blocking - run it in a worker thread so it
        # doesn't freeze every other session and listener while it waits
        return await asyncio.to_thread(_speak_sync)

    except Exception as e:
        print(f"Deepgram TTS Error: {e}")
        return None

async def generate_speech(text: str, session: Session, speaker_id: int = 0) -> Optional[bytes]:
    """Generate speech using the configured service."""
    service = session.config.get("tts_service", "elevenlabs")
    target_lang = session.config.get("target_lang", "en")
    
    # FALLBACK: If Deepgram is selected but the language is not supported (e.g. Turkish),
    # automatically switch to OpenAI to avoid "foreigner accent" issues.
    # Supported Deepgram Aura languages: en, fr, de, es, nl, it, ja
    # We check if it's NOT in our explicit map and NOT English
    if service == "deepgram" and target_lang not in ["en", "fr", "de", "es", "nl", "it", "ja"]:
        print(f"⚠️  Deepgram does not support TTS for '{target_lang}'. Falling back to OpenAI.")
        service = "openai"
        # Force a compatible voice for OpenAI
        voice_id = "onyx" 
    else:
        # Get voice based on speaker ID (for diarization)
        voice_id = get_speaker_voice(speaker_id, session=session)
    
    # Format text with SSML breaks for natural pauses (applies mostly to EL)
    # Start with standard formatting
    formatted_text = format_text_for_tts(text)
    
    try:
        if service == "elevenlabs":
            # Get speed from config and clamp to valid range (0.7-1.2)
            speed = session.config.get("tts_speed", 1.0)
            speed = max(0.7, min(1.2, speed))
            
            el_key = session.api_keys.get("elevenlabs")
            if not el_key:
                print("TTS Error (elevenlabs): no ElevenLabs API key provided for this session")
                return None
            
            # Model comes from ELEVENLABS_MODEL (default: a current multilingual model);
            # the target language is passed so non-English text is pronounced correctly.
            return await providers.elevenlabs_tts(
                el_key, voice_id, formatted_text, speed=speed, language_code=target_lang
            )
            
        elif service == "inworld":
            iw_key = providers.resolve_key(session.api_keys, "inworld", session.server_keys_allowed)
            if not iw_key:
                print("TTS Error (inworld): no Inworld API key (visitor not signed in, or INWORLD_API_KEY not set)")
                return None
            return await providers.inworld_tts(
                iw_key, voice_id, text, language=target_lang,
                speaking_rate=session.config.get("tts_speed", 1.0)
            )
            
        elif service == "openai":
            key = session.api_keys.get("openai")
            if not key: return None
            return await generate_openai_audio(text, voice_id, key)
            
        elif service == "fish_audio":
             # Legacy/Removed but if reactivated needs key
             pass
        
        elif service == "deepgram":
             key = session.api_keys.get("deepgram")
             if not key: return None
             return await generate_deepgram_audio(text, voice_id, key)
            
        else:
            print(f"Unknown TTS service: {service}")
            return None
            
    except Exception as e:
        print(f"TTS Error ({service}): {e}")
        return None

async def broadcast_to_listeners(session: Session, message: dict):
    """Broadcast a message to all connected listeners in a session in parallel."""
    if not session or not session.listener_ws_set:
        return
    
    # Define a safe send function that captures failures locally
    async def safe_send(ws):
        try:
            await ws.send_json(message)
            return None # Success
        except Exception:
            return ws # Failure (return the ws to mark for removal)

    # Run all sends concurrently
    # return_exceptions=True is implicit effectively because we catch Exception inside safe_send
    results = await asyncio.gather(*(safe_send(ws) for ws in session.listener_ws_set))
    
    # Collect disconnected sockets (those that returned themselves)
    disconnected = {ws for ws in results if ws is not None}
    
    # Remove disconnected listeners
    if disconnected:
        session.listener_ws_set -= disconnected
        # Optional: Print only if a significant number dropped to avoid log spam
        if len(disconnected) > 0:
             print(f"  📉 Removed {len(disconnected)} disconnected listeners")

async def notify_host_status(session: Session):
    """Tell the host how many listeners are connected."""
    host_ws = getattr(session, "host_ws", None)
    if host_ws is None:
        return
    try:
        await host_ws.send_json({
            "type": "status",
            "listener_count": len(session.listener_ws_set)
        })
    except Exception:
        pass


SPEAKER_PROBLEM_INTERVAL = 10.0   # seconds between repeated problem messages to the speaker

async def notify_speaker_problem(session: Session, message: str):
    """Tell only the person speaking (host, or the Personal Mode user) that something failed.

    Listeners are never told and never hear it. Repeats are limited to one every few seconds
    so a broken key doesn't flood the page.
    """
    now = time.time()
    if now - getattr(session, "_last_problem_notice", 0.0) < SPEAKER_PROBLEM_INTERVAL:
        return
    session._last_problem_notice = now

    if session.id == "PERSONAL":
        targets, msg = list(session.listener_ws_set), {"type": "warning", "message": message}
    else:
        host_ws = getattr(session, "host_ws", None)
        targets, msg = ([host_ws] if host_ws else []), {"type": "error", "message": message}
    for ws in targets:
        try:
            await ws.send_json(msg)
        except Exception:
            pass


def discard_session_if_idle(session: Session):
    """Remove a session that has neither a host nor listeners, and stop its worker."""
    if session.host_ws is None and not session.listener_ws_set:
        if sessions.get(session.id) is session:
            sessions.pop(session.id, None)
        session.processor.stop()
        if session.recording.is_recording:
            # Merging the audio is slow (pydub/ffmpeg) - do it in a worker thread
            asyncio.get_running_loop().create_task(asyncio.to_thread(session.recording.stop_recording))


# Minimum words required to process (filters out breathing, "um", etc.)
MIN_WORDS_TO_PROCESS = 3

# Removed global translation_processor instance

async def process_complete_sentence(text: str, session: Session, speaker_id: int = 0,
                                      history: list = None):
    """Enqueue a complete sentence for processing (Non-blocking)."""
    if session and hasattr(session, 'processor'):
        await session.processor.enqueue(text, speaker_id, history)
    else:
        print("❌ Error: Session has no processor!")


# ============== Static File Routes ==============

@app.get("/", response_class=HTMLResponse)
async def serve_landing():
    return FileResponse("static/index.html")

@app.get("/listen/{session_code}", response_class=HTMLResponse)
async def serve_listener(session_code: str):
    return FileResponse("static/listener.html")

@app.get("/settings", response_class=HTMLResponse)
async def serve_settings():
    return FileResponse("static/settings.html")

@app.get("/host", response_class=HTMLResponse)
async def serve_host():
    return FileResponse("static/host.html")

@app.get("/personal", response_class=HTMLResponse)
async def serve_personal():
    return FileResponse("static/personal.html")

@app.get("/setup", response_class=HTMLResponse)
async def serve_setup():
    return FileResponse("static/setup.html")

@app.get("/login", response_class=HTMLResponse)
async def serve_login():
    return FileResponse("static/login.html")

# ============== API Routes ==============

@app.get("/health")
async def health_check():
    return {"status": "healthy", "timestamp": datetime.now().isoformat()}

# The /api/context endpoints were removed: anyone who knew a Session ID could read its
# recent transcript, and the size/clear endpoints changed a global value nothing used.

@app.get("/api/session/{session_id}")
async def get_session_info(session_id: str):
    """Get session information"""
    session = get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")
    return session.to_dict()


@app.get("/api/config")
async def get_public_config():
    """Public, non-secret settings the web pages need."""
    return {"host_login_required": HOST_LOGIN_REQUIRED, **providers.describe()}

# Key tests are throttled per visitor so the endpoint can't be used to try many keys
KEY_TEST_LIMIT = 20          # tests ...
KEY_TEST_WINDOW = 60.0       # ... per this many seconds
_key_test_times: Dict[str, list] = {}

@app.post("/api/keys/test")
async def test_api_key(request: Request, service: str,
                       x_api_key: Optional[str] = Header(default=None)):
    """Check that an API key works (used by the guided setup page).

    The key arrives in the X-API-Key header, is used for one small request to the
    provider, and is neither stored nor logged.
    """
    if service not in ("deepgram", "openai", "elevenlabs"):
        raise HTTPException(status_code=400, detail="Unknown service")

    client_id = request.client.host if request.client else "unknown"
    now = time.time()
    recent = [t for t in _key_test_times.get(client_id, []) if now - t < KEY_TEST_WINDOW]
    if len(recent) >= KEY_TEST_LIMIT:
        return JSONResponse(status_code=429, content={
            "ok": False, "status": "error",
            "message": "Too many tests in a short time. Wait a minute and try again."
        })
    recent.append(now)
    _key_test_times[client_id] = recent
    if len(_key_test_times) > 5000:   # keep the table small
        for k in [k for k, v in _key_test_times.items() if not v or now - v[-1] > KEY_TEST_WINDOW]:
            _key_test_times.pop(k, None)

    return await providers.test_key(service, x_api_key or "")

@app.get("/api/languages")
async def get_languages():
    """Get available languages"""
    return {"languages": [{"code": c, "name": n} for c, n, _ in LANGUAGES]}

@app.get("/api/voices")
async def get_voices(service: str = "elevenlabs", refresh: bool = False,
                     x_api_key: Optional[str] = Header(default=None),
                     authorization: Optional[str] = Header(default=None)):
    """Get available voices for a specific service.
    
    Args:
        service: Service name
        refresh: Force refresh
        x_api_key: API key for the service, sent in the X-API-Key header
                   (never in the URL, so it stays out of access logs)
    """
    api_key = x_api_key
    
    # Check for custom voices first
    custom_voices = load_custom_voices()
    
    if service == "elevenlabs":
        if not api_key:
            return {"voices": [], "error": "API key required"}
            
        print(f"Fetching ElevenLabs voices with key ending in ...{api_key[-4:] if len(api_key)>4 else '****'}")
        voices = await fetch_elevenlabs_voices_api(api_key)
            
        # Add custom voices at the top
        return {"voices": [{"id": v[0], "name": v[1], "description": v[2]} for v in custom_voices + voices]}
        
    elif service == "openai":
         # OpenAI voices are static/hardcoded for now, no key check needed for listing
        return {"voices": [{"id": v[0], "name": v[1], "description": v[2]} for v in OPENAI_VOICES]}
        
    elif service == "deepgram":
        if not api_key:
             return {"voices": [], "error": "API key required"}
             
        print(f"Fetching Deepgram voices with key ending in ...{api_key[-4:] if len(api_key)>4 else '****'}")
        voices = await fetch_deepgram_voices_api(api_key)
            
        return {"voices": [{"id": v[0], "name": v[1], "description": v[2]} for v in voices]}
        
    elif service == "inworld":
        # The server's own Inworld key is only used for signed-in users (Authorization: Bearer <id token>)
        if not api_key:
            allowed = await server_keys_allowed(bearer_token(authorization))
            api_key = providers.resolve_key(None, "inworld", allowed)
        # Without a key this returns Inworld's built-in voice list (no request is made)
        voices = await providers.inworld_voices(api_key)
        return {"voices": [{"id": v[0], "name": v[1], "description": v[2]} for v in voices]}
        
    return {"voices": []}

@app.get("/api/prompts")
async def get_prompts():
    """Get available translation prompts"""
    return {
        "prompts": [
            {"key": k, "name": v.get("name", k), "description": v.get("description", "")}
            for k, v in TRANSLATION_PROMPTS.items()
        ]
    }

# ============== WebSocket Routes ==============

@app.websocket("/ws/listener/{session_id}")
async def listener_websocket(websocket: WebSocket, session_id: str):
    """WebSocket endpoint for listeners"""
    
    # Validate/Sanitize ID
    try:
        session_id = validate_session_id(session_id)
    except HTTPException:
        await websocket.accept()
        await websocket.close(code=4000, reason="Invalid Session ID")
        return

    # Look up session
    session = get_session(session_id)
    
    # Debug logging
    print(f"DEBUG: Listener connecting with session_id='{session_id}'")
    
    if not session:
        print(f"DEBUG: Session not found! Rejecting connection.")
        # Accept first so the browser receives the 4004 code (otherwise it only sees a generic failure)
        await websocket.accept()
        await websocket.close(code=4004, reason="Session not found")
        return
    
    await websocket.accept()
    session.listener_ws_set.add(websocket)
    await notify_host_status(session)
    
    print(f"Listener connected to {session_id} ({len(session.listener_ws_set)} total)")
    
    # Send current session status
    await websocket.send_json({
        "type": "session_info",
        "session": session.to_dict()
    })
    
    try:
        while True:
            # Wait for message with timeout for keepalive
            try:
                message = await asyncio.wait_for(websocket.receive(), timeout=15.0)
                if message["type"] == "websocket.disconnect":
                    break
                # Handle ping from client
                if message.get("type") == "websocket.receive":
                    data = message.get("text", "")
                    if data == "ping":
                        await websocket.send_text("pong")
            except asyncio.TimeoutError:
                # Send keepalive ping to client
                try:
                    await websocket.send_json({"type": "ping"})
                except Exception:
                    break  # Connection lost
    
    except WebSocketDisconnect:
        pass
    
    finally:
        if session:
             session.listener_ws_set.discard(websocket)
             print(f"Listener disconnected from {session_id} ({len(session.listener_ws_set)} remaining)")
             await notify_host_status(session)
             discard_session_if_idle(session)


@app.websocket("/ws/personal")
async def personal_translation_ws(websocket: WebSocket):
    """WebSocket endpoint for Personal Mode translation.
    
    Flow:
    1. Receive config with API keys, source/target lang
    2. Receive audio chunks from browser
    3. Send to Deepgram for transcription
    4. Translate via OpenAI
    5. Generate TTS
    6. Send audio back to browser
    """
    await websocket.accept()
    print("Personal Mode: Client connected")

    dg_connection = None
    user_config = {}
    session: Optional[Session] = None
    flush_task: Optional[asyncio.Task] = None
    
    try:
        # Wait for config message first
        config_msg = await websocket.receive_json()
        if config_msg.get("type") != "config":
            await websocket.send_json({"type": "error", "message": "Expected config message first"})
            return
        
        user_config = config_msg
        user_keys = config_msg.get("api_keys", {})
        user_context = config_msg.get("context", "")  # User-provided translation context
        
        # Signed-in users (optional in Personal Mode) may use the server's SONIOX/INWORLD keys
        allow_server_keys = await server_keys_allowed(config_msg.get("id_token"))

        # Strict BYOK Check
        if not check_api_keys(user_keys, allow_server_keys):
            print("Personal Mode: Missing API keys")
            await websocket.send_json({
                "type": "error",
                "message": "Missing API Keys. Please provide Deepgram and OpenAI keys in Settings (the budget tier also requires signing in)."
            })
            await websocket.close(code=4003, reason="Missing API Keys")
            return
        
        # Get language codes and names
        source_lang_code = config_msg.get("source_lang", "tr")
        target_lang_code = config_msg.get("target_lang", "en")
        source_lang_name = next((name for code, name, dg in LANGUAGES if code == source_lang_code), "Turkish")
        target_lang_name = next((name for code, name, dg in LANGUAGES if code == target_lang_code), "English")
        dg_lang_code = next((dg for code, name, dg in LANGUAGES if code == source_lang_code), "en")
        
        # Update config with user preferences including language names
        # Local config dict, not global 'config'
        local_config = {
            "source_lang": source_lang_code,
            "target_lang": target_lang_code,
            "source_lang_name": source_lang_name,
            "target_lang_name": target_lang_name,
            "tts_service": config_msg.get("tts_service") or providers.TTS_PROVIDER,
            "voice_id": config_msg.get("voice_id"), # Update voice preference
            "user_context": user_context,  # Store user context for translation
            "prompt_key": pick_prompt_key(config_msg.get("prompt_key"), "default"),
            "tts_speed": clamp_tts_speed(config_msg.get("tts_speed"), default=1.0),
            "enable_review_pass": config_msg.get("enable_review_pass") is True,
        }
        
        # Create a temporary session object for this personal connection
        # so we can use the helper functions that expect a Session
        session = Session(id="PERSONAL")
        session.api_keys = user_keys
        session.config = local_config
        session.server_keys_allowed = allow_server_keys
        # Add the current websocket to the listener set so the processor can send to it
        session.listener_ws_set.add(websocket)
        
        if user_context:
            print(f"Personal Mode: Using custom context ({len(user_context)} chars)")
        
        # Initialize Deepgram connection
        async def _stt_error(message: str):
            try:
                await websocket.send_json({"type": "error", "message": message})
            except Exception:
                pass
        
        if providers.STT_PROVIDER == "soniox":
            dg_connection = providers.SonioxConnection(
                api_key=providers.resolve_key(user_keys, "soniox", allow_server_keys),
                language=source_lang_code, diarize=False, interim=True,
                on_error=_stt_error
            )
        else:
            dg_client = DeepgramClient(user_keys["deepgram"])
            dg_connection = dg_client.listen.asyncwebsocket.v("1")
        
        # Buffer for accumulating transcripts - SAME SETTINGS AS GUI MODE
        # timeout_seconds=15.0 for batching, batch_threshold=10 words, min_words=3
        transcript_buffer = TranslationBuffer(timeout_seconds=15.0, batch_threshold=10)
        current_speaker = 0
        
        # Deepgram handlers - matching GUI mode logic
        async def on_transcript(self, result, **kwargs):
            nonlocal current_speaker
            
            transcript = result.channel.alternatives[0].transcript
            is_final = result.is_final
            
            if not transcript:
                return
            
            # Check audio confidence and warn if low
            confidence = result.channel.alternatives[0].confidence
            if confidence is not None and confidence < 0.7 and is_final:
                await websocket.send_json({
                    "type": "warning",
                    "message": "Low audio quality detected. Try moving closer to the speaker or reducing background noise.",
                    "confidence": round(confidence, 2)
                })
                print(f"  ⚠️ Low confidence ({confidence:.0%}): '{transcript[:40]}...'")
            
            # Extract speaker ID if diarization is enabled
            words = result.channel.alternatives[0].words
            speaker_id = current_speaker
            if words and len(words) > 0:
                first_word = words[0]
                if hasattr(first_word, 'speaker') and first_word.speaker is not None:
                    speaker_id = min(first_word.speaker, 2)
            
            if is_final:
                # Check if speaker changed - flush buffer first
                if speaker_id != current_speaker and transcript_buffer.has_pending():
                    content, old_speaker, history = transcript_buffer.flush()
                    if content:
                        await process_and_send(content, old_speaker, history)
                
                current_speaker = speaker_id
                
                # Add to buffer
                transcript_buffer.add_segment(transcript, speaker_id)
                
                # Check if we should flush
                if transcript_buffer.should_flush():
                    content, flush_speaker, history = transcript_buffer.flush()
                    if content:
                        await process_and_send(content, flush_speaker, history)
                else:
                    # Show buffering status on webpage
                    buffer_content = transcript_buffer.get_buffer_content()
                    word_count = transcript_buffer.get_word_count()
                    time_elapsed = transcript_buffer.get_time_elapsed()
                    
                    await websocket.send_json({
                        "type": "transcript", 
                        "text": buffer_content,
                        "buffering": True,
                        "word_count": word_count,
                        "time_elapsed": round(time_elapsed, 1)
                    })
                    
                    # Also show in console like GUI mode
                    preview = buffer_content[:60] + "..." if len(buffer_content) > 60 else buffer_content
                    print(f"  [Personal] ({word_count}w, {time_elapsed:.0f}s/{transcript_buffer.timeout_seconds:.0f}s) {preview}", end="\r")
            else:
                # Interim results - show live typing
                buffer_content = transcript_buffer.get_buffer_content()
                current = buffer_content + " " + transcript if buffer_content else transcript
                await websocket.send_json({
                    "type": "transcript",
                    "text": current,
                    "interim": True
                })
        
        async def process_and_send(text: str, speaker_id: int, history: list):
            """Enqueue to the session's personal worker queue."""
            if session and session.processor:
                await session.processor.enqueue(text, speaker_id, history)
            else:
                 # Fallback (shouldn't happen)
                 print("Error: Personal session has no processor")
        
        # Set handlers
        dg_connection.on(LiveTranscriptionEvents.Transcript, on_transcript)
        
        # Start Deepgram connection
        options = LiveOptions(
            model="nova-3",
            language=dg_lang_code,
            smart_format=True,
            punctuate=True,
            diarize=False,  # No diarization for personal mode (single user)
            interim_results=True,  # Show live typing
            endpointing=300,
        )
        
        connected = await dg_connection.start(options)
        if not connected:
            await websocket.send_json({"type": "error", "message": f"Failed to connect to speech recognition ({providers.STT_PROVIDER}). Check the API key."})
            return
        
        print(f"Personal Mode: Deepgram connected ({source_lang_code} -> {target_lang_code})")
        flush_task = asyncio.create_task(flush_on_timeout(transcript_buffer, process_and_send))
        
        # Receive audio chunks
        while True:
            message = await websocket.receive()
            
            if message["type"] == "websocket.disconnect":
                break
            
            if "bytes" in message:
                # Send audio to Deepgram
                await dg_connection.send(message["bytes"])
            elif "text" in message:
                # Handle text commands (ping, config updates)
                try:
                    data = json.loads(message["text"])
                    if data.get("type") == "ping":
                        await websocket.send_json({"type": "pong"})
                except Exception:
                    pass
    
    except WebSocketDisconnect:
        print("Personal Mode: Client disconnected")
    except Exception as e:
        print(f"Personal Mode error: {e}")
        try:
            await websocket.send_json({"type": "error", "message": "Something went wrong on the server. Please try again."})
        except Exception:
            pass
    finally:
        if flush_task:
            flush_task.cancel()
        if dg_connection:
            try:
                await dg_connection.finish()
            except Exception:
                pass

        # Cleanup processor
        if session and hasattr(session, 'processor'):
            session.processor.stop()
            
        print("Personal Mode: Connection closed")


@app.websocket("/ws/host/{session_id}")
async def host_broadcast_ws(websocket: WebSocket, session_id: str):
    """WebSocket endpoint for Host Mode broadcasting from browser.
    
    Similar to Personal Mode but also broadcasts to listeners.
    """
    
    # Validate ID
    try:
         session_id = validate_session_id(session_id)
    except HTTPException:
         await websocket.close(code=4000, reason="Invalid Session ID")
         return
         
    await websocket.accept()
    print(f"Host Mode: Client connected for session {session_id}")

    if len(session_id) < MIN_SESSION_ID_LENGTH:
        # Short codes like "TEST" are easy to guess - anyone could listen in
        await websocket.send_json({
            "type": "error",
            "message": f"Session ID must be at least {MIN_SESSION_ID_LENGTH} letters or numbers so it can't be guessed."
        })
        await websocket.close(code=4000, reason="Session ID too short")
        return

    dg_connection = None
    session: Optional[Session] = None
    transcript_buffer: Optional[TranslationBuffer] = None
    flush_task: Optional[asyncio.Task] = None

    try:
        # Wait for config message with KEYS (Strict BYOK)
        config_msg = await websocket.receive_json()
        if config_msg.get("type") != "config":
            await websocket.send_json({"type": "error", "message": "Expected config message first"})
            return
        
        # Hosting requires a signed-in user: verify the Firebase ID token on the server.
        # (The login page alone is not protection - anyone can open a WebSocket directly.)
        host_uid: Optional[str] = None
        if HOST_LOGIN_REQUIRED:
            host_uid = await verify_host_token(config_msg.get("id_token"))
            if not host_uid:
                print(f"Host Mode: Rejected unauthenticated host for session {session_id}")
                await websocket.send_json({
                    "type": "error",
                    "code": "login_required",
                    "message": "Please sign in to host a session. If you are signed in, sign out and back in, then try again."
                })
                await websocket.close(code=4001, reason="Login required")
                return
        
        user_keys = config_msg.get("api_keys", {})
        # Signed-in hosts (or local dev without login) may use the server's SONIOX/INWORLD keys
        allow_server_keys = bool(host_uid) or not HOST_LOGIN_REQUIRED

        # Strict BYOK Check
        if not check_api_keys(user_keys, allow_server_keys):
            await websocket.send_json({
                "type": "error",
                "message": "Missing API Keys. Please provide Deepgram and OpenAI keys in Settings (budget tier also needs SONIOX_API_KEY on the server)."
            })
            # Give client a moment to read error before closing?
            # Actually, just return, client can stay connected to try again or we close?
            # Let's close with policy violation
            await websocket.close(code=4003, reason="Missing API Keys")
            return
            
        user_context = config_msg.get("context", "")
        
        # Initialize Clients logic is now per-request/session based on keys
        # We don't init global clients.
        
        # Get language codes and names
        source_lang_code = config_msg.get("source_lang", "tr")
        target_lang_code = config_msg.get("target_lang", "en")
        source_lang_name = next((name for code, name, dg in LANGUAGES if code == source_lang_code), "Turkish")
        target_lang_name = next((name for code, name, dg in LANGUAGES if code == target_lang_code), "English")
        dg_lang_code = next((dg for code, name, dg in LANGUAGES if code == source_lang_code), "en")
        
        # Create Session if not exists, or update if exists
        # NOTE: If we want strict isolation, maybe we fail if session exists and keys don't match?
        # For simplicity: First host "claims" the session. Subsequent hosts on same ID?
        # If multiple hosts connect to same session ID, they share it.
        # But keys are stored in the Session object.
        # Ideally, we update the keys with the latest connector?
        # Let's say: Update keys.
        
        existing = sessions.get(session_id)
        if existing is not None and existing.host_ws is not None:
            # Someone is already broadcasting on this ID - never let a second
            # connection take over (or reconfigure) a live session.
            print(f"Host Mode: Rejected second host for live session {session_id}")
            await websocket.send_json({
                "type": "error",
                "message": "This Session ID is already being broadcast by another host. Please choose a different Session ID."
            })
            await websocket.close(code=4009, reason="Session in use")
            return
        
        if (existing is not None and HOST_LOGIN_REQUIRED
                and existing.owner_uid and existing.owner_uid != host_uid):
            # The session still has listeners from a different host's broadcast -
            # another account must not be able to step in and speak to them.
            print(f"Host Mode: Rejected non-owner host for session {session_id}")
            await websocket.send_json({
                "type": "error",
                "message": "This Session ID belongs to another host. Please choose a different Session ID."
            })
            await websocket.close(code=4009, reason="Session in use")
            return
        
        session = existing
        if not session:
            session = Session(
                id=session_id,
                source_lang=source_lang_code,
                target_lang=target_lang_code,
                source_lang_name=source_lang_name,
                target_lang_name=target_lang_name,
                is_live=True
            )
            sessions[session_id] = session
        else:
            # Update existing session
            session.source_lang = source_lang_code
            session.target_lang = target_lang_code
            session.source_lang_name = source_lang_name
            session.target_lang_name = target_lang_name
            session.is_live = True
            
        # This connection now owns the session
        session.host_ws = websocket
        if host_uid:
            session.owner_uid = host_uid
        
        # Store keys and config in session
        session.api_keys = user_keys
        session.server_keys_allowed = allow_server_keys
        session.config = {
             "source_lang": source_lang_code,
            "target_lang": target_lang_code,
            "source_lang_name": source_lang_name,
            "target_lang_name": target_lang_name,
            "tts_service": config_msg.get("tts_service") or providers.TTS_PROVIDER,
            "voice_id": config_msg.get("voice_id"),
            "translation_model": providers.TRANSLATION_MODEL,  # from TRANSLATOR_TIER / TRANSLATION_MODEL
            # The page may choose these; otherwise HOST_PROMPT_KEY / speed 0.8 (the previous fixed values)
            "prompt_key": pick_prompt_key(config_msg.get("prompt_key"), HOST_PROMPT_KEY),
            "tts_speed": clamp_tts_speed(config_msg.get("tts_speed"), default=0.8),
            "enable_review_pass": config_msg.get("enable_review_pass") is True,
            "main_speaker_name": "Speaker"
        }
        print(f"Host Mode: prompt '{session.config['prompt_key']}', speed {session.config['tts_speed']}, "
              f"review pass {'on' if session.config['enable_review_pass'] else 'off'}")
        
        if user_context:
            print(f"Host Mode: Using custom context ({len(user_context)} chars)")
            session.config["user_context"] = user_context
            
        # Update speaker map
        if "speakers" in config_msg:
            speakers_config = config_msg["speakers"]
            for sid, vid in speakers_config.items():
                try:
                    session.speaker_map[int(sid)] = vid
                except ValueError:
                    pass
        elif config_msg.get("voice_id"):
             session.speaker_map[0] = config_msg.get("voice_id")
             
        # Initialize translation buffer (local to this connection loop, 
        # but context is in session)
        transcript_buffer = TranslationBuffer(timeout_seconds=8.0, batch_threshold=10)
        
        # Initialize Deepgram
        async def _stt_error(message: str):
            try:
                await websocket.send_json({"type": "error", "message": message})
            except Exception:
                pass
        
        if providers.STT_PROVIDER == "soniox":
            dg_connection = providers.SonioxConnection(
                api_key=providers.resolve_key(user_keys, "soniox", allow_server_keys),
                language=source_lang_code, diarize=True, interim=False,
                on_error=_stt_error
            )
        else:
            dg_client = DeepgramClient(user_keys["deepgram"])
            dg_connection = dg_client.listen.asyncwebsocket.v("1")
        
        async def on_transcript(self, result, **kwargs):
            alternative = result.channel.alternatives[0]
            transcript = alternative.transcript
            if not transcript:
                return

            # Deepgram puts the speaker number on each word, not on the transcript
            speaker_id = speaker_from_result(alternative)
            speaker_name = get_speaker_name(speaker_id)

            # A new speaker starts: translate what the previous speaker said first,
            # so it is spoken in the previous speaker's voice
            if speaker_id != transcript_buffer.current_speaker and transcript_buffer.has_pending():
                content, old_speaker, history = transcript_buffer.flush()
                if content:
                    await process_complete_sentence(content, session, old_speaker, history)

            # Add to buffer first
            transcript_buffer.add_segment(transcript, speaker_id)
            
            # Show the current buffer content (what will be translated)
            buffer_content = transcript_buffer.get_buffer_content()
            if buffer_content:
                await websocket.send_json({
                    "type": "transcript", 
                    "text": buffer_content,
                    "speaker": speaker_name
                })
            
            # Check if ready
            if transcript_buffer.should_flush():
                content, spk_id, history = transcript_buffer.flush()
                if content:
                    try:
                        # Process translation + TTS (using helper which uses session)
                        # We need to call process_complete_sentence but it needs 'session'
                        # Wait, the helper `process_complete_sentence` handles broadcast too.
                        # So we can just call that!
                        
                        # The session worker translates, sends the text to the host,
                        # generates speech and broadcasts to listeners - exactly once.
                        await process_complete_sentence(content, session, spk_id, history)

                    except Exception as e:
                        print(f"Host Mode translation error: {e}")
        
        dg_connection.on(LiveTranscriptionEvents.Transcript, on_transcript)
        
        options = LiveOptions(
            model="nova-3",
            language=dg_lang_code,
            smart_format=True,
            punctuate=True,
            diarize=True,
            diarize_version="3",
            interim_results=False,
            endpointing=300,
        )
        
        connected = await dg_connection.start(options)
        if not connected:
            await websocket.send_json({"type": "error", "message": f"Failed to connect to speech recognition ({providers.STT_PROVIDER}). Check the API key."})
            return
        
        print(f"Host Mode: Broadcasting session {session_id}")

        async def _flush_to_session(content, speaker_id, history):
            await process_complete_sentence(content, session, speaker_id, history)
        flush_task = asyncio.create_task(flush_on_timeout(transcript_buffer, _flush_to_session))

        await notify_host_status(session)
        await broadcast_to_listeners(session, {"type": "status", "is_live": True})
        
        # Main loop
        while True:
            message = await websocket.receive()
            if message["type"] == "websocket.disconnect":
                break
            
            if "bytes" in message:
                await dg_connection.send(message["bytes"])
            elif "text" in message:
                try:
                    data = json.loads(message["text"])
                    if data.get("type") == "ping":
                        await websocket.send_json({
                            "type": "pong",
                            "listener_count": len(session.listener_ws_set) if session else 0
                        })
                except Exception:
                    pass
    
    except WebSocketDisconnect:
        print(f"Host Mode: Client disconnected from session {session_id}")
    except Exception as e:
        print(f"Host Mode error: {e}")
        try:
            await websocket.send_json({"type": "error", "message": "Something went wrong on the server. Please try again."})
        except Exception:
            pass
    finally:
        if flush_task:
            flush_task.cancel()
        if dg_connection:
            try:
                await dg_connection.finish()
            except Exception:
                pass

        # Translate the host's last words instead of dropping them (listeners still hear them)
        if session and session.host_ws is websocket and transcript_buffer and transcript_buffer.has_pending():
            try:
                content, spk_id, history = transcript_buffer.flush()
                if content:
                    await process_complete_sentence(content, session, spk_id, history)
            except Exception as e:
                print(f"Host Mode: could not translate the final words: {e}")

        # We don't necessarily destroy the session?
        # Listeners might still be there waiting for reconnect?
        # But if host leaves, it's not live.
        if session and session.host_ws is websocket:
            session.is_live = False
            session.host_ws = None
            # Tell listeners the speaker has stopped (they stay connected in case the host returns)
            await broadcast_to_listeners(session, {
                "type": "status",
                "is_live": False,
                "message": "The speaker has paused or ended the session."
            })
            discard_session_if_idle(session)
                
        print(f"Host Mode: Session {session_id} ended")

# ============== Startup / Shutdown ==============

@app.on_event("startup")
async def startup_event():
    """Initialize on server startup"""
    # Removed global session creation for Strict BYOK
    # Sessions are now created on demand
    
    # Web-only mode - print startup info
    print(f"\n{'='*50}")
    print("[ Realtime Translator Server ]")
    print(f"   Landing:  http://localhost:8000/")
    print(f"   Host:     http://localhost:8000/host")
    print(f"   Personal: http://localhost:8000/personal")
    print(f"{'='*50}\n")
    print("running in strict BYOK mode - Keys required per session")
    d = providers.describe()
    print(f"Tier: {d['tier'].upper()}  |  speech-to-text: {d['stt_provider']}  |  "
          f"translation: {d['translation_model']}  |  default voice service: {d['tts_provider']}")

@app.on_event("shutdown")
async def shutdown_event():
    """Cleanup on server shutdown"""
    # Notify sessions
    # (Optional: iterate sessions and notify)
    pass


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
        ws_ping_timeout=60
    )
