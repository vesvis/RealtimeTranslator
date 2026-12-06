"""Pin the settings the tests rely on, so results don't depend on the developer's .env.

server.py calls load_dotenv(override=True) on import and providers.py reads the tier settings
(TRANSLATOR_TIER, STT_PROVIDER, TRANSLATION_MODEL, ...) at import time, so a local .env would
otherwise change what the tests exercise. Call these from setUp/asyncSetUp: they patch the
module attributes after import and undo the patch when the test ends. Production code is untouched.
"""

from __future__ import annotations

import unittest
from unittest import mock

import providers

_PREMIUM = providers.TIERS["premium"]

PINNED_PROVIDER_SETTINGS = {
    "TIER": "premium",
    "STT_PROVIDER": _PREMIUM["stt"],
    "TRANSLATION_MODEL": _PREMIUM["translation_model"],
    "FALLBACK_TRANSLATION_MODEL": "gpt-4o-mini",
    "TTS_PROVIDER": _PREMIUM["tts"],
}


def pin_provider_settings(testcase: unittest.TestCase, **overrides) -> None:
    """Patch providers' env-derived tier settings to the premium defaults for one test."""
    patcher = mock.patch.multiple(providers, **{**PINNED_PROVIDER_SETTINGS, **overrides})
    patcher.start()
    testcase.addCleanup(patcher.stop)


def pin_server_settings(testcase: unittest.TestCase, server_module, **overrides) -> None:
    """Pin server's env-derived flags (and the provider tier) for one test."""
    pin_provider_settings(testcase)
    patcher = mock.patch.multiple(server_module, **{"LOG_TRANSCRIPTS": False, **overrides})
    patcher.start()
    testcase.addCleanup(patcher.stop)
