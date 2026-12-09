"""Server attack surface and key-source reporting (no network, no API keys).

- The unauthenticated /ws/personal endpoint stays removed; only /ws/host and /ws/listener exist.
- The startup banner always says strict BYOK. Provider key variables set in the environment are
  named in one warning, never with their values, and ignored (see test_strict_byok.py).

Run: python tests/test_security_surface.py   (or python -m unittest discover -s tests)
"""

from __future__ import annotations

import contextlib
import io
import os
import sys
import unittest
from pathlib import Path
from unittest import mock

TESTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TESTS_DIR.parent
for _p in (str(REPO_ROOT), str(TESTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from fastapi import HTTPException  # noqa: E402
from starlette.routing import WebSocketRoute  # noqa: E402

import server  # noqa: E402
from _bounded import BoundedAsyncTestCase  # noqa: E402
from _pinned_env import pin_provider_settings  # noqa: E402

# Sentinel values only; never real keys.
FAKE_SONIOX = "test-soniox-env-key-sentinel"
FAKE_INWORLD = "test-inworld-env-key-sentinel"
FAKE_OPENAI = "test-openai-env-key-sentinel"


def set_env_keys(testcase: unittest.TestCase, **keys: str) -> None:
    """Make the provider key variables exactly `keys` for one test (restored afterwards)."""
    patcher = mock.patch.dict(os.environ)
    patcher.start()
    testcase.addCleanup(patcher.stop)
    for name in server.PROVIDER_KEY_ENV_VARS:
        os.environ.pop(name, None)
    os.environ.update(keys)


class RemovedPersonalEndpointTest(unittest.TestCase):
    def test_only_host_and_listener_websockets_exist(self) -> None:
        ws_paths = sorted(r.path for r in server.app.routes if isinstance(r, WebSocketRoute))
        self.assertEqual(ws_paths, ["/ws/host/{session_id}", "/ws/listener/{session_id}"])

    def test_personal_is_not_a_valid_room_code(self) -> None:
        for raw in ("PERSONAL", "personal"):
            with self.assertRaises(HTTPException) as ctx:
                server.validate_session_id(raw)
            self.assertEqual(ctx.exception.status_code, 400)
        self.assertEqual(server.validate_session_id(" 123456 "), "123456")


class ProviderKeyEnvVarsTest(unittest.TestCase):
    def test_names_only_the_variables_that_are_set(self) -> None:
        set_env_keys(self, SONIOX_API_KEY=FAKE_SONIOX, OPENAI_API_KEY=FAKE_OPENAI, INWORLD_API_KEY="  ")
        self.assertEqual(server.provider_key_env_vars(), ["OPENAI_API_KEY", "SONIOX_API_KEY"])

    def test_none_set(self) -> None:
        set_env_keys(self)
        self.assertEqual(server.provider_key_env_vars(), [])

    def test_server_key_fallback_is_gone(self) -> None:
        self.assertFalse(hasattr(server, "server_key_fallback_providers"))
        self.assertFalse(hasattr(server.providers, "resolve_key"))


class StartupBannerTest(BoundedAsyncTestCase):
    async def _banner(self) -> str:
        for name, value in (("sessions", {}), ("_recently_ended_codes", {})):
            patcher = mock.patch.object(server, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            async with server.lifespan(server.app):
                pass
        return out.getvalue()

    async def test_banner_says_strict_byok_on_both_tiers(self) -> None:
        for tier in ({}, {"STT_PROVIDER": "soniox", "TTS_PROVIDER": "inworld"}):
            with self.subTest(tier=tier or "premium"):
                pin_provider_settings(self, **tier)
                set_env_keys(self, SONIOX_API_KEY=FAKE_SONIOX, INWORLD_API_KEY=FAKE_INWORLD)
                with self.assertLogs(server.logger, level="WARNING"):
                    banner = await self._banner()
                key_line = next(line for line in banner.splitlines() if line.startswith("API keys:"))
                self.assertIn("strict BYOK", key_line)
                self.assertIn("never uses its own", key_line)
                self.assertNotIn(FAKE_SONIOX, banner)
                self.assertNotIn(FAKE_INWORLD, banner)

    async def test_env_keys_get_one_warning_with_names_only(self) -> None:
        pin_provider_settings(self)
        set_env_keys(self, SONIOX_API_KEY=FAKE_SONIOX, INWORLD_API_KEY=FAKE_INWORLD, OPENAI_API_KEY=FAKE_OPENAI)
        with self.assertLogs(server.logger, level="WARNING") as logs:
            banner = await self._banner()
        self.assertEqual(len(logs.output), 1, logs.output)
        warning = logs.output[0]
        for name in ("OPENAI_API_KEY", "SONIOX_API_KEY", "INWORLD_API_KEY"):
            self.assertIn(name, warning)
        self.assertNotIn("DEEPGRAM_API_KEY", warning)
        self.assertIn("ignor", warning.lower())
        self.assertIn("deleted", warning)
        for value in (FAKE_SONIOX, FAKE_INWORLD, FAKE_OPENAI):
            self.assertNotIn(value, warning)
            self.assertNotIn(value, banner)

    async def test_no_warning_without_env_keys(self) -> None:
        pin_provider_settings(self)
        set_env_keys(self)
        with self.assertNoLogs(server.logger, level="WARNING"):
            banner = await self._banner()
        self.assertIn("API keys: strict BYOK", banner)


if __name__ == "__main__":
    unittest.main()
