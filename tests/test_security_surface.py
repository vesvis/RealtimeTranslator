"""Server attack surface and key-source reporting (no network, no API keys).

- The unauthenticated /ws/personal endpoint stays removed; only /ws/host and /ws/listener exist.
- The startup banner names the providers that would use a server key from the environment,
  never prints a key value, and only claims strict BYOK when no server key would be used.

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


def set_env_keys(testcase: unittest.TestCase, **keys: str) -> None:
    """Make SONIOX_API_KEY / INWORLD_API_KEY exactly `keys` for one test (restored afterwards)."""
    patcher = mock.patch.dict(os.environ)
    patcher.start()
    testcase.addCleanup(patcher.stop)
    for name in ("SONIOX_API_KEY", "INWORLD_API_KEY"):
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


class ServerKeyFallbackTest(unittest.TestCase):
    def test_premium_stack_never_uses_server_keys(self) -> None:
        pin_provider_settings(self)
        set_env_keys(self, SONIOX_API_KEY=FAKE_SONIOX, INWORLD_API_KEY=FAKE_INWORLD)
        self.assertEqual(server.server_key_fallback_providers(), [])

    def test_budget_stack_lists_providers_with_env_keys(self) -> None:
        pin_provider_settings(self, STT_PROVIDER="soniox", TTS_PROVIDER="inworld")
        set_env_keys(self, SONIOX_API_KEY=FAKE_SONIOX, INWORLD_API_KEY=FAKE_INWORLD)
        self.assertEqual(server.server_key_fallback_providers(), ["soniox", "inworld"])

    def test_budget_stack_without_env_keys_uses_none(self) -> None:
        pin_provider_settings(self, STT_PROVIDER="soniox", TTS_PROVIDER="inworld")
        set_env_keys(self)
        self.assertEqual(server.server_key_fallback_providers(), [])

    def test_only_the_active_providers_count(self) -> None:
        pin_provider_settings(self, STT_PROVIDER="soniox")  # premium voice service (openai)
        set_env_keys(self, SONIOX_API_KEY=FAKE_SONIOX, INWORLD_API_KEY=FAKE_INWORLD)
        self.assertEqual(server.server_key_fallback_providers(), ["soniox"])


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

    async def test_banner_names_server_key_providers_without_values(self) -> None:
        pin_provider_settings(self, STT_PROVIDER="soniox", TTS_PROVIDER="inworld")
        set_env_keys(self, SONIOX_API_KEY=FAKE_SONIOX, INWORLD_API_KEY=FAKE_INWORLD)
        banner = await self._banner()
        key_line = next(line for line in banner.splitlines() if line.startswith("API keys:"))
        self.assertIn("soniox, inworld", key_line)
        self.assertNotIn("strict BYOK", banner)
        self.assertNotIn(FAKE_SONIOX, banner)
        self.assertNotIn(FAKE_INWORLD, banner)

    async def test_banner_claims_strict_byok_only_without_server_keys(self) -> None:
        pin_provider_settings(self)
        set_env_keys(self, SONIOX_API_KEY=FAKE_SONIOX, INWORLD_API_KEY=FAKE_INWORLD)
        banner = await self._banner()
        self.assertIn("API keys: strict BYOK", banner)
        self.assertNotIn(FAKE_SONIOX, banner)
        self.assertNotIn(FAKE_INWORLD, banner)


if __name__ == "__main__":
    unittest.main()
