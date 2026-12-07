"""Fallback and retry behaviour of providers.chat_complete with a fake OpenAI client (no network).

Errors are real openai SDK exception classes, so status_code and messages match production.

Run: python tests/test_providers_fallback.py   (or python -m unittest discover -s tests)
"""

from __future__ import annotations

import contextlib
import io
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Dict, List
from unittest import mock

TESTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TESTS_DIR.parent
for _p in (str(REPO_ROOT), str(TESTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import httpx  # noqa: E402
import openai  # noqa: E402

import providers  # noqa: E402
from _bounded import BoundedAsyncTestCase  # noqa: E402
from _pinned_env import PINNED_PROVIDER_SETTINGS, pin_provider_settings  # noqa: E402

PRIMARY = PINNED_PROVIDER_SETTINGS["TRANSLATION_MODEL"]
FALLBACK = PINNED_PROVIDER_SETTINGS["FALLBACK_TRANSLATION_MODEL"]
MESSAGES = [{"role": "system", "content": "Translate."}, {"role": "user", "content": "Merhaba dünya."}]


def status_error(cls: type, status: int, message: str) -> openai.APIStatusError:
    request = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")
    return cls(message, response=httpx.Response(status, request=request), body=None)


class FakeOpenAIClient:
    """Mimics AsyncOpenAI.chat.completions.create; respond(kwargs) returns text or an exception."""

    def __init__(self, respond: Callable[[Dict[str, Any]], Any], api_key: str = "sk-test-not-a-real-key") -> None:
        self.api_key = api_key
        self.calls: List[Dict[str, Any]] = []
        self._respond = respond
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    async def _create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        result = self._respond(kwargs)
        if isinstance(result, BaseException):
            raise result
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=result))])

    def models(self) -> List[str]:
        return [c["model"] for c in self.calls]


class ChatCompleteFallbackTest(BoundedAsyncTestCase):
    def setUp(self) -> None:
        pin_provider_settings(self)
        # Fresh learned-quirk and rejected-model caches for every test
        for name in ("_model_quirks", "_rejected_models"):
            patcher = mock.patch.object(providers, name, {})
            patcher.start()
            self.addCleanup(patcher.stop)
        self.stdout = io.StringIO()
        redirect = contextlib.redirect_stdout(self.stdout)
        redirect.__enter__()
        self.addCleanup(redirect.__exit__, None, None, None)

    async def test_404_falls_back_and_skips_the_rejected_model_next_call(self) -> None:
        client = FakeOpenAIClient(
            lambda kw: status_error(openai.NotFoundError, 404, "The model does not exist")
            if kw["model"] == PRIMARY else f"translated by {kw['model']}"
        )

        first = await providers.chat_complete(client, MESSAGES)
        second = await providers.chat_complete(client, MESSAGES)

        self.assertEqual(first, f"translated by {FALLBACK}")
        self.assertEqual(second, f"translated by {FALLBACK}")
        self.assertEqual(client.models(), [PRIMARY, FALLBACK, FALLBACK],
                         "the rejected primary must be skipped on the next call")
        self.assertTrue(providers._is_rejected(client, PRIMARY))
        other_key = FakeOpenAIClient(lambda kw: "ok", api_key="sk-test-another-account")
        self.assertFalse(providers._is_rejected(other_key, PRIMARY), "rejection is scoped to one API key")
        self.assertIn("404", self.stdout.getvalue())
        self.assertNotIn(client.api_key, self.stdout.getvalue())
        self.assertNotIn(client.api_key, repr(providers._rejected_models))

    async def test_400_about_max_tokens_switches_parameter_and_retries_same_model(self) -> None:
        legacy_style = "gpt-4.1"  # not matched by the newer-model pattern, so it starts with max_tokens
        self.assertNotEqual(legacy_style, FALLBACK)
        client = FakeOpenAIClient(
            lambda kw: status_error(
                openai.BadRequestError, 400,
                "Unsupported parameter: 'max_tokens' is not supported with this model. "
                "Use 'max_completion_tokens' instead.",
            ) if "max_tokens" in kw else "translated"
        )

        result = await providers.chat_complete(client, MESSAGES, model=legacy_style, max_tokens=321)

        self.assertEqual(result, "translated")
        self.assertEqual(client.models(), [legacy_style, legacy_style], "must retry the same model, not fall back")
        self.assertEqual(client.calls[0].get("max_tokens"), 321)
        self.assertNotIn("max_tokens", client.calls[1])
        self.assertEqual(client.calls[1]["extra_body"]["max_completion_tokens"], 321)
        self.assertFalse(providers._is_rejected(client, legacy_style))

        # The quirk is remembered: the next call goes straight to max_completion_tokens
        await providers.chat_complete(client, MESSAGES, model=legacy_style, max_tokens=321)
        self.assertEqual(client.models(), [legacy_style] * 3)
        self.assertNotIn("max_tokens", client.calls[2])

    async def test_429_is_raised_to_the_caller_without_fallback(self) -> None:
        client = FakeOpenAIClient(lambda kw: status_error(openai.RateLimitError, 429, "Rate limit reached"))

        with self.assertRaises(openai.RateLimitError) as ctx:
            await providers.chat_complete(client, MESSAGES)

        self.assertEqual(ctx.exception.status_code, 429)
        self.assertEqual(client.models(), [PRIMARY], "a 429 must not be retried on the fallback model")
        self.assertFalse(providers._is_rejected(client, PRIMARY))


if __name__ == "__main__":
    unittest.main()
