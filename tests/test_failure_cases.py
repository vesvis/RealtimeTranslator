"""One failure classifier, in Python and JS alike (review round 7, Q5; no network or API keys).

tests/failure_cases.json lists failed provider requests (status, body, provider) with the kind and
retryable each must get. providers.classify_failure and classifyFailure in
static/js/personal-engine.js are both checked against every row; the JS check runs in Node and is
skipped when Node isn't installed.

Run: python tests/test_failure_cases.py   (or python -m unittest discover -s tests)
"""

from __future__ import annotations

import json
import subprocess
import sys
import unittest
from pathlib import Path
from typing import Any, Dict, List

TESTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TESTS_DIR.parent
for _p in (str(REPO_ROOT), str(TESTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import providers  # noqa: E402
from _node import NODE, needs_node  # noqa: E402

CASES_PATH = TESTS_DIR / "failure_cases.json"
JS_ENGINE_PATH = REPO_ROOT / "static" / "js" / "personal-engine.js"
CASES: List[Dict[str, Any]] = json.loads(CASES_PATH.read_text(encoding="utf-8"))["cases"]


def body_text(body: Any) -> str:
    """A row's body as response text (an object stands for its compact JSON, as JSON.stringify gives)."""
    return body if isinstance(body, str) else json.dumps(body, separators=(",", ":"), ensure_ascii=False)


class FailureTableTest(unittest.TestCase):
    def test_the_table_covers_the_required_cases(self) -> None:
        statuses = {case["status"] for case in CASES}
        self.assertTrue({None, 400, 401, 402, 403, 404, 429, 500}.issubset(statuses))
        kinds = {(case["status"], case["kind"]) for case in CASES}
        for required in [(401, "auth"), (401, "quota"), (403, "auth"), (403, "quota"), (403, "model"),
                         (402, "quota"), (429, "quota"), (429, None), (400, None), (404, "model"), (500, None)]:
            self.assertIn(required, kinds)
        for case in CASES:
            self.assertIn(case["kind"], ("quota", "auth", "model", None), case["case"])
            self.assertIsInstance(case["retryable"], bool, case["case"])
            self.assertFalse(case["kind"] and case["retryable"], f"{case['case']}: a kind is never retryable")

    def test_python_classifier(self) -> None:
        for case in CASES:
            with self.subTest(case=case["case"]):
                result = providers.classify_failure(case["status"], body_text(case["body"]))
                self.assertEqual((result.kind, result.retryable), (case["kind"], case["retryable"]))

    def test_python_exceptions_classify_like_their_status_and_body(self) -> None:
        class StatusError(Exception):
            def __init__(self, status: int, body: str) -> None:
                super().__init__(f"Error code: {status}")
                self.status_code = status
                self.response = type("Response", (), {"text": body})()

        for case in CASES:
            if case["status"] is None or case["status"] <= 0:
                continue
            with self.subTest(case=case["case"]):
                result = providers.classify_exception(StatusError(case["status"], body_text(case["body"])))
                self.assertEqual((result.kind, result.retryable), (case["kind"], case["retryable"]))


JS_HARNESS = r"""
import { readFileSync } from 'node:fs';
import { pathToFileURL } from 'node:url';

const [enginePath, casesPath] = process.argv.slice(1);
const { classifyFailure } = await import(pathToFileURL(enginePath).href);
const { cases } = JSON.parse(readFileSync(casesPath, 'utf8'));
const bodyText = (body) => (typeof body === 'string' ? body : JSON.stringify(body));
process.stdout.write(JSON.stringify(cases.map((c) => ({
    case: c.case, body: bodyText(c.body), ...classifyFailure(c.status, bodyText(c.body)),
}))));
"""


@needs_node("JS failure classifier")
class JsFailureTableTest(unittest.TestCase):
    js: List[Dict[str, Any]] = []

    @classmethod
    def setUpClass(cls) -> None:
        proc = subprocess.run(
            [NODE, "--input-type=module", "-e", JS_HARNESS, str(JS_ENGINE_PATH), str(CASES_PATH)],
            capture_output=True, text=True, encoding="utf-8", check=False, timeout=60,
        )
        if proc.returncode != 0:
            raise AssertionError(f"Node harness exited {proc.returncode}:\n{proc.stdout}\n{proc.stderr}")
        cls.js = json.loads(proc.stdout)

    def test_js_classifier(self) -> None:
        self.assertEqual(len(self.js), len(CASES))
        for case, got in zip(CASES, self.js):
            with self.subTest(case=case["case"]):
                self.assertEqual(got["body"], body_text(case["body"]), "both sides classify the same text")
                self.assertEqual((got["kind"], got["retryable"]), (case["kind"], case["retryable"]))


if __name__ == "__main__":
    unittest.main()
