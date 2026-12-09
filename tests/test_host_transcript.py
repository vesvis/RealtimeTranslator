"""
Host live transcript pairing in static/js/host-page.js (review round 6 B2, round 7 H3).

Each test runs tests/host_transcript_harness.js in Node: the page's module runs unchanged in a fake browser
(tests/host_page_env.js), goes live, receives one sequence of server messages over its socket, and the
harness reports failed checks. No network, audio or keys. Skipped when Node isn't installed.

Usage: python tests/test_host_transcript.py -v
"""

from __future__ import annotations

import json
import subprocess
import sys
import unittest
from pathlib import Path

TESTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TESTS_DIR.parent
HARNESS = TESTS_DIR / "host_transcript_harness.js"
HOST_PAGE_JS = REPO_ROOT / "static" / "js" / "host-page.js"
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))

from _node import NODE, needs_node  # noqa: E402


def run_host_page_scenario(testcase: unittest.TestCase, harness: Path, name: str) -> None:
    """Run one scenario of a host page harness (it loads the module with vm.SourceTextModule)."""
    proc = subprocess.run(
        [NODE, "--experimental-vm-modules", str(harness), str(HOST_PAGE_JS), name],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
        timeout=60,
    )
    testcase.assertEqual(proc.returncode, 0, f"harness exited {proc.returncode}: {proc.stderr}")
    result = json.loads(proc.stdout)
    testcase.assertEqual(result["failures"], [], f"scenario {name}:\n" + "\n".join(result["failures"]))


@needs_node("host page transcript checks")
class HostTranscriptTest(unittest.TestCase):
    def run_scenario(self, name: str) -> None:
        run_host_page_scenario(self, HARNESS, name)

    def test_each_translation_sits_next_to_its_own_source(self) -> None:
        self.run_scenario("pairs_translation_with_its_own_source")

    def test_draft_keeps_text_not_yet_translated(self) -> None:
        self.run_scenario("draft_keeps_untranslated_remainder")

    def test_only_whole_words_are_dropped_from_the_draft(self) -> None:
        self.run_scenario("word_boundaries_and_whitespace")

    def test_merged_chunk_shows_its_whole_source(self) -> None:
        self.run_scenario("merged_chunk_original")

    def test_merged_chunk_takes_the_draft_it_ends_with(self) -> None:
        self.run_scenario("merged_chunk_draft_is_dropped")

    def test_translation_without_original_fills_the_draft_as_before(self) -> None:
        self.run_scenario("missing_original_falls_back")

    def test_late_translation_after_reconnect_keeps_the_new_draft(self) -> None:
        self.run_scenario("late_translation_after_reconnect")

    def test_rows_keep_their_own_speaker(self) -> None:
        self.run_scenario("speaker_change")

    def test_row_cap_never_removes_the_draft(self) -> None:
        self.run_scenario("row_cap_keeps_the_draft")


if __name__ == "__main__":
    unittest.main()
