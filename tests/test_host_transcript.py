"""
Host live transcript pairing in static/host.html (review round 6, B2).

Each test runs tests/host_transcript_harness.js in Node: it takes the page's transcript functions and
message handler out of host.html's inline script, runs them in a vm with a small fake DOM, feeds one
sequence of server messages and reports failed checks. No network, audio or keys. Skipped when Node
isn't installed.

Usage: python tests/test_host_transcript.py -v
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import unittest
from pathlib import Path
from typing import Optional

REPO_ROOT = Path(__file__).resolve().parent.parent
HARNESS = Path(__file__).resolve().parent / "host_transcript_harness.js"
HOST_HTML = REPO_ROOT / "static" / "host.html"


def _find_node_binary() -> Optional[str]:
    """Locate Node.js on PATH or in the standard Windows install paths."""
    found = shutil.which("node")
    if found:
        return found
    if os.name == "nt":
        for candidate in (
            r"C:\Program Files\nodejs\node.exe",
            os.path.expandvars(r"%LOCALAPPDATA%\Programs\nodejs\node.exe"),
        ):
            if candidate and os.path.isfile(candidate):
                return candidate
    return None


NODE = _find_node_binary()


@unittest.skipUnless(NODE, "Node.js not found; host.html transcript checks not run")
class HostTranscriptTest(unittest.TestCase):
    def run_scenario(self, name: str) -> None:
        proc = subprocess.run(
            [NODE, str(HARNESS), str(HOST_HTML), name],
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
            timeout=60,
        )
        self.assertEqual(proc.returncode, 0, f"harness exited {proc.returncode}: {proc.stderr}")
        result = json.loads(proc.stdout)
        self.assertEqual(result["failures"], [], f"scenario {name}:\n" + "\n".join(result["failures"]))

    def test_each_translation_sits_next_to_its_own_source(self) -> None:
        self.run_scenario("pairs_translation_with_its_own_source")

    def test_draft_keeps_text_not_yet_translated(self) -> None:
        self.run_scenario("draft_keeps_untranslated_remainder")

    def test_only_whole_words_are_dropped_from_the_draft(self) -> None:
        self.run_scenario("word_boundaries_and_whitespace")

    def test_merged_chunk_shows_its_whole_source(self) -> None:
        self.run_scenario("merged_chunk_original")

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
