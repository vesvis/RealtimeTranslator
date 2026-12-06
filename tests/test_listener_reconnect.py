"""
Listener reconnect behaviour in static/js/listener.js (review round 6, A5).

Each test runs tests/listener_reconnect_harness.js in Node: it loads listener.js in a vm with a fake
DOM, WebSocket, audio player, wake lock and clock, plays one scenario and reports failed checks.
No network, audio or keys. Skipped when Node isn't installed.

Usage: python tests/test_listener_reconnect.py -v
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
HARNESS = Path(__file__).resolve().parent / "listener_reconnect_harness.js"
LISTENER_JS = REPO_ROOT / "static" / "js" / "listener.js"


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


@unittest.skipUnless(NODE, "Node.js not found; listener.js reconnect checks not run")
class ListenerReconnectTest(unittest.TestCase):
    def run_scenario(self, name: str) -> None:
        proc = subprocess.run(
            [NODE, str(HARNESS), str(LISTENER_JS), name],
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
            timeout=60,
        )
        self.assertEqual(proc.returncode, 0, f"harness exited {proc.returncode}: {proc.stderr}")
        result = json.loads(proc.stdout)
        self.assertEqual(result["failures"], [], f"scenario {name}:\n" + "\n".join(result["failures"]))

    def test_transient_close_keeps_buffered_audio_captions_and_wake_lock(self) -> None:
        # 1006 network drop, 1013 dropped as too slow (reconnect in 2 s), 4029 busy (15 s), offline.
        for name in ("transient_1006", "transient_1013", "transient_4029", "transient_offline"):
            with self.subTest(name):
                self.run_scenario(name)

    def test_terminal_close_stops_playback_and_releases_wake_lock(self) -> None:
        for name in ("terminal_4004", "terminal_4000"):
            with self.subTest(name):
                self.run_scenario(name)

    def test_host_pause_keeps_buffered_audio(self) -> None:
        self.run_scenario("paused_keeps_buffered_audio")

    def test_leaving_stops_playback_and_all_timers(self) -> None:
        self.run_scenario("leave_stops_everything")

    def test_events_from_replaced_sockets_are_ignored(self) -> None:
        self.run_scenario("stale_socket_ignored")

    def test_watchdog_reconnects_a_silent_socket(self) -> None:
        self.run_scenario("watchdog_fires_on_silence")

    def test_watchdog_stays_quiet_while_pongs_arrive(self) -> None:
        self.run_scenario("watchdog_quiet_with_pongs")

    def test_watchdog_catches_a_hung_connect(self) -> None:
        self.run_scenario("watchdog_catches_hung_connect")


if __name__ == "__main__":
    unittest.main()
