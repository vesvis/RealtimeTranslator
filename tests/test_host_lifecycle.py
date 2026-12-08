"""
The host page's broadcast lifecycle in static/js/host-page.js (review round 7: H1, H2, H3, H4, Q1, L4;
fix 23: auto-pause, Resume and the broadcast cap).

Each test runs one scenario of tests/host_lifecycle_harness.js in Node: the page's module runs unchanged in
a fake browser (tests/host_page_env.js) with a fake clock, fake sockets the test answers as the server
(accept-then-close too), a fake recorder whose first blob carries the WebM header, and visibility changes
with background-tab timer throttling. No network, audio or keys. Skipped when Node isn't installed.

Usage: python tests/test_host_lifecycle.py -v
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

TESTS_DIR = Path(__file__).resolve().parent
HARNESS = TESTS_DIR / "host_lifecycle_harness.js"
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))

from _node import needs_node  # noqa: E402
from test_host_transcript import run_host_page_scenario  # noqa: E402


@needs_node("host page lifecycle checks")
class HostLifecycleTest(unittest.TestCase):
    def run_scenario(self, name: str) -> None:
        run_host_page_scenario(self, HARNESS, name)

    def test_muted_reconnect_sends_the_webm_header_first_on_unmute(self) -> None:
        self.run_scenario("mute_reconnect_unmute_sends_header_first")

    def test_unmuted_reconnect_starts_recording_at_ready(self) -> None:
        self.run_scenario("unmuted_reconnect_starts_recording_at_ready")

    def test_translations_from_the_kept_socket_are_shown(self) -> None:
        self.run_scenario("retired_socket_translations_kept")

    def test_stop_leaves_no_translating_row(self) -> None:
        self.run_scenario("stop_clears_the_draft")

    def test_a_stale_sign_in_token_opens_no_second_socket(self) -> None:
        self.run_scenario("stale_token_never_opens_a_second_socket")

    def test_watchdog_stays_quiet_while_pongs_arrive(self) -> None:
        self.run_scenario("watchdog_quiet_while_pongs_arrive")

    def test_watchdog_fires_on_a_missing_pong(self) -> None:
        self.run_scenario("watchdog_fires_on_a_missing_pong")

    def test_a_sign_in_check_that_could_not_run_is_retried(self) -> None:
        self.run_scenario("transient_sign_in_check_failure_retries")

    def test_model_fault_and_voice_warnings_show_without_a_reconnect(self) -> None:
        self.run_scenario("model_fault_and_voice_warnings_without_reconnecting")

    def test_room_cap_and_missing_keys_are_both_shown(self) -> None:
        self.run_scenario("room_cap_and_missing_keys_both_shown")

    def test_accept_then_close_backs_off_then_gives_up(self) -> None:
        self.run_scenario("accept_then_close_backs_off_then_gives_up")

    def test_banners_are_told_to_screen_readers(self) -> None:
        # Review round 7 L4; host.html's markup is checked in test_listener_reconnect.LiveRegionMarkupTest.
        self.run_scenario("screen_reader_announcements")

    # Fix 23: the server's auto-pause and broadcast cap.
    def test_auto_pause_banner_resume_and_a_new_recorder_header_first(self) -> None:
        self.run_scenario("auto_pause_banner_and_resume_restart_the_recorder_header_first")

    def test_a_reconnect_while_paused_stays_paused(self) -> None:
        self.run_scenario("reconnect_while_paused_stays_paused")

    def test_the_wake_lock_is_released_while_paused_and_taken_again_on_resume(self) -> None:
        # Fix 24
        self.run_scenario("wake_lock_released_while_paused")

    def test_a_failed_resume_stays_paused_without_reconnecting(self) -> None:
        self.run_scenario("resume_failure_stays_paused")

    def test_the_broadcast_cap_is_final_and_start_begins_a_new_broadcast(self) -> None:
        self.run_scenario("broadcast_cap_is_final_and_start_begins_a_new_one")


if __name__ == "__main__":
    unittest.main()
