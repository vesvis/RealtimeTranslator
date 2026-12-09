"""
Listener reconnect behaviour in static/js/listener.js (review round 6, A5; review round 7, L1, L3, L4).

Each Node test runs tests/listener_reconnect_harness.js: it loads listener.js in a vm with a fake DOM,
WebSocket, audio player, wake lock and clock, plays one scenario and reports failed checks. No network,
audio or keys. Skipped when Node isn't installed.

LiveRegionMarkupTest reads listener.html and host.html (no Node): the banners are display:none until
shown, so screen readers hear them through always-rendered, visually hidden live regions.

Usage: python tests/test_listener_reconnect.py -v
"""

from __future__ import annotations

import ast
import json
import re
import subprocess
import sys
import unittest
from html.parser import HTMLParser
from pathlib import Path

TESTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TESTS_DIR.parent
HARNESS = TESTS_DIR / "listener_reconnect_harness.js"
LISTENER_JS = REPO_ROOT / "static" / "js" / "listener.js"
LISTENER_HTML = REPO_ROOT / "static" / "listener.html"
HOST_PAGE_JS = REPO_ROOT / "static" / "js" / "host-page.js"
HOST_HTML = REPO_ROOT / "static" / "host.html"
SERVER_PY = REPO_ROOT / "server.py"
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))

from _node import NODE, needs_node  # noqa: E402


def listener_fault_messages() -> dict:
    """server.py's LISTENER_FAULT_MESSAGES, read from the source (no import, no .env)."""
    tree = ast.parse(SERVER_PY.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", "") == "LISTENER_FAULT_MESSAGES" for t in node.targets):
            return ast.literal_eval(node.value)
    raise AssertionError("LISTENER_FAULT_MESSAGES not found in server.py")


@needs_node("listener.js reconnect checks")
class ListenerReconnectTest(unittest.TestCase):
    def run_scenario(self, name: str, *extra: str) -> None:
        proc = subprocess.run(
            [NODE, str(HARNESS), str(LISTENER_JS), name, *extra],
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
        # 4410: the room ended because its host was gone for SESSION_IDLE_TTL_SECONDS (fix 23).
        for name in ("terminal_4004", "terminal_4000", "terminal_4403", "terminal_4410"):
            with self.subTest(name):
                self.run_scenario(name)

    def test_a_refused_join_is_final_and_lets_a_late_wake_lock_go(self) -> None:
        # Accept-then-close with each final code while the wake lock request is still pending:
        # no lock held, no retry, `online`/`visibilitychange` don't reopen it, Retry does.
        for name in ("refused_4004_late_wake_lock", "refused_4000_late_wake_lock", "refused_4403_late_wake_lock"):
            with self.subTest(name):
                self.run_scenario(name)

    def test_accept_then_close_backs_off_until_a_join_succeeds(self) -> None:
        self.run_scenario("accept_then_close_backs_off")

    def test_one_wake_lock_request_at_a_time_kept_only_while_in_the_room(self) -> None:
        self.run_scenario("late_wake_lock")

    def test_an_offline_event_leaves_an_open_socket_and_its_status_alone(self) -> None:
        self.run_scenario("offline_event_with_a_healthy_socket")

    def test_a_close_while_offline_waits_for_online(self) -> None:
        for name in ("offline_close_waits_for_online", "offline_event_while_reconnecting"):
            with self.subTest(name):
                self.run_scenario(name)

    def test_visibility_change_retakes_the_wake_lock_or_reconnects(self) -> None:
        self.run_scenario("visibility_change")

    # Fix 24
    def test_a_busy_retry_is_not_cut_short_by_online_or_visibility(self) -> None:
        self.run_scenario("busy_wait_is_respected")

    def test_the_status_says_connecting_until_the_join_is_confirmed(self) -> None:
        self.run_scenario("status_waits_for_session_info")

    def test_captions_of_clips_drained_while_audio_is_locked_are_kept(self) -> None:
        self.run_scenario("locked_drain_keeps_captions")

    def test_a_stale_listener_dropped_with_1013_rejoins_quickly_with_its_audio(self) -> None:
        self.run_scenario("stale_listener_dropped_with_1013_twice")

    def test_translation_stopped_notice_is_neutral(self) -> None:
        texts = listener_fault_messages()
        # Fix 14's "model" fault (like no credit or a refused key) can only be fixed by the host: the
        # listener isn't told it is temporary, only that the speaker knows.
        self.assertIn("speaker has been told", texts["translation"])
        self.assertNotIn("temporarily", texts["translation"])
        self.run_scenario("translation_stopped_notice", json.dumps(texts))  # ASCII-escaped on the command line

    def test_screen_reader_announcements(self) -> None:
        for name in ("screen_reader_announcements", "join_error_is_announced"):
            with self.subTest(name):
                self.run_scenario(name)

    def test_host_pause_keeps_buffered_audio(self) -> None:
        self.run_scenario("paused_keeps_buffered_audio")

    # Fix 23: the server's auto-pause and the broadcast's end at its time limit.
    def test_auto_pause_shows_the_waiting_state_without_reconnecting(self) -> None:
        self.run_scenario("auto_paused_waits_then_goes_live")

    def test_broadcast_ended_status_is_final_until_a_new_broadcast(self) -> None:
        self.run_scenario("broadcast_ended_status")

    def test_resume_and_end_keep_the_player_and_lag_reports_clean(self) -> None:
        self.run_scenario("resume_and_end_keep_the_player_and_lag_reports_clean")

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


VOID_TAGS = {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "source", "track", "wbr"}


class _Elements(HTMLParser):
    """Each element with an id: its tag, attributes and the tags of its ancestors."""

    def __init__(self) -> None:
        super().__init__()
        self.stack: list[str] = []
        self.by_id: dict[str, dict] = {}

    def _record(self, tag: str, attrs: list) -> None:
        attributes = dict(attrs)
        if "id" in attributes:
            self.by_id[attributes["id"]] = {"tag": tag, "attrs": attributes, "ancestors": list(self.stack)}

    def handle_starttag(self, tag: str, attrs: list) -> None:
        self._record(tag, attrs)
        if tag not in VOID_TAGS:
            self.stack.append(tag)

    def handle_startendtag(self, tag: str, attrs: list) -> None:
        self._record(tag, attrs)

    def handle_endtag(self, tag: str) -> None:
        if tag in self.stack:
            while self.stack.pop() != tag:
                pass


def page_elements(path: Path) -> dict:
    parser = _Elements()
    parser.feed(path.read_text(encoding="utf-8"))
    return parser.by_id


def ids_looked_up(script: Path) -> set:
    return set(re.findall(r"getElementById\('([\w-]+)'\)", script.read_text(encoding="utf-8")))


class LiveRegionMarkupTest(unittest.TestCase):
    """Review round 7 L4: the banners are display:none until shown, and a live region that appears
    with its text often isn't announced. Each page has always-rendered, visually hidden regions
    (children of <body>, outside every hidden panel) that get the banners' text; the banners
    themselves carry no live role, so nothing is read twice."""

    def check_page(self, html: Path, script: Path, regions: dict, banners: tuple) -> None:
        elements = page_elements(html)
        for region_id, role in regions.items():
            with self.subTest(region=region_id):
                region = elements.get(region_id)
                self.assertIsNotNone(region, f"{html.name} has no #{region_id}")
                self.assertEqual(region["ancestors"][-1:], ["body"], f"#{region_id} must be a child of <body>")
                self.assertIn("sr-only", region["attrs"].get("class", "").split())
                self.assertEqual(region["attrs"].get("role"), role)
                self.assertEqual(region["attrs"].get("aria-live"), "polite" if role == "status" else "assertive")
                self.assertEqual(region["attrs"].get("aria-atomic"), "true")
        for banner_id in banners:
            with self.subTest(banner=banner_id):
                attrs = elements[banner_id]["attrs"]
                self.assertIn("banner", attrs.get("class", "").split())
                self.assertNotIn("role", attrs, f"#{banner_id}: the sr-only region announces it")
                self.assertNotIn("aria-live", attrs, f"#{banner_id}: the sr-only region announces it")
        missing = sorted(ids_looked_up(script) - set(elements))
        self.assertEqual(missing, [], f"{script.name} looks up ids that {html.name} doesn't have")

    def test_listener_page(self) -> None:
        self.check_page(
            LISTENER_HTML, LISTENER_JS,
            {"srNotice": "status", "srInfo": "status", "srError": "alert"},
            ("serviceNotice", "infoMessage", "errorMessage", "joinError"),
        )

    def test_host_page(self) -> None:
        self.check_page(
            HOST_HTML, HOST_PAGE_JS,
            {"srReconnect": "status", "srPause": "status", "srService": "alert", "srError": "alert"},
            ("errorBanner", "reconnectBanner", "pauseBanner", "serviceBanner"),
        )


if __name__ == "__main__":
    unittest.main()
