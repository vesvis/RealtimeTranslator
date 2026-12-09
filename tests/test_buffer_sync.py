"""
Shared cross-language TranslationBuffer & text-filter sync test suite.

Runs every case in tests/shared_buffer_cases.json against:
  1. server.py (Python: TranslationBuffer, has_minimum_content, sentence extraction)
     using a deterministic mocked clock (server.time.monotonic), plus the FlushResult
     contract checks.
  2. static/js/personal-engine.js (JS: TranslationBuffer, hasMinimumContent) via
     Node.js ESM when `node` is available, asserting exact Python == JS parity
     (including FlushResult.history, the [PREVIOUS_SOURCE] input).
  3. Static regex/constant/feature parity checks against static/js/personal-engine.js.
     These always run, with or without Node.

An event's window_start_s/window_end_s (the recognition result's audio window, which dates the segment's
speech) go to mark_activity for an interim and to add_segment for a final, like the host loop.

A fixture case (or minimum_content case) may carry "known_drift": "<reason>". Its
expected values come from Python; the JS differences are reported as known drift
instead of failing, and the run fails if the drift disappears so the marker gets removed.

Usage: python tests/test_buffer_sync.py [--js-engine PATH]
Exit code: 0 if all checks pass, non-zero on any mismatch.
"""

from __future__ import annotations

import argparse
import inspect
import json
import re
import subprocess
import sys
import unittest
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple
from unittest.mock import patch

TESTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TESTS_DIR.parent
FIXTURE_PATH = TESTS_DIR / "shared_buffer_cases.json"
JS_ENGINE_PATH = REPO_ROOT / "static" / "js" / "personal-engine.js"

for _p in (str(REPO_ROOT), str(TESTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import server  # noqa: E402
from _node import NODE, REQUIRE_NODE, missing_node_message, require_node  # noqa: E402

LIVE_PARITY = "live JS buffer parity"
NODE_RUN_TIMEOUT_S = 120


# ============== Helpers: Python Buffer Adapter ==============


def _make_python_buffer(clock_fn) -> Any:
    """Instantiate server.TranslationBuffer, passing now_fn if supported."""
    sig = inspect.signature(server.TranslationBuffer.__init__)
    if "now_fn" in sig.parameters:
        return server.TranslationBuffer(now_fn=clock_fn)
    return server.TranslationBuffer()


def _call_python_add_segment(
    buf: Any,
    text: str,
    speaker: int,
    start_s: Optional[float],
    end_s: Optional[float],
    window_start_s: Optional[float] = None,
    window_end_s: Optional[float] = None,
) -> None:
    """Call buf.add_segment, passing optional audio timestamps (and the result's audio window) if accepted."""
    params = inspect.signature(buf.add_segment).parameters
    kwargs: Dict[str, Any] = {}
    if window_start_s is not None or window_end_s is not None:
        kwargs["window_start_s"] = window_start_s
        kwargs["window_end_s"] = window_end_s

    if start_s is not None:
        for name in ("start_s", "src_start_s", "start_sec", "audio_start_s", "start"):
            if name in params:
                kwargs[name] = start_s
                break
    if end_s is not None:
        for name in ("end_s", "src_end_s", "end_sec", "audio_end_s", "end"):
            if name in params:
                kwargs[name] = end_s
                break

    buf.add_segment(text, speaker, **kwargs)


def _normalize_python_flush(res: Any, t: float) -> Optional[Dict[str, Any]]:
    """Normalize poll_flush() FlushResult output directly from its attributes (no side channels)."""
    if res is None:
        return None

    if not isinstance(res, server.FlushResult):
        raise AssertionError(f"Expected FlushResult from poll_flush(), got {type(res).__name__}")
    if not isinstance(res, tuple) or len(res) != 5:
        raise AssertionError(f"Expected FlushResult to be a 5-tuple, got len={len(res) if isinstance(res, tuple) else 'N/A'}")

    content = str(res.content or "")
    if not content:
        return None

    return {
        "t": round(float(t), 6),
        "text": content,
        "ends_sentence": bool(res.ends_sentence),
        "speaker": int(res.speaker_id),
        "source_span_s": float(res.source_span_s) if res.source_span_s is not None else None,
        "src_start_s": float(res.src_start_s) if res.src_start_s is not None else None,
        "src_end_s": float(res.src_end_s) if res.src_end_s is not None else None,
        "speaker_gap_s": float(res.speaker_gap_s) if res.speaker_gap_s is not None else None,
        "speech_dur_s": float(res.speech_dur_s) if res.speech_dur_s is not None else None,
        "spoken_at": float(res.spoken_at) if res.spoken_at is not None else None,
        "history": [str(h) for h in res.history],
    }


def _build_timeline(case: Dict[str, Any]) -> Tuple[List[float], Set[float]]:
    """Build deterministic merged event + watchdog timeline (rounded to 6 decimals)."""
    step = float(case.get("watchdog_step_s", 0.25))
    events = case.get("events", [])
    max_ev_t = max((float(ev["t"]) for ev in events), default=0.0)
    end_t = float(case.get("end_t", max_ev_t + 0.5))

    watchdog_ticks: Set[float] = set()
    if step > 0:
        k = 0
        while True:
            tick = round(k * step, 6)
            if tick > end_t + 1e-9:
                break
            watchdog_ticks.add(tick)
            k += 1

    all_times = set(watchdog_ticks)
    for ev in events:
        all_times.add(round(float(ev["t"]), 6))

    return sorted(all_times), watchdog_ticks


def run_python_case(case: Dict[str, Any]) -> Dict[str, Any]:
    """Run one fixture case against server.py with a mocked deterministic clock."""
    clock = [0.0]

    def fake_monotonic() -> float:
        return clock[0]

    timeline, watchdog_ticks = _build_timeline(case)
    events_by_t: Dict[float, List[Dict[str, Any]]] = {}
    for ev in case.get("events", []):
        key = round(float(ev["t"]), 6)
        events_by_t.setdefault(key, []).append(ev)

    flushes: List[Dict[str, Any]] = []
    single_sentence_results: List[Dict[str, Any]] = []
    split_sentence_results: List[Dict[str, Any]] = []

    with patch.object(server.time, "monotonic", side_effect=fake_monotonic):
        buf = _make_python_buffer(fake_monotonic)
        if hasattr(buf, "last_emit_meta"):
            raise AssertionError("TranslationBuffer must not expose legacy last_emit_meta side channel")

        def drain_flushes(now_t: float) -> None:
            guard = 0
            while guard < 16:
                guard += 1
                raw = buf.poll_flush()
                if raw is None:
                    break
                norm = _normalize_python_flush(raw, now_t)
                if norm is not None:
                    flushes.append(norm)
                else:
                    break

        for t in timeline:
            clock[0] = t
            for ev in events_by_t.get(t, []):
                ev_type = ev.get("type", "final")
                if ev_type == "interim":
                    # Only the interim's audio window (window_start_s/window_end_s) dates its segment
                    buf.mark_activity(ev.get("window_start_s"), ev.get("window_end_s"))
                elif ev_type == "final":
                    _call_python_add_segment(
                        buf,
                        ev.get("text", ""),
                        int(ev.get("speaker", 0)),
                        ev.get("start_s"),
                        ev.get("end_s"),
                        ev.get("window_start_s"),
                        ev.get("window_end_s"),
                    )
                    drain_flushes(t)
                else:
                    raise ValueError(f"Unknown event type: {ev_type!r}")

            if t in watchdog_ticks:
                drain_flushes(t)

        # Optional direct sentence-extraction checks (no flush, inspect sentence_queue)
        for sent in case.get("single_sentence_checks", []):
            clock[0] = 0.0
            sbuf = _make_python_buffer(fake_monotonic)
            _call_python_add_segment(sbuf, sent, 0, 0.0, 2.0)
            single_sentence_results.append({
                "input": sent,
                "sentence_queue": list(sbuf.sentence_queue),
                "pending_text": str(sbuf.pending_text),
            })

        # Optional direct split-sentence checks (_split_next_sentence + sentence_queue)
        for chk in case.get("split_sentence_checks", []):
            inp = chk["input"]
            raw_split = server._split_next_sentence(inp)
            clock[0] = 0.0
            sbuf = _make_python_buffer(fake_monotonic)
            _call_python_add_segment(sbuf, inp, 0, 0.0, 2.0)
            split_sentence_results.append({
                "input": inp,
                "split": list(raw_split) if raw_split is not None else None,
                "sentence_queue": list(sbuf.sentence_queue),
                "pending_text": str(sbuf.pending_text),
            })

    return {
        "id": case["id"],
        "flushes": flushes,
        "single_sentence_results": single_sentence_results,
        "split_sentence_results": split_sentence_results,
    }


def run_python_suite(fixture: Dict[str, Any]) -> Dict[str, Any]:
    cases_out = [run_python_case(case) for case in fixture["cases"]]
    min_content_out = [
        {
            "text": item["text"],
            "actual": bool(server.has_minimum_content(item["text"])),
            "expected": bool(item["expected"]),
        }
        for item in fixture.get("minimum_content_cases", [])
    ]
    return {
        "cases": cases_out,
        "minimum_content": min_content_out,
    }


# ============== Validation Against Fixture Expectations ==============


def validate_case_result(case: Dict[str, Any], result: Dict[str, Any], runtime_label: str) -> List[str]:
    """Validate one case's flushes & sentence-extraction checks; return list of error strings."""
    errors: List[str] = []
    cid = case["id"]
    flushes = result["flushes"]

    if "expected_flushes" in case:
        expected = case["expected_flushes"]
        if len(flushes) != len(expected):
            errors.append(
                f"[{runtime_label}:{cid}] flush count mismatch: got {len(flushes)}, expected {len(expected)}. "
                f"Actual flushes={flushes}"
            )
        else:
            for idx, (act, exp) in enumerate(zip(flushes, expected)):
                if act["text"] != exp["text"]:
                    errors.append(
                        f"[{runtime_label}:{cid}] flush[{idx}] text mismatch:\n"
                        f"  got:      {act['text']!r}\n"
                        f"  expected: {exp['text']!r}"
                    )
                if "ends_sentence" in exp and bool(act["ends_sentence"]) != bool(exp["ends_sentence"]):
                    errors.append(
                        f"[{runtime_label}:{cid}] flush[{idx}] ends_sentence={act['ends_sentence']}, "
                        f"expected {exp['ends_sentence']}"
                    )
                if "speaker" in exp and int(act["speaker"]) != int(exp["speaker"]):
                    errors.append(
                        f"[{runtime_label}:{cid}] flush[{idx}] speaker={act['speaker']}, "
                        f"expected {exp['speaker']}"
                    )
                if "min_t" in exp and act["t"] < float(exp["min_t"]) - 1e-6:
                    errors.append(
                        f"[{runtime_label}:{cid}] flush[{idx}] flushed too early at t={act['t']}s "
                        f"(min_t={exp['min_t']}s)"
                    )
                if "max_t" in exp and act["t"] > float(exp["max_t"]) + 1e-6:
                    errors.append(
                        f"[{runtime_label}:{cid}] flush[{idx}] flushed too late at t={act['t']}s "
                        f"(max_t={exp['max_t']}s)"
                    )
                if "src_start_s" in exp:
                    if act["src_start_s"] is None:
                        errors.append(
                            f"[{runtime_label}:{cid}] flush[{idx}] missing src_start_s "
                            f"(expected {exp['src_start_s']})"
                        )
                    elif abs(float(act["src_start_s"]) - float(exp["src_start_s"])) > 1e-3:
                        errors.append(
                            f"[{runtime_label}:{cid}] flush[{idx}] src_start_s={act['src_start_s']}, "
                            f"expected {exp['src_start_s']}"
                        )
                if "src_end_s" in exp:
                    if act["src_end_s"] is None:
                        errors.append(
                            f"[{runtime_label}:{cid}] flush[{idx}] missing src_end_s "
                            f"(expected {exp['src_end_s']})"
                        )
                    elif abs(float(act["src_end_s"]) - float(exp["src_end_s"])) > 1e-3:
                        errors.append(
                            f"[{runtime_label}:{cid}] flush[{idx}] src_end_s={act['src_end_s']}, "
                            f"expected {exp['src_end_s']}"
                        )
                if "min_speaker_gap_s" in exp:
                    if act["speaker_gap_s"] is None:
                        errors.append(
                            f"[{runtime_label}:{cid}] flush[{idx}] missing speaker_gap_s "
                            f"(expected >= {exp['min_speaker_gap_s']})"
                        )
                    elif float(act["speaker_gap_s"]) < float(exp["min_speaker_gap_s"]) - 1e-3:
                        errors.append(
                            f"[{runtime_label}:{cid}] flush[{idx}] speaker_gap_s={act['speaker_gap_s']}, "
                            f"expected >= {exp['min_speaker_gap_s']}"
                        )
                if "max_speaker_gap_s" in exp and act["speaker_gap_s"] is not None:
                    if float(act["speaker_gap_s"]) > float(exp["max_speaker_gap_s"]) + 1e-3:
                        errors.append(
                            f"[{runtime_label}:{cid}] flush[{idx}] speaker_gap_s={act['speaker_gap_s']}, "
                            f"expected <= {exp['max_speaker_gap_s']}"
                        )
                if "speech_dur_s" in exp:
                    if act.get("speech_dur_s") is None:
                        errors.append(
                            f"[{runtime_label}:{cid}] flush[{idx}] missing speech_dur_s "
                            f"(expected {exp['speech_dur_s']})"
                        )
                    elif abs(float(act["speech_dur_s"]) - float(exp["speech_dur_s"])) > 1.01e-3:
                        errors.append(
                            f"[{runtime_label}:{cid}] flush[{idx}] speech_dur_s={act['speech_dur_s']}, "
                            f"expected {exp['speech_dur_s']}"
                        )
                if "spoken_at" in exp:
                    if act.get("spoken_at") is None:
                        errors.append(
                            f"[{runtime_label}:{cid}] flush[{idx}] missing spoken_at "
                            f"(expected {exp['spoken_at']})"
                        )
                    elif abs(float(act["spoken_at"]) - float(exp["spoken_at"])) > 1e-3:
                        errors.append(
                            f"[{runtime_label}:{cid}] flush[{idx}] spoken_at={act['spoken_at']}, "
                            f"expected {exp['spoken_at']}"
                        )
                if "history" in exp and act.get("history") != exp["history"]:
                    errors.append(
                        f"[{runtime_label}:{cid}] flush[{idx}] history mismatch:\n"
                        f"  got:      {act.get('history')!r}\n"
                        f"  expected: {exp['history']!r}"
                    )

    if "invariants" in case:
        inv = case["invariants"]
        if not flushes:
            errors.append(f"[{runtime_label}:{cid}] produced 0 flushes; expected >= 1")
        else:
            reconstructed = " ".join(f["text"] for f in flushes)
            if "expected_full_text" in case and reconstructed != case["expected_full_text"]:
                errors.append(
                    f"[{runtime_label}:{cid}] reconstructed text mismatch:\n"
                    f"  got:      {reconstructed!r}\n"
                    f"  expected: {case['expected_full_text']!r}"
                )
            if "max_flushes" in inv and len(flushes) > int(inv["max_flushes"]):
                errors.append(
                    f"[{runtime_label}:{cid}] over-fragmented into {len(flushes)} flushes "
                    f"(max_flushes={inv['max_flushes']}): {flushes}"
                )
            if "min_first_flush_t" in inv and flushes[0]["t"] < float(inv["min_first_flush_t"]) - 1e-6:
                errors.append(
                    f"[{runtime_label}:{cid}] premature first flush at t={flushes[0]['t']}s "
                    f"(min_first_flush_t={inv['min_first_flush_t']}s): {flushes[0]['text']!r}"
                )
            if "speaker" in inv:
                for idx, f in enumerate(flushes):
                    if int(f["speaker"]) != int(inv["speaker"]):
                        errors.append(
                            f"[{runtime_label}:{cid}] flush[{idx}] speaker={f['speaker']}, expected {inv['speaker']}"
                        )
            if "max_wait_s" in inv:
                max_wait_budget = float(inv["max_wait_s"])
                for idx, f in enumerate(flushes):
                    if f.get("src_start_s") is None:
                        errors.append(
                            f"[{runtime_label}:{cid}] flush[{idx}] missing src_start_s for max_wait_s check"
                        )
                    else:
                        wait_s = float(f["t"]) - float(f["src_start_s"])
                        if wait_s > max_wait_budget + 1e-3:
                            errors.append(
                                f"[{runtime_label}:{cid}] flush[{idx}] waited {wait_s:.3f}s "
                                f"(t={f['t']}s - src_start_s={f['src_start_s']}s > {max_wait_budget}s)"
                            )
            if "first_flush_starts_with" in inv:
                prefix = str(inv["first_flush_starts_with"])
                if not flushes[0]["text"].startswith(prefix):
                    errors.append(
                        f"[{runtime_label}:{cid}] flush[0] text={flushes[0]['text']!r} "
                        f"does not start with {prefix!r}"
                    )
            if "first_flush_min_words" in inv:
                min_w = int(inv["first_flush_min_words"])
                got_w = len(flushes[0]["text"].split())
                if got_w < min_w:
                    errors.append(
                        f"[{runtime_label}:{cid}] flush[0] word count {got_w} < first_flush_min_words={min_w}"
                    )
            if "first_flush_src_start_s" in inv:
                exp_s = float(inv["first_flush_src_start_s"])
                got_s = flushes[0].get("src_start_s")
                if got_s is None or abs(float(got_s) - exp_s) > 1e-3:
                    errors.append(
                        f"[{runtime_label}:{cid}] flush[0] src_start_s={got_s}, expected {exp_s}"
                    )
            if "first_flush_spoken_at_s" in inv:
                exp_sa = float(inv["first_flush_spoken_at_s"])
                got_sa = flushes[0].get("spoken_at")
                if got_sa is None or abs(float(got_sa) - exp_sa) > 1e-3:
                    errors.append(
                        f"[{runtime_label}:{cid}] flush[0] spoken_at={got_sa}, expected {exp_sa}"
                    )
            if "first_flush_ends_sentence" in inv:
                exp_es = bool(inv["first_flush_ends_sentence"])
                if bool(flushes[0]["ends_sentence"]) != exp_es:
                    errors.append(
                        f"[{runtime_label}:{cid}] flush[0] ends_sentence={flushes[0]['ends_sentence']}, "
                        f"expected {exp_es}"
                    )

            forbid_tokens = [tok.lower() for tok in inv.get("forbid_split_before_tokens", [])]
            allowed_endings = tuple(inv.get("intermediate_must_end_with_any", []))
            forbid_mid_sent_end = bool(allowed_endings) or bool(inv.get("intermediate_must_not_end_sentence", False))
            for idx in range(len(flushes) - 1):
                cur_text = flushes[idx]["text"].strip()
                nxt_text = flushes[idx + 1]["text"].strip()
                if forbid_mid_sent_end and flushes[idx]["ends_sentence"]:
                    errors.append(
                        f"[{runtime_label}:{cid}] intermediate flush[{idx}] unexpectedly set ends_sentence=True: {cur_text!r}"
                    )
                if allowed_endings and not cur_text.endswith(allowed_endings):
                    errors.append(
                        f"[{runtime_label}:{cid}] intermediate flush[{idx}] did not split at punctuation "
                        f"{allowed_endings}: {cur_text!r}"
                    )
                nxt_first = nxt_text.split()[0].lower() if nxt_text.split() else ""
                cur_last = cur_text.split()[-1].lower() if cur_text.split() else ""
                for tok in forbid_tokens:
                    if nxt_first == tok or cur_last == tok:
                        errors.append(
                            f"[{runtime_label}:{cid}] forbidden split on token {tok!r} between "
                            f"{cur_text!r} and {nxt_text!r}"
                        )

            last_flush = flushes[-1]
            if "final_ends_sentence" in inv and bool(last_flush["ends_sentence"]) != bool(inv["final_ends_sentence"]):
                errors.append(
                    f"[{runtime_label}:{cid}] final flush ends_sentence={last_flush['ends_sentence']}, "
                    f"expected {inv['final_ends_sentence']}"
                )
            if "final_min_t" in inv and last_flush["t"] < float(inv["final_min_t"]) - 1e-6:
                errors.append(
                    f"[{runtime_label}:{cid}] final flush too early at t={last_flush['t']}s "
                    f"(final_min_t={inv['final_min_t']}s)"
                )
            if "final_max_t" in inv and last_flush["t"] > float(inv["final_max_t"]) + 1e-6:
                errors.append(
                    f"[{runtime_label}:{cid}] final flush too late at t={last_flush['t']}s "
                    f"(final_max_t={inv['final_max_t']}s)"
                )

    for sres in result.get("single_sentence_results", []):
        inp = sres["input"]
        sq = sres["sentence_queue"]
        pt = sres["pending_text"]
        if sq != [inp] or pt != "":
            errors.append(
                f"[{runtime_label}:{cid}] single_sentence_check failed for {inp!r}: "
                f"sentence_queue={sq!r}, pending_text={pt!r}"
            )

    expected_splits = case.get("split_sentence_checks", [])
    actual_splits = result.get("split_sentence_results", [])
    if len(expected_splits) != len(actual_splits):
        errors.append(
            f"[{runtime_label}:{cid}] split_sentence_checks count mismatch: "
            f"got {len(actual_splits)}, expected {len(expected_splits)}"
        )
    else:
        for exp_chk, act_chk in zip(expected_splits, actual_splits):
            inp = exp_chk["input"]
            if "expected_split" in exp_chk and act_chk["split"] != exp_chk["expected_split"]:
                errors.append(
                    f"[{runtime_label}:{cid}] split_next_sentence({inp!r})={act_chk['split']!r}, "
                    f"expected {exp_chk['expected_split']!r}"
                )
            if "expected_queue" in exp_chk and act_chk["sentence_queue"] != exp_chk["expected_queue"]:
                errors.append(
                    f"[{runtime_label}:{cid}] sentence_queue({inp!r})={act_chk['sentence_queue']!r}, "
                    f"expected {exp_chk['expected_queue']!r}"
                )
            if "expected_pending" in exp_chk and act_chk["pending_text"] != exp_chk["expected_pending"]:
                errors.append(
                    f"[{runtime_label}:{cid}] pending_text({inp!r})={act_chk['pending_text']!r}, "
                    f"expected {exp_chk['expected_pending']!r}"
                )

    return errors


def _known_drift_ids(fixture: Dict[str, Any]) -> Tuple[Dict[str, str], Dict[str, str]]:
    """Return ({case_id: reason}, {minimum_content text: reason}) for fixture entries marked known_drift."""
    cases = {c["id"]: str(c["known_drift"]) for c in fixture["cases"] if c.get("known_drift")}
    texts = {
        m["text"]: str(m["known_drift"])
        for m in fixture.get("minimum_content_cases", [])
        if m.get("known_drift")
    }
    return cases, texts


def validate_suite_result(
    fixture: Dict[str, Any],
    suite_result: Dict[str, Any],
    runtime_label: str,
    skip_case_ids: Set[str] = frozenset(),
    skip_texts: Set[str] = frozenset(),
) -> List[str]:
    errors: List[str] = []
    cases_by_id = {c["id"]: c for c in fixture["cases"]}
    for res in suite_result["cases"]:
        if res["id"] in skip_case_ids:
            continue
        errors.extend(validate_case_result(cases_by_id[res["id"]], res, runtime_label))

    for item in suite_result.get("minimum_content", []):
        if item["text"] in skip_texts:
            continue
        if item["actual"] != item["expected"]:
            errors.append(
                f"[{runtime_label}:has_minimum_content] text={item['text']!r}: "
                f"got {item['actual']}, expected {item['expected']}"
            )
    return errors


# ============== Live Node.js ESM Parity Runner ==============

JS_HARNESS = r"""
import fs from 'node:fs';
import { pathToFileURL } from 'node:url';

const [fixturePath, jsEnginePath] = process.argv.slice(1);
const fixture = JSON.parse(fs.readFileSync(fixturePath, 'utf8'));
const mod = await import(pathToFileURL(jsEnginePath).href);
const { TranslationBuffer, hasMinimumContent, splitNextSentence } = mod;

function round6(x) {
    return Math.round(Number(x) * 1e6) / 1e6;
}

function buildTimeline(c) {
    const step = Number(c.watchdog_step_s ?? 0.25);
    const events = c.events || [];
    const maxEvT = events.reduce((m, e) => Math.max(m, Number(e.t)), 0);
    const endT = Number(c.end_t ?? (maxEvT + 0.5));
    const watchdogTicks = new Set();
    if (step > 0) {
        let k = 0;
        while (true) {
            const tick = round6(k * step);
            if (tick > endT + 1e-9) break;
            watchdogTicks.add(tick);
            k += 1;
        }
    }
    const all = new Set(watchdogTicks);
    for (const e of events) all.add(round6(e.t));
    return {
        timeline: Array.from(all).sort((a, b) => a - b),
        watchdogTicks,
    };
}

function callAddSegment(buf, text, speaker, startS, endS, windowStartS = null, windowEndS = null) {
    const src = String(buf.addSegment);
    const header = src.slice(0, src.indexOf(')') + 1);
    if (header.includes('{')) {
        buf.addSegment(text, speaker, {
            startSec: startS ?? null,
            endSec: endS ?? null,
            startS: startS ?? null,
            endS: endS ?? null,
            start_s: startS ?? null,
            end_s: endS ?? null,
        });
    } else if (windowStartS !== null || windowEndS !== null) {
        buf.addSegment(text, speaker, startS ?? null, endS ?? null, windowStartS, windowEndS);
    } else if (startS !== undefined && startS !== null) {
        buf.addSegment(text, speaker, startS, endS ?? null);
    } else {
        buf.addSegment(text, speaker);
    }
}

function normalizeFlush(res, t) {
    if (!res) return null;
    const content = String(res.content ?? res.text ?? '');
    if (!content) return null;
    const srcStart = res.srcStartSec ?? null;
    const srcEnd = res.srcEndSec ?? null;
    const speakerGap = res.speakerGapSec ?? null;
    const speechDur = res.speechDurSec ?? null;
    const spokenAtMs = res.spokenAtMs ?? null;
    return {
        t: round6(t),
        text: content,
        ends_sentence: Boolean(res.endsSentence ?? true),
        speaker: Number(res.speakerId ?? 0),
        source_span_s: res.sourceSpanSec != null ? Number(res.sourceSpanSec) : null,
        src_start_s: srcStart != null ? Number(srcStart) : null,
        src_end_s: srcEnd != null ? Number(srcEnd) : null,
        speaker_gap_s: speakerGap != null ? Number(speakerGap) : null,
        speech_dur_s: speechDur != null ? Number(speechDur) : null,
        spoken_at: spokenAtMs != null ? round6(Number(spokenAtMs) / 1000) : null,
        history: Array.isArray(res.history) ? res.history.map(String) : null,
    };
}

const casesOut = [];
for (const c of fixture.cases) {
    let nowSec = 0;
    const nowFn = () => nowSec * 1000;
    const buf = new TranslationBuffer({ nowFn });
    const { timeline, watchdogTicks } = buildTimeline(c);
    const eventsByT = new Map();
    for (const ev of (c.events || [])) {
        const key = round6(ev.t);
        if (!eventsByT.has(key)) eventsByT.set(key, []);
        eventsByT.get(key).push(ev);
    }

    const flushes = [];
    const drain = (t) => {
        for (let i = 0; i < 16; i++) {
            const raw = buf.pollFlush();
            if (!raw) break;
            const norm = normalizeFlush(raw, t);
            if (norm) flushes.push(norm);
            else break;
        }
    };

    for (const t of timeline) {
        nowSec = t;
        for (const ev of (eventsByT.get(t) || [])) {
            const evType = ev.type || 'final';
            if (evType === 'interim') {
                buf.markActivity(ev.window_start_s ?? null, ev.window_end_s ?? null);
            } else if (evType === 'final') {
                callAddSegment(buf, ev.text || '', Number(ev.speaker ?? 0), ev.start_s, ev.end_s,
                    ev.window_start_s ?? null, ev.window_end_s ?? null);
                drain(t);
            } else {
                throw new Error(`Unknown event type: ${evType}`);
            }
        }
        if (watchdogTicks.has(t)) {
            drain(t);
        }
    }

    const singleSentenceResults = [];
    for (const sent of (c.single_sentence_checks || [])) {
        nowSec = 0;
        const sbuf = new TranslationBuffer({ nowFn });
        callAddSegment(sbuf, sent, 0, 0.0, 2.0);
        singleSentenceResults.push({
            input: sent,
            sentence_queue: [...sbuf.sentenceQueue],
            pending_text: String(sbuf.pendingText),
        });
    }

    const splitSentenceResults = [];
    for (const chk of (c.split_sentence_checks || [])) {
        const inp = chk.input;
        const rawSplit = splitNextSentence(inp);
        nowSec = 0;
        const sbuf = new TranslationBuffer({ nowFn });
        callAddSegment(sbuf, inp, 0, 0.0, 2.0);
        splitSentenceResults.push({
            input: inp,
            split: rawSplit ? [rawSplit[0], rawSplit[1]] : null,
            sentence_queue: [...sbuf.sentenceQueue],
            pending_text: String(sbuf.pendingText),
        });
    }

    casesOut.push({
        id: c.id,
        flushes,
        single_sentence_results: singleSentenceResults,
        split_sentence_results: splitSentenceResults,
    });
}

const minimumContent = (fixture.minimum_content_cases || []).map((item) => ({
    text: item.text,
    actual: Boolean(hasMinimumContent(item.text)),
    expected: Boolean(item.expected),
}));

process.stdout.write(JSON.stringify({ cases: casesOut, minimum_content: minimumContent }));
"""


def _get_node_version(node_bin: str) -> str:
    """Return `node --version` string (or 'unknown' if querying fails)."""
    try:
        proc = subprocess.run(
            [node_bin, "--version"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
            timeout=10,
        )
        ver = (proc.stdout or "").strip()
        if proc.returncode == 0 and ver:
            return ver
    except Exception:
        pass
    return "unknown"


def run_node_suite(
    node_bin: Optional[str] = None,
    js_engine_path: Optional[Path] = None,
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Run the shared fixture against static/js/personal-engine.js (or js_engine_path) using Node.js ESM."""
    node_bin = node_bin or NODE
    if not node_bin:
        return None, None
    engine_path = Path(js_engine_path) if js_engine_path is not None else JS_ENGINE_PATH

    try:
        proc = subprocess.run(
            [node_bin, "--input-type=module", "-e", JS_HARNESS, str(FIXTURE_PATH), str(engine_path)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
            timeout=NODE_RUN_TIMEOUT_S,
        )
    except subprocess.TimeoutExpired:
        return None, f"Node ESM runner did not finish within {NODE_RUN_TIMEOUT_S}s"
    if proc.returncode != 0:
        return None, f"Node ESM runner failed (exit {proc.returncode}):\nSTDOUT: {proc.stdout}\nSTDERR: {proc.stderr}"
    try:
        return json.loads(proc.stdout), None
    except json.JSONDecodeError as exc:
        return None, f"Failed to parse Node ESM runner JSON output ({exc}): {proc.stdout!r}"


def _compare_case(cid: str, py_c: Dict[str, Any], js_c: Dict[str, Any]) -> List[str]:
    """Compare one case's Python and JS results field by field (flushes, history, sentence checks)."""
    errors: List[str] = []
    py_f = py_c["flushes"]
    js_f = js_c["flushes"]
    if len(py_f) != len(js_f):
        errors.append(
            f"[PARITY:{cid}] flush count mismatch: python={len(py_f)} vs js={len(js_f)}\n"
            f"  python={py_f}\n  js={js_f}"
        )
    else:
        for idx, (pf, jf) in enumerate(zip(py_f, js_f)):
            if pf["text"] != jf["text"]:
                errors.append(
                    f"[PARITY:{cid}] flush[{idx}] text mismatch:\n  python={pf['text']!r}\n  js=    {jf['text']!r}"
                )
            if bool(pf["ends_sentence"]) != bool(jf["ends_sentence"]):
                errors.append(
                    f"[PARITY:{cid}] flush[{idx}] ends_sentence mismatch: "
                    f"python={pf['ends_sentence']} vs js={jf['ends_sentence']}"
                )
            if int(pf["speaker"]) != int(jf["speaker"]):
                errors.append(
                    f"[PARITY:{cid}] flush[{idx}] speaker mismatch: python={pf['speaker']} vs js={jf['speaker']}"
                )
            if abs(float(pf["t"]) - float(jf["t"])) > 1e-4:
                errors.append(
                    f"[PARITY:{cid}] flush[{idx}] flush time mismatch: python={pf['t']}s vs js={jf['t']}s"
                )
            for field, tol in (
                ("src_start_s", 1.01e-3),
                ("src_end_s", 1.01e-3),
                ("speaker_gap_s", 1.01e-3),
                ("speech_dur_s", 1.01e-3),
                ("spoken_at", 1e-4),
            ):
                pv, jv = pf.get(field), jf.get(field)
                if (pv is None) != (jv is None):
                    errors.append(
                        f"[PARITY:{cid}] flush[{idx}] {field} presence mismatch: python={pv} vs js={jv}"
                    )
                elif pv is not None and jv is not None and abs(float(pv) - float(jv)) > tol:
                    errors.append(
                        f"[PARITY:{cid}] flush[{idx}] {field} value mismatch: python={pv} vs js={jv}"
                    )
            # history is the [PREVIOUS_SOURCE] context sent to the translator with this flush
            if pf.get("history") != jf.get("history"):
                errors.append(
                    f"[PARITY:{cid}] flush[{idx}] history mismatch:\n"
                    f"  python={pf.get('history')!r}\n  js=    {jf.get('history')!r}"
                )

    if py_c["single_sentence_results"] != js_c["single_sentence_results"]:
        errors.append(
            f"[PARITY:{cid}] single_sentence_results mismatch:\n"
            f"  python={py_c['single_sentence_results']}\n  js={js_c['single_sentence_results']}"
        )
    if py_c.get("split_sentence_results", []) != js_c.get("split_sentence_results", []):
        errors.append(
            f"[PARITY:{cid}] split_sentence_results mismatch:\n"
            f"  python={py_c.get('split_sentence_results')}\n  js={js_c.get('split_sentence_results')}"
        )
    return errors


def compare_python_and_js(
    py_suite: Dict[str, Any],
    js_suite: Dict[str, Any],
    skip_case_ids: Set[str] = frozenset(),
    skip_texts: Set[str] = frozenset(),
) -> List[str]:
    """Assert strict Python == JS parity across all cases, flushes, history, sentence checks, and filters."""
    errors: List[str] = []

    py_cases = {c["id"]: c for c in py_suite["cases"]}
    js_cases = {c["id"]: c for c in js_suite["cases"]}
    if set(py_cases) != set(js_cases):
        errors.append(f"[PARITY] Case ID mismatch: python={sorted(py_cases)} js={sorted(js_cases)}")
        return errors

    for cid, py_c in py_cases.items():
        if cid in skip_case_ids:
            continue
        errors.extend(_compare_case(cid, py_c, js_cases[cid]))

    py_min, js_min = py_suite["minimum_content"], js_suite["minimum_content"]
    if [p["text"] for p in py_min] != [j["text"] for j in js_min]:
        errors.append("[PARITY:has_minimum_content] Python and JS ran different minimum_content cases")
        return errors
    for p_item, j_item in zip(py_min, js_min):
        if p_item["text"] in skip_texts:
            continue
        if p_item["actual"] != j_item["actual"]:
            errors.append(
                f"[PARITY:has_minimum_content] text={p_item['text']!r}: "
                f"python={p_item['actual']} vs js={j_item['actual']}"
            )

    return errors


def check_known_drift(
    fixture: Dict[str, Any],
    py_suite: Dict[str, Any],
    js_suite: Dict[str, Any],
) -> Tuple[List[str], List[str]]:
    """Return (errors, notes) for fixture entries marked known_drift.

    A note is recorded while Python and JS still differ; an error is raised once they agree,
    so the stale known_drift marker gets removed and the entry becomes a normal parity check.
    """
    errors: List[str] = []
    notes: List[str] = []
    drift_cases, drift_texts = _known_drift_ids(fixture)
    cases_by_id = {c["id"]: c for c in fixture["cases"]}
    py_cases = {c["id"]: c for c in py_suite["cases"]}
    js_cases = {c["id"]: c for c in js_suite["cases"]}

    for cid, reason in drift_cases.items():
        if cid not in py_cases or cid not in js_cases:
            errors.append(f"[KNOWN-DRIFT:{cid}] case missing from the Python or JS results")
            continue
        diffs = validate_case_result(cases_by_id[cid], js_cases[cid], "js") + _compare_case(
            cid, py_cases[cid], js_cases[cid]
        )
        if diffs:
            notes.append(f"[KNOWN-DRIFT:{cid}] {reason} ({len(diffs)} difference(s); first: {diffs[0]})")
        else:
            errors.append(
                f"[KNOWN-DRIFT RESOLVED:{cid}] Python and JS now agree; remove its known_drift marker."
            )

    js_min = {j["text"]: j for j in js_suite["minimum_content"]}
    for p_item in py_suite["minimum_content"]:
        text = p_item["text"]
        if text not in drift_texts:
            continue
        j_item = js_min.get(text)
        if j_item is None:
            errors.append(f"[KNOWN-DRIFT:has_minimum_content] text={text!r} missing from the JS results")
        elif p_item["actual"] != j_item["actual"]:
            notes.append(
                f"[KNOWN-DRIFT:has_minimum_content] text={text!r}: python={p_item['actual']} vs "
                f"js={j_item['actual']}. {drift_texts[text]}"
            )
        else:
            errors.append(
                f"[KNOWN-DRIFT RESOLVED:has_minimum_content] text={text!r}: Python and JS now agree "
                f"({p_item['actual']}); remove its known_drift marker."
            )

    return errors, notes


# ============== Static JS Parity Checks (Always Run) ==============


def _extract_conjunction_tokens(pattern_str: str) -> Set[str]:
    """Extract lowercase word tokens from a CLAUSE_CONJ_RE alternation."""
    inner_match = re.search(r"\(\?:([^)]+)\)", pattern_str)
    source = inner_match.group(1) if inner_match else pattern_str
    # Strip regex escape sequences like \s, \b before tokenizing words
    cleaned = re.sub(r"\\[a-zA-Z]", " ", source)
    return {tok.lower() for tok in re.findall(r"[A-Za-zÇĞİÖŞÜçğıöşü]+", cleaned)}


def run_static_js_parity_checks(js_engine_path: Optional[Path] = None) -> List[str]:
    """Verify JS regex, constructor defaults, word lists and feature parity statically (no Node needed)."""
    errors: List[str] = []
    engine_path = Path(js_engine_path) if js_engine_path is not None else JS_ENGINE_PATH
    if not engine_path.is_file():
        return [f"[STATIC-JS] Missing {engine_path}"]

    js_text = engine_path.read_text(encoding="utf-8")

    # 1. TranslationBuffer constructor default parity (Python vs JS)
    ctor_match = re.search(
        r"export\s+class\s+TranslationBuffer\s*\{.*?constructor\s*\(\s*\{(?P<body>[^}]*)\}\s*=\s*\{\}\s*\)",
        js_text,
        re.DOTALL,
    )
    if not ctor_match:
        errors.append("[STATIC-JS] Could not locate TranslationBuffer constructor in personal-engine.js")
    else:
        js_defaults: Dict[str, float] = {}
        for m in re.finditer(r"(\w+)\s*=\s*([0-9]+(?:\.[0-9]+)?)", ctor_match.group("body")):
            js_defaults[m.group(1)] = float(m.group(2))

        py_params = inspect.signature(server.TranslationBuffer.__init__).parameters
        param_pairs = [
            ("timeout_seconds", "timeoutMs", 1000.0),
            ("batch_threshold", "batchThreshold", 1.0),
            ("min_sentence_flush_words", "minSentenceFlushWords", 1.0),
            ("sentence_age_flush_s", "sentenceAgeFlushMs", 1000.0),
            ("sentence_silence_flush_s", "sentenceSilenceFlushMs", 1000.0),
            ("sentence_clean_flush_s", "sentenceCleanFlushMs", 1000.0),
            ("pending_true_silence_s", "pendingTrueSilenceMs", 1000.0),
            ("clause_split_words", "clauseSplitWords", 1.0),
            ("clause_split_age_s", "clauseSplitAgeMs", 1000.0),
            ("hard_max_words", "hardMaxWords", 1.0),
        ]
        matched_count = 0
        for py_name, js_name, scale in param_pairs:
            if py_name in py_params and js_name in js_defaults:
                matched_count += 1
                py_val = float(py_params[py_name].default)
                js_val_sec = js_defaults[js_name] / scale
                if abs(py_val - js_val_sec) > 1e-6:
                    errors.append(
                        f"[STATIC-JS] TranslationBuffer default mismatch: "
                        f"server.py {py_name}={py_val} vs personal-engine.js {js_name}={js_defaults[js_name]} "
                        f"({js_val_sec}s)"
                    )
        if matched_count < 6:
            errors.append(
                f"[STATIC-JS] Expected >= 6 matching TranslationBuffer default params, found only {matched_count}"
            )

    # 2. CLAUSE_CONJ_RE parity
    js_conj_match = re.search(r"const\s+CLAUSE_CONJ_RE\s*=\s*/(?P<pat>(?:\\/|[^/\n])+)/[a-z]*;", js_text)
    if not js_conj_match:
        errors.append("[STATIC-JS] Could not locate CLAUSE_CONJ_RE in personal-engine.js")
    else:
        js_tokens = _extract_conjunction_tokens(js_conj_match.group("pat"))
        py_tokens = _extract_conjunction_tokens(server._CLAUSE_CONJ_RE.pattern)
        if js_tokens != py_tokens:
            errors.append(
                f"[STATIC-JS] CLAUSE_CONJ_RE token mismatch: "
                f"python-only={sorted(py_tokens - js_tokens)}, js-only={sorted(js_tokens - py_tokens)}"
            )
        forbidden = {"ve", "hem", "sonra", "dolayısıyla"}
        leaked = forbidden & js_tokens
        if leaked:
            errors.append(f"[STATIC-JS] Non-split conjunctions still present in JS CLAUSE_CONJ_RE: {sorted(leaked)}")
        required = {"çünkü", "fakat", "ama"}
        missing = required - js_tokens
        if missing:
            errors.append(f"[STATIC-JS] True clause conjunctions missing from JS CLAUSE_CONJ_RE: {sorted(missing)}")

    # 3. Ordinal & abbreviation protection parity in JS sentence splitter
    tb_idx = js_text.find("export class TranslationBuffer")
    cand_idx = js_text.find("SENTENCE_END_CANDIDATE_RE")
    if cand_idx == -1:
        errors.append("[STATIC-JS] Missing SENTENCE_END_CANDIDATE_RE in personal-engine.js")
    abbrev_m = re.search(r"const\s+NON_SPLIT_ABBREVS\s*=\s*new\s+Set\s*\(\s*\[(?P<body>[^\]]*)\]\s*\)", js_text, re.DOTALL)
    if not abbrev_m:
        errors.append("[STATIC-JS] Missing NON_SPLIT_ABBREVS Set in personal-engine.js")
    else:
        js_abbrevs = {m.group(1).lower() for m in re.finditer(r"['\"]([^'\"]+)['\"]", abbrev_m.group("body"))}
        py_abbrevs = set(server._NON_SPLIT_ABBREVS)
        if js_abbrevs != py_abbrevs:
            errors.append(
                f"[STATIC-JS] NON_SPLIT_ABBREVS mismatch: "
                f"python-only={sorted(py_abbrevs - js_abbrevs)}, js-only={sorted(js_abbrevs - py_abbrevs)}"
            )
    filler_m = re.search(r"const\s+FILLER_WORDS\s*=\s*new\s+Set\s*\(\s*\[(?P<body>[^\]]*)\]\s*\)", js_text, re.DOTALL)
    if not filler_m:
        errors.append("[STATIC-JS] Missing FILLER_WORDS Set in personal-engine.js")
    else:
        js_fillers = {m.group(1) for m in re.finditer(r"['\"]([^'\"]+)['\"]", filler_m.group("body"))}
        py_fillers = set(server._FILLER_INTERJECTIONS)
        if js_fillers != py_fillers:
            errors.append(
                f"[STATIC-JS] FILLER_WORDS mismatch: "
                f"python-only={sorted(py_fillers - js_fillers)}, js-only={sorted(js_fillers - py_fillers)}"
            )
    splitter_fn_m = re.search(r"export\s+function\s+splitNextSentence\s*\([^)]*\)\s*\{(?P<body>.*?)\n\}", js_text, re.DOTALL)
    if not splitter_fn_m:
        errors.append("[STATIC-JS] Missing exported splitNextSentence in personal-engine.js")
    else:
        sbody = splitter_fn_m.group("body")
        if r"/^\d+\.$/" not in sbody or "matchStr === '.'" not in sbody:
            errors.append("[STATIC-JS] splitNextSentence must guard only standalone numeric ordinals (matchStr === '.' && /^\\d+\\.$/)")

    # 4. MIN_WORDS_TO_PROCESS / MIN_NO_SPACE_CHARS / STT_LATENCY parity
    for const_name in ("MIN_WORDS_TO_PROCESS", "MIN_NO_SPACE_CHARS"):
        py_val = getattr(server, const_name, None)
        js_const_m = re.search(rf"(?:export\s+)?const\s+{const_name}\s*=\s*(\d+)\s*;", js_text)
        if py_val is not None and js_const_m:
            if int(py_val) != int(js_const_m.group(1)):
                errors.append(
                    f"[STATIC-JS] {const_name} mismatch: server.py={py_val} vs personal-engine.js={js_const_m.group(1)}"
                )

    js_lat_m = re.search(r"(?:export\s+)?const\s+STT_LATENCY_MS\s*=\s*([0-9]+(?:\.[0-9]+)?)\s*;", js_text)
    if not js_lat_m:
        errors.append("[STATIC-JS] Missing STT_LATENCY_MS constant in personal-engine.js")
    else:
        js_lat_s = float(js_lat_m.group(1)) / 1000.0
        if abs(float(server.STT_LATENCY_S) - js_lat_s) > 1e-6:
            errors.append(
                f"[STATIC-JS] STT_LATENCY mismatch: server.py={server.STT_LATENCY_S}s vs personal-engine.js={js_lat_m.group(1)}ms"
            )

    # The spoken_at estimator's other constants (seconds on both sides)
    for py_name, js_name in (
        ("NO_TIMESTAMP_WORDS_PER_S", "NO_TIMESTAMP_WORDS_PER_SEC"),
        ("SEGMENT_START_MATCH_S", "SEGMENT_START_MATCH_SEC"),
    ):
        js_m = re.search(rf"export\s+const\s+{js_name}\s*=\s*([0-9]+(?:\.[0-9]+)?)\s*;", js_text)
        if not js_m:
            errors.append(f"[STATIC-JS] Missing exported {js_name} constant in personal-engine.js")
        elif abs(float(getattr(server, py_name)) - float(js_m.group(1))) > 1e-9:
            errors.append(
                f"[STATIC-JS] {py_name} mismatch: server.py={getattr(server, py_name)} vs "
                f"personal-engine.js {js_name}={js_m.group(1)}"
            )

    # 5. Timestamp, spokenAtMs, active speechDurSec, and merged short-sentence parity inside TranslationBuffer
    if tb_idx != -1:
        tb_end = js_text.find("// ==============", tb_idx)
        tb_body = js_text[tb_idx: tb_end if tb_end != -1 else tb_idx + 14000]
        for label, pat in (
            ("source start timestamp", r"srcStartSec"),
            ("source end timestamp", r"srcEndSec"),
            ("speaker gap tracking", r"speakerGapSec"),
            ("per-sentence spans", r"_sentenceSpans"),
            ("pending speech duration sum", r"_pendingSpeechDurSec"),
            ("pending spokenAtMs tracking", r"_pendingSpokenAtMs"),
            ("per-segment arrival offset from interims", r"_windowOffsetMs"),
            ("segment spoken-times estimator", r"_spokenTimesMs"),
            ("proportional pending span splitter", r"_splitPendingSpan"),
            ("span combiner", r"_combineSpans"),
            ("oldest spokenAtMs helper", r"_oldestSpokenAtMs"),
            ("emitted spokenAtMs field", r"\bspokenAtMs\b"),
            ("merged short sentence + clause mode", r"sentences_plus_clause"),
            ("short sentence minLeft formula", r"Math\.max\s*\(\s*1\s*,\s*10\s*-\s*sentWords\s*\)"),
        ):
            if not re.search(pat, tb_body):
                errors.append(f"[STATIC-JS] TranslationBuffer in personal-engine.js appears to be missing {label}")

        for forbidden_label, pat in (
            ("legacy 0.1..0.9 split clamp", r"Math\.max\s*\(\s*0\.1\s*,\s*Math\.min\s*\(\s*0\.9"),
            ("legacy whole-buffer _bufStartSec", r"_bufStartSec"),
            ("legacy whole-buffer _bufEndSec", r"_bufEndSec"),
            ("legacy end-start speechDurSec formula", r"Math\.max\s*\(\s*0\.4\s*,\s*srcEndSec\s*-\s*srcStartSec\s*\)"),
            ("partial flush clock reset to now", r"this\.lastFlushTime\s*=\s*now\s*;"),
        ):
            if re.search(pat, tb_body):
                errors.append(f"[STATIC-JS] TranslationBuffer in personal-engine.js still contains {forbidden_label}")

    # 6. Required ESM exports
    for export_pat, label in (
        (r"export\s+class\s+TranslationBuffer\b", "TranslationBuffer"),
        (r"export\s+function\s+hasMinimumContent\b", "hasMinimumContent"),
        (r"export\s+function\s+splitNextSentence\b", "splitNextSentence"),
        (r"export\s+const\s+STT_LATENCY_MS\b", "STT_LATENCY_MS"),
    ):
        if not re.search(export_pat, js_text):
            errors.append(f"[STATIC-JS] Missing ESM export {label} in personal-engine.js")

    return errors


def run_python_contract_checks() -> List[str]:
    """Verify FlushResult tuple/attribute contract, ProcessingTask.spoken_at, and partial-flush age retention."""
    errors: List[str] = []
    clock = [0.0]

    with patch.object(server.time, "monotonic", side_effect=lambda: clock[0]):
        buf = server.TranslationBuffer()
        if hasattr(buf, "last_emit_meta"):
            errors.append("[python:contract] TranslationBuffer must not have last_emit_meta attribute")

        # Partial sentence flush leaving pending_text must carry pending_text's real spoken_at forward
        clock[0] = 2.0
        buf.add_segment("Bir iki üç dört.", 0, start_s=0.0, end_s=2.0)  # spoken_at = -0.6
        clock[0] = 4.5
        buf.add_segment("beş altı yedi", 0, start_s=2.5, end_s=4.5)  # spoken_at = 1.9
        # At t=4.5, sentence age = 4.5 - (-0.6) = 5.1 >= 4.8 (sentence_clean_flush_s) -> flushes sentence only
        res = buf.poll_flush()
        if not isinstance(res, server.FlushResult):
            errors.append(f"[python:contract] Expected FlushResult, got {type(res).__name__}")
        else:
            c, spk, hist, span_s, ends = res
            if c != "Bir iki üç dört." or spk != 0 or not ends or span_s <= 0:
                errors.append(f"[python:contract] Unexpected 5-tuple unpack values: {(c, spk, hist, span_s, ends)!r}")
            if res.spoken_at is None or abs(res.spoken_at - (-0.6)) > 1e-6:
                errors.append(f"[python:contract] Expected sentence spoken_at=-0.6, got {res.spoken_at!r}")
            # Remaining pending_text age MUST be 4.5 - 1.9 = 2.6s (NOT 0.0s!)
            rem_age = buf.get_time_elapsed()
            if abs(rem_age - 2.6) > 1e-6:
                errors.append(f"[python:contract] Partial flush reset remaining age: got {rem_age:.6f}s, expected 2.6s")
            # Negative clock test: buf.flush() backward-compatible 3-tuple still works
            legacy = buf.flush(force_all=True)
            if not isinstance(legacy, tuple) or len(legacy) != 3 or legacy[0] != "beş altı yedi":
                errors.append(f"[python:contract] Legacy flush() 3-tuple mismatch: {legacy!r}")

    # Verify ProcessingTask.spoken_at field & enqueue signature
    pt = server.ProcessingTask(text="hi", session_id="000000", speaker_id=0)
    if not hasattr(pt, "spoken_at") or pt.spoken_at is not None:
        errors.append(f"[python:contract] ProcessingTask.spoken_at default should be None, got {getattr(pt, 'spoken_at', '<missing>')!r}")
    enq_params = inspect.signature(server.TranslationProcessor.enqueue).parameters
    if "spoken_at" not in enq_params:
        errors.append("[python:contract] TranslationProcessor.enqueue missing spoken_at parameter")

    return errors


# ============== CLI Entrypoint ==============


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Python == JS TranslationBuffer parity checks.")
    parser.add_argument(
        "--js-engine",
        type=Path,
        default=None,
        help="Path to the JS engine to check (default: static/js/personal-engine.js).",
    )
    args = parser.parse_args(argv)
    js_engine_path: Path = args.js_engine if args.js_engine is not None else JS_ENGINE_PATH
    # Turkish text in the report must not crash a non-UTF-8 console (e.g. cp1252 on Windows)
    try:
        sys.stdout.reconfigure(errors="backslashreplace")
    except (AttributeError, ValueError):
        pass

    fixture = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
    all_errors: List[str] = []
    drift_notes: List[str] = []
    drift_cases, drift_texts = _known_drift_ids(fixture)
    n_cases = len(fixture["cases"])
    n_min = len(fixture.get("minimum_content_cases", []))

    print(f"Loaded {n_cases} buffer cases and {n_min} minimum-content cases from {FIXTURE_PATH.name}")
    print(f"JS engine under test: {js_engine_path}")

    # 1. Python (server.py)
    py_suite = run_python_suite(fixture)
    py_errors = validate_suite_result(fixture, py_suite, "python")
    py_errors.extend(run_python_contract_checks())
    all_errors.extend(py_errors)
    if not py_errors:
        print(f"[PASS] Python (server.py): all {n_cases} cases + minimum_content + contract checks passed.")
    else:
        print(f"[FAIL] Python (server.py): {len(py_errors)} error(s).")

    # 2. JS live parity via Node ESM (when Node is installed)
    node_bin = NODE
    if node_bin:
        node_version = _get_node_version(node_bin)
        print(f"[INFO] Found node {node_version} at {node_bin}; running live ESM parity suite...")
        js_suite, node_err = run_node_suite(node_bin, js_engine_path)
        if node_err is not None or js_suite is None:
            all_errors.append(node_err or "[JS] Unknown Node runner failure")
            print("[FAIL] JS live parity: Node runner failed.")
        else:
            skip_ids, skip_texts = set(drift_cases), set(drift_texts)
            js_errors = validate_suite_result(fixture, js_suite, "js", skip_ids, skip_texts)
            parity_errors = compare_python_and_js(py_suite, js_suite, skip_ids, skip_texts)
            drift_errors, drift_notes = check_known_drift(fixture, py_suite, js_suite)
            all_errors.extend(js_errors)
            all_errors.extend(parity_errors)
            all_errors.extend(drift_errors)
            if not js_errors and not parity_errors and not drift_errors:
                print(
                    f"[PASS] JS live parity (node {node_version}): all {n_cases} cases + {n_min} minimum_content "
                    f"checks match Python exactly (flushes, timing, history), "
                    f"{len(drift_notes)} known drift(s) reported below."
                )
            else:
                print(
                    f"[FAIL] JS live parity (node {node_version}): {len(js_errors)} case error(s), "
                    f"{len(parity_errors)} parity mismatch(es), {len(drift_errors)} known-drift error(s)."
                )
    elif REQUIRE_NODE:
        all_errors.append(missing_node_message(LIVE_PARITY))
        print(f"[FAIL] {missing_node_message(LIVE_PARITY)}.")
    else:
        print(f"[SKIP] {missing_node_message(LIVE_PARITY)}.")

    # 3. Static JS parity checks: always run, with or without Node
    static_errors = run_static_js_parity_checks(js_engine_path)
    all_errors.extend(static_errors)
    if not static_errors:
        print("[PASS] Static JS parity checks (constants, regexes, word lists, features) passed.")
    else:
        print(f"[FAIL] Static JS parity checks: {len(static_errors)} mismatch(es).")

    if drift_notes:
        print("\n--- KNOWN DRIFT (not failing; fix the code, then remove the fixture's known_drift marker) ---")
        for note in drift_notes:
            print(f"  * {note}")

    if all_errors:
        print("\n--- FAILURE DETAILS ---")
        for err in all_errors:
            print(f"  * {err}")
        return 1

    print("\nALL BUFFER SYNC CHECKS PASSED.")
    return 0


class BufferSyncParityTest(unittest.TestCase):
    """Lets `python -m unittest discover -s tests` run the full parity script. Without Node the Python
    and static checks still run (and can fail the test), but the test is then reported as skipped,
    because the live JS parity it is named for didn't run."""

    def test_python_js_buffer_parity(self) -> None:
        self.assertEqual(main([]), 0, "buffer parity checks failed; see the output above")
        require_node(self, f"{LIVE_PARITY} (the Python and static JS checks passed)")


if __name__ == "__main__":
    raise SystemExit(main())
