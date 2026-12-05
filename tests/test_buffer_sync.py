"""
Shared cross-language TranslationBuffer & text-filter sync test suite.

Runs every case in tests/shared_buffer_cases.json against:
  1. server.py (Python: TranslationBuffer, has_minimum_content, sentence extraction)
     using a deterministic mocked clock (server.time.monotonic).
  2. static/js/personal-engine.js (JS: TranslationBuffer, hasMinimumContent) via
     Node.js ESM when `node` is available, asserting exact Python == JS parity.
     When `node` is unavailable on the machine, runs static regex/constant/feature
     parity checks against static/js/personal-engine.js.

Exit code: 0 if all checks pass, non-zero on any mismatch.
"""

from __future__ import annotations

import inspect
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parent.parent
FIXTURE_PATH = Path(__file__).resolve().parent / "shared_buffer_cases.json"
JS_ENGINE_PATH = REPO_ROOT / "static" / "js" / "personal-engine.js"

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import server  # noqa: E402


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
) -> None:
    """Call buf.add_segment, passing optional audio timestamps if accepted."""
    params = inspect.signature(buf.add_segment).parameters
    kwargs: Dict[str, Any] = {}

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


def _first_present(mapping: Dict[str, Any], *keys: str) -> Any:
    for key in keys:
        if key in mapping and mapping[key] is not None:
            return mapping[key]
    return None


def _first_attr(obj: Any, *names: str) -> Any:
    for name in names:
        val = getattr(obj, name, None)
        if val is not None:
            return val
    return None


def _normalize_python_flush(res: Any, buf: Any, t: float) -> Optional[Dict[str, Any]]:
    """Normalize poll_flush() output from tuple, NamedTuple, dataclass, or dict."""
    if res is None:
        return None

    content = ""
    speaker = 0
    ends_sentence = True
    source_span_s = None
    src_start_s = None
    src_end_s = None
    speaker_gap_s = None

    if isinstance(res, dict):
        content = str(res.get("content", res.get("text", "")) or "")
        speaker = int(res.get("speaker_id", res.get("speaker", 0)))
        ends_sentence = bool(res.get("ends_sentence", True))
        source_span_s = _first_present(res, "source_span_s", "source_span_sec")
        src_start_s = _first_present(res, "src_start_s", "start_s", "src_start_sec")
        src_end_s = _first_present(res, "src_end_s", "end_s", "src_end_sec")
        speaker_gap_s = _first_present(res, "speaker_gap_s", "speaker_gap_sec", "gap_s")
    elif isinstance(res, tuple):
        if hasattr(res, "_fields"):
            content = str(getattr(res, "content", getattr(res, "text", res[0])) or "")
            speaker = int(getattr(res, "speaker_id", getattr(res, "speaker", res[1])))
            source_span_s = _first_attr(res, "source_span_s", "source_span_sec")
            if source_span_s is None and len(res) > 3:
                source_span_s = res[3]
            ends_sentence = bool(getattr(res, "ends_sentence", res[4] if len(res) > 4 else True))
            src_start_s = _first_attr(res, "src_start_s", "start_s", "src_start_sec")
            src_end_s = _first_attr(res, "src_end_s", "end_s", "src_end_sec")
            speaker_gap_s = _first_attr(res, "speaker_gap_s", "speaker_gap_sec")
        else:
            content = str(res[0] or "")
            speaker = int(res[1])
            source_span_s = res[3] if len(res) > 3 else None
            ends_sentence = bool(res[4]) if len(res) > 4 else True
            if len(res) >= 8:
                src_start_s, src_end_s, speaker_gap_s = res[5], res[6], res[7]
            elif len(res) == 6 and isinstance(res[5], dict):
                meta = res[5]
                src_start_s = _first_present(meta, "src_start_s", "start_s", "src_start_sec")
                src_end_s = _first_present(meta, "src_end_s", "end_s", "src_end_sec")
                speaker_gap_s = _first_present(meta, "speaker_gap_s", "speaker_gap_sec", "gap_s")
    else:
        content = str(_first_attr(res, "content", "text") or "")
        speaker = int(_first_attr(res, "speaker_id", "speaker") or 0)
        source_span_s = _first_attr(res, "source_span_s", "source_span_sec")
        es = _first_attr(res, "ends_sentence")
        ends_sentence = True if es is None else bool(es)
        src_start_s = _first_attr(res, "src_start_s", "start_s", "src_start_sec")
        src_end_s = _first_attr(res, "src_end_s", "end_s", "src_end_sec")
        speaker_gap_s = _first_attr(res, "speaker_gap_s", "speaker_gap_sec")

    # Fallback: check optional metadata attributes on TranslationBuffer instance
    last_meta = getattr(buf, "last_emit_meta", None) or getattr(buf, "last_flush_meta", None)
    if isinstance(last_meta, dict):
        if src_start_s is None:
            src_start_s = _first_present(last_meta, "src_start_s", "start_s", "src_start_sec")
        if src_end_s is None:
            src_end_s = _first_present(last_meta, "src_end_s", "end_s", "src_end_sec")
        if speaker_gap_s is None:
            speaker_gap_s = _first_present(last_meta, "speaker_gap_s", "speaker_gap_sec")

    if src_start_s is None:
        src_start_s = _first_attr(buf, "last_src_start_s", "last_emitted_src_start_s")
    if src_end_s is None:
        src_end_s = _first_attr(buf, "last_src_end_s", "last_emitted_src_end_s")
    if speaker_gap_s is None:
        speaker_gap_s = _first_attr(buf, "last_speaker_gap_s", "last_emitted_speaker_gap_s")

    if not content:
        return None

    return {
        "t": round(float(t), 6),
        "text": content,
        "ends_sentence": ends_sentence,
        "speaker": speaker,
        "source_span_s": float(source_span_s) if source_span_s is not None else None,
        "src_start_s": float(src_start_s) if src_start_s is not None else None,
        "src_end_s": float(src_end_s) if src_end_s is not None else None,
        "speaker_gap_s": float(speaker_gap_s) if speaker_gap_s is not None else None,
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

    with patch.object(server.time, "monotonic", side_effect=fake_monotonic):
        buf = _make_python_buffer(fake_monotonic)

        def drain_flushes(now_t: float) -> None:
            guard = 0
            while guard < 16:
                guard += 1
                raw = buf.poll_flush()
                if raw is None:
                    break
                norm = _normalize_python_flush(raw, buf, now_t)
                if norm is not None:
                    flushes.append(norm)
                else:
                    break

        for t in timeline:
            clock[0] = t
            for ev in events_by_t.get(t, []):
                ev_type = ev.get("type", "final")
                if ev_type == "interim":
                    buf.mark_activity()
                elif ev_type == "final":
                    _call_python_add_segment(
                        buf,
                        ev.get("text", ""),
                        int(ev.get("speaker", 0)),
                        ev.get("start_s"),
                        ev.get("end_s"),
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

    return {
        "id": case["id"],
        "flushes": flushes,
        "single_sentence_results": single_sentence_results,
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

            forbid_tokens = [tok.lower() for tok in inv.get("forbid_split_before_tokens", [])]
            allowed_endings = tuple(inv.get("intermediate_must_end_with_any", []))
            for idx in range(len(flushes) - 1):
                cur_text = flushes[idx]["text"].strip()
                nxt_text = flushes[idx + 1]["text"].strip()
                if flushes[idx]["ends_sentence"]:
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

    return errors


def validate_suite_result(fixture: Dict[str, Any], suite_result: Dict[str, Any], runtime_label: str) -> List[str]:
    errors: List[str] = []
    cases_by_id = {c["id"]: c for c in fixture["cases"]}
    for res in suite_result["cases"]:
        errors.extend(validate_case_result(cases_by_id[res["id"]], res, runtime_label))

    for item in suite_result.get("minimum_content", []):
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

const [fixturePath, jsEnginePath] = process.argv.slice(2);
const fixture = JSON.parse(fs.readFileSync(fixturePath, 'utf8'));
const mod = await import(pathToFileURL(jsEnginePath).href);
const { TranslationBuffer, hasMinimumContent } = mod;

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

function callAddSegment(buf, text, speaker, startS, endS) {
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
    } else if (startS !== undefined && startS !== null) {
        buf.addSegment(text, speaker, startS, endS ?? null);
    } else {
        buf.addSegment(text, speaker);
    }
}

function normalizeFlush(res, buf, t) {
    if (!res) return null;
    const content = String(res.content ?? res.text ?? '');
    if (!content) return null;
    const srcStart = res.srcStartSec ?? res.srcStartS ?? res.src_start_s ?? buf.lastSrcStartSec ?? buf.lastSrcStartS ?? null;
    const srcEnd = res.srcEndSec ?? res.srcEndS ?? res.src_end_s ?? buf.lastSrcEndSec ?? buf.lastSrcEndS ?? null;
    const speakerGap = res.speakerGapSec ?? res.speakerGapS ?? res.speaker_gap_s ?? buf.lastSpeakerGapSec ?? buf.lastSpeakerGapS ?? null;
    return {
        t: round6(t),
        text: content,
        ends_sentence: Boolean(res.endsSentence ?? res.ends_sentence ?? true),
        speaker: Number(res.speakerId ?? res.speaker_id ?? res.speaker ?? 0),
        source_span_s: res.sourceSpanSec != null ? Number(res.sourceSpanSec) : null,
        src_start_s: srcStart != null ? Number(srcStart) : null,
        src_end_s: srcEnd != null ? Number(srcEnd) : null,
        speaker_gap_s: speakerGap != null ? Number(speakerGap) : null,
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
            const norm = normalizeFlush(raw, buf, t);
            if (norm) flushes.push(norm);
            else break;
        }
    };

    for (const t of timeline) {
        nowSec = t;
        for (const ev of (eventsByT.get(t) || [])) {
            const evType = ev.type || 'final';
            if (evType === 'interim') {
                buf.markActivity();
            } else if (evType === 'final') {
                callAddSegment(buf, ev.text || '', Number(ev.speaker ?? 0), ev.start_s, ev.end_s);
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

    casesOut.push({
        id: c.id,
        flushes,
        single_sentence_results: singleSentenceResults,
    });
}

const minimumContent = (fixture.minimum_content_cases || []).map((item) => ({
    text: item.text,
    actual: Boolean(hasMinimumContent(item.text)),
    expected: Boolean(item.expected),
}));

process.stdout.write(JSON.stringify({ cases: casesOut, minimum_content: minimumContent }));
"""


def run_node_suite() -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Run the shared fixture against static/js/personal-engine.js using Node.js ESM."""
    node_bin = shutil.which("node")
    if not node_bin:
        return None, None

    proc = subprocess.run(
        [node_bin, "--input-type=module", "-e", JS_HARNESS, str(FIXTURE_PATH), str(JS_ENGINE_PATH)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    if proc.returncode != 0:
        return None, f"Node ESM runner failed (exit {proc.returncode}):\nSTDOUT: {proc.stdout}\nSTDERR: {proc.stderr}"
    try:
        return json.loads(proc.stdout), None
    except json.JSONDecodeError as exc:
        return None, f"Failed to parse Node ESM runner JSON output ({exc}): {proc.stdout!r}"


def compare_python_and_js(py_suite: Dict[str, Any], js_suite: Dict[str, Any]) -> List[str]:
    """Assert strict Python == JS parity across all cases, flushes, sentence checks, and filters."""
    errors: List[str] = []

    py_cases = {c["id"]: c for c in py_suite["cases"]}
    js_cases = {c["id"]: c for c in js_suite["cases"]}
    if set(py_cases) != set(js_cases):
        errors.append(f"[PARITY] Case ID mismatch: python={sorted(py_cases)} js={sorted(js_cases)}")
        return errors

    for cid, py_c in py_cases.items():
        js_c = js_cases[cid]
        py_f = py_c["flushes"]
        js_f = js_c["flushes"]
        if len(py_f) != len(js_f):
            errors.append(
                f"[PARITY:{cid}] flush count mismatch: python={len(py_f)} vs js={len(js_f)}\n"
                f"  python={py_f}\n  js={js_f}"
            )
            continue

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
            for field in ("src_start_s", "src_end_s", "speaker_gap_s"):
                pv, jv = pf.get(field), jf.get(field)
                if (pv is None) != (jv is None):
                    errors.append(
                        f"[PARITY:{cid}] flush[{idx}] {field} presence mismatch: python={pv} vs js={jv}"
                    )
                elif pv is not None and jv is not None and abs(float(pv) - float(jv)) > 1e-3:
                    errors.append(
                        f"[PARITY:{cid}] flush[{idx}] {field} value mismatch: python={pv} vs js={jv}"
                    )

        if py_c["single_sentence_results"] != js_c["single_sentence_results"]:
            errors.append(
                f"[PARITY:{cid}] single_sentence_results mismatch:\n"
                f"  python={py_c['single_sentence_results']}\n  js={js_c['single_sentence_results']}"
            )

    for p_item, j_item in zip(py_suite["minimum_content"], js_suite["minimum_content"]):
        if p_item["actual"] != j_item["actual"]:
            errors.append(
                f"[PARITY:has_minimum_content] text={p_item['text']!r}: "
                f"python={p_item['actual']} vs js={j_item['actual']}"
            )

    return errors


# ============== Static JS Parity Fallback (When `node` Is Unavailable) ==============


def _extract_conjunction_tokens(pattern_str: str) -> Set[str]:
    """Extract lowercase word tokens from a CLAUSE_CONJ_RE alternation."""
    inner_match = re.search(r"\(\?:([^)]+)\)", pattern_str)
    source = inner_match.group(1) if inner_match else pattern_str
    # Strip regex escape sequences like \s, \b before tokenizing words
    cleaned = re.sub(r"\\[a-zA-Z]", " ", source)
    return {tok.lower() for tok in re.findall(r"[A-Za-zÇĞİÖŞÜçğıöşü]+", cleaned)}


def run_static_js_parity_checks() -> List[str]:
    """Verify JS regex, constructor defaults, and feature parity statically when node is absent."""
    errors: List[str] = []
    if not JS_ENGINE_PATH.is_file():
        return [f"[STATIC-JS] Missing {JS_ENGINE_PATH}"]

    js_text = JS_ENGINE_PATH.read_text(encoding="utf-8")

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

    # 3. Ordinal & abbreviation protection presence in JS
    tb_idx = js_text.find("export class TranslationBuffer")
    splitter_region = js_text[max(0, js_text.find("SENTENCE_SPLIT_RE") - 200): tb_idx + 2500] if tb_idx != -1 else js_text
    lower_region = splitter_region.lower()
    for abbrev in ("hz", "prof", "dr"):
        if not re.search(rf"\b{abbrev}\b", lower_region):
            errors.append(f"[STATIC-JS] Missing abbreviation guard {abbrev!r} in personal-engine.js sentence splitter")

    # 4. MIN_WORDS_TO_PROCESS / MIN_NO_SPACE_CHARS parity when defined in both
    for const_name in ("MIN_WORDS_TO_PROCESS", "MIN_NO_SPACE_CHARS"):
        py_val = getattr(server, const_name, None)
        js_const_m = re.search(rf"const\s+{const_name}\s*=\s*(\d+)\s*;", js_text)
        if py_val is not None and js_const_m:
            if int(py_val) != int(js_const_m.group(1)):
                errors.append(
                    f"[STATIC-JS] {const_name} mismatch: server.py={py_val} vs personal-engine.js={js_const_m.group(1)}"
                )

    # 5. Timestamp & speaker gap tracking presence inside TranslationBuffer class
    if tb_idx != -1:
        tb_end = js_text.find("// ==============", tb_idx)
        tb_body = js_text[tb_idx: tb_end if tb_end != -1 else tb_idx + 8000]
        for label, pat in (
            ("source start timestamp", r"src_?start|start_?s(?:ec)?"),
            ("source end timestamp", r"src_?end|end_?s(?:ec)?"),
            ("speaker gap tracking", r"speaker_?gap"),
        ):
            if not re.search(pat, tb_body, re.IGNORECASE):
                errors.append(f"[STATIC-JS] TranslationBuffer in personal-engine.js appears to be missing {label}")

    return errors


# ============== CLI Entrypoint ==============


def main() -> int:
    fixture = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
    all_errors: List[str] = []

    print(f"Loaded {len(fixture['cases'])} buffer cases and "
          f"{len(fixture.get('minimum_content_cases', []))} minimum-content cases from {FIXTURE_PATH.name}")

    # 1. Python (server.py)
    py_suite = run_python_suite(fixture)
    py_errors = validate_suite_result(fixture, py_suite, "python")
    all_errors.extend(py_errors)
    if not py_errors:
        print(f"[PASS] Python (server.py): all {len(fixture['cases'])} cases + minimum_content checks passed.")
    else:
        print(f"[FAIL] Python (server.py): {len(py_errors)} error(s).")

    # 2. JS (static/js/personal-engine.js) — live Node ESM or static parity fallback
    node_bin = shutil.which("node")
    if node_bin:
        print(f"[INFO] Found node at {node_bin}; running live ESM parity suite against {JS_ENGINE_PATH.name}...")
        js_suite, node_err = run_node_suite()
        if node_err is not None or js_suite is None:
            all_errors.append(node_err or "[JS] Unknown Node runner failure")
            print("[FAIL] JS (personal-engine.js): Node runner failed.")
        else:
            js_errors = validate_suite_result(fixture, js_suite, "js")
            parity_errors = compare_python_and_js(py_suite, js_suite)
            all_errors.extend(js_errors)
            all_errors.extend(parity_errors)
            if not js_errors and not parity_errors:
                print(
                    f"[PASS] JS (personal-engine.js): all {len(fixture['cases'])} cases passed "
                    f"with exact Python == JS parity."
                )
            else:
                print(
                    f"[FAIL] JS (personal-engine.js): {len(js_errors)} case error(s), "
                    f"{len(parity_errors)} parity mismatch(es)."
                )
    else:
        print(
            "[INFO] 'node' not found on PATH; running static regex/constant/feature parity checks "
            f"against {JS_ENGINE_PATH.name} (install Node.js for full live JS execution parity)."
        )
        static_errors = run_static_js_parity_checks()
        all_errors.extend(static_errors)
        if not static_errors:
            print("[PASS] Static JS parity checks (personal-engine.js) passed.")
        else:
            print(f"[FAIL] Static JS parity checks: {len(static_errors)} mismatch(es).")

    if all_errors:
        print("\n--- FAILURE DETAILS ---")
        for err in all_errors:
            print(f"  * {err}")
        return 1

    print("\nALL BUFFER SYNC CHECKS PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
