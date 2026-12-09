"""Player timeline benchmark (review round 5 #1, round 7 fix 21): how the listener's playback lines up
with the speaker, measured against the TRUE speech time.

Each trace (a speech-recognition event log: t, is_final, start, duration, transcript, speaker) goes
through:
1. the real server.TranslationBuffer on the trace's clock, giving the chunks the server translates;
2. a model of the server's lanes: one translation at a time, a voice per item (the server's own split of
   a chunk into sentences, server._split_tts_sentences), items delivered in order, each with a number
   (seq); latency is lognormal (`latency`), the voice lasts `ratio` x the source speech, and
   `drop_rate` of the chunks are dropped untranslated (their numbers skipped, like the server);
3. the real listener page and player (listener.js + audio-utils.js) in Node on a fake clock
   (tests/listener_reconnect_harness.js, `replay`), which reports when each item started and ended.

Playback is then measured against when the words were really spoken (the items' src_start_s, the
recogniser's stream time; the traces were streamed live, so stream time is wall time), not against the
spoken_at estimate the player schedules from (that one can't show its own error):
- sentence-start delay p5/p50/p95: start of a sentence's first item minus its true speech start;
- mid-sentence gaps (over 0.15 s) per 9 minutes, and the longest: silence between two pieces of a
  sentence (with no dropped piece between them);
- long silences at sentence ends: over 3 s between two sentences the speaker said less than 1.5 s apart;
- early starts: sentences that start over 1 s before their true speech start + D (D = target delay);
- the delay over a long session (review fix 21b): its growth (least-squares slope of the sentence-start
  delay against speech time, s per minute), its p50 per minute, and after 10 minutes (sentences that start
  in the 11th minute); the share of the voice (by audio length) played at 1.10x or faster, the fastest rate;
- the page's own lag reports (what the server logs): the largest behind_s and queued_s, and dropped clips.

Usage:
  python tests/timeline_benchmark.py [TRACE_DIR] [--pattern GLOB] [--seeds N] [--ratio R]
      [--ratio-spread S] [--drop-rate P] [--chain-minutes M] [--static DIR] [--json]
TRACE_DIR defaults to tests/timeline_traces (a small synthetic trace). --chain-minutes plays the matching
traces back to back (cycling through them) as one session of at least M minutes, per seed, instead of
each trace on its own. --static is a folder holding a listener.js and audio-utils.js to measure instead
of static/js (e.g. an older version, for before/after).
Needs Node (see tests/_node.py). No network, no keys.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import random
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Sequence, Tuple
from unittest import mock

TESTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TESTS_DIR.parent
for _p in (str(REPO_ROOT), str(TESTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import server  # noqa: E402
from _node import NODE  # noqa: E402

HARNESS = TESTS_DIR / "listener_reconnect_harness.js"
DEFAULT_TRACES = TESTS_DIR / "timeline_traces"
DEFAULT_STATIC = REPO_ROOT / "static" / "js"

NETWORK_S = 0.04        # server -> listener
POLL_S = 0.25           # how often the host loop polls the buffer between transcripts
MID_GAP_S = 0.15        # a silence inside a sentence longer than this is a gap
SPEAKER_PAUSE_S = 1.5   # two sentences closer than this: the speaker didn't pause
LONG_SILENCE_S = 3.0
EARLY_S = 1.0
NINE_MINUTES_S = 540.0
REPLAY_TIMEOUT_S = 600
CHAIN_GAP_S = 1.0       # between two chained traces
FAST_RATE = 1.10        # the share of the voice played at this rate or faster
AFTER_MINUTES = 10      # "the delay after 10 minutes": sentences that start in the 11th minute of speech
TRUTH_KEYS = ("true_s", "true_end_s", "starts_sentence", "after_drop")  # never shown to the page


@dataclass
class Flush:
    """A chunk the TranslationBuffer flushed (server.FlushResult's fields the pipeline uses)."""
    at: float
    text: str
    ends_sentence: bool
    src_start_s: Optional[float]
    src_end_s: Optional[float]
    source_span_s: float
    speech_dur_s: float
    spoken_at: Optional[float]


def load_events(path: Path) -> List[Dict[str, Any]]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)["events"]


def chain_events(traces: Sequence[Sequence[Dict[str, Any]]], min_seconds: float,
                 gap_s: float = CHAIN_GAP_S) -> List[Dict[str, Any]]:
    """The traces back to back, cycling through them, as one session of at least min_seconds: each trace's
    events (arrival time t and stream start) shifted to begin gap_s after the one before ends."""
    events: List[Dict[str, Any]] = []
    offset, i = 0.0, 0
    while offset < min_seconds and any(traces):
        trace = traces[i % len(traces)]
        i += 1
        for event in trace:
            shifted = dict(event, t=event["t"] + offset)
            if event.get("start") is not None:
                shifted["start"] = event["start"] + offset
            events.append(shifted)
        offset += trace_seconds(trace) + gap_s
    return events


def flushes_for(events: Sequence[Dict[str, Any]]) -> List[Flush]:
    """The chunks the real TranslationBuffer flushes for a trace, as the host loop drives it: activity on
    every transcript (an interim with its audio window, which dates its segment's speech), a segment and a
    poll on each final, a poll every POLL_S, and a final flush. The timestamps and windows come from the
    server's own extract_speech_timestamps and extract_result_window (the traces have no word times).
    The buffer's clock (time.monotonic) is the trace's clock."""
    now = [0.0]
    out: List[Flush] = []

    def take(result: Any) -> None:
        if result and result.content:
            out.append(Flush(
                at=now[0], text=result.content, ends_sentence=bool(result.ends_sentence),
                src_start_s=result.src_start_s, src_end_s=result.src_end_s,
                source_span_s=float(result.source_span_s),
                speech_dur_s=float(result.speech_dur_s or result.source_span_s),
                spoken_at=result.spoken_at,
            ))

    ordered = sorted(events, key=lambda e: e["t"])
    with mock.patch.object(server.time, "monotonic", lambda: now[0]):
        buf = server.TranslationBuffer()
        i, t = 0, 0.0
        t_end = (ordered[-1]["t"] if ordered else 0.0) + 20.0
        while t <= t_end:
            while i < len(ordered) and ordered[i]["t"] <= t + 1e-9:
                event = ordered[i]
                i += 1
                now[0] = event["t"]
                text = (event.get("transcript") or "").strip()
                if not text:
                    continue
                result = SimpleNamespace(start=event.get("start"), duration=event.get("duration"))
                window_start_s, window_end_s = server.extract_result_window(result)
                if not event.get("is_final"):
                    buf.mark_activity(window_start_s, window_end_s)
                    continue
                buf.mark_activity()
                start, end = server.extract_speech_timestamps(result, SimpleNamespace(words=[]))
                buf.add_segment(text, event.get("speaker") or 0, start_s=start, end_s=end,
                                window_start_s=window_start_s, window_end_s=window_end_s)
                take(buf.poll_flush())
            now[0] = t
            take(buf.poll_flush())
            t = round(t + POLL_S, 6)
        if buf.has_pending():
            take(buf.flush_with_meta(force_all=True))
    return out


def split_items(flush: Flush) -> List[Dict[str, Any]]:
    """The items the server sends for one chunk (TranslationProcessor._process_task), with the source
    text standing in for its translation: one item, or one per sentence when the chunk has two or more
    substantial ones, each with its share of the chunk's source span, speech start and words.
    tests/test_timeline_benchmark.py checks this against the real processor."""
    parts = server._split_tts_sentences(flush.text, min_words=7)
    if len(parts) < 2:
        return [{
            "text": flush.text, "share": 1.0, "ends_sentence": flush.ends_sentence,
            "src_start_s": flush.src_start_s, "src_end_s": flush.src_end_s, "spoken_at": flush.spoken_at,
        }]
    weights = [max(1, server._effective_word_units(p)) for p in parts]
    total = sum(weights)
    items, cum = [], 0
    for idx, (part, weight) in enumerate(zip(parts, weights)):
        is_first, is_last = idx == 0, idx == len(parts) - 1
        frac_start = cum / total
        cum += weight
        frac_end = cum / total
        if flush.src_start_s is not None and flush.src_end_s is not None:
            span = max(0.0, flush.src_end_s - flush.src_start_s)
            start = round(flush.src_start_s + span * frac_start, 3)
            end = round(flush.src_start_s + span * frac_end, 3)
        else:
            span = max(0.0, flush.source_span_s)
            start = flush.src_start_s if is_first else None
            end = flush.src_end_s if is_last else None
        items.append({
            "text": part, "share": weight / total,
            "ends_sentence": flush.ends_sentence if is_last else True,
            "src_start_s": start, "src_end_s": end,
            "spoken_at": round(flush.spoken_at + span * frac_start, 6) if flush.spoken_at is not None else None,
        })
    return items


def latency(rng: random.Random, kind: str, words: int) -> float:
    """Seconds a translation ("llm") or a voice ("tts") takes: round 5's base model (longer for more
    words), times a lognormal factor (median about 0.9, p95 about 1.9)."""
    size = min(1.8, words / 14)
    base = 1.8 * (0.8 + 0.2 * size) if kind == "llm" else 1.2 * (0.85 + 0.15 * size)
    return base * rng.lognormvariate(-0.1, 0.45)


def build_run(flushes: Sequence[Flush], rng: random.Random, *, ratio: float, ratio_spread: float,
              drop_rate: float, target_delay_s: float) -> Dict[str, Any]:
    """One session's items as the listener receives them. Each item has what the page gets (recv_s,
    spoken_s, dur_s, ends, seq, src, text) and the truth it is measured against: true_s and true_end_s
    (its source span), starts_sentence (the source piece before it, heard or dropped, ended its
    sentence) and after_drop (a dropped chunk came right before it)."""
    items: List[Dict[str, Any]] = []
    llm_free = 0.0
    prev_send = 0.0
    seq = 0
    prev_ends = True
    dropped = False
    for flush in flushes:
        llm_start = max(flush.at, llm_free)
        llm_free = llm_start + latency(rng, "llm", len(flush.text.split()))
        if rng.random() < drop_rate:  # dropped untranslated: the server skips a number
            seq += 1
            prev_ends = flush.ends_sentence
            dropped = True
            continue
        for part in split_items(flush):
            if part["spoken_at"] is None:
                continue  # the buffer always estimates it; the player would use its legacy path
            words = max(1, len(part["text"].split()))
            send = max(prev_send + 0.01, llm_free + latency(rng, "tts", words))
            prev_send = send
            seq += 1
            dur = flush.speech_dur_s * part["share"] * ratio * rng.lognormvariate(0.0, ratio_spread)
            src = part["src_start_s"], part["src_end_s"]
            items.append({
                "id": len(items),
                "recv_s": round(send + NETWORK_S, 4),
                # The server stamps the age when it queues the frame; the page subtracts it on arrival.
                "spoken_s": round(part["spoken_at"] + NETWORK_S, 4),
                "dur_s": round(max(0.5, dur), 4),
                "ends": part["ends_sentence"],
                "seq": seq,
                "src": list(src) if None not in src else None,
                "text": part["text"],
                "captions_only": False,
                "true_s": src[0],
                "true_end_s": src[1],
                "starts_sentence": prev_ends,
                "after_drop": dropped,
            })
            prev_ends = part["ends_sentence"]
            dropped = False
    return {"target_delay_s": target_delay_s, "items": items}


def replay(runs: Sequence[Dict[str, Any]], static_dir: Path = DEFAULT_STATIC) -> Dict[str, Any]:
    """Plays the runs on the real listener page and player in Node. Returns {"target_delay_s": the page's
    own default D (AudioUtils.computeTargetDelaySec), "runs": per run, per item, {id, start_s, end_s,
    rate}} (start_s/end_s None for an item never played). Each run's page gets its target_delay_s
    from session_info, like the server's."""
    if NODE is None:
        raise RuntimeError("Node.js not found (see tests/_node.py)")
    listener_js = Path(static_dir) / "listener.js"
    page_runs = [{"target_delay_s": r["target_delay_s"],
                  "items": [{k: v for k, v in item.items() if k not in TRUTH_KEYS}
                            for item in r["items"]]} for r in runs]
    fd, path = tempfile.mkstemp(prefix="timeline-runs-", suffix=".json")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(page_runs, f)
        proc = subprocess.run(
            [NODE, str(HARNESS), str(listener_js), "replay", path],
            capture_output=True, text=True, encoding="utf-8", check=False, timeout=REPLAY_TIMEOUT_S,
        )
    finally:
        os.unlink(path)
    if proc.returncode != 0:
        raise RuntimeError(f"replay failed ({proc.returncode}): {proc.stderr.strip()[-2000:]}")
    out = json.loads(proc.stdout)
    if out["failures"]:
        raise RuntimeError("replay problems: " + "; ".join(out["failures"][:5]))
    return out["result"]


def _pct(values: Sequence[float], q: float) -> Optional[float]:
    if not values:
        return None
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(q * len(ordered)))]


def _slope(points: Sequence[Tuple[float, float]]) -> Optional[float]:
    """Least-squares slope of y against x."""
    if len(points) < 2:
        return None
    mx = sum(x for x, _ in points) / len(points)
    my = sum(y for _, y in points) / len(points)
    sxx = sum((x - mx) ** 2 for x, _ in points)
    return sum((x - mx) * (y - my) for x, y in points) / sxx if sxx > 0 else None


def measure(runs: Sequence[Dict[str, Any]], plays: Sequence[Sequence[Dict[str, Any]]],
            seconds: float) -> Dict[str, Any]:
    """The metrics for played runs (build_run's items and replay's results), against true speech time.
    seconds: the speech time the runs cover, for the per-9-minutes rates."""
    delays: List[float] = []
    delay_points: List[Tuple[float, float]] = []  # (true start in minutes, delay)
    voiced_s = fast_s = 0.0
    max_rate: Optional[float] = None
    mid_gaps: List[float] = []
    mid_gaps_late = 0
    boundary: List[float] = []
    early: List[float] = []
    n_items = not_played = 0
    target_delay_s = None
    for run, played in zip(runs, plays):
        target_delay_s = run["target_delay_s"]
        d = run["target_delay_s"]
        by_id = {p["id"]: p for p in played}
        heard = []
        for item in run["items"]:
            n_items += 1
            p = by_id.get(item["id"])
            if p is None or p["start_s"] is None or p["end_s"] is None:
                not_played += 1
                continue
            heard.append((p["start_s"], p["end_s"], item))
            if p.get("rate") is not None:  # a clip (a captions-only item has no rate)
                voiced_s += item["dur_s"]
                fast_s += item["dur_s"] if p["rate"] >= FAST_RATE - 1e-9 else 0.0
                max_rate = p["rate"] if max_rate is None else max(max_rate, p["rate"])
        heard.sort(key=lambda h: h[0])
        prev = None
        for start, end, item in heard:
            # Sentences are the speaker's: an item after a dropped chunk that ended its sentence starts
            # one, even though the item heard before it left its own sentence open.
            if item["starts_sentence"] and item["true_s"] is not None:
                delays.append(start - item["true_s"])
                delay_points.append((item["true_s"] / 60.0, start - item["true_s"]))
                if start < item["true_s"] + d - EARLY_S:
                    early.append(item["true_s"] + d - start)
            if prev is not None:
                silence = start - prev[1]
                if not item["starts_sentence"]:
                    # Inside a sentence. After a dropped piece the sentence's middle is missing anyway.
                    if silence > MID_GAP_S and not item["after_drop"]:
                        mid_gaps.append(silence)
                        if item["recv_s"] > item["spoken_s"] + d:
                            mid_gaps_late += 1  # it came after its own slot: no rule could close this gap
                elif item["true_s"] is not None and prev[2]["true_end_s"] is not None:
                    if item["true_s"] - prev[2]["true_end_s"] < SPEAKER_PAUSE_S:
                        boundary.append(silence)
            prev = (start, end, item)
    per9 = (NINE_MINUTES_S / seconds) if seconds > 0 else float("nan")
    by_minute: Dict[int, List[float]] = {}
    for minute, delay in delay_points:
        by_minute.setdefault(int(minute), []).append(delay)
    after = by_minute.get(AFTER_MINUTES, [])
    return {
        "target_delay_s": target_delay_s,
        "runs": len(runs),
        "items": n_items,
        "not_played": not_played,
        "speech_minutes": round(seconds / 60.0, 2),
        "sentence_start_delay_s": {q: _round(_pct(delays, v)) for q, v in (("p5", .05), ("p50", .5), ("p95", .95))},
        "mid_sentence_gaps_per_9min": _round(len(mid_gaps) * per9, 2),
        "mid_sentence_gap_max_s": _round(max(mid_gaps) if mid_gaps else 0.0),
        "mid_sentence_gaps_after_their_slot": mid_gaps_late,
        "long_sentence_end_silences_per_9min": _round(sum(s > LONG_SILENCE_S for s in boundary) * per9, 2),
        "sentence_end_silence_s": {q: _round(_pct(boundary, v)) for q, v in (("p50", .5), ("p90", .9))},
        "sentence_end_silence_max_s": _round(max(boundary) if boundary else 0.0),
        "early_starts_per_9min": _round(len(early) * per9, 2),
        "early_start_max_s": _round(max(early) if early else 0.0),
        "delay_growth_s_per_min": _round(_slope(delay_points), 3),
        "delay_p50_by_minute_s": {str(m): _round(_pct(v, .5)) for m, v in sorted(by_minute.items())},
        "delay_after_10_min_s": {q: _round(_pct(after, v)) for q, v in (("p50", .5), ("p95", .95))},
        "voice_at_or_above_1_10": _round(fast_s / voiced_s, 3) if voiced_s > 0 else None,
        "max_rate": max_rate,
    }


def _round(value: Optional[float], digits: int = 2) -> Optional[float]:
    return None if value is None or not math.isfinite(value) else round(value, digits)


def trace_seconds(events: Sequence[Dict[str, Any]]) -> float:
    return max((e["t"] for e in events), default=0.0)


def run_benchmark(trace_dir: Path, *, pattern: str = "*.json", seeds: int = 10, ratio: float = 0.83,
                  ratio_spread: float = 0.15, drop_rate: float = 0.0, chain_minutes: float = 0.0,
                  static_dir: Path = DEFAULT_STATIC) -> Dict[str, Any]:
    paths = sorted(glob.glob(os.path.join(str(trace_dir), pattern)))
    if not paths:
        raise FileNotFoundError(f"no traces matching {pattern} in {trace_dir}")
    target_delay_s = server.compute_target_delay_s()
    runs: List[Dict[str, Any]] = []
    plays: List[List[Dict[str, Any]]] = []
    lag_reports: List[Dict[str, Any]] = []
    seconds = 0.0
    sessions = [load_events(Path(path)) for path in paths]
    if chain_minutes > 0:
        sessions = [chain_events(sessions, chain_minutes * 60.0)]
    for events in sessions:
        flushes = flushes_for(events)
        trace_runs = [build_run(flushes, random.Random(seed), ratio=ratio, ratio_spread=ratio_spread,
                                drop_rate=drop_rate, target_delay_s=target_delay_s) for seed in range(seeds)]
        runs.extend(trace_runs)
        result = replay(trace_runs, static_dir)
        plays.extend(result["runs"])
        lag_reports.extend(r for run_reports in result.get("lag_reports", []) for r in run_reports)
        seconds += trace_seconds(events) * seeds
    metrics = measure(runs, plays, seconds)
    metrics["lag_reports"] = {
        "count": len(lag_reports),
        "behind_max_s": max((r["behind_s"] for r in lag_reports), default=None),
        "queued_max_s": max((r["queued_s"] for r in lag_reports), default=None),
        "dropped_max": max((r["dropped"] for r in lag_reports), default=None),
    }
    metrics["config"] = {
        "traces": [os.path.basename(p) for p in paths], "seeds": seeds, "ratio": ratio,
        "ratio_spread": ratio_spread, "drop_rate": drop_rate, "chain_minutes": chain_minutes,
        "static": str(static_dir),
    }
    return metrics


def format_report(m: Dict[str, Any]) -> str:
    c = m["config"]
    d, b = m["sentence_start_delay_s"], m["sentence_end_silence_s"]
    a, lag = m["delay_after_10_min_s"], m["lag_reports"]
    chained = f", chained into one {c['chain_minutes']}+ min session per seed" if c.get("chain_minutes") else ""
    fast = m["voice_at_or_above_1_10"]
    return "\n".join([
        f"{len(c['traces'])} trace(s){chained} x {c['seeds']} latency seeds = {m['speech_minutes']} min of speech; "
        f"voice/source ratio {c['ratio']} (spread {c['ratio_spread']}), dropped chunks {c['drop_rate']:.0%}; "
        f"D = {m['target_delay_s']} s; player: {c['static']}",
        f"  items {m['items']}, not played {m['not_played']}",
        f"  sentence-start delay vs true speech: p5 {d['p5']} s, p50 {d['p50']} s, p95 {d['p95']} s",
        f"  mid-sentence gaps > {MID_GAP_S} s: {m['mid_sentence_gaps_per_9min']} per 9 min, longest "
        f"{m['mid_sentence_gap_max_s']} s ({m['mid_sentence_gaps_after_their_slot']} came after their slot)",
        f"  sentence-end silences (speaker paused < {SPEAKER_PAUSE_S} s): > {LONG_SILENCE_S} s "
        f"{m['long_sentence_end_silences_per_9min']} per 9 min; p50 {b['p50']} s, p90 {b['p90']} s, "
        f"max {m['sentence_end_silence_max_s']} s",
        f"  early starts (> {EARLY_S} s before true speech + D): {m['early_starts_per_9min']} per 9 min, "
        f"most {m['early_start_max_s']} s",
        f"  delay growth {m['delay_growth_s_per_min']} s per minute of speech; after {AFTER_MINUTES} min "
        f"(sentences starting in minute {AFTER_MINUTES + 1}): p50 {a['p50']} s, p95 {a['p95']} s",
        "  delay p50 by minute: " + " ".join(f"{k}:{v}" for k, v in m["delay_p50_by_minute_s"].items()),
        f"  voice played at >= {FAST_RATE:.2f}x: {'-' if fast is None else f'{fast:.0%}'}, fastest {m['max_rate']}x",
        f"  the page's lag reports: {lag['count']}, behind_s max {lag['behind_max_s']}, queued_s max "
        f"{lag['queued_max_s']}, dropped max {lag['dropped_max']}",
    ])


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("trace_dir", nargs="?", default=str(DEFAULT_TRACES), help="folder of trace JSON files")
    parser.add_argument("--pattern", default="*.json", help="trace file pattern (default *.json)")
    parser.add_argument("--seeds", type=int, default=10, help="latency seeds per trace (default 10)")
    parser.add_argument("--ratio", type=float, default=0.83, help="voice length / source speech (default 0.83)")
    parser.add_argument("--ratio-spread", type=float, default=0.15, help="lognormal sigma of that ratio per clip")
    parser.add_argument("--drop-rate", type=float, default=0.0, help="share of chunks dropped untranslated")
    parser.add_argument("--chain-minutes", type=float, default=0.0,
                        help="play the traces back to back as one session of at least this many minutes")
    parser.add_argument("--static", default=str(DEFAULT_STATIC), help="folder with listener.js and audio-utils.js")
    parser.add_argument("--json", action="store_true", help="print the metrics as JSON")
    args = parser.parse_args(argv)
    metrics = run_benchmark(Path(args.trace_dir), pattern=args.pattern, seeds=args.seeds, ratio=args.ratio,
                            ratio_spread=args.ratio_spread, drop_rate=args.drop_rate,
                            chain_minutes=args.chain_minutes, static_dir=Path(args.static))
    print(json.dumps(metrics, indent=2) if args.json else format_report(metrics))
    return 0


if __name__ == "__main__":
    sys.exit(main())
