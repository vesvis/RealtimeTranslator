"""Translation prompt and payload: batch flags, and Python/JS parity (review round 6, B1 and F3).

- batch_flags(current, history, ends_sentence) -> (continues, unfinished): continues when the newest
  [PREVIOUS_SOURCE] item stopped mid-sentence; unfinished when the batch stops mid-sentence (the
  buffer's ends_sentence decides when given, else the sentence-end regex on the text).
- construct_payload puts both on the tag: [TARGET_BATCH continues=yes|no unfinished=yes|no].
- The real translate_text, run by _process_task, sends the task's flags; for a task merged with a
  carried chunk (a transient failure), they follow the merged text and the history without that chunk.
- static/js/personal-engine.js gives byte-identical output: buildSystemPrompt == build_system_prompt,
  constructPayload == construct_payload and batchFlags == batch_flags for the cases below, and
  translateSegment / PersonalTranslatorSession pass the item's endsSentence and history to the payload.

The JS checks run in Node and are skipped when Node isn't installed. No network or API keys.

Run: python tests/test_prompt_parity.py -v   (or python -m unittest discover -s tests)
"""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import subprocess
import sys
import unittest
from pathlib import Path
from typing import Any, Dict, List, Optional
from unittest import mock

TESTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TESTS_DIR.parent
for _p in (str(REPO_ROOT), str(TESTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import providers  # noqa: E402
import server  # noqa: E402
from _pinned_env import pin_server_settings  # noqa: E402

JS_ENGINE_PATH = REPO_ROOT / "static" / "js" / "personal-engine.js"

# ---------------------------------------------------------------------------------------------
# Cases (shared by the Python checks and the Node run)
# ---------------------------------------------------------------------------------------------

PROMPT_CASES: List[List[str]] = [
    ["Turkish", "English", ""],
    ["Turkish", "English", "Topic: Risale-i Nur lectures.\nKeep 'Üstad' as Ustad; \"Haşir\" stays Hashr.\n  "],
    ["English", "Turkish", "   \n\t "],
    ["Arabic", "German", "Formal register (Sie). Literal `${notATemplate}` and \\n and {braces} stay as typed."],
    ["Japanese", "Spanish", "Glosario:\r\n- 間 → pausa\r\n- 道 → camino"],
    ["Turkish", "English", "Terimler: " + "can sıkıntısı, " * 700],  # over MAX_CONTEXT_CHARS: cut at 8000
]

_HISTORY_7 = [f"Kaynak parça {i}{',' if i % 2 else '.'}" for i in range(1, 8)]
_TARGETS_6 = [f"Translated part {i}." for i in range(1, 7)]

PAYLOAD_CASES: List[Dict[str, Any]] = []
for _history, _current, _targets in (
    ([], "Merhaba dünya.", []),
    (["Önceki cümle bitti."], "Bu durum adaletli,", []),
    (_HISTORY_7, "münasip düşmüyor.", _TARGETS_6),  # only the last 5 sources and 4 translations go in
    ([], "hedef geçmiş tek başına", ["Only a translation so far."]),
    (["Dedi ki: \"Sabret.\""], "Satır\niçinde yeni satır ve sekme\tvar", ["He said: \"Be patient.\""]),
    (["كيف حالك؟"], "我很好。", ["How are you?"]),
):
    for _continues in (False, True):
        for _unfinished in (False, True):
            PAYLOAD_CASES.append({"history": _history, "current": _current, "target_history": _targets,
                                  "continues": _continues, "unfinished": _unfinished})

# [current, history, ends_sentence (None: judge the text), expected [continues, unfinished]]
FLAG_CASES: List[List[Any]] = [
    ["Bu bir cümle.", [], None, [False, False]],                       # finished, nothing before it
    ["Bu durum adaletli,", [], None, [False, True]],                    # cut after a comma
    ["Bu durum adaletli", ["Önceki cümle bitti."], None, [False, True]],  # cut mid-clause, no punctuation
    ["münasip düşmüyor.", ["Önceki cümle bitti.", "Bu durum adaletli,"], None, [True, False]],
    ["ve devam ediyor", ["Bu durum adaletli,"], None, [True, True]],    # a middle piece of a long sentence
    ["Yeni soru?", ["Bitti!"], None, [False, False]],
    ["Dedi ki: \"Sabret.\"", ["O zaman (bkz. 19. Mektup.)"], None, [False, False]],  # closing quote/paren
    ["Bitti...", ["Önceki parça bitti.  "], None, [False, False]],      # trailing space; an ellipsis ends
    ["这是一个句子。", ["كيف حالك؟"], None, [False, False]],             # CJK and Arabic terminators
    ["Cümle bitti.", ["Açık kalan kısım;"], None, [True, False]],
    ["", ["Açık kalan kısım"], None, [True, False]],                    # empty batch counts as finished
    ["Noktalama yok ama bitti", [], True, [False, False]],              # the buffer's verdict wins ...
    ["Nokta var ama kesildi.", [], False, [False, True]],               # ... both ways
    ["Bu bir cümle.", None, None, [False, False]],                      # no history at all
    ["Bu bir cümle.", [""], None, [False, False]],                      # an empty history item
]

# translateSegment / PersonalTranslatorSession wiring: [text, history, ends_sentence, target_history]
WIRING_CASES: List[List[Any]] = [
    ["  Bu durum adaletli,  ", ["Önceki cümle bitti."], None, []],
    ["münasip düşmüyor.", ["Önceki cümle bitti.", "Bu durum adaletli,"], True, ["This situation is fair,"]],
    ["Nokta var ama kesildi.", ["Açık kalan kısım"], False, []],
]


def _python_flags(current: str, history: Optional[list], ends_sentence: Optional[bool]) -> List[bool]:
    return list(server.batch_flags(current, history, ends_sentence))


def _python_payload(case: Dict[str, Any]) -> str:
    return server.construct_payload(
        case["history"], case["current"], case["target_history"],
        continues=case["continues"], unfinished=case["unfinished"],
    )


def _python_wired_payload(text: str, history: list, ends_sentence: Optional[bool], targets: list) -> str:
    current = text.strip()
    continues, unfinished = server.batch_flags(current, history, ends_sentence)
    return server.construct_payload(history, current, targets, continues=continues, unfinished=unfinished)


# ---------------------------------------------------------------------------------------------
# Python: flags, payload tag and prompt
# ---------------------------------------------------------------------------------------------


class BatchFlagsTest(unittest.TestCase):
    def test_flag_cases(self) -> None:
        for current, history, ends, expected in FLAG_CASES:
            with self.subTest(current=current, history=history, ends_sentence=ends):
                self.assertEqual(_python_flags(current, history, ends), expected)

    def test_buffer_flushes_agree_with_the_text_check(self) -> None:
        # The buffer sets ends_sentence with the same regex, so its verdict and the fallback agree.
        buf = server.TranslationBuffer()
        seen = []
        for text in ("Bu durum adaletli,", "münasip düşmüyor.", "Neden?", "ve devam ediyor", "Bitti."):
            buf.add_segment(text, 0)
            flushed = buf.flush_with_meta(force_all=True)
            self.assertEqual(flushed.content, text)
            flags = server.batch_flags(flushed.content, flushed.history, flushed.ends_sentence)
            self.assertEqual(flags, server.batch_flags(flushed.content, flushed.history, None), text)
            seen.append(flags)
        self.assertEqual(seen, [(False, True), (True, False), (False, False), (False, True), (True, False)])

    def test_payload_tag_carries_both_flags(self) -> None:
        tags = {
            (False, False): "[TARGET_BATCH continues=no unfinished=no]",
            (True, False): "[TARGET_BATCH continues=yes unfinished=no]",
            (False, True): "[TARGET_BATCH continues=no unfinished=yes]",
            (True, True): "[TARGET_BATCH continues=yes unfinished=yes]",
        }
        for (continues, unfinished), tag in tags.items():
            payload = server.construct_payload(["Önce."], "Şimdi", ["Before."],
                                               continues=continues, unfinished=unfinished)
            self.assertEqual(payload, "[PREVIOUS_SOURCE]\nÖnce.\n[/PREVIOUS_SOURCE]\n\n"
                                      "[PREVIOUS_TRANSLATION]\nBefore.\n[/PREVIOUS_TRANSLATION]\n\n"
                                      f"{tag}\nŞimdi\n[/TARGET_BATCH]")
        # Default (no flags given): a finished, non-continuing batch, still stated explicitly.
        self.assertEqual(server.construct_payload([], "Merhaba."),
                         "[TARGET_BATCH continues=no unfinished=no]\nMerhaba.\n[/TARGET_BATCH]")

    def test_prompt_explains_the_flags_and_keeps_rule_2(self) -> None:
        prompt = server.build_system_prompt("Turkish", "English")
        self.assertIn("When the batch is finished (unfinished=no), make every sentence complete", prompt)
        self.assertIn("unfinished=yes: translate ONLY what was said", prompt)
        self.assertIn("End with a comma, never a period", prompt)
        self.assertIn("continues=yes: carry on the open sentence", prompt)
        self.assertIn("starting in lowercase where English allows", prompt)
        self.assertIn("an unfinished=yes batch ends with a comma", prompt)
        self.assertNotIn("complete English sentences.", prompt, "rule 1 no longer demands it of every batch")
        self.assertIn(
            "2. Continue seamlessly from [PREVIOUS_TRANSLATION]. Never re-translate [PREVIOUS_SOURCE]; "
            "translate everything in [TARGET_BATCH] faithfully", prompt)
        self.assertNotIn("Maintain consistent terminology, pronouns, and rhetorical flow.", prompt)


class ProcessTaskFlagsTest(unittest.IsolatedAsyncioTestCase):
    """The real translate_text through _process_task, with a fake chat completion."""

    async def asyncSetUp(self) -> None:
        pin_server_settings(self, server)
        self.session = server.Session(id="654321")
        self.session.get_openai_client = lambda: object()
        self.processor = self.session.processor
        self.replies: List[str] = []
        self.payloads: List[str] = []
        self.system_prompts: List[str] = []

        async def fake_chat(client: Any, messages: list, **kwargs: Any) -> str:
            self.system_prompts.append(messages[0]["content"])
            self.payloads.append(messages[1]["content"])
            return self.replies.pop(0) if self.replies else "EN."

        patcher = mock.patch.object(providers, "chat_complete", fake_chat)
        patcher.start()
        self.addCleanup(patcher.stop)

    async def asyncTearDown(self) -> None:
        proc = self.processor
        tasks = [t for t in (proc._worker_task, proc._delivery_task) if t is not None]
        proc.stop()
        await asyncio.gather(*tasks, return_exceptions=True)

    def task(self, text: str, history: list, ends_sentence: bool) -> server.ProcessingTask:
        return server.ProcessingTask(text=text, session_id=self.session.id, speaker_id=0, history=list(history),
                                     source_span_s=2.0, ends_sentence=ends_sentence)

    async def test_task_ends_sentence_reaches_the_tag(self) -> None:
        await self.processor._process_task(self.task("Bu durum adaletli,", ["Önceki cümle bitti."], False))
        await self.processor._process_task(self.task("münasip düşmüyor.", ["Önceki cümle bitti.", "Bu durum adaletli,"], True))
        # The buffer's verdict is used as given, even where the text alone would say otherwise.
        await self.processor._process_task(self.task("Nokta var ama kesildi.", ["münasip düşmüyor."], False))
        tags = [p.split("\n[TARGET_BATCH", 1)[1].split("]", 1)[0] for p in self.payloads]
        self.assertEqual(tags, [" continues=no unfinished=yes", " continues=yes unfinished=no",
                                " continues=no unfinished=yes"])
        self.assertEqual(self.system_prompts[0], server.build_system_prompt("English", "Turkish", ""))

    async def test_merged_carry_task_flags_follow_the_merged_text_and_history(self) -> None:
        before, failed, nxt = "Önceki cümle bitti.", "Bu durum adaletli,", "münasip düşmüyor."
        self.replies = [""]  # the first translation fails transiently, so its chunk is carried
        await self.processor._process_task(self.task(failed, [before], False))
        self.assertIsNotNone(self.processor._carry)
        await self.processor._process_task(self.task(nxt, [before, failed], True))

        self.assertEqual(len(self.payloads), 2)
        self.assertEqual(self.payloads[0], server.construct_payload([before], failed, [], unfinished=True))
        # Merged: the carried chunk is translated in [TARGET_BATCH], not counted as an open sentence in
        # [PREVIOUS_SOURCE] (which would have said continues=yes), and the batch ends where `nxt` ends.
        self.assertEqual(self.payloads[1], server.construct_payload(
            [before], f"{failed} {nxt}", [], continues=False, unfinished=False))

    async def test_merged_carry_task_continuing_and_unfinished(self) -> None:
        before, failed, nxt = "Şunu söyleyeyim,", "bu durum adaletli,", "münasip düşmüyor ama"
        self.session.translation_context = [(before, "Let me say this,")]
        self.replies = [""]
        await self.processor._process_task(self.task(failed, [before], False))
        await self.processor._process_task(self.task(nxt, [before, failed], False))
        self.assertEqual(self.payloads[1], server.construct_payload(
            [before], f"{failed} {nxt}", ["Let me say this,"], continues=True, unfinished=True))


# ---------------------------------------------------------------------------------------------
# JS parity (Node)
# ---------------------------------------------------------------------------------------------

JS_HARNESS = r"""
import fs from 'node:fs';
import { pathToFileURL } from 'node:url';

const [enginePath] = process.argv.slice(1);
const input = JSON.parse(fs.readFileSync(0, 'utf8'));
const mod = await import(pathToFileURL(enginePath).href);
const { buildSystemPrompt, constructPayload, batchFlags, translateSegment, PersonalTranslatorSession } = mod;

function fakeFetch(captured, onCall = null) {
    return async (url, init) => {
        captured.push(JSON.parse(init.body).messages);
        onCall?.();
        return { ok: true, status: 200, json: async () => ({ choices: [{ message: { content: 'EN.' } }] }) };
    };
}

const out = {
    prompts: input.prompts.map(([s, t, u]) => buildSystemPrompt(s, t, u)),
    payloads: input.payloads.map((c) => constructPayload(
        c.history, c.current, c.target_history, { continues: c.continues, unfinished: c.unfinished })),
    flags: input.flags.map(([current, history, ends]) => {
        const f = batchFlags(current, history, ends);
        return [f.continues, f.unfinished];
    }),
    translate_segment: [],
    session: [],
};

for (const [text, history, ends, targets] of input.wiring) {
    const captured = [];
    await translateSegment({
        text, history, endsSentence: ends, targetHistory: targets,
        sourceLangName: 'Turkish', targetLangName: 'English',
        apiKey: 'sk-test-not-a-key', model: 'gpt-test', fetchImpl: fakeFetch(captured),
    });
    out.translate_segment.push(captured.map((m) => m[1].content));
}

for (const [text, history, ends] of input.wiring) {
    // The queue item from a buffer flush ({content, history, endsSentence}) through the session.
    const captured = [];
    let session = null;
    session = new PersonalTranslatorSession({
        keys: { openai: 'sk-test-not-a-key', deepgram: 'dg-test-not-a-key' },
        translationModel: 'gpt-test',
        fetchImpl: fakeFetch(captured, () => { session._running = false; }),  // stop before any voice
    });
    session._running = true;
    session._enqueue({ content: text.trim(), history, endsSentence: ends ?? undefined, sourceSpanSec: 2 });
    for (let i = 0; i < 400 && session._processing; i++) {
        await new Promise((r) => setTimeout(r, 5));
    }
    out.session.push(captured.map((m) => [m[0].content, m[1].content]));
}

process.stdout.write(JSON.stringify(out));
"""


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


@unittest.skipUnless(NODE, "Node.js not found; JS prompt/payload parity not run")
class JsParityTest(unittest.TestCase):
    js: Dict[str, Any] = {}

    @classmethod
    def setUpClass(cls) -> None:
        payload = json.dumps({"prompts": PROMPT_CASES, "payloads": PAYLOAD_CASES, "flags": [c[:3] for c in FLAG_CASES],
                              "wiring": WIRING_CASES}, ensure_ascii=False)
        proc = subprocess.run(
            [NODE, "--input-type=module", "-e", JS_HARNESS, str(JS_ENGINE_PATH)],
            input=payload, capture_output=True, text=True, encoding="utf-8", check=False, timeout=60,
        )
        if proc.returncode != 0:
            raise AssertionError(f"Node harness exited {proc.returncode}:\n{proc.stdout}\n{proc.stderr}")
        cls.js = json.loads(proc.stdout)

    def test_system_prompt_is_identical(self) -> None:
        self.assertEqual(len(self.js["prompts"]), len(PROMPT_CASES))
        for (source, target, user), js_prompt in zip(PROMPT_CASES, self.js["prompts"]):
            with self.subTest(source=source, target=target, user=user[:40]):
                self.assertEqual(js_prompt, server.build_system_prompt(source, target, user))

    def test_payload_is_identical(self) -> None:
        self.assertEqual(len(self.js["payloads"]), len(PAYLOAD_CASES))
        for case, js_payload in zip(PAYLOAD_CASES, self.js["payloads"]):
            with self.subTest(**{k: case[k] for k in ("current", "continues", "unfinished")}):
                self.assertEqual(js_payload, _python_payload(case))

    def test_batch_flags_are_identical(self) -> None:
        self.assertEqual(len(self.js["flags"]), len(FLAG_CASES))
        for (current, history, ends, expected), js_flags in zip(FLAG_CASES, self.js["flags"]):
            with self.subTest(current=current, history=history, ends_sentence=ends):
                self.assertEqual(js_flags, expected)

    def test_translate_segment_sends_the_flags(self) -> None:
        for (text, history, ends, targets), sent in zip(WIRING_CASES, self.js["translate_segment"]):
            with self.subTest(text=text):
                self.assertEqual(sent, [_python_wired_payload(text, history, ends, targets)])

    def test_session_passes_the_queue_items_ends_sentence(self) -> None:
        for (text, history, ends, _targets), sent in zip(WIRING_CASES, self.js["session"]):
            with self.subTest(text=text):
                expected_ends = True if ends is None else ends  # the session's queue defaults to true
                self.assertEqual(sent, [[server.build_system_prompt("Turkish", "English", ""),
                                         _python_wired_payload(text, history, expected_ends, [])]])


if __name__ == "__main__":
    unittest.main()
