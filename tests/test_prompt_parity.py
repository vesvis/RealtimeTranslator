"""Translation prompt and payload: batch flags, and Python/JS parity (review round 6, B1 and F3).

- batch_flags(current, history, ends_sentence, continues) -> (continues, unfinished): continues is the
  translation lane's verdict when given, else whether the newest [PREVIOUS_SOURCE] item stopped
  mid-sentence; unfinished when the batch stops mid-sentence (the buffer's ends_sentence decides when
  given, else the sentence-end regex on the text).
- construct_payload puts both on the tag: [TARGET_BATCH continues=yes|no unfinished=yes|no].
- The real translate_text, run by _process_task, sends the task's flags with the lane's context: the
  chunks it translated as [PREVIOUS_SOURCE], and continues only when the last of them left this
  speaker's sentence open. A task merged with a carried chunk (a transient failure) follows the merged
  text; an empty reply (fillers only) and a dropped chunk are not context.
- static/js/personal-engine.js gives byte-identical output: buildSystemPrompt == build_system_prompt,
  constructPayload == construct_payload and batchFlags == batch_flags for the cases below,
  translateSegment passes endsSentence, continues and history to the payload, and PersonalTranslatorSession
  sends the same requests as the server's lane for the same sequence of chunks and replies.

The JS checks run in Node and are skipped when Node isn't installed. No network or API keys.

Run: python tests/test_prompt_parity.py -v   (or python -m unittest discover -s tests)
"""

from __future__ import annotations

import asyncio
import json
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
from _bounded import BoundedAsyncTestCase  # noqa: E402
from _node import NODE, needs_node  # noqa: E402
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

# [current, history, ends_sentence (None: judge the text), continues (None: judge the history),
#  expected [continues, unfinished]]
FLAG_CASES: List[List[Any]] = [
    ["Bu bir cümle.", [], None, None, [False, False]],                       # finished, nothing before it
    ["Bu durum adaletli,", [], None, None, [False, True]],                    # cut after a comma
    ["Bu durum adaletli", ["Önceki cümle bitti."], None, None, [False, True]],  # cut mid-clause, no punctuation
    ["münasip düşmüyor.", ["Önceki cümle bitti.", "Bu durum adaletli,"], None, None, [True, False]],
    ["ve devam ediyor", ["Bu durum adaletli,"], None, None, [True, True]],    # a middle piece of a long sentence
    ["Yeni soru?", ["Bitti!"], None, None, [False, False]],
    ["Dedi ki: \"Sabret.\"", ["O zaman (bkz. 19. Mektup.)"], None, None, [False, False]],  # closing quote/paren
    ["Bitti...", ["Önceki parça bitti.  "], None, None, [False, False]],      # trailing space; an ellipsis ends
    ["这是一个句子。", ["كيف حالك؟"], None, None, [False, False]],             # CJK and Arabic terminators
    ["Cümle bitti.", ["Açık kalan kısım;"], None, None, [True, False]],
    ["", ["Açık kalan kısım"], None, None, [True, False]],                    # empty batch counts as finished
    ["Noktalama yok ama bitti", [], True, None, [False, False]],              # the buffer's verdict wins ...
    ["Nokta var ama kesildi.", [], False, None, [False, True]],               # ... both ways
    ["Bu bir cümle.", None, None, None, [False, False]],                      # no history at all
    ["Bu bir cümle.", [""], None, None, [False, False]],                      # an empty history item
    ["münasip düşmüyor.", ["Bu durum adaletli,"], None, False, [False, False]],  # the lane's verdict wins ...
    ["ve devam ediyor", ["Bitti."], False, True, [True, True]],               # ... both ways
    ["ve devam ediyor", [], None, True, [True, True]],
]

# translateSegment wiring: [text, history, ends_sentence, target_history, continues]
WIRING_CASES: List[List[Any]] = [
    ["  Bu durum adaletli,  ", ["Önceki cümle bitti."], None, [], None],
    ["münasip düşmüyor.", ["Önceki cümle bitti.", "Bu durum adaletli,"], True, ["This situation is fair,"], None],
    ["Nokta var ama kesildi.", ["Açık kalan kısım"], False, [], None],
    ["münasip düşmüyor.", ["Bu durum adaletli,"], True, ["This situation is fair,"], False],
    ["ve devam ediyor", ["Bitti."], False, ["It is over."], True],
]

# The server's lane and PersonalTranslatorSession, chunk by chunk: [text, speaker, ends_sentence, reply]
# with reply "ok" (the fakes answer "EN: <text>"), "empty" (no text), "comma" (only ",", which is nothing to say
# too) or "fail" (401: the chunk is lost on both sides). Lone fillers ("Ee.") send no request. "continues"
# lists the flag each request must carry.
SEQUENCE_CASES: List[Dict[str, Any]] = [
    {"name": "fillers and an empty reply leave the open sentence open",
     "steps": [["Bu durum adaletli,", 0, False, "ok"], ["Ee.", 0, True, "ok"],
               ["Eee, şey, yani…", 0, False, "empty"], ["Iıı... şey... ee", 0, False, "comma"],
               ["münasip düşmüyor.", 0, True, "ok"], ["Yeni bir cümle", 0, False, "ok"],
               ["devam ediyor.", 0, True, "ok"]],
     "continues": [False, True, True, True, False, True]},
    {"name": "a lost chunk and a speaker change end the open sentence",
     "steps": [["Şunu söyleyeyim,", 0, False, "ok"], ["bu durum", 0, False, "fail"],
               ["adaletli değil.", 0, True, "ok"], ["Ve şimdi asıl önemli olan", 0, False, "ok"],
               ["Hocam bir sorum var,", 1, False, "ok"], ["sorabilir miyim?", 1, True, "ok"],
               ["Buyurun,", 0, False, "ok"], ["devam edelim.", 0, True, "ok"]],
     "continues": [False, True, False, False, False, True, False, True]},
    {"name": "the context holds the last translated chunks",
     "steps": [[f"Parça {i}{',' if i % 2 else '.'}", 0, i % 2 == 0, "ok"] for i in range(1, 9)],
     "continues": [False, True, False, True, False, True, False, True]},
]


class _Unauthorized(Exception):
    """A 401 from the chat call, as the SDK raises it (the lane drops the chunk as a fatal failure)."""

    status_code = 401


def _python_flags(current: str, history: Optional[list], ends_sentence: Optional[bool],
                  continues: Optional[bool]) -> List[bool]:
    return list(server.batch_flags(current, history, ends_sentence, continues))


def _python_payload(case: Dict[str, Any]) -> str:
    return server.construct_payload(
        case["history"], case["current"], case["target_history"],
        continues=case["continues"], unfinished=case["unfinished"],
    )


def _python_wired_payload(text: str, history: list, ends_sentence: Optional[bool], targets: list,
                          continues: Optional[bool] = None) -> str:
    current = text.strip()
    continues, unfinished = server.batch_flags(current, history, ends_sentence, continues)
    return server.construct_payload(history, current, targets, continues=continues, unfinished=unfinished)


def _target_text(payload: str) -> str:
    return payload.split("\n")[-2]  # the line before [/TARGET_BATCH]


def _tag_continues(payload: str) -> bool:
    return "[TARGET_BATCH continues=yes" in payload


async def _python_sequence(steps: List[List[Any]]) -> List[str]:
    """The user payloads the server's lane sends for `steps` (see SEQUENCE_CASES)."""
    replies = {text: reply for text, _speaker, _ends, reply in steps}
    payloads: List[str] = []

    async def fake_chat(client: Any, messages: list, **kwargs: Any) -> str:
        payloads.append(messages[1]["content"])
        text = _target_text(messages[1]["content"])
        if replies[text] == "fail":
            raise _Unauthorized("401")
        return {"empty": "", "comma": ","}.get(replies[text], f"EN: {text}")

    session = server.Session(id="654322")
    session.config = {"source_lang_name": "Turkish", "target_lang_name": "English"}
    session.get_openai_client = lambda: object()
    proc = session.processor
    try:
        with mock.patch.object(providers, "chat_complete", fake_chat), \
                mock.patch.object(server.logger, "disabled", True):
            for text, speaker, ends, _reply in steps:
                await proc._process_task(server.ProcessingTask(
                    text=text, session_id=session.id, speaker_id=speaker, ends_sentence=ends, source_span_s=2.0))
    finally:
        tasks = [t for t in (proc._worker_task, proc._delivery_task) if t is not None]
        proc.stop()
        await asyncio.gather(*tasks, return_exceptions=True)
    return payloads


# ---------------------------------------------------------------------------------------------
# Python: flags, payload tag and prompt
# ---------------------------------------------------------------------------------------------


class BatchFlagsTest(unittest.TestCase):
    def test_flag_cases(self) -> None:
        for current, history, ends, continues, expected in FLAG_CASES:
            with self.subTest(current=current, history=history, ends_sentence=ends, continues=continues):
                self.assertEqual(_python_flags(current, history, ends, continues), expected)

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
        # T7 (a): only the batch's last sentence is open; the ones before it are complete.
        self.assertIn("unfinished=yes: only the batch's last sentence is unfinished; every earlier sentence in "
                      "the batch is complete. Of that last sentence, translate ONLY what was said", prompt)
        self.assertIn("End with a comma, never a period", prompt)
        self.assertIn("continues=yes: carry on the open sentence", prompt)
        self.assertIn("starting in lowercase where English allows", prompt)
        self.assertIn("an unfinished=yes batch ends with a comma", prompt)
        self.assertNotIn("complete English sentences.", prompt, "rule 1 no longer demands it of every batch")
        self.assertIn(
            "2. Continue seamlessly from [PREVIOUS_TRANSLATION]. Never re-translate [PREVIOUS_SOURCE]; "
            "translate everything in [TARGET_BATCH] faithfully", prompt)
        self.assertNotIn("Maintain consistent terminology, pronouns, and rhetorical flow.", prompt)
        self.assertTrue(prompt.endswith(
            "- If [TARGET_BATCH] holds only fillers or false starts, output nothing (an empty reply).\n"))

    def test_the_hosts_style_guidance_never_overrides_rules_1_to_5(self) -> None:
        # T7 (b): said where the host's own instructions go in; without them the defaults need no such line.
        prompt = server.build_system_prompt("Turkish", "English", "Style: always end with a period.")
        self.assertIn("**DOMAIN, STYLE & TERMINOLOGY GUIDANCE (prioritize these over generic defaults, never over "
                      "rules 1-5 above):**\nStyle: always end with a period.\n\n", prompt)
        self.assertLess(prompt.index("5. Batches are cut by time"), prompt.index("never over rules 1-5 above"))
        default = server.build_system_prompt("Turkish", "English", "")
        self.assertIn(f"**STYLE & APPROACH:**\n{server.DEFAULT_STYLE_INSTRUCTIONS}\n\n", default)


class ProcessTaskFlagsTest(BoundedAsyncTestCase):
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
            reply = self.replies.pop(0) if self.replies else "EN."
            if isinstance(reply, BaseException):
                raise reply
            return reply

        patcher = mock.patch.object(providers, "chat_complete", fake_chat)
        patcher.start()
        self.addCleanup(patcher.stop)

    async def asyncTearDown(self) -> None:
        proc = self.processor
        tasks = [t for t in (proc._worker_task, proc._delivery_task) if t is not None]
        proc.stop()
        await asyncio.gather(*tasks, return_exceptions=True)

    def task(self, text: str, ends_sentence: bool) -> server.ProcessingTask:
        return server.ProcessingTask(text=text, session_id=self.session.id, speaker_id=0,
                                     source_span_s=2.0, ends_sentence=ends_sentence)

    async def test_task_ends_sentence_reaches_the_tag(self) -> None:
        await self.processor._process_task(self.task("Bu durum adaletli,", False))
        await self.processor._process_task(self.task("münasip düşmüyor.", True))
        # The buffer's verdict is used as given, even where the text alone would say otherwise.
        await self.processor._process_task(self.task("Nokta var ama kesildi.", False))
        tags = [p.split("[TARGET_BATCH", 1)[1].split("]", 1)[0] for p in self.payloads]
        self.assertEqual(tags, [" continues=no unfinished=yes", " continues=yes unfinished=no",
                                " continues=no unfinished=yes"])
        self.assertEqual(self.system_prompts[0], server.build_system_prompt("English", "Turkish", ""))

    async def test_merged_carry_task_flags_follow_the_merged_text_and_history(self) -> None:
        before, failed, nxt = "Önceki cümle bitti.", "Bu durum adaletli,", "münasip düşmüyor."
        self.replies = ["Before.", asyncio.TimeoutError()]  # `failed` fails transiently, so it is carried
        await self.processor._process_task(self.task(before, True))
        await self.processor._process_task(self.task(failed, False))
        self.assertIsNotNone(self.processor._carry)
        await self.processor._process_task(self.task(nxt, True))

        self.assertEqual(len(self.payloads), 3)
        self.assertEqual(self.payloads[1], server.construct_payload([before], failed, ["Before."], unfinished=True))
        # Merged: the carried chunk is translated in [TARGET_BATCH], not counted as an open sentence in
        # [PREVIOUS_SOURCE] (which would have said continues=yes), and the batch ends where `nxt` ends.
        self.assertEqual(self.payloads[2], server.construct_payload(
            [before], f"{failed} {nxt}", ["Before."], continues=False, unfinished=False))

    async def test_merged_carry_task_continuing_and_unfinished(self) -> None:
        before, failed, nxt = "Şunu söyleyeyim,", "bu durum adaletli,", "münasip düşmüyor ama"
        self.replies = ["Let me say this,", asyncio.TimeoutError()]
        await self.processor._process_task(self.task(before, False))
        await self.processor._process_task(self.task(failed, False))
        await self.processor._process_task(self.task(nxt, False))
        self.assertEqual(self.payloads[2], server.construct_payload(
            [before], f"{failed} {nxt}", ["Let me say this,"], continues=True, unfinished=True))

    async def test_empty_reply_is_nothing_to_say(self) -> None:
        before, fillers, after = "Bu durum adaletli,", "Eee, şey, yani…", "münasip düşmüyor."
        self.replies = ["This situation is fair,", "", "EN."]
        notices: List[str] = []
        self.processor._notify_warning = lambda message: asyncio.sleep(0, notices.append(message))
        for text, ends in ((before, False), (fillers, False), (after, True)):
            await self.processor._process_task(self.task(text, ends))

        self.assertEqual(notices, [], "an empty answer is not a failure")
        self.assertIsNone(self.processor._carry, "nor carried")
        self.assertEqual([src for src, _ in self.session.translation_context], [before, after])
        self.assertEqual(self.payloads[2], server.construct_payload(
            [before], after, ["This situation is fair,"], continues=True, unfinished=False))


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
    flags: input.flags.map(([current, history, ends, cont]) => {
        const f = batchFlags(current, history, ends, cont);
        return [f.continues, f.unfinished];
    }),
    translate_segment: [],
    session: [],
    sequences: [],
};

for (const [text, history, ends, targets, cont] of input.wiring) {
    const captured = [];
    await translateSegment({
        text, history, endsSentence: ends, continues: cont, targetHistory: targets,
        sourceLangName: 'Turkish', targetLangName: 'English',
        apiKey: 'sk-test-not-a-key', model: 'gpt-test', fetchImpl: fakeFetch(captured),
    });
    out.translate_segment.push(captured.map((m) => m[1].content));
}

for (const steps of input.sequences) {
    // The same chunks and replies as the Python lane (see SEQUENCE_CASES), muted so no voice is made.
    const replies = new Map(steps.map(([text, , , reply]) => [text, reply]));
    const sent = [];
    const fetchImpl = async (url, init) => {
        const content = JSON.parse(init.body).messages[1].content;
        sent.push(content);
        const lines = content.split('\n');
        const text = lines[lines.length - 2];
        if (replies.get(text) === 'fail') {
            return { ok: false, status: 401, text: async () => '{"error": {"message": "bad key"}}' };
        }
        const reply = { empty: '', comma: ',' }[replies.get(text)] ?? `EN: ${text}`;
        return { ok: true, status: 200, json: async () => ({ choices: [{ message: { content: reply } }] }) };
    };
    const session = new PersonalTranslatorSession({
        keys: { openai: 'sk-test-not-a-key', deepgram: 'dg-test-not-a-key' },
        translationModel: 'gpt-test', muted: true, fetchImpl,
    });
    session._running = true;
    for (const [text, speaker, ends] of steps) {
        // The buffer's flush history rides along on the item; the session must not send it.
        session._enqueue({ content: text, speakerId: speaker, history: ['buffer history'], endsSentence: ends,
            sourceSpanSec: 2 });
    }
    for (let i = 0; i < 400 && (session._processing || session._delivering); i++) {
        await new Promise((r) => setTimeout(r, 5));
    }
    session._running = false;
    out.sequences.push(sent);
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


@needs_node("JS prompt/payload parity")
class JsParityTest(unittest.TestCase):
    js: Dict[str, Any] = {}

    @classmethod
    def setUpClass(cls) -> None:
        payload = json.dumps({"prompts": PROMPT_CASES, "payloads": PAYLOAD_CASES, "flags": [c[:4] for c in FLAG_CASES],
                              "wiring": WIRING_CASES, "sequences": [c["steps"] for c in SEQUENCE_CASES]},
                             ensure_ascii=False)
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
        for (current, history, ends, continues, expected), js_flags in zip(FLAG_CASES, self.js["flags"]):
            with self.subTest(current=current, history=history, ends_sentence=ends, continues=continues):
                self.assertEqual(js_flags, expected)

    def test_translate_segment_sends_the_flags(self) -> None:
        for (text, history, ends, targets, continues), sent in zip(WIRING_CASES, self.js["translate_segment"]):
            with self.subTest(text=text):
                self.assertEqual(sent, [_python_wired_payload(text, history, ends, targets, continues)])

    def test_session_passes_the_queue_items_ends_sentence_but_not_its_history(self) -> None:
        # The first request of a session: nothing translated yet, so no context and no continues,
        # whatever the buffer's flush history said.
        for (text, _history, ends, _targets, _continues), sent in zip(WIRING_CASES, self.js["session"]):
            with self.subTest(text=text):
                expected_ends = True if ends is None else ends  # the session's queue defaults to true
                self.assertEqual(sent, [[server.build_system_prompt("Turkish", "English", ""),
                                         _python_wired_payload(text, [], expected_ends, [], False)]])

    def test_session_sends_what_the_servers_lane_sends(self) -> None:
        self.assertEqual(len(self.js["sequences"]), len(SEQUENCE_CASES))
        for case, js_sent in zip(SEQUENCE_CASES, self.js["sequences"]):
            with self.subTest(case=case["name"]):
                py_sent = asyncio.run(_python_sequence(case["steps"]))
                self.assertEqual([_tag_continues(p) for p in py_sent], case["continues"])
                self.assertEqual(js_sent, py_sent)
                self.assertNotIn("buffer history", "".join(js_sent))


if __name__ == "__main__":
    unittest.main()
