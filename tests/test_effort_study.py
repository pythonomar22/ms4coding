import asyncio
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from studybench.train import episode, render
from studybench.experiments import (
    cheatsheet_passages,
    effort_data,
    effort_pool,
    practice_memory,
    rehearsal_train,
    worked,
    worked_retention,
)
from studybench.train.validate import select_tasks


class EffortTests(unittest.TestCase):
    def test_rehearsal_arms_have_identical_targets_and_equal_segment_weights(self):
        target = [91, 92, render.ANSWER, 23, 24, *worked.END]
        row = {"student": [1, 2], "teacher": [1, 3, 4, 2], "target": target}
        sizes = []
        for arm in rehearsal_train.ARMS:
            datum = rehearsal_train.datum(row, arm)
            weights = datum.loss_fn_inputs["weights"].data
            tokens = datum.loss_fn_inputs["target_tokens"].data
            active = [(token, w) for token, w in zip(tokens, weights, strict=True) if w]
            self.assertEqual([t for t, _ in active], target)
            self.assertAlmostEqual(sum(w for _, w in active[:2]), 256, places=4)
            self.assertAlmostEqual(sum(w for _, w in active[2:]), 256, places=4)
            sizes.append(len(tokens))
        self.assertEqual(sizes[0], sizes[1])

    def test_passages_preserve_long_unicode_lines_within_the_visible_limit(self):
        text = "# Heading\n\n" + "blackberry 🍓 " * 520 + "\n" + "か" * 900
        parts = [r["stem"] for r in cheatsheet_passages.passages(text).values()]
        self.assertEqual("".join("".join(parts).split()), "".join(text.split()))
        self.assertTrue(all(cheatsheet_passages.token_count(p) <= 200 for p in parts))

    def test_interleaved_native_reply_keeps_only_visible_text_in_the_answer(self):
        tokenizer = render.TOKENIZER
        parser = render.prompt_tokens("fixture")[1]
        thinking = [worked.HEADER[0], tokenizer.encode_special("content_thinking")]
        first = tokenizer.encode_ordinary("first") + worked.END[:1]
        middle = thinking + tokenizer.encode_ordinary("private")
        last = (
            worked.END[:1]
            + worked.HEADER
            + tokenizer.encode_ordinary("last")
            + worked.END
        )
        complete = render.reply(parser, worked.HEADER + first + middle + last)
        self.assertEqual(complete["content"], "firstlast")
        self.assertEqual(complete["reasoning_content"], "private")
        cut = worked_retention.decoded_reply(
            parser, worked.HEADER, first + middle, True
        )
        self.assertEqual(cut["content"], "first")
        self.assertEqual(cut["reasoning_content"], "private")
        regular_cut = render.reply(parser, worked.HEADER + first + middle)
        self.assertEqual(regular_cut["content"], "first")
        self.assertEqual(regular_cut["reasoning_content"], "private")

    def test_memory_uses_only_visible_stems_and_breaks_ties_by_record(self):
        bank = {
            "b": {"stem": "schedule a routine"},
            "c": {"stem": "show an itinerary"},
            "a": {"stem": "schedule a routine"},
        }
        self.assertEqual(
            practice_memory.retrieve(bank, "routine\n\nitinerary"), ["a", "b"]
        )
        self.assertEqual(practice_memory.retrieve(bank, "itinerary")[0], "c")

    def test_deployment_effort_changes_only_the_tool_free_call(self):
        sampler = AsyncMock()
        sampler.sample.return_value.sequences = [
            SimpleNamespace(tokens=[1], logprobs=[-1], stop_reason="stop")
        ]
        answer = {"role": "assistant", "content": "done"}
        search = {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "c",
                    "type": "function",
                    "function": {"name": "glob", "arguments": '{"pattern":"*.py"}'},
                }
            ],
        }
        repo = AsyncMock()
        repo.call.return_value = "a.py"
        repo.schemas = episode.SCHEMAS
        for budget, replies, efforts in (
            (0, [answer], [500]),
            (1, [search, answer], [900, 500]),
            (5, [answer], [900]),
        ):
            with (
                patch.object(episode, "repo", return_value=repo),
                patch.object(
                    render, "conversation", wraps=render.conversation
                ) as calls,
                patch.object(render, "reply", side_effect=replies),
            ):
                ep = asyncio.run(
                    episode.play(
                        sampler,
                        "commerce",
                        "test",
                        budget,
                        100,
                        65536,
                        final_effort=500,
                    )
                )
            self.assertEqual(ep.answer, "done")
            self.assertEqual(
                [c.kwargs["effort"] for c in calls.call_args_list], efforts
            )

    def test_witnesses_follow_each_questions_original_pool(self):
        with tempfile.TemporaryDirectory() as tmp:
            for source, tasks in (("original", ("a", "unused")), ("extension", ("b",))):
                root = Path(tmp) / source
                root.mkdir()
                (root / "witnesses.jsonl").write_text(
                    "".join(json.dumps({"task": t}) + "\n" for t in tasks)
                )
            with patch.object(
                effort_pool.worked_pool,
                "source_dir",
                side_effect=lambda n, s: Path(tmp) / s,
            ):
                lookup = effort_pool.source_witnesses(
                    "repo", {"a": "original", "b": "extension"}
                )
                self.assertEqual(set(lookup), {"a", "b"})
                with self.assertRaises(ValueError):
                    effort_pool.source_witnesses("repo", {"a": "extension"})

    def test_first_trace_must_have_a_complete_verified_answer(self):
        good = {
            "calibrated": True,
            "passed": 1,
            "audit": {"status": "tracked", "flags": []},
            "ran": True,
            "truncated": False,
            "tool_reply": False,
            "empty": False,
        }
        self.assertTrue(effort_data.accepted(good, [5, *worked.END]))
        self.assertFalse(effort_data.accepted(good, [5]))
        for flag in ("truncated", "tool_reply", "empty"):
            self.assertFalse(
                effort_data.accepted({**good, flag: True}, [5, *worked.END])
            )

    def test_shared_views_are_not_counted_as_distinct_questions(self):
        records = [
            {"task": str(i), "budget": b, "lengths": {"500": 25, "900": 100}}
            for i in range(8)
            for b in (0, 5)
        ]
        self.assertFalse(effort_data.study_gate(records)["advance"])
        records.extend(
            {"task": str(i), "budget": 0, "lengths": {"500": 25, "900": 100}}
            for i in range(8, 12)
        )
        self.assertTrue(effort_data.study_gate(records)["advance"])

    def test_frozen_evaluation_subset_keeps_canonical_order(self):
        pool = [SimpleNamespace(id=k) for k in ("a", "b", "c")]
        self.assertEqual([t.id for t in select_tasks(pool, ["c", "a"])], ["a", "c"])
        for bad in ([], ["a", "a"], ["x"]):
            with self.assertRaises(ValueError):
                select_tasks(pool, bad)
