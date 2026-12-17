import asyncio
import hashlib
import json
import random
import struct
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest

from studybench.train import data, dependence, episode, evidence, opsd, validate
from studybench.experiments import explanation_eval
from studybench import resume
from studybench.config import MODEL, PAID_MODEL
from studybench.tools import SCHEMAS


class ProtocolTests(unittest.TestCase):
    def test_checkpoint_cannot_grade_its_own_explanations(self):
        sampler = object()
        cfg = {"sampler_checkpoint": "saved-adapter"}
        for judge in (None, sampler):
            with self.assertRaisesRegex(ValueError, "separate base-model judge"):
                asyncio.run(explanation_eval.run(
                    "commerce", sampler, design=({}, {}, cfg), judge_sampler=judge,
                ))

    def test_partial_mutation_audit_ignores_only_unfinished_append(self):
        row = {"task": "one", "budget": 5, "sample": 0}
        first = validate.key(row)
        expected = {first, ("two", 5, 0)}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "episodes.jsonl"
            data = (json.dumps(row) + "\n").encode()
            path.write_bytes(data + b'{"task":')
            self.assertEqual(dependence.score_jobs(path, expected, True), [(first, row)])
            self.assertEqual(path.read_bytes(), data + b'{"task":')
            path.write_bytes(data)
            with self.assertRaisesRegex(ValueError, "Finish"):
                dependence.score_jobs(path, expected)
            path.write_bytes(data + data)
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                dependence.score_jobs(path, expected, True)

    def test_server_calibrated_chat_tokens(self):
        # These prompts matched the server's first 32 completion-token logprobs exactly.
        messages = [{"role": "system", "content": "You are a precise archivist. Reply with one short sentence."},
                    {"role": "user", "content": "What color is a ripe banana?"}]
        history = [{"role": "assistant", "content": "", "reasoning_content": "I should inspect the task.",
                    "tool_calls": [{"type": "function", "id": "c1",
                                    "function": {"name": "glob", "arguments": '{"pattern":"*.py"}'}}]},
                   {"role": "tool", "tool_call_id": "c1", "content": "2 files\nblue.py\ngold.py"},
                   {"role": "user", "content": "Answer in one word."}]
        for msgs, tools, fingerprint in (
            (messages, None, "da5ef142b1aef61fa8599b1cdaf481f153d995ef9b2d3cf29717756c6abf55d7"),
            (messages, SCHEMAS, "5abe2b0c9c057f6af39d2b5518ea67e34558b6976d74230bb2c85650db4bf47b"),
            (messages + history, None, "20b65dd0d71efe50b5f80db9530e852364043c2cd1abc8a511ce39d841fe29f4"),
            (messages + history, SCHEMAS, "7960f81a6e6a6c03e3e9d91e58b297a27db02546b7c1094e88f71e41ef284b84"),
        ):
            server, _ = episode.render.conversation(msgs, tools)
            legacy, _ = episode.render.conversation(msgs, tools, render_order="legacy")
            self.assertEqual(len(server), len(legacy))
            self.assertNotEqual(server, legacy)
            self.assertEqual(hashlib.sha256(struct.pack(f"<{len(server)}I", *server)).hexdigest(), fingerprint)
            if tools is None:
                self.assertEqual(resume.render_prompt(msgs)[0], server)

    def test_checkpoint_continuation(self):
        checkpoint = "tinker://example/sampler_weights/final"
        for free in (checkpoint, MODEL + ";" + checkpoint):
            self.assertEqual(resume.continuation_model(free), PAID_MODEL + ";" + checkpoint)
        self.assertEqual(resume.continuation_model(MODEL), PAID_MODEL)
        self.assertIsNone(resume.continuation_model(PAID_MODEL + ";" + checkpoint))

    def test_epoch_keeps_tail_and_never_wraps_a_batch(self):
        runner = opsd.Run.__new__(opsd.Run)
        runner.cfg = opsd.Config(codebase="commerce", run="unused", batch=3)
        runner.rng = random.Random(0)
        runner.order = list(range(7))
        runner.batches = 3
        for start in (1, 4):
            rows = [runner.batch_for_step(i) for i in range(start, start + 3)]
            self.assertEqual([len(b) for b, _ in rows], [3, 3, 1])
            self.assertEqual(sorted(t for b, _ in rows for t in b), list(range(7)))
            self.assertEqual(rows[-1][1], (start + 2) // 3)

    def test_voluntary_answer_with_tools_is_a_final_turn(self):
        runner = opsd.Run.__new__(opsd.Run)
        runner.cfg = opsd.Config(codebase="commerce", run="unused", supervision="final", budget=5)
        runner.flight, runner.done = {}, 0
        final = episode.Call([1, 2], [3, episode.render.ANSWER, 4], [-1.] * 3, False, True)
        ep = episode.Episode([{"role": "assistant", "content": "done"}], [final], answer="done")
        teacher = AsyncMock()
        teacher.compute_logprobs.return_value = [-1.] * 3
        task = data.Task("fixture", "commerce", "", "")
        with (patch.object(episode, "play", AsyncMock(return_value=ep)),
              patch.object(episode, "teacher_prompts", return_value=[[2, 3]]),
              patch.object(opsd.grade, "score", AsyncMock(return_value={"passed": 0.}))):
            row = asyncio.run(runner.episode(None, teacher, task, "test", False, 0))
        self.assertEqual(row["split"], 1)
        self.assertTrue(row["segments"][0]["active"])
        self.assertEqual(row["search_tokens"], 0)

    def test_clipped_and_empty_reads(self):
        observed = [{"role": "tool", "content": "./a b.py (lines 9-99 of 100)\n    9  hello\n   10  x\n... [truncated]"},
                    {"role": "tool", "content": "x.py (lines 1-4 of 4)\n... [truncated]"},
                    {"role": "tool", "content": "1 matching lines\nx.py:8:one"}]
        self.assertEqual(evidence.spans(observed), [("a b.py", 9, 10), ("x.py", 8, 8)])

    @pytest.mark.usefixtures("practice_questions")
    def test_grouped_split_has_no_overlapping_source(self):
        for name in ("openbot", "commerce"):
            train, challenge = data.grouped_split(data.tasks(name))
            self.assertTrue(train and challenge)
            reserved = [(d["path"], d["start"], d["end"]) for t in challenge for d in t.defs]
            self.assertFalse(any(t.watch or any(d["path"] == p and start <= d["end"] and d["start"] <= end
                                 for d in t.defs for p, start, end in reserved) for t in train))

    def test_only_teacher_extra_can_shrink(self):
        # Each character of the extra costs one token. The actual student transcript costs 8.
        call = episode.Call(list(range(8)), [1, 2, 3, 4], [0.] * 4, False, True)
        ep = episode.Episode([{"role": "system"}, {"role": "user"}, {"role": "assistant", "content": "done"}], [call])
        def fake_opening(name, question, budget, extra):
            return [{"role": "system", "content": extra}, {"role": "user", "content": question}]
        def fake_render(messages, tools, **kwargs):
            return list(range(8 + len(messages[0]["content"]))), None
        with patch.object(episode, "opening", fake_opening), patch.object(episode.render, "conversation", fake_render):
            self.assertEqual(len(episode.teacher_prompts(ep, "", "", 5, "123456", 15)[0]), 11)
            self.assertEqual(episode.teacher_prompts(ep, "", "", 5, "123456", 12)[0], call.prompt)

    def test_search_turn_mask_keeps_model_input(self):
        runner = opsd.Run.__new__(opsd.Run)
        runner.cfg = opsd.Config(codebase="commerce",run="unused")
        sg = {"s_ids": [9,8], "tokens": [7,6], "slp": [-1.,-1.], "kl": [-0.5,0.7]}
        all_turns = runner.datum(sg)
        final_only = runner.datum({**sg,"active":False})
        self.assertEqual(all_turns.model_input, final_only.model_input)
        self.assertEqual(final_only.loss_fn_inputs["advantages"].data, [0.,0.,0.])
        for actual, expected in zip(all_turns.loss_fn_inputs["advantages"].data, [0., 0.5, -0.7], strict=True):
            self.assertAlmostEqual(actual, expected)

    def test_mismatched_and_missing_grid_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(validate,"BASE",Path(tmp)):
            out=Path(tmp)/"test"/"commerce"
            out.mkdir(parents=True)
            (out/"config.json").write_text(json.dumps({"tasks":["t"],"samples":2,"budgets":[5],"window":100,"max_tokens":100}))
            (out/"episodes.jsonl").write_text(json.dumps({"task":"t","budget":5,"sample":0})+"\n")
            with self.assertRaisesRegex(ValueError,"Incomplete"):
                validate.compare("commerce",["test"])

    def test_witness_edits_replay_exactly(self):
        for a,b in (("abc","abb"),("a","abc"),("abc","a"),("class A: pass","class B: pass"),("","A")):
            p=dependence.patch(a,b)
            start=p["offset"]
            self.assertEqual(a[start:start+len(p["old"])],p["old"])
            self.assertEqual(a[:start]+p["new"]+a[start+len(p["old"]):],b)

    def test_resume_preserves_partial_append_and_separates_valid_last_row(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, "episodes.jsonl")
            path.write_bytes(b'{"a":1}\n{"b"')
            self.assertEqual(validate.resume_rows(path), [{"a": 1}])
            self.assertEqual(next(Path(tmp).glob("*.partial")).read_bytes(), b'{"b"')
            self.assertEqual(path.read_bytes(), b'{"a":1}\n')
            path.write_bytes(b'{"c":2}')
            self.assertEqual(validate.resume_rows(path), [{"c": 2}])
            self.assertTrue(path.read_bytes().endswith(b"\n"))


if __name__=="__main__":
    unittest.main()
