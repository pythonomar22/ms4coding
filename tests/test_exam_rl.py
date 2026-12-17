import unittest

from studybench.train import exam_rl


class MarksTest(unittest.TestCase):
    def test_a_reply_is_marks_only_when_it_has_one_valid_mark_a_point(self):
        self.assertEqual(exam_rl.marks("Here: [1, 0.5, 0]", 3), [1.0, 0.5, 0.0])
        self.assertIsNone(exam_rl.marks("[1, 0.5]", 3))
        self.assertIsNone(exam_rl.marks("[1, 0.7, 0]", 3))
        self.assertIsNone(exam_rl.marks("no list here", 3))

    def test_reward_is_the_mark_less_the_price_of_the_tokens(self):
        self.assertAlmostEqual(exam_rl.reward(0.8, exam_rl.COST, 0.5), 0.3)  # price given
        self.assertIsNone(exam_rl.reward(None, 3000, 0.5))

    def test_chunks_cut_before_passing_the_token_limit(self):
        data = [("a", 300), ("b", 300), ("c", 500), ("d", 100)]
        self.assertEqual(exam_rl.chunks(data, 600), [["a", "b"], ["c", "d"]])
        self.assertEqual(exam_rl.chunks([("a", 900)], 600), [["a"]])


class Stage2(unittest.TestCase):
    """The stage as the staged plan runs it (2026-12-04): a ladder of exact rungs, a price per budget, the advantage
    on every token, a penalty for leaving the reference."""

    def test_reward(self):
        self.assertAlmostEqual(exam_rl.reward(0.5, 3450, 0.0, 0.6, 0.5), 0.8)       # mark + half the ladder, no price
        self.assertAlmostEqual(exam_rl.reward(0.5, 6900, 0.26), 0.5 - 0.52)         # twice the cost at the k5 price
        self.assertIsNone(exam_rl.reward(None, 3450, 0.0))

    def test_ladder_pays_no_program_that_only_runs(self):
        from studybench.train import reward
        runs_only = dict.fromkeys(reward.RUNGS, False) | {"program": True, "parses": True, "imports": True, "runs": True}
        self.assertAlmostEqual(reward.ladder(runs_only), 3 / 5)                    # as one that stops at its imports
        self.assertAlmostEqual(reward.ladder(runs_only | {"depends": True, "catches": True}), 1.0)

    def test_advantage_on_every_token(self):
        from types import SimpleNamespace as S
        calls = [S(prompt=[1, 2, 3], tokens=[4, 5], logprobs=[-0.1, -0.2]), S(prompt=[1, 2, 3, 4, 5, 6], tokens=[7, 8, 9],
                                                                            logprobs=[-0.3, -0.1, -0.2])]
        ep = S(calls=calls, output_tokens=5)
        weights = lambda data: [d.loss_fn_inputs["advantages"].tolist() for d, _ in data]  # noqa: E731
        plain = weights(exam_rl.datums(ep, 0.4, spread=False))
        self.assertEqual([[round(x, 6) for x in w] for w in plain], [[0, 0, 0.4, 0.4], [0, 0, 0, 0, 0, 0.4, 0.4, 0.4]])
        spread = weights(exam_rl.datums(ep, 0.4, spread=True))
        self.assertAlmostEqual(spread[0][-1], 0.4 * exam_rl.EPISODE_TOKENS / 5, places=4)   # the runs before 12-04
        held = weights(exam_rl.datums(ep, 0.4, spread=False, bonus=[[0.01, -0.02], [0.0, 0.0, 0.05]]))
        self.assertAlmostEqual(held[0][-1], 0.38, places=5)
        self.assertAlmostEqual(held[1][-1], 0.45, places=5)


def test_expertise_is_the_metrics_weight_of_the_cost():
    assert exam_rl.expertise(0.8, 2_400) == 0.8  # under the anchor a token costs nothing
    assert exam_rl.expertise(0.8, 6_000) == 0.4  # twice the anchor: half the weight
    assert exam_rl.expertise(None, 2_400) is None


def test_a_practice_question_in_the_exams_form(monkeypatch):
    monkeypatch.setattr(exam_rl.units, "lines_of", lambda name, path: [f"line {i}" for i in range(1, 40)])
    q = {"id": "a.py:1-9#1", "group": "a.py:1-9", "question": "What happens?", "points": ["It returns None.", "It logs."],
         "evidence": [{"path": "a.py", "start": 3, "end": 4}]}
    exam = exam_rl.as_exam("commerce", q)
    assert [c["weight"] for c in exam["rubric"]] == [50.0, 50.0] and exam["rubric"][1]["statement"] == "It logs."
    assert exam["evidence"][0]["excerpt"] == "line 3\nline 4" and exam["rubric"][0]["span_ids"] == ["s1"]
    from studybench import grade
    prompt = grade.prompt_of(exam_rl.CODEBASES["commerce"], exam, "an answer")
    assert "It returns None." in prompt and "[s1] a.py:3-4" in prompt and "an answer" in prompt
    claims = grade.parse('{"claims": [{"claim_id": "c1", "rationale": "r", "score": 1}, {"claim_id": "c2", "rationale": "r", "score": 0.5}]}', exam["rubric"])
    assert grade.scored(claims, exam["rubric"]) == 75.0
