from studybench.train import study_best
from studybench.train.study_best import chosen, examples


def row(qid, sample, score, budget=0, kept=True, thinking="The code that decides this: a.py (lines 1-9).", ran=False):
    return {"id": qid, "budget": budget, "sample": sample, "score": score, "kept": kept, "ran": ran, "why": "" if kept else "no answer",
            "messages": [{"role": "system", "content": "s"}, {"role": "user", "content": "q"},
                         {"role": "assistant", "reasoning_content": thinking, "content": f"answer {sample}"}]}


def test_the_first_ranked_answer_is_chosen_where_it_leads():
    rows = [row("q1", 0, 0.2), row("q1", 1, 0.8), row("q1", 2, 0.4),      # a clear first
            row("q2", 0, 0.5), row("q2", 1, 0.55), row("q2", 2, 0.5),     # all alike: nothing to choose
            row("q3", 0, 0.1), row("q3", 1, 0.9),                         # too few scored
            row("q4", 0, 0.9), row("q4", 1, 0.9), row("q4", 2, 0.2)]      # a tie at the top: no first
    got = chosen(rows)
    assert [(r["id"], r["sample"]) for r in got] == [("q1", 1)]
    assert examples(got[0]) == [(got[0]["messages"], None)]


def test_only_eligible_answers_count():
    rows = [row("q1", 0, 0.3), row("q1", 1, 0.4), row("q1", 2, 0.35),
            row("q1", 3, 0.95, kept=False),                                  # broke a practice rule: not eligible
            row("q1", 4, 0.9, thinking="One call left, so I answer now."),    # not fit to study
            row("q1", 5, None)]                                              # the judge gave no score
    assert chosen(rows) == []
    rows.append(row("q1", 6, 0.7))
    assert [(r["id"], r["sample"]) for r in chosen(rows)] == [("q1", 6)]


def test_budgets_are_ranked_apart():
    rows = [row("q1", k, s, budget=b) for b, scores in ((0, (0.2, 0.3, 0.7)), (5, (0.6, 0.6, 0.6))) for k, s in enumerate(scores)]  # noqa: E501
    assert [(r["budget"], r["sample"]) for r in chosen(rows)] == [(0, 2)]


def test_with_runs_only_an_answer_whose_program_ran_is_chosen():
    rows = [row("q1", 0, 0.9), row("q1", 1, 0.6, ran=True), row("q1", 2, 0.3),   # the best that ran, at the mean
            row("q2", 0, 0.9), row("q2", 1, 0.8), row("q2", 2, 0.2, ran=True),    # the one that ran is below the mean
            row("q3", 0, 0.5), row("q3", 1, 0.6), row("q3", 2, 0.7)]              # none ran
    assert [(r["id"], r["sample"]) for r in chosen(rows, runs=True)] == [("q1", 1)]
    assert [(r["id"], r["sample"]) for r in chosen(rows)] == [("q1", 0), ("q2", 0)]  # (q3's answers span 0.2)


def test_final_form_fits_by_the_last_turn_and_trains_only_it():
    def row(sample, score, ran, thinking="a long thinking " * 600, said="The answer.", error=False):
        return {"id": "q", "budget": 20, "sample": sample, "score": score, "kept": True, "ran": ran, "messages": [
            {"role": "system", "content": "s"}, {"role": "user", "content": "q"},
            {"role": "assistant", "content": "", "reasoning_content": "look", "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "c1", "content": "Error: no such file" if error else "x.py (lines 1-2 of 2)"},
            {"role": "user", "content": "Write your final answer now."},
            {"role": "assistant", "content": said, "reasoning_content": thinking}]}

    rows = [row(0, 0.9, True, error=True), row(1, 0.5, True), row(2, 1.0, False), row(3, 0.2, True)]
    assert study_best.chosen(rows, runs=True) == []  # the short forms' rules: a long thinking, a failed call
    picked = study_best.chosen(rows, runs=True, final=True)
    assert [r["sample"] for r in picked] == [0]  # the highest of those whose program ran, a failed search call or not
    (messages, tools), = study_best.examples(picked[0], final=True)
    assert tools is None and messages[2].get("given") is True and "given" not in messages[-1]
    assert "given" not in picked[0]["messages"][2]  # the row itself is left as it was
    tricky = [row(0, 0.9, True, said="import sys; sys.path.insert(0, 'x')"), row(1, 0.5, True), row(2, 0.4, True),
              row(3, 0.3, True)]
    assert [r["sample"] for r in study_best.chosen(tricky, runs=True, final=True)] == [1]  # the trick is not ranked
