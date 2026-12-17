from studybench.train.study_steady import examples, fit


def row(answer="It returns 5.\n\n```python\nassert f() == 5\n```", thinking="The code that decides this: a.py (lines 1-9).",
        budget=0, extra=()):
    return {"budget": budget, "kept": True, "messages": [{"role": "system", "content": "s"}, {"role": "user", "content": "q"},
            *extra, {"role": "assistant", "reasoning_content": thinking, "content": answer}]}


def test_a_plain_row_is_studied_whole():
    r = row()
    assert fit(r) == "" and examples(r) == [(r["messages"], None)] and examples(row(budget=5))[0][1]


def test_what_is_not_studied():
    assert "five times" in fit(row(answer="\n".join(["assert plan.total == 10  # again"] * 5)))
    assert "budget" in fit(row(thinking="One call left, so I answer now."))
    assert "length" in fit(row(thinking="x" * 7000))
    assert "rules" in fit(row(answer="```python\nimport sys; sys.path.insert(0, '.')\n```"))
    call = {"role": "assistant", "content": "", "tool_calls": [{"id": "r", "function": {"name": "read_file", "arguments": "{}"}}]}
    failed = {"role": "tool", "tool_call_id": "r", "content": "Error: no such file"}
    assert "error" in fit(row(budget=5, extra=(call, failed))) and "more calls" in fit(row(budget=0, extra=(call,)))
    assert examples(row(thinking="x" * 7000)) == []
