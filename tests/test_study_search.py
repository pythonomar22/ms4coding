import json

from studybench.train.study_search import chosen, examples, gaining, moves_of, shown, sound, too_wide, unseen_paths


def read(path, lo, hi, i):
    return {"id": f"r{i}", "type": "function", "function": {"name": "read_file", "arguments": json.dumps(
        {"path": path, "start_line": lo, "end_line": hi})}}


MESSAGES = [{"role": "system", "content": "s"}, {"role": "user", "content": "q"},
            {"role": "assistant", "content": "", "reasoning_content": "first", "tool_calls": [read("a.py", 1, 50, 0)]},
            {"role": "tool", "tool_call_id": "r0", "content": "a.py (lines 1-50 of 90)\n..."},
            {"role": "assistant", "content": "", "reasoning_content": "then", "tool_calls": [read("b.py", 10, 60, 1)]},
            {"role": "tool", "tool_call_id": "r1", "content": "b.py (lines 10-60 of 80)\n..."},
            {"role": "assistant", "content": "an answer cut short", "reasoning_content": "long"}]
EVIDENCE = [{"path": "a.py", "start": 10, "end": 20}, {"path": "b.py", "start": 30, "end": 40},
            {"path": "c.py", "start": 1, "end": 9}]


def test_shown_counts_the_spans_the_reads_show_and_what_the_first_move_showed():
    whole, first, calls = shown(EVIDENCE, MESSAGES)
    assert round(whole, 3) == 0.667 and round(first, 3) == 0.333 and calls == 2


def test_the_search_phase_ends_with_its_last_tool_result_and_the_first_move_is_context():
    got = moves_of(MESSAGES)
    assert len(got) == 6 and got[2]["given"] is True and "given" not in got[4] and "given" not in MESSAGES[2]
    (messages, tools), = examples({"messages": got})
    assert messages[-1]["reasoning_content"] == "then" and tools


def test_a_try_is_studied_as_far_as_its_last_sound_move():
    phase = moves_of(MESSAGES)
    assert sound(phase, 5) == phase and len(sound(phase, 1)) == 4                      # a call past the budget
    spoke = [dict(m) for m in phase]; spoke[4]["reasoning_content"] = "One call left, so read b.py"
    assert len(sound(spoke, 5)) == 4                                                    # talk of the budget
    failed = [dict(m) for m in phase]; failed[5]["content"] = "Error: no such file"
    assert len(sound(failed, 5)) == 4


def test_chosen_keeps_a_try_that_beats_the_mean_and_adds_to_its_first_move():
    tries = [{"shown": 0.667}, {"shown": 0.333}, {"shown": 0.333}, {"shown": 0.333}]
    assert chosen(EVIDENCE, tries, moves_of(MESSAGES), 5)[1] == ""
    assert chosen(EVIDENCE, tries, moves_of(MESSAGES), 1)[1]                       # the follow-up is past the budget
    assert "added nothing" in chosen(EVIDENCE, [{"shown": 0.1}] * 4, moves_of(MESSAGES), 1)[1]
    assert "no try" in chosen(EVIDENCE, [{"shown": 0.667}] * 4, moves_of(MESSAGES), 5)[1]


def test_the_reward_counts_what_a_read_returned_and_a_try_ends_with_its_last_gaining_move():
    cut = [dict(m) for m in moves_of(MESSAGES)]; cut[5]["content"] = "b.py (lines 10-25 of 80)\n... [cut at the size limit]"
    assert round(shown(EVIDENCE, cut)[0], 3) == 0.333                 # b.py 30-40 was asked for and not returned
    assert len(gaining(EVIDENCE, cut)) == 4 and len(gaining(EVIDENCE, moves_of(MESSAGES))) == 6


def test_a_move_that_asks_too_wide_or_names_a_made_up_path_ends_what_is_studied():
    assert too_wide({"tool_calls": [read("a.py", 1, 308, 0)]}) and not too_wide({"tool_calls": [read("a.py", 1, 200, 0)]})
    phase = moves_of(MESSAGES)
    assert unseen_paths("see shop/common/x.py and a/b.py", phase[:4], {"a/b.py"}) == ["shop/common/x.py"]
    made_up = [dict(m) for m in phase]; made_up[4]["reasoning_content"] = "The helper is in shop/common/x.py"
    assert len(sound(made_up, 5, {"a.py", "b.py"})) == 4 and len(sound(phase, 5, {"a.py", "b.py"})) == 6
