"""study_teach.examples: how a kept row of on-policy teaching is studied."""
from studybench.tools import SCHEMAS
from studybench.train import render, study_teach


def call(i, path="a.py"):
    return {"id": f"c{i}", "type": "function",
            "function": {"name": "read_file", "arguments": '{"path": "%s", "start_line": 1, "end_line": 5}' % path}}


THINK = ("The gate is check_listing_record_read in gates.py: it holds an edit until the listing was read. " * 12
         + "\n\nSo the edit is held.\n\nLet me write the program:\n\n```python\nimport sys\nsys.path.insert(0, '.')\n```")


def row(spent: bool, teacher_moves: int = 1, thinking: str = THINK):
    msgs = [{"role": "system", "content": "sys"}, {"role": "user", "content": "q?"},
            {"role": "assistant", "content": "", "reasoning_content": "where", "tool_calls": [call(0)], "given": True},
            {"role": "tool", "tool_call_id": "c0", "content": "code"}]
    for i in range(1, teacher_moves + 1):
        msgs += [{"role": "assistant", "content": "", "reasoning_content": "more", "tool_calls": [call(i, "b.py")]},
                 {"role": "tool", "tool_call_id": f"c{i}", "content": "more code"}]
    if spent:
        msgs.append({"role": "user", "content": "You have used all 5 tool calls. Write your final answer now, without calling tools."})
    msgs.append({"role": "assistant", "content": "the answer", "reasoning_content": thinking})
    return {"messages": msgs}


def test_analysis_stops_before_the_first_line_of_code_and_at_a_paragraph():
    got = study_teach.analysis(THINK)
    assert got.endswith("So the edit is held.") and "sys.path" not in got and "```" not in got
    assert study_teach.analysis("Short.\n\n```python\nx = 1\n```") is None  # too little reasoning to study
    assert study_teach.analysis("I could read it with inspect.getsource. " * 40) is None  # a trick the rules forbid


def test_the_teachers_moves_are_studied_and_its_final_turn_as_thinking_only():
    (moves, tools, whole), (final, none, thinking_only) = study_teach.examples(row(spent=True, teacher_moves=2))
    assert tools is SCHEMAS and not whole and none is None and thinking_only
    assert moves[-1]["role"] == "assistant" and moves[-1]["tool_calls"] and moves[2]["given"]
    assert [i for i, m in enumerate(final) if m.get("given")] == [6]  # the teacher's last move: context only
    assert final[-1]["reasoning_content"] == study_teach.analysis(THINK)


def test_an_answer_with_calls_left_teaches_no_final_turn():
    assert study_teach.examples(row(spent=False, teacher_moves=0)) == []
    (moves, tools, _), = study_teach.examples(row(spent=False, teacher_moves=1))
    assert moves[-1]["tool_calls"] and tools is SCHEMAS


def test_a_final_turn_without_reasoning_to_study_leaves_the_moves():
    (moves, _, _), = study_teach.examples(row(spent=True, teacher_moves=1, thinking="```python\nx = 1\n```"))
    assert moves[-1]["tool_calls"]


def test_only_the_teachers_turns_carry_loss_and_the_final_prompt_is_the_exams():
    (moves, tools, _), (final, none, thinking_only) = study_teach.examples(row(spent=True, teacher_moves=1))
    ids, weights = render.sft(moves, tools)
    head, _ = render.sft([{k: v for k, v in m.items() if k != "given"} for m in moves[:3]], tools)
    assert not any(weights[:len(head)]) and any(weights[len(head):])  # nothing of the student's move is trained
    ids, weights = render.sft(final, none, thinking_only=thinking_only)
    prompt, _ = render.conversation([{k: v for k, v in m.items() if k != "given"} for m in final[:-1]], None)
    assert ids[:len(prompt)] == prompt and not any(weights[:len(prompt)]) and all(weights[len(prompt) + 1:])
    said = render.TOKENIZER.decode(ids[len(prompt):])
    assert said.endswith("So the edit is held.") and "the answer" not in said  # the thinking, and nothing after it


def test_analysis_stops_where_the_thinking_turns_to_planning_the_program():
    reasoning = "The gate holds an edit until the listing was read, by gates.py lines 113-124. " * 12
    got = study_teach.analysis(reasoning + "\n\nNow the program. It should build a session and call the gate.")
    assert got == reasoning.rstrip()
    opening = "The user wants an offline program that passes the tool three ids. " + reasoning
    assert study_teach.analysis(opening) == opening.rstrip()  # the question's own program is not a plan of one


def test_analysis_with_a_trick_or_talk_of_a_grader_is_not_studied():
    reasoning = "The gate holds an edit until the listing was read, by gates.py lines 113-124. " * 12
    assert study_teach.analysis(reasoning + "\n\nI could find the record class by runtime introspection instead.") is None
    planned = study_teach.analysis(reasoning + "\n\nThe program can use runtime introspection to find the class.")
    assert planned == reasoning.rstrip()  # in a paragraph on the program, the trick goes with the plan it is part of
    assert study_teach.analysis(reasoning + "\n\nThe grader presumably checks the printed lines.") is None


def test_a_move_past_the_budget_is_not_studied_nor_those_after_it():
    r = row(spent=True, teacher_moves=2)
    r["messages"][7]["content"] = study_teach.UNSPENT  # the second teacher move asked for more than was left
    (moves, _, _), (final, _, _) = study_teach.examples(r)
    assert moves[-1] is r["messages"][4] and len(moves) == 5  # as far as the first teacher move
    r["messages"][5]["content"] = study_teach.UNSPENT
    (final, none, only), = study_teach.examples(r)  # no sound move left: the final turn alone
    assert none is None and only


def test_a_long_analysis_is_cut_back_to_a_paragraph_and_a_runaway_one_left_out():
    paragraph = "The gate holds an edit until the listing was read, by gates.py lines 113-124. " * 10
    got = study_teach.analysis("\n\n".join([paragraph.strip()] * 13))
    assert study_teach.LEAST <= len(got) <= study_teach.MOST and got.endswith("113-124.")
    assert study_teach.analysis("\n\n".join([paragraph.strip()] * 30)) is None


def test_an_analysis_wrong_about_its_own_situation_is_not_studied():
    reasoning = "The gate holds an edit until the listing was read, by gates.py lines 113-124. " * 12
    assert study_teach.analysis(reasoning + "I have used 3 tool calls.", calls=5) is None
    assert study_teach.analysis(reasoning + "I have used 5 tool calls.", calls=5) is not None
    assert study_teach.analysis(reasoning + "One more read is allowed, so let me check types.py.", calls=5) is None
    assert study_teach.analysis(reasoning + "I can't run code here, so I reason from the source.", calls=5) is None


def test_quotes_of_the_question_do_not_count_as_reasoning():
    question = "Marta is building a read-only supplier dashboard for the travel example and wants to know the order. " * 8
    assert study_teach.analysis(question + "\n\nSo: sorted by category then id.", question) is None
    assert study_teach.analysis(question + "\n\nSo: sorted by category then id.") is not None  # without it, counted


def test_a_move_that_cites_a_search_never_made_is_not_studied():
    r = row(spent=True, teacher_moves=2)
    r["messages"][4]["reasoning_content"] = "My grep earlier showed the class at line 84, so read it."
    (final, none, only), = study_teach.examples(r)  # the opening move was a read: no moves example is left
    assert none is None and only


def test_analysis_stops_at_a_paragraph_that_says_it_will_write_the_program():
    reasoning = "The gate holds an edit until the listing was read, by gates.py lines 113-124. " * 12
    got = study_teach.analysis("I need to write a complete offline program. " + reasoning + "\n\nThe app is built in "
                               "main.py. I should write a program that imports the app and posts the route.\n\nMore.")
    assert got == ("I need to write a complete offline program. " + reasoning).rstrip()  # the opening may say so


def test_analysis_stops_at_a_later_paragraph_that_speaks_of_the_program():
    reasoning = "The gate holds an edit until the listing was read, by gates.py lines 113-124. " * 12
    opening = "The user wants an offline program that passes the tool three ids. " + reasoning
    got = study_teach.analysis(opening + "\n\nMore of the rule.\n\nThat could mean the program should show the raw input.\n\nEnd.")
    assert got == (opening + "\n\nMore of the rule.").rstrip()


def test_a_move_that_plans_the_program_or_names_a_trick_is_not_studied():
    for said in ("Now design the offline program.", "One robust approach: monkey-patch the bun module.", "x" * 1600):
        r = row(spent=True, teacher_moves=2)
        r["messages"][4]["reasoning_content"] = said
        (final, none, only), = study_teach.examples(r)
        assert none is None and only
    assert study_teach.analysis("I have used all 3 tool calls. " + "The gate holds the edit, by gates.py. " * 30, calls=5) is None


def test_a_verified_answer_makes_the_final_turn_whole():
    from studybench.train import study_teach, study_verify
    analysis = ("The handler reads the limit from the config and clamps it before the query runs. " * 12).strip()
    row = {"id": "q", "budget": 20, "kept": True, "student": {"mark": 0.6}, "messages": [
        {"role": "system", "content": "s"}, {"role": "user", "content": "What does the handler do with the limit?"},
        {"role": "assistant", "content": "", "reasoning_content": "The code that decides this: a.py", "given": True,
         "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": "{\"path\": \"a.py\"}"}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "a.py (lines 1-9 of 9)"},
        {"role": "user", "content": "You have used all 20 tool calls. Write your final answer now, without calling tools."},
        {"role": "assistant", "content": "the teacher's own answer", "reasoning_content": analysis}]}
    plain = study_teach.examples(row)
    assert plain[-1][2] is True and plain[-1][0][-1]["content"] == "the teacher's own answer"
    whole = study_teach.examples(row, "the answer whose program ran")
    messages, tools, thinking_only = whole[-1]
    assert thinking_only is False and tools is None and messages[-1]["content"] == "the answer whose program ran"
    assert messages[-1]["reasoning_content"] == plain[-1][0][-1]["reasoning_content"]
    assert row["messages"][-1]["content"] == "the teacher's own answer"  # the row itself is left as it was
    asked, first = study_verify.final_turn(row)
    assert first["content"] == "the teacher's own answer" and asked[-1]["role"] == "user" and all("given" not in m for m in asked)
    assert study_verify.final_turn({**row, "messages": row["messages"][:4]}) is None
    assert study_verify.kept({"answer": "a", "mark": 0.7}, row, "commerce") and not study_verify.kept({"answer": "a", "mark": 0.55}, row, "commerce")
    assert not study_verify.kept({"answer": None, "mark": None}, row, "commerce") and not study_verify.kept({"answer": "a", "mark": 0.4}, {"student": {}, "messages": row["messages"]}, "commerce")
    assert not study_verify.kept({"answer": "No sys.path edits: the packages import as installed.", "mark": 0.9}, row, "commerce")
    assert not study_verify.kept({"answer": "I could not read `policyInitiator` in this pass.", "mark": 0.9}, row, "commerce")
    assert not study_verify.kept({"answer": "With my tool calls spent, the wiring is not fully traceable.", "mark": 0.9}, row, "commerce")
    assert study_verify.kept({"answer": "The handler does not check the limit; it reads the config.", "mark": 0.9}, row, "commerce")


def test_an_answer_ends_on_its_program_or_is_written_again():
    from studybench.train import study_verify
    listing = "It clamps.\n\n```python\nimport commerce_common\nassert commerce_common\n```\n\nExpected output:\n\n```\nok\n```\n"
    assert not study_verify.last("commerce", listing)
    assert study_verify.last("commerce", "It clamps.\n\n```python\nimport commerce_common\n```\n")
    assert not study_verify.last("commerce", "no code at all")


def test_a_program_that_assigns_the_repositorys_names_or_a_reasoning_that_owns_to_unread_code_is_not_kept():
    from studybench.train import study_teach, study_verify
    patch = "import commerce_common.merchant as merchant_mod\n\ndef capture(*a):\n    return 1\n\nmerchant_mod.build_merchant_router = capture\n"
    assert study_verify.patched("commerce", patch) == "merchant_mod.build_merchant_router"
    assert study_verify.patched("commerce", "import commerce_common\nimport sys\nsys.argv = ['x']\nstate = commerce_common.State()\nstate.limit = 3\n") == ""
    assert study_verify.patched("openbot", 'import { a } from "./server/src/a";\n') == ""
    unread = {"id": "q", "budget": 5, "kept": True, "student": {"mark": 0.5}, "messages": [
        {"role": "system", "content": "s"}, {"role": "user", "content": "What does the registry return?"},
        {"role": "assistant", "content": "", "reasoning_content": "The code that decides this: r.py", "given": True,
         "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "r.py (lines 1-9 of 9)"},
        {"role": "user", "content": "You have used all 5 tool calls. Write your final answer now, without calling tools."},
        {"role": "assistant", "content": "x", "reasoning_content": (
            "The registry builds the tool list from the config, one entry for each enabled tool, in the order the config names them. "
            "Each entry carries a schema, and the schema's title comes from a small helper that takes the thing being titled. "
            "The helper caps the title at eighty characters and puts the name into a fixed description sentence. "
            "A tool that is disabled in the config is left out before the schemas are built, so it never reaches the model. "
            "The presentation tools are appended after the client tools, and they do not get a status field at all. "
            "The order matters because the model sees the list as it is built, and the tests compare it entry by entry. "
            "I don't have the actual content of registry.py, so how the title helper is called is a guess.")}]}
    assert any(e[1] is None for e in study_teach.examples(unread))  # there is a reasoning to study, and it owns up
    assert not study_verify.kept({"answer": "It returns the list.", "mark": 0.9}, unread, "commerce")
    sound = {**unread, "messages": unread["messages"][:-1] + [{**unread["messages"][-1], "reasoning_content":
             unread["messages"][-1]["reasoning_content"].rsplit("I don't", 1)[0]}]}
    assert study_verify.kept({"answer": "It returns the list.", "mark": 0.9, "repairs": 0, "copied": False}, sound, "commerce")
    assert not study_verify.kept({"answer": "It returns the list.", "mark": 0.9, "repairs": 2, "copied": False}, sound, "commerce")
    assert study_verify.kept({"answer": "It returns the list.", "mark": 0.9, "repairs": 2, "copied": True}, sound, "commerce")
