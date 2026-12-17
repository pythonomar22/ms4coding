import pytest

from studybench.train.study_set import by_range, recited

KNOWN = {"a.py": [{"symbol": "f", "start": 10, "end": 12, "fact": "F1."}, {"symbol": "f", "start": 13, "end": 15, "fact": "F2."},
                  {"symbol": "g", "start": 40, "end": 44, "fact": "G1."}],
         "b.py": [{"symbol": "h", "start": 1, "end": 30, "fact": "H1."}]}
EVIDENCE = [{"path": "a.py", "start": 10, "end": 16}, {"path": "b.py", "start": 5, "end": 9}, {"path": "a.py", "start": 40, "end": 44}]


def test_by_range_takes_a_fact_from_each_range_in_turn_and_names_each_file_once():
    assert by_range("lead", EVIDENCE, KNOWN, 3) == "lead\nIn a.py:\n- `f`: F1.\n- `g`: G1.\nIn b.py:\n- `h`: H1."
    assert by_range("lead", EVIDENCE, KNOWN, 9).count("\n- ") == 4 and by_range("lead", [], KNOWN, 9) == "lead"


def test_recited_takes_the_facts_that_overlap_most_and_keeps_its_form():
    assert recited("lead", EVIDENCE, KNOWN, 1) == "lead\n- `h` in b.py: H1."


@pytest.mark.usefixtures("practice_checkout")
def test_voted_move_reads_the_most_requested_windows_and_names_their_places_from_the_code():
    import json
    from studybench.train import study_exam
    from studybench.train.study_set import voted_move
    path = "commerce-common/commerce_common/presentation.py"
    samples = [[[path, 100, 183]], [[path, 110, 183], ["no/such/file.py", 1, 50]], [[path, 1, 60]]]
    said = [f"{study_exam.LEAD}`run_presentation` in {path} (lines 120-144).",
            f"{study_exam.LEAD}`made_up_name` in {path} (lines 170-183); `run_presentation` in {path} (lines 120-140); "
            f"`x` in {path} (lines 150-400); `y` in {path} (lines 160-155).", "hm"]
    move = voted_move("commerce", samples, said)
    reads = [json.loads(c["function"]["arguments"]) for c in move["tool_calls"]]
    assert [(r["start_line"], r["end_line"]) for r in reads] == [(1, 60), (100, 183)]   # the widest of the most asked for
    said_now = move["reasoning_content"]
    assert said_now.startswith(f"{study_exam.LEAD}{path} (lines 1-60); `run_presentation` in {path} (lines 120-140); ")
    assert "made_up_name" not in said_now and "(lines 170-183)" in said_now               # the range stays, under the code's name
    assert "150-400" not in said_now and "160-155" not in said_now and said_now.count("run_presentation") == 1
    assert voted_move("commerce", [[["no/such/file.py", 1, 50]]], []) is None


@pytest.mark.usefixtures("practice_checkout")
def test_voted_move_prefers_a_place_from_a_sample_that_named_real_files():
    import json
    from studybench.train.study_set import voted_move
    a, b = "commerce-common/commerce_common/presentation.py", "commerce-common/commerce_common/config.py"
    samples = [[[a, 1, 60], ["no/such/file.py", 1, 9]], [[b, 1, 60]]] + [[[a, 100, 160]]] * 2
    reads = [json.loads(c["function"]["arguments"]) for c in voted_move("commerce", samples * 1, [])["tool_calls"]]
    assert [(r["path"], r["start_line"]) for r in reads] == [(b, 1), (a, 1), (a, 100)]
