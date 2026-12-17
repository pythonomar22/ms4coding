from studybench.train.study_dense import fit, imports_only, named, windows


def test_windows_cover_every_line_once_and_cut_at_definitions():
    got = windows(1, 200, [1, 40, 55, 130, 190], 60)
    assert got[0] == (1, 54) and got[1][0] == 55            # the last definition start within 60 lines
    assert [a for a, _ in got[1:]] == [b + 1 for _, b in got[:-1]] and got[-1][1] == 200


def test_a_long_definition_is_cut_after_the_window_size():
    assert windows(10, 189, [], 60) == [(10, 69), (70, 129), (130, 189)]


def test_a_short_tail_joins_the_window_before_it():
    assert windows(1, 125, [], 60) == [(1, 60), (61, 125)]
    assert windows(1, 40, [], 60) == [(1, 40)]


SOURCE = ['"""Module."""', "import os", "from a import (", "    b,", ")", "", "LIMIT = 6", "def f(x):", "    if x > LIMIT:",
          "        raise ValueError('too many')", "    return x"]
FACT = {"symbol": "f", "start": 8, "end": 10, "fact": "f raises ValueError('too many') when x > LIMIT (lines 9-10).",
        "situation": "I pass seven and see an error; why?", "question": "What does f raise at line 10?"}


def test_imports_only_is_import_lines_with_comments_between():
    assert imports_only(SOURCE[1:6]) and not imports_only(SOURCE[:1]) and not imports_only(SOURCE[1:7])
    assert imports_only(["import {", "  a,", "} from 'x';", "// why", "export * from './y';"])
    assert not imports_only(["// a comment alone", ""]) and not imports_only(["export const a = 1;"])


def test_fit_strips_cited_lines_and_leaves_out_a_question_that_needs_them():
    got = fit(FACT, SOURCE, (1, 11), False)
    assert got["fact"] == "f raises ValueError('too many') when x > LIMIT." and got["question"] == "" and got["situation"]


def test_fit_drops_window_talk_header_facts_and_the_edge_of_a_cut_function():
    assert fit({**FACT, "fact": "This range defines f."}, SOURCE, (1, 11), False) is None
    assert fit({**FACT, "start": 2, "end": 5}, SOURCE, (1, 11), False) is None and fit({**FACT, "start": 1, "end": 1}, SOURCE, (1, 11), False)
    assert fit(FACT, SOURCE, (1, 10), True) is None and fit(FACT, SOURCE, (1, 10), False) is not None


def test_a_symbol_that_is_not_in_the_code_takes_the_definition_around_the_lines():
    G = {"nodes": {"a": {"kind": "file", "path": "r.ts", "start": 1, "end": 90},
                   "b": {"kind": "function", "path": "r.ts", "qual": "registerRoutes", "start": 5, "end": 80},
                   "c": {"kind": "function", "path": "r.ts", "qual": "registerRoutes.onPost", "start": 20, "end": 30}}}
    code = "function registerRoutes(app) {\n  app.post('/sessions', function onPost() {})\n}"
    assert named({"symbol": "POST /sessions", "start_line": 22}, code, G, "r.ts")["symbol"] == "registerRoutes.onPost"
    assert named({"symbol": "POST /sessions", "start_line": 50}, code, G, "r.ts")["symbol"] == "registerRoutes"
    assert named({"symbol": "`registerRoutes`", "start_line": 50}, code, G, "r.ts")["symbol"] == "`registerRoutes`"
    assert named({"symbol": "x", "start_line": 85}, code, G, "r.ts")["symbol"] == "x" and named("junk", code, G, "r.ts") == "junk"
