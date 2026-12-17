"""study_forward's checks: the asked list, the labelled asserts, and a derivation held to what the asserts check."""
from studybench.train import study_forward as sf

PY = '''
from shop import total_of
rows = [1, 2, 3]
assert rows, "setup"
assert total_of(rows) == 6, "(1) the total sums every row"
assert total_of([]) is None, f"(2) an empty list gives {None}"
assert total_of(rows, cap=2) == 2 and label == "capped at", "(3) the cap wins"
print("ok")
'''
TS = '''
import assert from "node:assert/strict";
import { totalOf } from "./server/src/shop";
assert.ok(totalOf);
assert.equal(totalOf([1, 2, 3]), 6, "(1) the total sums every row");
assert.strictEqual(totalOf([]), null, `(2) an empty list (not "(9)") gives null`);
console.log("ok");
'''
READ = "def total_of(rows, cap=None):\n    '''capped at cap'''\n    limit = 404\n"


def test_asked_list():
    items, why = sf.asked("1. What is the total of the rows\n2) what an empty list gives\n\n```python\nx = 1\n```")
    assert items == ["What is the total of the rows", "what an empty list gives"] and not why
    assert "does not ask" in sf.asked("1. Which rule fires\n2. The policy rule wins\n```\n```")[1]
    assert sf.asked("Here it is:\n```python\nx = 1\n```")[1]            # no list
    assert sf.asked("1. a\n3. b\n```\n```")[1]                           # numbers out of order
    assert sf.asked("1. a\n2. " + "word " * 12 + "\n```\n```")[1]        # a line too long
    assert sf.asked("\n".join(f"{k}. thing" for k in range(1, 8)))[1]   # seven things


def test_labelled_asserts():
    by, rest = sf.labelled("python", PY)
    assert by == {1: [[6]], 2: [[None]], 3: [[2, "capped at", 2]]}      # the setup assert has no label
    assert "assert" not in rest and "rows = [1, 2, 3]" in rest          # what is left: inputs and calls
    by, rest = sf.labelled("ts", TS)
    assert by == {1: [[1.0, 2.0, 3.0, 6.0]], 2: [[None]]}
    assert "assert.equal" not in rest and "import { totalOf }" in rest
    # a key the assert only subscripts by is not a value it compares against
    assert sf.labelled("python", 'assert r["pricing"]["id"] == "AR-2103", "(1) own id"')[0] == {1: [["AR-2103"]]}
    assert sf.labelled("ts", 'assert.equal(r["pricing"].id, "AR-2103", "(1) own id");')[0] == {1: [["AR-2103"]]}


def test_program_is_covered():
    assert sf.covered("python", PY, 3, PY, READ) == "" and sf.covered("ts", TS, 2, TS, "") == ""
    assert "(3)" in sf.covered("ts", TS, 3, TS, "")                       # nothing checks thing 3
    assert "not in the list" in sf.covered("python", PY, 2, PY, READ)     # an assert numbered past the list
    assert sf.covered("python", "assert (", 1, "", "") == "the program does not parse"
    assert "grew by" in sf.covered("python", PY + "x = 1\n" * 10, 3, PY, READ)


def test_expected_values_have_a_source():
    figure = 'from shop import total_of\nassert total_of() == 17338.41, "(1) the total"\nprint(1)'
    assert "17338.41" in sf.covered("python", figure, 1, figure, READ)    # a figure only the output shows
    assert sf.covered("python", figure, 1, figure, READ + "sales = 17_338.41") == ""
    own = 'from shop import total_of\nrows = [1200, 800]\nassert total_of(rows) == 1200, "(1) the first"\nprint(1)'
    assert sf.covered("python", own, 1, own, "") == ""                     # the program's own input
    code = 'from shop import total_of\nassert total_of() == 404 and mode == 0o600, "(1) the limit"\nprint(1)'
    assert "384" in sf.covered("python", code, 1, code, READ)             # 404 is in the code read, 0o600 is not
    assert sf.covered("python", code, 1, code, READ + "os.open(path, flags, 0o600)") == ""
    dated = 'from shop import total_of\nassert total_of() == "2026-11-20/2026-11-26", "(1) the window"\nprint(1)'
    assert "2026-11-20" in sf.covered("python", dated, 1, dated, READ)    # a date from the repository's data
    small = 'from shop import total_of\nassert total_of() == 7 and name == "AN-1", "(1) a count and a short id"\nprint(1)'
    assert "AN-1" in sf.covered("python", small, 1, small, "")            # an id's prefix must have been read
    assert sf.covered("python", small, 1, small, "ids run AN-1, AN-2, ...") == ""
    assert sf.covered("python", small.replace("AN-1", "step-2"), 1, small.replace("AN-1", "step-2"), "next step") == ""
    plain = 'from shop import total_of\nassert total_of() == 17338.41\nassert total_of([1]) == 1, "(1) one row"\nprint(1)'
    assert "an assert without a number" in sf.covered("python", plain, 1, plain, READ)  # a figure in an old assert
    dump = ('from shop import total_of\nassert str(err) == "1 validation error for Cart\\n  Value error, capped at cap '
            'For further information visit https://errors.pydantic.dev/2.13/v/value_error", "(1) the error"\nprint(1)')
    assert "pydantic.dev" in sf.covered("python", dump, 1, dump, READ)       # a library's rendering, only a run shows it
    tag = 'from shop import total_of\nassert total_of() == "<merchant_data>", "(1) the fence"\nprint(1)'
    assert "merchant_data" in sf.covered("python", tag, 1, tag, READ)        # a short string none of whose words were read
    assert sf.covered("python", tag, 1, tag, READ + 'LABEL = "merchant_data"') == ""
    own = 'from shop import parse\nassert parse("camping tent").query == "camping tent", "(1) the query"\nprint(1)'
    assert sf.covered("python", own, 1, own, READ) == ""                      # what an assert passes in is its own input
    known = tag.replace("<merchant_data>", "builtins.ValueError")
    assert sf.covered("python", known, 1, known, READ) == ""                  # the language's own names
    joined = tag.replace("<merchant_data>", "mcp__storefront__total_of")
    assert sf.covered("python", joined, 1, joined, READ + "mcp storefront") == ""   # names joined, each part read
    guess = 'try:\n    from shop import total_of\nexcept ImportError:\n    from shop.core import total_of\nassert total_of([1]) == 1, "(1) one"\nprint(1)'
    assert "guesses" in sf.covered("python", guess, 1, guess, READ)
    local = 'from shop import total_of\nHOST = "127.0.0.1"\nassert abs(total_of() - 404) < 1e-09 and url == "http://127.0.0.1:8200/mcp", "(1) near"\nprint(1)'
    assert sf.covered("python", local, 1, local, READ + "PORT = 8200") == ""   # a tolerance; a link to a host read


def test_a_line_states_its_value():
    assert sf.states("`total_of` adds 1 + 2 + 3, so the total is 6.", [6])
    assert not sf.states("`total_of` adds the rows, so the total is 16.", [6])
    assert sf.states("sales come to 17,338.41 over the window", [17338.41])
    assert sf.states("the price is 23", [23.0]) and not sf.states("version 1.23.0", [23.0])
    assert sf.states("created with mode 0o600", [384]) and sf.states("a discount of -5", [-5])
    assert sf.states("with no rows it returns None", [None]) and sf.states("no frame is sent", [None])
    assert not sf.states("it returns the first row", [None])
    assert sf.states("the gate runs once", [1]) and sf.states("no host events are queued", [0])
    assert sf.states("the rate is 0.8 at ten units", [0.80]) and sf.states("(0.80, 10)", [0.8])
    # where the deciding code was not read the line may leave the value to the program
    assert sf.states("the order comes from `build_tools`; the program will show it", [7])
    assert not sf.states("the order comes from `build_tools`", [7])
    assert sf.states("raises StateError: this tier still has open tickets", ["still has open tickets"])
    assert sf.states("anything", [])
    assert sf.states("so two rows are kept", [2]) and not sf.states("so twelve rows are kept", [2])


def test_what_an_assert_expects():
    program = ('assert round(cost(r), 1) == 13.8 and n > 1, "(1) the cost"\n'
               'assert found is not None and "Paris" not in found and found["city"] != "Rome", "(2) found"\n'
               'assert out == {"status": "ok", "left": -2} and kind in ("a", "bb") and gone is None, "(3) shapes"\n'
               'assert len(load(root / "c1")) == 2 and "needle" in text, "(4) loaded"\n')
    by, _ = sf.labelled("python", program, sf.expected)
    assert by == {1: [[13.8]], 2: [[]], 3: [["ok", -2, "bb", None]], 4: [[2, "needle"]]}
    # every literal still needs a source: the wider reading is the default
    assert sorted(sf.labelled("python", program)[0][1][0]) == [1, 1, 13.8]
    assert sf.asserted("python", 'assert x == 5\nassert y == 6, "(1) y"')[0] == {0: [[5]], 1: [[6]]}
    conditional = 'assert got == (3 if mode == 0 else 4) and [r for r in rows if r.kind == "bb"] == [], "(1) c"'
    assert sf.labelled("python", conditional, sf.expected)[0] == {1: [[3, 4]]}   # not the 0 or "bb" of a condition
    template = 'pid = "AR-9"\nassert err == ("Unavailable", f"{pid} is out of stock") and seen == ["AR-9"], "(1) text"'
    assert sf.labelled("python", template, sf.expected)[0] == {1: [["Unavailable", "is out of stock", "AR-9"]]}
    assert sf.held("python", template) == {1: [["Unavailable", "is out of stock", "AR-9"]]}
    assert sf.held("python", 'pid = "AR-9"\nassert seen == ["AR-9"], "(1) the id passes through"') == {1: [[]]}  # its own
    ts = 'assert.equal(f(2), 4, "doubles");\nassert.equal(f(3), 6, "(1) triples");'
    assert sf.asserted("ts", ts)[0] == {0: [[2.0, 4.0]], 1: [[3.0, 6.0]]}  # an unnumbered message is not a value


def test_what_the_student_was_shown():
    read = ("shop/cart.py (lines 100-103 of 2026)\n  100  def cap(n):\n  101      return min(n, 404)\n"
            "  102  \n... [cut at the size limit: continue from line 103]")
    student = [{"role": "system", "content": "up to 5 tool calls"}, {"role": "user", "content": "What caps 500?"},
               {"role": "assistant", "content": "", "reasoning_content": "cart.py (lines 100-250)"},
               {"role": "tool", "content": read}]
    shown = sf.shown(student)
    assert "return min(n, 404)" in shown and "What caps 500?" in shown
    assert sf.numbers(shown) == {500.0, 404.0}                       # not 100-103, 2026 or 250: the tool's and the move's
    assert "shop/cart.py" in shown                                    # a read's path is known
    assert sf.unread("1. `cap` returns min(500, 404) = 404.", shown) == ""
    assert sf.unread("1. `cap` returns 101 for the item at 103.", shown) == "101"
    assert sf.unread("1. it holds seat AT-TIX-101-PIT.", shown) == "101"  # an id from a fixture that was not read


def test_derivation():
    by = sf.held("python", PY)
    seen = PY + READ
    good = ("1. `total_of` sums the rows: 1 + 2 + 3 gives 6.\n2. With an empty list `total_of` returns None.\n"
            "3. A cap below the sum wins: `total_of(rows, cap=2)` gives 2.\nProgram: imports `total_of` from shop and "
            "calls it with a list and with cap=2.")
    assert sf.unfit(good, 3, by, seen) == ""
    lines, program = sf.parts(good, 3)
    text = sf.thinking(["the total", "an empty list", "the cap."], lines, program)
    assert text.startswith("Asked: (1) the total; (2) an empty list; (3) the cap.\n1. `total_of` sums")
    assert text.endswith("with cap=2.\n" + sf.CLOSE)
    assert "numbered lines" in sf.unfit(good.replace("3. A cap", "A cap"), 3, by, seen)
    assert "line 1 does not arrive" in sf.unfit(good.replace("gives 6", "gives 7"), 3, by, seen)
    assert "printed" in sf.unfit(good.replace("gives 6.", "gives 6, as printed."), 3, by, seen)
    assert "assert checks" in sf.unfit(good.replace("gives 6.", "gives 6; the assert checks it."), 3, by, seen)
    assert "sum_rows_fast" in sf.unfit(good.replace("sums the rows", "calls `sum_rows_fast`"), 3, by, seen)
    assert sf.unfit(good.replace("sums the rows", "sums the `total_ofs`"), 3, by, seen) == ""  # a plural of a name read
    assert sf.unfit(good.replace("sums the rows", "sums the rows ('a:\\ntotal_of')"), 3, by, seen) == ""  # not `ntotal_of`
    joined = good.replace("sums the rows", "sums the rows as `total_of__shop__`")
    assert sf.unfit(joined, 3, by, seen) == ""  # names joined by double underscores, each part read
    assert "total_of__cart__" in sf.unfit(joined.replace("shop__", "cart__"), 3, by, seen)
    assert sf.unfit(good + "\n```\nx\n```", 3, by, seen) == "a code block"
    assert sf.unfit(good.split("Program:")[0] + "Program:", 3, by, seen) == "the Program line is empty"
    assert "Program line has" in sf.unfit(good + " and" * 60, 3, by, seen)
    assert "words: at most" in sf.unfit(good.replace("gives 6.", "gives 6. " + "so " * 300), 3, by, seen)
    marks = good.replace("1. ", "(1) ").replace("2. ", "2: ").replace("3. ", "3) ")
    assert sf.unfit(marks, 3, by, seen) == ""                              # the number's punctuation is free
    assert sf.unfit(good.replace("sums the rows", "sums the rows, caveat lines 3 in all"), 3, by, seen) == ""
    # the code's own words are not talk of the process
    assert "this request" in sf.unfit(good.replace("gives 6.", "gives 6 for this request."), 3, by, seen)
    said = good.replace("gives 6.", "gives 6 for this request.")
    assert sf.unfit(said, 3, by, seen + 'raise Refused("tool refused this request")') == ""
    ran = good.replace("sums the rows", "sums the rows of the run-analysis step")
    assert "the run" in sf.unfit(ran, 3, by, seen) and sf.unfit(ran, 3, by, seen + "name = 'run-analysis'") == ""
    # a value needs a source in what was shown, not in the conversation's other text
    figure = good.replace("gives 6.", "gives 6 of 7250.")
    assert sf.unfit(figure, 3, by, seen + "lines 7250-7300", values=seen).startswith("it states 7250")


def test_list_names_what_is_asked():
    by, _ = sf.labelled("python", 'assert pin("x") == "search_policies", "(1) mixed"\nassert n == 404, "(2) code"')
    question = "Which read does a mixed message pin, and what status comes back?"
    assert sf.answered(["which read a mixed message pins", "the status"], by, question) == ""
    assert "(1)" in sf.answered(["a mixed message pins search_policies", "the status"], by, question)
    assert "(2)" in sf.answered(["which read it pins", "the status is 404"], by, question)
    assert sf.answered(["which read it pins", "whether it is 404"], by, question + " Is it 404?") == ""


def test_no_docstring_checks():
    doc = 'from shop import total_of\nassert "capped" in total_of.__doc__, "(1) the cap"\nprint(1)'
    assert "docstring" in sf.covered("python", doc, 1, doc, READ)


OLD = '''from shop import Cart, total_of
cart = Cart(backend=StandIn())
rows = [1, 2, 3]
print("rows", rows)
assert total_of(rows) == 6
assert cart.items == [] and total_of([]) is None
'''


def test_a_rewrite_changes_only_asserts():
    labelled_only = OLD.replace("== 6", '== 6, "(1) the sum"').replace("is None", 'is None, "(2) empty"')
    assert sf.rewritten("python", OLD, labelled_only, 2) == ""
    split = labelled_only.replace("assert cart.items == [] and total_of([]) is None, \"(2) empty\"",
                                  'assert cart.items == [], "(2) empty cart"\nassert total_of([]) is None, "(2) empty"')
    assert sf.rewritten("python", OLD, split, 2) == ""                                   # a check split in two
    reprinted = labelled_only.replace('print("rows", rows)', 'print("the rows:", rows)')
    assert sf.rewritten("python", OLD, reprinted, 2) == ""                              # prints may change
    swapped = labelled_only.replace("Cart(backend=StandIn())", "Cart(backend=load_mock())")
    assert sf.rewritten("python", OLD, swapped, 2) == ""                                # one line may change
    rows = 'rows = [1, 2, 3]'
    assert rows in OLD  # the fixture's set-up, changed with two more lines below
    many = swapped.replace(rows, "rows = [4]").replace("from shop import Cart, total_of", "from shop import total_of")
    assert "at most 2 lines may change" in sf.rewritten("python", OLD, many, 2)
    multi = labelled_only.replace("from shop import Cart, total_of", "from shop import (\n    Cart,\n    total_of,\n)")
    assert sf.rewritten("python", OLD, multi, 2) == ""                                  # an import over three lines
    dropped = labelled_only.replace("cart.items == [] and ", "")
    assert sf.rewritten("python", OLD, dropped, 2) == ""                                # an old check may go
    reimported = labelled_only.replace("from shop import Cart, total_of", "from shop import Cart, total_of, Fee")
    assert sf.rewritten("python", OLD, reimported, 2) == ""                             # an import may gain names
    unimported = labelled_only.replace("from shop import Cart, total_of", "from shop import Fee")
    assert sf.rewritten("python", OLD, unimported, 2) == ""                             # two names dropped
    assert "at most 2" in sf.rewritten("python", OLD, unimported.replace(rows, "rows = [4]"), 2)  # and a line
    grown = labelled_only + "x = 1\n" * 7
    assert "added 7 lines" in sf.rewritten("python", OLD, grown, 2)
    ts_old = 'import { f } from "./server/src/f";\nconst x = f(2);\nassert.equal(x, 4, "doubles");\n'
    ts_new = 'import { f } from "./server/src/f";\nconst x = f(2);\nassert.equal(x, 4, "(1) doubles");\n'
    assert sf.rewritten("ts", ts_old, ts_new, 1) == ""
    assert sf.rewritten("ts", ts_old, ts_new.replace("f(2)", "f(3)"), 1) == ""
    ts_three = ts_old.replace("const x = f(2);", "const x = f(2);\nconst y = f(x);\nconst z = f(y);")
    assert "changed a line" in sf.rewritten("ts", ts_three, ts_new.replace("f(2)", "f(5)"), 1)
    ts_multi = ts_new.replace("import { f }", "import {\n  f,\n}")
    assert sf.rewritten("ts", ts_old, ts_multi, 1) == ""


def test_sums_and_modules():
    assert sf.sums("sold 4→2, remaining = 4−2−2 = 1") == "`4−2−2 = 1` is wrong (4-2-2 is 0)"
    assert sf.sums("1200+800+400=2400; 500 - 204 - 204 = 92; 74/39 = 1.90") == ""
    assert sf.sums("offered=min(2,2)//2*2=2 and dates 2026-01-06") == ""
    assert sf.sums("the window opens 2026-08-01 = the start date") == ""  # not a sum (it ended a run, 12-03)
    assert sf.sums("2026-10-18 - 2026-10-15 = 3 days apart") == ""        # a difference of dates
    assert sf.sums("conversion = round(21/280×100, 2) = 7.5; stride = (75 - 1)/(40 - 1) = 74/39 ≈ 1.9") == ""
    assert "is wrong" in sf.sums("AOV = round(36.4/21, 2) = 1.83") and "is wrong" in sf.sums("40*7 = 290")
    pieces, _ = sf.worked("stride = (75 - 1)/(40 - 1) = 74/39 ≈ 1.9")
    assert pieces[0][0] == {75.0, 1.0, 40.0, 74.0, 39.0} and 74.0 in pieces[0][1] and pieces[1][0] == {74.0, 39.0, 1.9}
    program = "from merchant_agent import AnalysisResult\nfrom shopping_agent.grounding import RULES\nprint(1)"
    assert sf.named("python", "imports AnalysisResult from merchant_agent.types", program) == "merchant_agent.types"
    assert sf.named("python", "imports RULES from shopping_agent.grounding and calls state.remember", program) == ""
    assert sf.named("python", "calls shopping_agent.grounding.RULES and merchant_agent.AnalysisResult", program) == ""
    assert sf.named("ts", 'imports f from ./server/src/f.ts', 'import { f } from "./server/src/f";') == "./server/src/f.ts"


def test_verdicts_and_second_thoughts():
    found = sf.VERDICT.findall("LINE 2: wrong total\nASSERT 3 - checks its own input\nEXPLAIN: disagrees")
    assert found == [("LINE", "2", "wrong total"), ("ASSERT", "3", "checks its own input"), ("EXPLAIN", "", "disagrees")]
    assert sf.VERDICT.findall("- LINE 4: states a rule as known\n**ASSERT 1**: compares a copy") == [
        ("LINE", "4", "states a rule as known"), ("ASSERT", "1", "compares a copy")]   # as a list item, in bold
    assert sf.SECOND_THOUGHT.search("falls back to the row-capped list's... no, to `len(table.rows)`")
    assert not sf.SECOND_THOUGHT.search("returns None... the caller then retries")
    assert not sf.SECOND_THOUGHT.search("the store's name — rather than the merchant id — is the brand")
    assert not sf.SECOND_THOUGHT.search("it returns 404 — no fallback is tried")
    assert sf.SECOND_THOUGHT.search("the cap is 40 — wait, the suffix counts too")


def test_the_thinking_states_only_what_was_read():
    seen = "def window(rows, days=30):\n    raise HTTPException(401, f'Start a session first (POST {start_route})')\n" \
           "rows = [500, 204]\nid = 'AR-2102'"
    assert sf.unread("1. `window` keeps 30 rows; a 30-day window; 500 - 204 = 296, then 296 - 204 = 92.", seen) == ""
    assert sf.unread("1. it raises \"Start a session first (POST /api/session)\" for AR-2102.", seen) == ""
    assert sf.unread("1. daily revenue runs to 11742.98.", seen) == "11742.98"
    assert sf.unread("1. the window is 2026-10-28/2026-11-26.", seen).startswith("2026")
    assert sf.unread('1. it raises "Unknown session id for this store" with 401.', seen).startswith('"Unknown')
    assert sf.unread('1. any value but "0", and any non-"1" value keeps it off; "(from session X)" is added.', seen) == ""
    figure = 'from shop import f\nassert f() == "Start a session first (POST /start)", "(1) no header"\nprint(1)'
    assert sf.unread("1. 800-100 = 700 is over 500, so it is capped.", seen + "rows = [800, 100]") == ""
    # arithmetic written out: its result is worked out; one of its numbers may follow from the others (299)
    assert sf.unread("1. keeps the first 299 + 1 = 300 characters.", seen + "CAP = 300") == ""
    assert sf.unread("1. conversion = round(204/500×100, 2) = 40.8.", seen + "pct = n / d * 100") == ""
    assert sf.unread("1. conversion = round(204/500×100, 2) = 40.8.", seen) == "100"   # two unknowns in one sum
    rows = "1. sales 107+108+109 = 324 over the window."
    assert sf.unread(rows, seen) == "107"                                  # its operands have no source
    assert sf.unread(rows, seen, strict=False) == ""                       # a draft made without the output in view
    assert sf.unread("1. sales come to 324 for rows 0..38.", seen, strict=False) == ""
    assert sf.unread("1. it holds seat AT-TIX-101-PIT.", seen, strict=False) == "AT-TIX-101-PIT"  # an id is not worked out
    assert sf.unread("1. AOV = round(36.4/21, 2) = 1.73 and 21/280 = 0.075.", seen + "36.4, 21, 280") == ""  # decimals whole
    assert sf.unread("1. the window runs 2026-06-08/2026-06-14.", seen + "start = date(2026, 6, 1)  # 2026-06-01") == ""
    assert sf.unread("1. the window runs 2026-12-03/2026-12-09.", seen + "start = '2026-06-01'").startswith("2026")
    assert sf.unread("1. a 2026-06-01-anchored window.", seen + "start = '2026-06-01'") == ""
    assert sf.unread('1. `{"key":""}` fails and `{"key":"size"}` passes.', seen) == ""   # quotes paired across JSON
    assert sf.unsourced(sf.labelled("python", figure)[0], seen) == ""          # the template's words are read
    unread_message = figure.replace("Start a session first", "Session missing, please retry")
    assert "Session missing" in sf.unsourced(sf.labelled("python", unread_message)[0], seen)


def test_list_lines_ask_about_the_code():
    assert "asks about the program" in sf.asked("1. What does the program print\n2. Which rule fires\n```\n```")[1]


def test_the_explanation_follows_the_derivation():
    values = "def window(rows, days=30):\n    return rows[:days]\nrows = [500, 204]"
    assert sf.loose("`window` in shop/window.py keeps the first 30 rows, so both 500 and 204 stay.", values) == ""
    assert sf.loose("The program builds two rows and calls window.", values) == "opens with the program"
    assert "11742.98" in sf.loose("`window` keeps both rows; daily revenue is 11742.98.", values)
    assert "Printed" in sf.loose("`window` keeps both rows. Printed: [500, 204].", values)
    assert "second thought" in sf.loose("`window` keeps 30 rows — wait, 31 with the header.", values)
    assert "total_rows_fast" in sf.loose("`window` calls `total_rows_fast` on both rows.", values)
    assert sf.loose("`window` returns `rows[:days]`, here `window(rows, days=30)` with both rows.", values) == ""
    assert sf.loose('It raises "Start a session first please".', values).startswith('it states "Start a session')
    assert "unread" in sf.loose("`window` keeps both rows; the cap comes from an unread helper.", values)
    assert "the reasoning" in sf.loose("`window` keeps both rows; the reasoning gives the rule, not the number.", values)
    assert sf.loose("`window` keeps both rows at a rate of `rows × days / 30`.", values) == ""   # a formula, not a message
    assert "The program checks" in sf.loose("`window` keeps both rows. The program checks that.", values)
    for aside in ("the order is left to the program", "the rest are decided by the program", "Output bears this out.",
                  "`find_product` is not defined in the read", "In the constructed run, both rows stay.",
                  "that set is module-level and not part of the read", "nothing further is established",
                  "No numeric cap is stated by the excerpts, so none is reported.", "no other figure is stated",
                  "`clamp` (not read) caps it", "Correction: the prompt is not only the disabled sentence",
                  "the cap is not stated here", "which was not read, so no widening claim is made"):
        assert sf.loose("`window` keeps both rows; " + aside, values), aside
    printed = "`window` keeps both rows, so none is reported."
    assert sf.loose(printed, values + 'print("so none is reported")') == ""            # the code's own words pass
    assert "so none" in sf.loose(printed, values + 'print("so none is reported")', code=values)  # the program's do not
    assert sf.DEFERS.search("the order comes from build_tools; the program will show it")
    assert sf.DEFERS.search("`clamp_limit` decides the cap and its value is left to the program")
    assert not sf.DEFERS.search("the program will import build_tools")
    assert sf.DEFERS.search("`promotion_targets` is unread, program shows items")
    assert not sf.DEFERS.search("Then the program, with an assert for each of these.")


def test_what_still_stands_of_an_earlier_row():
    worked = 'from shop import total_of\nrows = [1, 2, 3]\nprint(total_of(rows))\nassert total_of(rows) == 6\n'
    program = worked.replace("== 6", '== 6, "(1) the total"') + 'assert total_of([]) is None, "(2) empty"\n'
    read = "shop.py (lines 1-3 of 3)\n    1  def total_of(rows):\n    2      return sum(rows) if rows else None\n"
    row = {"program": worked, "messages": [{"role": "system", "content": "s"}, {"role": "user", "content": "What is the total?"},
                                           {"role": "assistant", "content": "", "reasoning_content": "shop.py"},
                                           {"role": "tool", "content": read}, {"role": "assistant", "content": "the answer"}]}
    lines = "1. `total_of` sums 1 + 2 + 3 = 6.\n2. With no rows `total_of` returns None.\nProgram: imports `total_of` from shop."
    thinking = "Asked: (1) What is the total; (2) What an empty list gives.\n" + lines + "\n" + sf.CLOSE
    old = {"asked": ["What is the total", "What does an empty list give"], "program": program, "output": "6", "runs": True,
           "explanation": "`total_of` in shop.py sums the rows, 6 here, and gives None for none.",
           "messages": row["messages"][:-1] + [{"role": "assistant", "reasoning_content": thinking, "content": "x"}]}
    got, derived, whole = sf.standing("python", row, old)
    assert got["program"] == program and derived == thinking.replace("What an empty list gives", "What does an empty list give") and whole
    figure = old | {"explanation": old["explanation"] + " Revenue was 11742.98."}
    assert sf.standing("python", row, figure)[1:] == (derived, False)     # the explanation states an unread figure
    deferred = lines.replace("sums 1 + 2 + 3 = 6", "decides it; the program will show it")
    left = old | {"messages": old["messages"][:-1] + [{"role": "assistant", "content": "x", "reasoning_content":
                                                       thinking.replace(lines, deferred)}]}
    got, again, whole = sf.standing("python", row, left)
    assert got and deferred in again and not whole                        # the explanation is written again
    assert sf.standing("python", row, left | {"start": "derivation"})[2]  # but not one written after its derivation
    lost = {"asked": old["asked"], "program": program, "output": "6", "runs": False,
            "drafts": [{"why": "x", "text": lines}, {"why": "y", "text": "1. unfinished"}]}
    assert sf.standing("python", row, lost) == (got, derived, False)      # a draft that stands is the derivation
    assert sf.standing("python", row, lost | {"drafts": lost["drafts"][1:]}) == (got, None, False)
    grown = lost | {"program": program + "x = 1\n" * 9}
    assert sf.standing("python", row, grown) == (None, None, False)      # its program no longer passes: from COVER
    assert sf.standing("python", row, None) == (None, None, False)
