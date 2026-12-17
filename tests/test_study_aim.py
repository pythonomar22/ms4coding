from studybench.train.study_aim import aimed, fits, lead, tidy

QUESTION = "I ask for recent orders and pass an unknown id; what does get_orders return, and is max_items applied?"


def test_a_clause_fits_when_the_question_alone_could_give_it():
    assert fits("how many recent orders come back, and in what order", QUESTION)
    assert fits("whether max_items is applied by get_orders", QUESTION)       # the question's own names
    assert not fits("the clamp_limit helper caps the count", QUESTION)         # a name only the code has
    assert not fits("see `Ledger.stage`", QUESTION) and not fits("in a/b.py", QUESTION)
    assert not fits("", QUESTION) and not fits(" ".join(["word"] * 30), QUESTION) and not fits(None, QUESTION)


def test_a_clause_that_gives_the_code_away_does_not_fit():
    assert not fits("whether the block is shown, not reminder text", QUESTION)          # an outcome set against another
    assert not fits("what is sent but not after staging", QUESTION) and not fits("nothing about orders", QUESTION)
    cited = '"""Run the reminder pass before the turn can close."""'
    assert not fits("whether it gets the reminder pass before the turn can close", QUESTION, cited)
    assert fits("whether it gets the reminder pass before the turn can close", QUESTION + " the reminder pass before the turn can close", cited)


def test_tidy_drops_the_stop_and_a_plain_capital():
    assert tidy("How approval works.") == "how approval works" and tidy("HTTP status returned") == "HTTP status returned"


def test_lead_goes_thing_by_thing():
    assert lead(["what an unknown id returns.", "the cap"], ["`f` in a.py (lines 1-9)", "b.py (lines 2-3)"]) == (
        "The code that decides this: what an unknown id returns: `f` in a.py (lines 1-9); the cap: b.py (lines 2-3).")


def test_aimed_leads_the_places_it_covers_and_leaves_the_rest():
    aim = {"places": ["`f` in a.py (lines 1-9)", "b.py (lines 2-3)"], "aspects": ["what an unknown id returns.", "the cap"]}
    said = "The code that decides this: `f` in a.py (lines 1-9); c.py (lines 1-60); b.py (lines 2-3)."
    assert aimed(said, aim) == ("The code that decides this: what an unknown id returns: `f` in a.py (lines 1-9); "
                                "c.py (lines 1-60); the cap: b.py (lines 2-3).")
    assert aimed("I recall the ledger.", aim) == "I recall the ledger."
    assert aimed(said, {**aim, "aspects": ["", "the cap"]}).startswith("The code that decides this: `f` in a.py (lines 1-9); c.py")
