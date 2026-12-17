"""The notebook: a window of code is found by the model's own writing about it, and a key can be left out."""
import asyncio

from studybench import agent, notebook, tools
from studybench.config import CODEBASES
from studybench.train.search_probe import returned


def book(limit: int = 8000) -> notebook.Notebook:
    chunks = [{"path": "cart.py", "start": 1, "lines": ["def total(items):", "    return sum(i.price for i in items)"]},
              {"path": "cart.py", "start": 16, "lines": ["def clear(cart):", "    cart.items = []"]},
              {"path": "ship.py", "start": 1, "lines": ["def quote(weight_kg):", "    return 4 + 2 * weight_kg"]}]
    keys = [{"id": "q1", "text": "What does a customer pay for delivery of a heavy parcel?", "spans": [("ship.py", 1, 2)]},
            {"id": "note:cart#0", "text": "Emptying the basket drops every line item.", "spans": [("cart.py", 16, 17)]}]
    return notebook.Notebook(chunks, keys, limit)


def test_tokens_split_identifiers():
    assert notebook.tokens("runPresentation(seen_products)") == ["runpresentation", "run", "presentation",
                                                                  "seen_product", "seen", "product"]


def test_a_question_in_plain_words_finds_code_through_the_models_own_question():
    nb = book()
    assert nb.chunks[nb.rank("how much is delivery for a parcel")[0]]["path"] == "ship.py"
    assert nb.chunks[nb.rank("empty the basket")[0]]["start"] == 16
    # (the code's own text does not hold these words: without the key the window is not found)
    assert not nb.rank("how much is delivery for a parcel", without=("q1",))


def test_a_result_reads_like_read_file_and_is_counted_on_screen():
    nb = book()
    out = nb.search("delivery parcel customer weight")
    assert out.startswith("ship.py (lines 1-2 of 2)\n    1  def quote(weight_kg):")
    messages = [{"role": "assistant", "tool_calls": [{"id": "a", "function": {"name": "search_notebook", "arguments": "{}"}}]},
                {"role": "tool", "tool_call_id": "a", "content": "cart.py (lines 1-2 of 17)\n    1  x\n\nship.py (lines 1-2 of 2)\n    1  y"}]
    assert returned(messages) == [("cart.py", 1, 2), ("ship.py", 1, 2)]


def test_pages_follow_each_other():
    nb = book(limit=1040)  # room for one window a result
    first, second = nb.search("def items cart price"), nb.search("def items cart price", page=2)
    assert first.startswith("cart.py") and "Next for this query (page 2)" in first
    assert second.split("\n")[0] != first.split("\n")[0]
    assert nb.search("zebra") == "No passages match."


def test_offered_only_when_the_repository_has_a_notebook(tmp_path):
    cb = CODEBASES["commerce"]
    plain, studied = tools.Repo(tmp_path), tools.Repo(tmp_path, notebook=book())
    assert plain.schemas is tools.SCHEMAS and [s["function"]["name"] for s in studied.schemas][-1] == "search_notebook"
    assert "search_notebook" not in agent.answer_prompt(cb, 5, None)
    assert "search_notebook" in agent.answer_prompt(cb, 5, None, True)
    assert asyncio.run(studied.call("search_notebook", '{"query": "empty the basket"}')).startswith("cart.py (lines 16-17")
    assert asyncio.run(plain.call("search_notebook", '{"query": "x"}')).startswith("Error")
    assert plain.asking("anything") is plain


def test_with_no_query_the_question_is_the_query(tmp_path):
    studied = tools.Repo(tmp_path, notebook=book())
    asked = studied.asking("What will a customer pay for delivery of a parcel?")
    assert asyncio.run(asked.call("search_notebook", "{}")).startswith("ship.py")
    assert asyncio.run(asked.call("search_notebook", '{"query": "empty the basket"}')).startswith("cart.py (lines 16-17")
    # (a practice question asked back to the notebook does not find itself)
    assert asyncio.run(studied.asking("delivery of a heavy parcel", ("q1",)).call("search_notebook", "{}")) == "No passages match."


def test_the_practice_exams_points_are_given_when_asked_for(tmp_path):
    chunks = book().chunks
    keys = [{"id": "q1", "text": "What does a customer pay for delivery of a heavy parcel?", "spans": [("ship.py", 1, 2)],
             "points": ["quote adds 2 per kilogram to a base of 4."]},
            {"id": "q2", "text": "How is a basket emptied?", "spans": [("cart.py", 16, 17)], "points": ["clear drops every item."]}]
    nb = notebook.Notebook(chunks, keys, practice=True)
    out = nb.search(question="what is charged to deliver a parcel", practice=True)
    assert out.startswith("From your practice exam") and "- quote adds 2 per kilogram" in out and "ship.py (lines 1-2)" in out
    assert "quote adds" not in nb.search(question="what is charged to deliver a parcel", practice=True, without=("q1",))
    assert "practice" in nb.schema["function"]["parameters"]["properties"] and "practice" not in notebook.SCHEMA["function"]["parameters"]["properties"]
    calls = agent.scripted("search_notebook", 1, True)["tool_calls"]
    assert [c["function"]["arguments"] for c in calls] == ["{}", '{"practice": true}']
    studied = tools.Repo(tmp_path, notebook=nb).asking("what is charged to deliver a parcel")
    assert asyncio.run(studied.call("search_notebook", '{"practice": true}')).startswith("From your practice exam")


def test_a_notebook_that_only_answers_the_scripted_search_is_not_offered(tmp_path):
    studied = tools.Repo(tmp_path, notebook=book())
    studied.offered = False
    asked = studied.asking("What will a customer pay for delivery of a parcel?")
    assert asked.schemas is tools.SCHEMAS  # (the three tools; the view keeps the setting)
    assert asyncio.run(asked.call("search_notebook", "{}")).startswith("ship.py")  # the scripted call is still answered
