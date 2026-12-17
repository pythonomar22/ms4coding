"""Fresh ordinary offline DSPy inputs, with references computed by the pinned checkout."""

import asyncio
import json

from ..practice import sandbox
from .opening_query import freeze

CASES = {
    "Example.keys": (
        "An Example is constructed with the listed field names in insertion order. Each input gives [fields, include_dspy]. What ordered list of names does keys(include_dspy=...) return?",
        [
            [
                [["name", "dspy_split", "answer"], False],
                [["dspy_note", "note"], True],
                [["dspy", "quote"], False],
            ],
            [
                [["Dspy_one", "dspy_two", "x"], False],
                [["left", "right"], True],
                [["dspy_mark"], False],
            ],
        ],
    ),
    "Example.labels": (
        "An Example has the listed fields in insertion order. The second list is supplied to with_inputs; null means with_inputs was never called. Which field names appear in labels().keys(), in order? For an exception give its class name.",
        [
            [
                [["city", "country", "code"], ["country"]],
                [["reading", "label"], []],
                [["who", "when"], None],
            ],
            [
                [["a", "dspy_group", "b"], ["a"]],
                [["tree", "age"], ["absent"]],
                [["day", "year"], ["year", "day"]],
            ],
        ],
    ),
    "Prediction.from_completions": (
        "Each input is the complete object passed to Prediction.from_completions. Give the resulting prediction's ordinary field/value dictionary, or the exception class name if construction fails.",
        [
            [
                [{"vote": "up", "n": 1}, {"vote": "down", "n": 2}],
                {"word": ["oak", "ash"], "count": [2, 5]},
                {"label": ["sun"], "rank": [1, 2]},
            ],
            [
                [{"left": "L"}, {"right": "R"}],
                {"count": [], "word": []},
                [{"a": 0, "b": True}, {"b": False, "a": 4}],
            ],
        ],
    ),
    "Completions.__getitem__": (
        "A Completions object contains the field columns in each [columns, index] pair. What field/value dictionary is produced by integer indexing? Give the exception class name for an invalid index.",
        [
            [
                [{"day": ["Sun", "Mon"], "n": [1, 2]}, 1],
                [{"day": ["Thu", "Fri"]}, -1],
                [{"x": [3, 8, 1]}, 3],
            ],
            [
                [{"color": ["red", "blue"]}, 0],
                [{"ok": [True, False, False]}, 2],
                [{"amount": [7]}, 1],
            ],
        ],
    ),
    "majority": (
        "A DSPy majority vote on field 'answer' receives these completions in order, each with one of the answer strings shown. With its default normalization, give the original answer string in the returned prediction.",
        [
            [
                ["The Oak", "oak!", "Ash"],
                ["plum", "pear", "pear", "plum"],
                ["the", "a", "an"],
            ],
            [
                ["an elm", "ELM", "pine", "pine"],
                ["the", "Birch", "a"],
                ["The U.S.", "us", "UK"],
            ],
        ],
    ),
    "normalize_text": (
        "For scoring answers, what exact string does DSPy's standard normalize_text return for each input? Preserve the resulting characters and spaces.",
        [
            ["The blue-green  bird.", "An  ART, a hope!", "THE.SEED"],
            ["a/the path", "We’re an Isle", "Sun—Moon!"],
        ],
    ),
    "answer_exact_match": (
        "DSPy evaluates answer_exact_match with [prediction text, gold answer or alternatives, frac]. What Boolean result does each produce?",
        [
            [
                ["red kite", "kite", 0.6],
                ["no", "yes", 1.0],
                ["The Oak", ["ash", "oak"], 1.0],
            ],
            [
                ["red red blue", "red blue blue", 0.7],
                ["stone path", "the stone", 0.5],
                ["A.B.", "AB", 1.1],
            ],
        ],
    ),
    "hotpot_f1_score": (
        "What numeric HotPotQA-style F1 score does DSPy assign to each [prediction,gold] string pair? Round each to three decimal places.",
        [
            [
                ["Yes", "yes indeed"],
                ["red red kite", "red kite kite"],
                ["noanswer", "The noanswer"],
            ],
            [["no", "no way"], ["a red bike", "bike"], ["plum", "pear"]],
        ],
    ),
    "infer_prefix": (
        "DSPy infers a human-facing prefix for a signature field from its attribute name. Give the exact returned prefix string for each name.",
        [
            ["HTTPServer2Port", "pageURL4", "raw_count"],
            ["SQL2JSON", "ipV6Address", "parseXMLDocument"],
        ],
    ),
    "Signature.insert": (
        "For each independent case start with signature 'a, b -> u, v' and insert a new string field 't'. The input is [input or output, insertion index]. Give all resulting field names in order, or the exception class name.",
        [
            [["input", -1], ["output", 0], ["input", -4]],
            [["output", -2], ["input", 2], ["output", 3]],
        ],
    ),
    "_translate_pydantic_field_constraints": (
        "DSPy converts field constraint keyword arguments to a human-readable string. For each ordered keyword dictionary, give exactly the resulting constraint string.",
        [
            [
                {"gt": 0, "lt": 9},
                {"min_length": 1, "desc": "short"},
                {"multiple_of": 3},
            ],
            [
                {"pattern": "m.*"},
                {"ge": 2, "le": 5},
                {"max_length": 6, "min_length": 2},
            ],
        ],
    ),
    "DataLoader.train_test_split": (
        "DSPy's DataLoader.train_test_split is given [dataset length, train_size, test_size], with null test_size meaning omitted. Give [number in train, number in test] or the exception class name.",
        [
            [[7, 0.5, None], [8, 3, 2], [5, 4, 0.6]],
            [[10, 0.34, 0.34], [9, 0.8, None], [4, 1.0, None]],
        ],
    ),
    "batch": (
        "DSPy splits the given sequence into batches. For each [sequence, batch size, provide_offset], give the complete iterator contents as JSON (a tuple is represented by an array).",
        [
            [[[2, 1, 4], 2, True], [[5, 4], 3, False], [[], 2, True]],
            [[["x", "y", "z", "w"], 3, True], [[3, 1, 2], 1, False], [["q"], 2, True]],
        ],
    ),
    "zipstar": (
        "DSPy's zipstar transposes each collection of rows with lazy=False. Give the resulting arrays, or the exception class name if a row is too short.",
        [
            [[[1, 2], [3, 4]], [[1], [2, 3]], [[1, 2], [3]]],
            [[[], [7]], [], [["a", "b", "c"], ["d", "e", "f"]]],
        ],
    ),
    "groupby_first_item": (
        "DSPy groups each collection by the first element in each row. Give the resulting ordinary JSON dictionary of groups and values.",
        [
            [[["a", 1], ["b", 2, 3], ["a", 4]], [["x"]], []],
            [[["k", 2, 3], ["k", 4, 5]], [["p", "q"]], [["a"], ["a", 1], ["b", 3]]],
        ],
    ),
    "lengths2offsets": (
        "Given successive lengths, DSPy emits an offset pair for each element. Give the full sequence of pairs for each input list as JSON arrays.",
        [[[2, 0, 3], [1, 4], []], [[0, 0, 4], [3], [5, 2, 0, 1]]],
    ),
}

PREFIX = """import json, dspy
from dspy.primitives.prediction import Completions
from dspy.predict.aggregation import majority
from dspy.evaluate.metrics import normalize_text,answer_exact_match,hotpot_f1_score
from dspy.signatures.signature import infer_prefix
from dspy.signatures.field import _translate_pydantic_field_constraints
from dspy.datasets.dataloader import DataLoader
from dspy.dsp.utils.utils import batch,zipstar,groupby_first_item,lengths2offsets
def labels(x):
    ex=dspy.Example(**dict.fromkeys(x[0],1))
    return (ex if x[1] is None else ex.with_inputs(*x[1])).labels().keys()
def split_size(x):
    v=DataLoader().train_test_split(list(range(x[0])),train_size=x[1],test_size=x[2],random_state=19)
    return [len(v['train']),len(v['test'])]
def insert(x):
    sig=dspy.Signature('a, b -> u, v')
    return list(sig.insert(x[1],'t',dspy.InputField() if x[0]=='input' else dspy.OutputField(),str).fields)
"""
EXPR = {
    "Example.keys": "dspy.Example(**dict.fromkeys(x[0],1)).keys(include_dspy=x[1])",
    "Example.labels": "labels(x)",
    "Prediction.from_completions": "dspy.Prediction.from_completions(x).toDict()",
    "Completions.__getitem__": "Completions(x[0])[x[1]].toDict()",
    "majority": "majority([{'answer':s} for s in x],field='answer').answer",
    "normalize_text": "normalize_text(x)",
    "answer_exact_match": "bool(answer_exact_match(dspy.Example(answer=x[1]),dspy.Prediction(answer=x[0]),frac=x[2]))",
    "hotpot_f1_score": "round(hotpot_f1_score(*x),3)",
    "infer_prefix": "infer_prefix(x)",
    "Signature.insert": "insert(x)",
    "_translate_pydantic_field_constraints": "_translate_pydantic_field_constraints(**x)",
    "DataLoader.train_test_split": "split_size(x)",
    "batch": "list(batch(*x))",
    "zipstar": "zipstar(x)",
    "groupby_first_item": "dict(groupby_first_item(x))",
    "lengths2offsets": "list(lengths2offsets(x))",
}


async def output():
    program = (
        PREFIX
        + "\nfn={"
        + ", ".join(repr(k) + ":lambda x:" + v for k, v in EXPR.items())
        + "}\n"
    )
    program += "data=" + repr({k: v[1] for k, v in CASES.items()}) + "\n"
    program += """def observe(k,x):
    try: return fn[k](x)
    except (IndexError, AssertionError, ValueError) as e: return type(e).__name__
print('RULE_OUTPUT='+json.dumps({k:[[observe(k,x) for x in group] for group in groups] for k,groups in data.items()}))
"""
    r = await sandbox.run("dspy", program, timeout=120)
    if r.code:
        raise ValueError(r.text[-1800:])
    rows = [line for line in r.out.splitlines() if line.startswith("RULE_OUTPUT=")]
    if len(rows) != 1:
        raise ValueError("Missing reference output")
    return json.loads(rows[0].removeprefix("RULE_OUTPUT="))


async def prepare(root, frame):
    a, b = await asyncio.gather(output(), output())
    if a != b or set(a) != set(frame) or set(a) != set(CASES):
        raise ValueError("Unstable or mismatched DSPy oracle")
    qs = {}
    for k, (stem, groups) in CASES.items():
        if len(groups) != 2 or len(a[k]) != 2 or any(len(x) != 3 for x in a[k]):
            raise ValueError("Incorrect number of cases")
        for i, (x, y) in enumerate(zip(groups, a[k], strict=True)):
            msg = (
                stem
                + "\nInputs in order: "
                + json.dumps(x, ensure_ascii=False)
                + ".\nAnswer with a JSON array of exactly three results, in input order."
            )
            qs[f"{k}-{i}"] = {"family": k, "inputs": x, "question": msg, "expected": y}
    freeze(root / "questions.json", qs)
    return qs
