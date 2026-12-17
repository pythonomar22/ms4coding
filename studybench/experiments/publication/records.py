"""Read the saved December runs. No inference, no regrading, no test questions or answer text exported.

Only the frozen baseline and exam arms used in looks 9-11 plus named development arms are included.
Check the actual trial
metadata. Keep every rollout of the question together, including zeros. Do not take intersections
silently if a question or grade is missing.
"""
from collections import defaultdict
from pathlib import Path

try:
    from orjson import loads
except ImportError:
    from json import loads

from ...config import CODEBASES, MODEL, PAID_MODEL, ROOT, tool_calls

JUDGE = "codex:gpt-6.1-terra"
DEV = ("commerce", "openbot")
EXAM = (*DEV, "dspy", "openclaw")
FIRST = ("direct", "k5")
ALL = (*FIRST, "k20")
BOOK = "notes+questions"

# Each run includes different splits in different directories. A given budget is read once.
# (model, search keys, scripted pages, [(development run stem, budgets)])
DEV_ARMS = {
    "base": ("base", None, 0, [("base", FIRST), ("base-k20", ("k20",))]),
    "sheet": ("base", None, 0, [("base", FIRST), ("base-k20", ("k20",))]),
    "sheet2": ("base", None, 0, [("base2", FIRST)]),
    "sheet3": ("base", None, 0, [("base3", FIRST)]),
    "f2": ("f2", None, 0, [("f2", FIRST)]),
    "recite": ("recite", None, 0, [("recite", FIRST)]),
    "recipe": ("recipe", None, 0, [("recipe", FIRST), ("recipe-k20", ("k20",))]),
    "long": ("long", None, 0, [("long", FIRST), ("long-k20", ("k20",))]),
    "quote": ("quote", None, 0, [("code", FIRST)]),
    "base_code": ("base", "code", 1, [("nbcode-base", ("k5",))]),
    "base_notes": ("base", "notes", 1, [("nbnotes-base", ("k5",))]),
    "base_questions": ("base", "questions", 1, [("nbq-base", ("k5",))]),
    "base_book": ("base", BOOK, 1, [("nbf-base", ("k5",)), ("nbf-base-k20", ("k20",))]),
    "base_two_pages": ("base", BOOK, 2, [("nbf2-base", ("k5",))]),
    "base_three_pages": ("base", BOOK, 3, [("nbf3-base", ("k5",))]),
    "long_code": ("long", "code", 1, [("nbcode-long", ("k5",))]),
    "long_book": ("long", BOOK, 1, [("nbf-long", ("k5",)), ("nbf-long-k20", ("k20",)), ("nbf1-long", ("k1",))]),
    "recite_book": ("recite", BOOK, 1, [("nbf-recite", ("k5",))]),
    "recipe_book": ("recipe", BOOK, 1, [("nbf-recipe", ("k5",)), ("nbf-recipe-k20", ("k20",))]),
    "quote_book": ("quote", BOOK, 1, [("nbf-code", ("k5",))]),
    "quote_then_long": ("code-long", BOOK, 1, [("codelong", FIRST), ("codelong-k20", ("k20",))]),
    "long_then_quote": ("long-code", BOOK, 1, [("longcode", FIRST)]),
}
EXAM_ARMS = {
    "base": ("base", None, 0, [("base", FIRST), ("base-k20", ("k20",))]),
    "sheet": ("base", None, 0, [("base", FIRST), ("base-k20", ("k20",))]),
    "f2": ("f2", None, 0, [("f2", FIRST)]),
    "recite": ("recite", None, 0, [("recite", FIRST)]),
    "recipe": ("recipe", None, 0, [("recipe", FIRST), ("recipe-k20", ("k20",))]),
}


def checkpoint(model, cb):
    if model == "base":
        return ""
    recite = "recite2" if cb == "commerce" else "recite" if model == "recite" else "recite-ob"
    label = {"recite": recite, "recipe": {"commerce": "recite2-taught7", "openbot": "recite-ob-taught3"}.get(cb, "recipe"),
             "long": recite + "-long", "quote": recite + "-code", "code-long": recite + "-code-long",
             "long-code": recite + "-long-code", "f2": "f2"}[model]
    return f"study-{label}-{cb}"


def run_name(stem, split, cb):
    if split == "test":
        return f"test-{stem}-e90"
    prefix = "dev" if split == "dev" else "dev-b" if stem in ("f2", "recite", "recipe") else "devb"
    if stem in ("recite", "recipe"):
        stem = checkpoint(stem, cb).removeprefix("study-").removesuffix("-" + cb)
    return f"{prefix}-{stem}-e90"


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def read(exam=False, inspect_dev=None, arms=None):
    """Cells by arm, budget, question. Optional diagnostics see only dev records."""
    if exam and inspect_dev:
        raise ValueError("No transcript diagnostics on the exams")
    configs = EXAM_ARMS if exam else DEV_ARMS
    splits = ("test",) if exam else ("dev", "dev-b")
    refs, samplers, cells = {}, {}, {}
    for name in arms or configs:
        model, keys, pages, runs = configs[name]
        condition = "cheatsheet" if name.startswith("sheet") else "nostudy"
        repos = EXAM if exam else DEV[:1] if name in ("quote_then_long", "long_then_quote") else DEV
        n = 5 if name == "recite" and not exam else 3
        cells[name] = {}
        for stem, budgets in runs:
            for budget in budgets:
                cells[name][budget] = {}
                for split in splits:
                    for cb in repos:
                        run = ROOT / "runs" / run_name(stem, split, cb)
                        folder = Path(cb) / condition / budget
                        graded = run / "grades" / "codex_gpt-6.1-terra" / folder
                        paths = sorted((run / "trials" / folder).glob("*.json"))
                        nq = 50 if exam else {("dev", "commerce"): 42, ("dev", "openbot"): 43,
                                              ("dev-b", "commerce"): 41, ("dev-b", "openbot"): 36}[split, cb]
                        require(len(paths) == n * nq, f"{run.name} {folder} expected {n * nq}, got {len(paths)}")
                        batch = defaultdict(dict)
                        for path in paths:
                            t, g = loads(path.read_bytes()), loads((graded / path.name).read_bytes())
                            ident = (split, cb, t["topic"], t["question_id"])
                            i = t["rollout"]
                            err = f"{run.name} {folder} metadata or grade mismatch"
                            require(path.name == f"{ident[-1]}__r{i}.json", err)
                            require((t["exam"], t["codebase"], t["commit"], t["condition"], t["budget"], t["harness"])
                                    == (split, cb, CODEBASES[cb].commit, condition, budget, 2), err)
                            require(t["max_tool_calls"] == tool_calls(budget) >= t["tool_calls"], err)
                            require(g["judge"] == JUDGE and 0 <= g["score"] <= 100, err)
                            require(not any(t.get(k) is not None for k in
                                            ("effort", "answerer", "opener", "temperature", "top_p", "top_k")), err)
                            require(t.get("notebook") == keys and int(t.get("notebook_first") or 0) == pages
                                    and not t.get("notebook_scripted"), err)
                            endpoint, _, sampler = t["model"].partition(";")
                            require(endpoint in (MODEL, PAID_MODEL) and sampler.split("/")[-1] == checkpoint(model, cb)
                                    and bool(sampler) == sampler.startswith("tinker://"), err)
                            require(samplers.setdefault((cb, model), sampler) == sampler, f"mixed samplers in {name} {cb}")
                            if budget == "k20":
                                require(endpoint == PAID_MODEL and t.get("context") == 1_000_000
                                        and t.get("max_output") == 65536, err)
                            else:
                                require(t.get("context") in (None, 65536) and t.get("max_output") is None, err)
                            if exam and budget != "k20":
                                require(endpoint == MODEL, err)
                            calls = t["calls"]
                            require(sum(c["completion_tokens"] for c in calls) == t["output_tokens"]
                                    and sum(c["prompt_tokens"] for c in calls) == t["input_tokens"], err)
                            require(i not in batch[ident] and 0 <= i < n, err)
                            row = dict(score=g["score"], cost=t["output_tokens"] + t["input_tokens"] / 6,
                                       output=t["output_tokens"], empty=int(not t["answer"].strip()),
                                       capped=int(calls[-1]["finish_reason"] == "length"), tools=t["tool_calls"],
                                       paid=int(endpoint == PAID_MODEL), elided=calls[-1].get("elided_tool_outputs", 0))
                            require(not row["empty"] or row["score"] == 0, err)
                            if inspect_dev:
                                row.update(inspect_dev(t, g))
                            batch[ident][i] = row
                        require(len(batch) == nq and all(len(v) == n for v in batch.values()), err)
                        require(refs.setdefault((split, cb), set(batch)) == set(batch), f"unpaired {run.name}")
                        cells[name][budget].update({k: [v[i] for i in range(n)] for k, v in batch.items()})
    return cells
