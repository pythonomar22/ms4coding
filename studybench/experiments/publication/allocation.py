"""Development only. Which existing practice questions help search at fixed text budgets?

Hold the notes and the underlying source windows fixed. Randomize the order of study groups
and the order of questions within each. Compare taking whole groups, a random sample across
the repository, and one question per group before taking a second. Every selection uses the
same cap on the number of retained, tokenized search terms before copying to windows.
This is index ablation, not a controlled experiment in the cost of generating new questions.
"""
from collections import defaultdict
import itertools
import json
import random
from statistics import fmean

from ...notebook import Notebook, tokens
from .records import DEV, ROOT
from .retrieval import material, scored, summarize


def orders(ids, group, seed):
    rng = random.Random(seed)
    groups = defaultdict(list)
    for k in ids:
        groups[group[k]].append(k)
    lists = list(groups.values())
    rng.shuffle(lists)
    for items in lists:
        rng.shuffle(items)
    flat = list(itertools.chain.from_iterable(lists))
    uniform = sorted(ids)
    rng.shuffle(uniform)
    breadth = [k for row in itertools.zip_longest(*lists) for k in row if k is not None]
    return {"whole_groups": flat, "uniform": uniform, "round_robin": breadth}


def take(order, cost, budget):
    chosen = []
    for i in order:
        if cost[i] <= budget:
            chosen.append(i)
            budget -= cost[i]
    return chosen


def run(cb):
    chunks, keys, qs = material(cb)
    directory = ROOT / "runs" / "study" / cb
    group = {q["id"]: q["group"] for q in map(json.loads, (directory/"questions.jsonl").read_bytes().splitlines())}
    pool = {k["id"]: k for k in keys if k["id"] in group}
    notes = [k for k in keys if k["id"] not in pool]
    cost = {i: len(tokens(k["text"])) for i, k in pool.items()}
    total = sum(cost.values())
    result = {"practice_terms": total, "groups": len(set(group.values())), "questions": len(pool)}
    for fraction in (.10, .30):
        draws = defaultdict(list)
        cap = int(fraction * total)
        for seed in range(3):
            for name, order in orders(pool, group, seed).items():
                subset = take(order, cost, cap)
                selection = [pool[i] for i in subset]
                book = Notebook(chunks, notes + selection)
                detail = dict(terms=sum(cost[i] for i in subset), groups=len({group[i] for i in subset}),
                              files=len({span[0] for k in selection for span in k["spans"]}),
                              questions=len(selection), keyed_windows=sum(map(bool, book.keyed)))
                detail.update(summarize(scored(book, qs)))
                draws[name].append(detail)
        result[str(fraction)] = {k: {field: fmean(r[field] for r in rows) for field in rows[0]}
                                 | {"page_one_by_draw": [r["1"] for r in rows]} for k, rows in draws.items()}
    return result


if __name__ == "__main__":
    print(json.dumps({cb: run(cb) for cb in DEV}, indent=2))
