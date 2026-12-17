"""Separate practice inputs from new cases before asking the student about either."""
from itertools import combinations, product

from ...practice.contracts import canon
from .source import order


def get(row, pair, field="outputs"):
    return [row[field][i] for i in pair]


def same(xs):
    a, b = xs
    return canon(a) == canon(b)


def split(row):
    """Each block needs disjoint changed and unchanged pairs, plus a verified intervention."""
    ranked = sorted(range(len(row["values"])), key=lambda i: order(f'{row["id"]}/{i}'))
    pairs = {True: [], False: []}
    for pair in combinations(ranked, 2):
        outputs = get(row, pair)
        if canon(outputs) != canon(get(row, pair, "values")):
            pairs[same(outputs)].append(pair)
    if min(map(len, pairs.values())) < 2 or len(row["affected"]) < 2:
        return None
    blocks = []
    for x, y in product(pairs[True], pairs[False]):
        indices = frozenset(x + y)
        if len(indices) == 4 and not indices.isdisjoint(row["affected"]):
            blocks.append((indices, (x, y)))
    for first, a in blocks:
        for second, b in blocks:
            if not first.isdisjoint(second):
                continue
            coin = int(order(row["id"])[:4], 16)
            return dict(practice=a[::-1] if coin & 1 else a,
                        reserved=b[::-1] if coin & 2 else b,
                        ordinary=(coin >> 2) & 1, member=(coin >> 3) & 1)
    return None


def misconception(row, answers):
    """Select only demonstrated mistakes, preferring errors in the relation between two outcomes."""
    if answers is None:
        return None
    errors = []
    for i, pair in enumerate(row["practice"]):
        gold = get(row, pair)
        guess = answers[i]
        if canon(guess) != canon(gold):
            errors.append((same(guess) == same(gold), i))
    return min(errors)[1] if errors else None
