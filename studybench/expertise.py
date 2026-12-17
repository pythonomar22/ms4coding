"""Expertise: the weighted area under accuracy vs. inference compute (paper, Appendix C)."""
from .config import EXPERTISE_ANCHOR_TOKENS


def expertise(points: list[tuple[float, float]], anchor: float = EXPERTISE_ANCHOR_TOKENS) -> float:
    """Expertise of (tokens, score) points, one per inference budget.

    On the axis x = log10(tokens / anchor), x >= 0, the weight density w(x) = ln(10) 10^-x halves
    with every doubling of compute, so the weight beyond `tokens` is min(1, anchor / tokens).
    Performance at a cost is the best score reached at or below it: zero before the cheapest
    point and carried forward after the last.

    The paper's worked example (Appendix C):
    >>> round(expertise([(5e3, 10), (1e4, 20), (2e4, 30), (1e5, 40)]), 1)
    10.8
    """
    points = sorted(points)
    tail = [1.0 if tokens <= anchor else anchor / tokens for tokens, _ in points] + [0.0]
    best = total = 0.0
    for i, (_, score) in enumerate(points):
        best = max(best, score)
        total += best * (tail[i] - tail[i + 1])
    return total
