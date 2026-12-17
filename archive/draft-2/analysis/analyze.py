"""Reproduce the main comparisons from the anonymous numerical export. Requires NumPy."""
import csv
import gzip
import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SIZES = {
    "four": {"commerce": 50, "openbot": 50, "dspy": 50, "openclaw": 50},
    "released": {"dspy": 30, "openclaw": 20},
    "controls": {"commerce": 50, "openbot": 50},
}
MODELS = ("base", "sheet", "adapter")
POLICIES = ("direct", "k5", "k20")
SHORT = ("brief", "cap", "text", "predict")
FIELDS = ("score", "input", "output", "cached", "calls", "empty", "capped", "shown",
          "names", "recalled", "eligible", "ran", "topic", "initial", "prior_overlap", "blind")


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def load():
    """Every question must have three distinct trials in every applicable cell."""
    data = defaultdict(lambda: defaultdict(lambda: defaultdict(lambda: defaultdict(dict))))
    grid = {(m, "ordinary", p) for m in MODELS for p in POLICIES}
    control_grid = (grid | {(m, "ordinary", p) for m in MODELS for p in SHORT}
                    | {(m, s, p) for m in ("base", "adapter") for s in ("source", "expanded")
                       for p in ("k5", "k20")})
    stages = {(m, "ordinary", p) for m in ("early", "recitation", "distill5")
              for p in (POLICIES if m == "distill5" else POLICIES[:2])}
    grids = {"four": grid | stages, "released": grid, "controls": control_grid}
    topics, ids = {}, defaultdict(dict)
    with gzip.open(HERE / "measurements.csv.gz", "rt") as f:
        for r in csv.DictReader(f):
            name, repo, q = r["set"], r["repo"], int(r["item"])
            key = r["model"], r["search"], r["policy"]
            trial = int(r["trial"])
            cell = data[name][repo][key][q]
            require(trial not in cell, "Duplicate trial")
            require(topics.setdefault((name, repo, q), r["topic"]) == r["topic"], "Topic mismatch")
            values = {k: float(r[k]) for k in FIELDS if r[k] != ""}
            require(0 <= values["cached"] <= values["input"] and values["output"] >= 0, "Token count error")
            require(values["empty"] in (0, 1) and values["capped"] in (0, 1), "Flag error")
            require(0 <= values["score"] <= 100, "Score out of range")
            require(0 <= values["calls"] <= {"k5": 5, "k20": 20}.get(r["policy"], 0), "Exceeded call limit")
            require(not values["empty"] or not values["score"], "Nonzero grade on empty answer")
            values["perfect"] = float(values["score"] == 100)
            if "ran" in values:
                require(values["ran"] in (0, 1) and values["eligible"] in (0, 1)
                        and values["ran"] <= values["eligible"], "Execution flag error")
                values["passed_credit"] = values["ran"]*values["score"]
                values["passed_perfect"] = values["ran"]*values["perfect"]
            if name == "controls" and key[0] == "adapter" and key[1] != "ordinary" and key[2] == "k5":
                require(bool(r["repeat"]) == (trial == 0), "Repeated grade missing or extra")
                values["first"] = 3*values["score"] if trial == 0 else 0.
                values["regrade"] = 3*float(r["repeat"]) if trial == 0 else 0.
                values["regrade_mae"] = abs(values["first"]-values["regrade"])
            cell[trial] = values
    require(data.keys() == SIZES.keys(), "Missing set")
    for name, repos in SIZES.items():
        require(data[name].keys() == repos.keys(), "Missing repository")
        for repo, n in repos.items():
            cells = data[name][repo]
            require(cells.keys() == grids[name], "Grid mismatch")
            questions = list(sorted(cells["base", "ordinary", "direct"]))
            require(len(questions) == n, "Incorrect item count")
            ids[name][repo] = questions
            for key, cell in cells.items():
                require(sorted(cell) == questions, "Unpaired questions")
                require(all(set(t) == {0, 1, 2} for t in cell.values()), "Incomplete trials")
                # Average trials within a question before drawing bootstrap samples.
                trials = [cell[q][i] for q in questions for i in range(3)]
                require(all(t.keys() == trials[0].keys() for t in trials), "Missing measurements")
                cells[key] = {f: np.array([t[f] for t in trials]).reshape(n, 3).mean(axis=1)
                              for f in trials[0]}
    return data, ids


def question_draws(sizes):
    """Match the original within-repository resampling order."""
    rng = random.Random(0)
    draws = {r: np.empty((4000, n), dtype=int) for r, n in sizes.items()}
    for i in range(4000):
        for r, n in sizes.items():
            draws[r][i] = np.bincount([rng.randrange(n) for _ in range(n)], minlength=n)
    # First row is the point estimate. Use the same draws across systems and budgets.
    return {r: np.vstack([np.ones(n), draws[r]]) / n for r, n in sizes.items()}


def weights(name):
    sizes = SIZES[name]
    if name != "controls":
        return question_draws(sizes)
    rng = np.random.default_rng(20261211)
    return {r: np.vstack([np.ones(n), rng.multinomial(n, np.full(n, 1/n), size=10000)]) / n
            for r, n in sizes.items()}


def interval(x):
    if len(x) == 4001:
        lo, hi = np.sort(x[1:])[[100, 3899]]
    elif len(x) == 2001:
        lo, hi = np.sort(x[1:])[[50, 1949]]
    else:
        lo, hi = np.quantile(x[1:], [.025, .975])
    return list(map(float, (x[0], lo, hi)))


def expertise(cost, score, anchor=3000, *, log_high=None):
    """Integrate the best affordable mean score, with zero below the first policy.

    With log_high, give every doubling in [anchor, log_high] equal weight.
    Both estimators integrate the same step function. Neither interpolates scores.
    """
    ix = np.argsort(cost, axis=1)
    ordered = np.take_along_axis(cost, ix, axis=1)
    if log_high is None:
        tail = np.minimum(1., anchor / ordered)
    else:
        require(log_high > anchor > 0, "Invalid log-budget range")
        tail = np.clip(np.log(log_high / ordered) / np.log(log_high / anchor), 0., 1.)
    best = np.maximum.accumulate(np.take_along_axis(score, ix, axis=1), axis=1)
    return -(best * np.diff(tail, axis=1, append=0.)).sum(axis=1)


def matched_budget(cost, score, limit, *, plan=False):
    """Solve the single mean-cost constraint by enumerating pure policies and crossing pairs."""
    low = cost <= limit
    require(low.any(1).all(), "No affordable policy")
    affordable = np.where(low, score, -np.inf)
    best = affordable.max(axis=1)
    if plan:
        allocation = np.eye(cost.shape[1])[affordable.argmax(axis=1)]
    for i in range(cost.shape[1]):
        for j in range(cost.shape[1]):
            q = low[:, i] & ~low[:, j]
            if not np.any(q):
                continue
            p = (limit - cost[q, i]) / (cost[q, j] - cost[q, i])
            candidate = (1-p) * score[q, i] + p * score[q, j]
            if plan:
                better = candidate > best[q]
                rows = np.flatnonzero(q)[better]
                allocation[rows] = 0
                allocation[rows, i] = 1-p[better]
                allocation[rows, j] = p[better]
            best[q] = np.maximum(best[q], candidate)
    if plan:
        return allocation
    return best


def cost_for_score(cost, score, target, *, plan=False):
    """Minimize mean cost at a specified mean score without extrapolating.

    Maximize negative cost subject to negative score at most -target. This
    is the same two-policy optimization as matched_budget, with axes exchanged.
    Fail on an unreachable target rather than dropping a draw.
    """
    require((score.max(axis=1) >= target).all(), "Unreachable target score")
    value = matched_budget(-score, -cost, -target, plan=plan)
    return value if plan else -value


def conditions(policies, search):
    """All closed-book outcomes are shared across the three search comparisons."""
    return [(search if p in POLICIES[1:] else "ordinary", p) for p in policies]


def heldout_topics(repos, search, limit, *, match_score=False, capped=None):
    """Fit policy probabilities on the other topics in the same repository.

    Report the expected score and cost of that lottery on each held-out topic.
    Costs can differ from the training allowance. No grade from a held-out
    topic is used to select its probabilities.
    """
    optimizer = cost_for_score if match_score else matched_budget
    answer = {}
    for model in ("base", "adapter"):
        values = []
        for repo, cells in repos.items():
            topic = cells[model, "ordinary", "direct"]["topic"]
            data = [cells[model, s, p] for s, p in conditions(POLICIES+SHORT, search)]
            score = np.column_stack([d["score"] for d in data])
            cost = np.column_stack([d["output"] + d["input"]/6 for d in data])
            if capped is not None:
                extra = capped[repo, model, search]
                score = np.column_stack((score, extra[:, :, 0]))
                cost = np.column_stack((cost, extra[:, :, 1]))
            for label in np.unique(topic):
                test = topic == label
                train_c = cost[~test].mean(axis=0, keepdims=True)
                train_s = score[~test].mean(axis=0, keepdims=True)
                prob = optimizer(train_c, train_s, limit, plan=True)[0]
                require(np.all(prob >= 0) and np.isclose(prob.sum(), 1), "Invalid probabilities")
                if match_score:
                    require(train_s[0] @ prob >= limit - 1e-6, "Score target missed on fitting data")
                else:
                    require(train_c[0] @ prob <= limit + 1e-6, "Training budget exceeded")
                values.extend(zip(score[test] @ prob, cost[test] @ prob))
        answer[model] = dict(zip(("score", "cost"), map(float, np.mean(values, axis=0))))
    answer["gap"] = answer["adapter"]["score"] - answer["base"]["score"]
    return answer


def index_coverage(ids, w):
    """Average span fractions within each question before pooling or resampling."""
    trials = defaultdict(dict)
    methods = ("raw", "production", "notes", "questions", "through_round_2",
               "full", "rotated", "shuffled", "file_masked")
    with gzip.open(HERE / "retrieval.csv.gz", "rt") as f:
        for row in csv.DictReader(f):
            repo, q, label = row["repo"], int(row["item"]), row["index"]
            require(q in ids[repo] and label in methods, "Unknown query or index")
            entry = trials[repo, q, label]
            n, one, five = map(int, (row["spans"], row["page1"], row["page5"]))
            require(n > 0 and 0 <= one <= five <= n, "Invalid retrieval counts")
            require(row["seed"] not in entry, "Duplicated retrieval trial")
            entry[row["seed"]] = (one*100/n, five*100/n)
    estimates = {}
    table = {}
    for label in methods:
        seeds = {"0", "1", "2"} if label in ("rotated", "shuffled") else {""}
        blocks = []
        rec = table[label] = {}
        for repo, qs in ids.items():
            items = [trials[repo, q, label] for q in qs]
            require(all(item.keys() == seeds for item in items), "Missing retrieval trial")
            values = np.array([np.mean(list(item.values()), axis=0) for item in items])
            blocks.append(w[repo] @ values)
            rec[repo] = list(map(float, values.mean(axis=0)))
        estimates[label] = np.mean(blocks, axis=0)
        for k, key in enumerate(("page1", "page5")):
            rec[key] = interval(estimates[label][:, k])
    for label in methods:
        for k, key in enumerate(("page1", "page5")):
            table[label][key+"_vs_full"] = interval((estimates[label]-estimates["full"])[:, k])
    return table


def study_costs(draw):
    """Uncached list prices on the controls, conditional on logged study costs.

    All costs here are USD per 1,000 requests. Refit the score-constrained
    policies at the actual price ratio in each paired question resample.
    """
    preparation = json.loads((HERE / "preparation.json").read_text())
    require(preparation.keys() == SIZES["four"].keys(), "Missing preparation totals")
    result = {}
    for repo in draw:
        counts = preparation[repo]
        cost = (.15*counts["input"] + .50*counts["output"] + .75*counts["training"])/1e6
        prices = result[repo] = {"recorded_usd": cost}

        def compare(label, base, adapter):
            savings = base - adapter
            rates = prices[label] = {"base": interval(base), "adapter": interval(adapter),
                                     "usd_saved_per_1000": interval(savings)}
            if savings[0] > 0:
                rates["requests"] = float(1000*cost / savings[0])

        def charge(cell):
            return (.15*cell["input"] + .50*cell["output"])/1000

        for policy in ("direct", "brief", "k5", "k20"):
            compare(policy, *(charge(draw[repo][m, "ordinary", policy]) for m in ("base", "adapter")))
        # Both search options are available to the original model without study.
        for search in ("ordinary", "source"):
            charges = []
            for model in ("base", "adapter"):
                cells = [draw[repo][model, s, p] for s, p in conditions(POLICIES+SHORT, search)]
                dollars = np.column_stack([charge(cell) for cell in cells])
                scores = np.column_stack([cell["score"] for cell in cells])
                charges.append(cost_for_score(dollars, scores, 50))
            compare("target50_" + search, *charges)
    return result


def capped_turns(questions, w):
    grid = {(s, t, m) for s in ("standard", "visible") for t in ("ordinary", "source", "expanded")
            for m in ("base", "adapter")}
    data = {k: {r: {} for r in questions} for k in grid}
    with gzip.open(HERE / "ceilings.csv.gz", "rt") as f:
        for row in csv.DictReader(f):
            key = row["start"], row["search"], row["model"]
            pairs = data[key][row["repo"]]
            q = int(row["item"]), int(row["trial"])
            require(q not in pairs and 0 < float(row["cost"]) <= 20000, "Trial or ceiling error")
            require(0 <= float(row["score"]) <= 100 and row["empty"] in ("0", "1")
                    and row["capped"] in ("0", "1"), "Invalid ceiling result")
            require(not int(row["empty"]) or not float(row["score"]), "Grade on empty ceiling response")
            pairs[q] = [float(row[k]) for k in ("score", "cost", "empty", "capped")]
    out, scores, extra = {}, {}, defaultdict(list)
    for key, by_repo in sorted(data.items()):
        scores[key] = 0
        totals = np.zeros(4)
        for r, pairs in by_repo.items():
            qs = [(q, t) for q in questions[r] for t in range(3)]
            require(set(qs) == set(pairs), "Incomplete ceiling experiment")
            measured = np.array([pairs[q] for q in qs]).reshape(-1, 3, 4)
            means = measured.mean(axis=1)
            scores[key] += w[r] @ means[:, 0] / len(by_repo)
            extra[r, key[2], key[1]].append(means[:, :2])
            totals += measured.sum(axis=(0, 1))
        out["/".join(key)] = dict(score=totals[0]/300, cost=totals[1]/300,
                                   empty=int(totals[2]), capped=int(totals[3]))
    for s, t, m in sorted(data):
        if m == "adapter":
            out[f"{s}/{t}/gap"] = interval(scores[s, t, m] - scores[s, t, "base"])
    # Item x start (standard, visible) x (score, cost). Keep the original question pairing.
    return out, {key: np.stack(parts, axis=1) for key, parts in extra.items()}


def additional_policies(repos, w, point, capped):
    """Cross access to search with policy choice, then repeat the optimizations with capped turns."""
    results = {}
    for search in ("ordinary", "source", "expanded"):
        table = results[search] = {"expertise": {}, "budgets": {}, "targets": {}}
        policies = {}
        for repo in repos:
            for model in ("base", "adapter"):
                cost, score = point(repo, model, POLICIES+SHORT, 1/6, search)
                extra = capped[repo, model, search]
                policies[repo, model] = (np.column_stack((cost, w[repo] @ extra[:, :, 1])),
                                         np.column_stack((score, w[repo] @ extra[:, :, 0])))
        # The first three columns are direct, k5 and k20. Four cheap direct policies follow,
        # then the two capped five-call variants. Use the same menu for both agents.
        for label, cols in (("tools", slice(1, 3)), ("original", slice(3)),
                            ("seven", slice(7)), ("nine", slice(9))):
            by_model = {}
            for model in ("base", "adapter"):
                means = []
                for repo in repos:
                    cost, score = policies[repo, model]
                    means.append(expertise(cost[:, cols], score[:, cols]))
                by_model[model] = np.mean(means, axis=0)
            by_model["gap"] = by_model["adapter"] - by_model["base"]
            table["expertise"][label] = {k: interval(v) for k, v in by_model.items()}
        for key, optimize, limits in (("budgets", matched_budget, (10000, 20000, 40000, 80000)),
                                      ("targets", cost_for_score, (30, 40, 50, 60))):
            target = key == "targets"
            for limit in limits:
                b, a = (np.mean([optimize(*policies[r, m], limit) for r in repos], axis=0)
                        for m in ("base", "adapter"))
                row = dict(base=interval(b), adapter=interval(a),
                           heldout=heldout_topics(repos, search, limit, match_score=target, capped=capped))
                if target:
                    row["percent_saved"] = interval(100*(b-a)/b)
                else:
                    row["gap"] = interval(a-b)
                table[key][str(limit)] = row
    return results


def common_evidence(repos, ids, w):
    """Credit on claims for which all three trials of both agents saw every cited line.

    This is a descriptive split by a post-treatment observation. The agents
    may retrieve different additional material. A claim is never a sampling unit.
    """
    groups = defaultdict(dict)
    conditions = {(s, p) for s in ("ordinary", "source", "expanded") for p in ("k5", "k20")}
    arms = [(m, i) for m in ("base", "adapter") for i in range(3)]
    with gzip.open(HERE / "claims.csv.gz", "rt") as stream:
        for r in csv.DictReader(stream):
            s, p, m, i = r["search"], r["policy"], r["model"], int(r["trial"])
            require((s, p) in conditions and (m, i) in arms, "Unexpected condition")
            key = r["repo"], int(r["item"]), s, p, m, i
            claim, weight, grade = int(r["claim"]), int(r["weight"]), float(r["grade"])
            full, half = int(r["complete"]), int(r["covered"])
            require(0 <= full <= half <= 1 and grade in (0, .5, 1) and weight > 0, "Invalid claim")
            require(claim not in groups[key], "Duplicate claim")
            groups[key][claim] = weight, grade, full, half

    out, counts = {}, {}
    for s, p in sorted(conditions):
        total = None
        for repo in repos:
            rows = []
            for ix, item in enumerate(ids[repo]):
                trials = [groups.pop((repo, item, s, p, m, i)) for m, i in arms]
                order = sorted(trials[0])
                require(all(sorted(t) == order for t in trials), "Claim pairing mismatch")
                raw = np.array([[t[k] for k in order] for t in trials])
                points = raw[0, :, 0]
                require(np.all(raw[:, :, 0] == points) and points.sum() == 100, "Incorrect weights")
                require(counts.setdefault((repo, item), list(points)) == list(points), "Rubric changed")
                grades = raw[:, :, 1].reshape(2, 3, -1).mean(axis=1)
                scores = grades @ points
                for j, m in enumerate(("base", "adapter")):
                    require(abs(scores[j] - repos[repo][m, s, p]["score"][ix]) < 1e-8,
                            "Claim totals disagree with response-level scores")
                row = []
                for column in (2, 3):
                    included = raw[:, :, column].all(axis=0)
                    selected = points * included
                    a, b = grades @ selected
                    row.extend([included.any(), included.sum(), selected.sum(), a, b,
                                (scores[1] - scores[0]) - (b - a)])
                rows.append(row)
            samples = w[repo] @ np.array(rows, dtype=float) / len(repos)
            total = samples if total is None else total + samples
        for j, rule in enumerate(("complete", "covered")):
            any_claim, n, possible, base, adapter, rest = total[:, 6*j:6*j+6].T
            result = dict(questions=round(float(any_claim[0])*100), claims=round(float(n[0])*100),
                          possible=interval(possible), base=interval(base), adapter=interval(adapter),
                          gap=interval(adapter-base), other_gap=interval(rest))
            # Some resamples have no qualifying five-call claim. Report unnormalized totals for all cells.
            if possible.min() > 0:
                result.update(base_percent=interval(100*base/possible),
                              adapter_percent=interval(100*adapter/possible),
                              gap_percent=interval(100*(adapter-base)/possible))
            out[f"{s}/{p}/{rule}"] = result
    require(not groups and sum(map(len, counts.values())) == 790, "Unexpected evidence records")
    return out


def cluster_or_subset(repos, topic=False, select="all"):
    """Equal repository weight for the control set, even in unequal-sized sensitivity slices."""
    rng = np.random.default_rng(20261211)
    result = defaultdict(float)
    n = 0
    for cells in repos.values():
        a = cells["adapter", "ordinary", "k5"]
        b = cells["base", "ordinary", "k5"]
        expanded = cells["adapter", "expanded", "k5"]
        source = cells["adapter", "source", "k5"]
        subset = {"all": np.ones_like(a["topic"], dtype=bool), "blind": a["blind"] <= 40,
                  "overlap": a["prior_overlap"] <= .6}[select]
        k = int(subset.sum())
        n += k
        index = np.unique(a["topic"][subset], return_inverse=True)[1] if topic else np.arange(k)
        groups = int(index.max()+1)
        counts = rng.multinomial(groups, np.full(groups, 1/groups), size=10000)[:, index]
        w = np.vstack([np.ones(k), counts])
        w = w / w.sum(axis=1, keepdims=True) / len(repos)
        for key, values in (("training", a["score"]-b["score"]), ("expansion", expanded["score"]-source["score"]),
                            ("expanded", expanded["score"]), ("blind", a["blind"])):
            result[key] += w @ values[subset]
    return {"questions": n, **{k: interval(v) for k, v in result.items()}}


def development_comparison(pooled):
    """Compare selected development means with the separate control questions.

    Retain the historical 83:79 weighting. Draw independently of the 50:50
    control questions and pair all systems within each panel.
    """
    with gzip.open(HERE / "development.csv.gz", "rt") as f:
        rows = sorted(csv.DictReader(f), key=lambda r: int(r["item"]))
    require([int(r["item"]) for r in rows] == list(range(162)), "Development identifiers")
    weights = np.ones((10001, len(rows)))
    rng = np.random.default_rng(20261211)
    for repo, expected in (("commerce", (42, 41)), ("openbot", (43, 36))):
        ix = [i for i, r in enumerate(rows) if r["repo"] == repo]
        require(tuple(sum(rows[i]["split"] == s for i in ix) for s in ("A", "B")) == expected,
                "Development question count")
        n = len(ix)
        weights[1:, ix] = rng.multinomial(n, np.full(n, 1/n), size=10000)
    np.random.default_rng(6112026).shuffle(weights[1:])
    weights /= len(rows)
    previous, current = {}, {}
    for m, search in (("base", "ordinary"), ("sheet", "ordinary"), ("adapter", "ordinary"),
                      ("base", "source"), ("adapter", "source"),
                      ("base", "expanded"), ("adapter", "expanded")):
        key = m if search == "ordinary" else m + "_" + search
        values = np.array([float(r[key]) for r in rows])
        require(np.all((values>=0) & (values<=100)), "Development score out of bounds")
        previous[key] = weights @ values
        current[key] = pooled((m, search, "k5"))
    for panel in (previous, current):
        for m in ("base", "adapter"):
            panel[m + "_gain"] = panel[m + "_expanded"] - panel[m + "_source"]
        for search in ("ordinary", "source", "expanded"):
            suffix = "" if search == "ordinary" else "_" + search
            panel["gap_" + search] = panel["adapter" + suffix] - panel["base" + suffix]
    return {k: {"development": interval(previous[k]), "controls": interval(current[k]),
                "change": interval(current[k]-previous[k])} for k in previous}


def self_assessment():
    """Reproduce the two policy-gradient comparisons and the separate supervised pilot in Appendix G."""
    with gzip.open(HERE / "development.csv.gz", "rt") as stream:
        items = {int(r["item"]): r["split"] for r in csv.DictReader(stream) if r["repo"] == "commerce"}
    order, cells = {}, defaultdict(dict)
    with gzip.open(HERE / "self_assessment.csv.gz", "rt") as stream:
        for r in csv.DictReader(stream):
            item, split, pos = int(r["item"]), r["split"], int(r["position"])
            original = order.setdefault((split, pos), item)
            require(items.get(item) == split and original == item, "Inconsistent Commerce question")
            cell = cells[r["model"], r["policy"], item]
            trial, score = int(r["trial"]), float(r["score"])
            cost = int(r["input"]) / 6 + int(r["output"])
            require(trial not in cell and 0 <= score <= 100 and cost > 0, "Invalid pilot trial")
            cell[trial] = (score, cost)

    # Each draw uses 42 questions from A and 41 from B. Share it across all five checkpoints.
    positions = [(s, j) for s, count in (("A", 42), ("B", 41)) for j in range(count)]
    require(len(items) == 83 and set(order) == set(positions) and set(order.values()) == set(items),
            "Incomplete pilot panel")
    rng = random.Random(0)
    w = np.ones((2001, len(items)))
    for row in w[1:]:
        sample = rng.choices(range(42), k=42) + rng.choices(range(42, 83), k=41)
        row[:] = np.bincount(sample, minlength=len(items))
    w /= len(items)
    trials = {"recitation": 5, "checks": 5, "weighted": 5, "distilled": 3, "ranked": 3}
    parents = {"checks": "recitation", "weighted": "recitation", "ranked": "distilled"}
    result = {}
    for policy in ("direct", "k5"):
        values = {}
        for model, n in trials.items():
            means = []
            for pos in positions:
                data = cells.pop((model, policy, order[pos]), {})
                require(set(data) == set(range(n)), "Missing pilot trials")
                means.append(np.mean(list(data.values()), axis=0))
            values[model] = w @ means
        result[policy] = {
            "means": {m: dict(score=float(v[0, 0]), cost=float(v[0, 1])) for m, v in values.items()},
            "effects": {m: interval(values[m][:, 0] - values[parent][:, 0]) for m, parent in parents.items()},
        }
    require(not cells, "Unexpected pilot records")
    return result


def development_stages():
    """Reproduce the development stage comparison and describe the final turns of all 486 trials per arm."""
    sizes = {"commerce": 83, "openbot": 79}
    w = question_draws(sizes)
    with gzip.open(HERE / "development.csv.gz", "rt") as f:
        panel = {int(r["item"]): r for r in csv.DictReader(f)}
    cells, order = defaultdict(dict), {}
    with gzip.open(HERE / "stages.csv.gz", "rt") as f:
        for r in csv.DictReader(f):
            i, pos, t = (int(r[k]) for k in ("item", "position", "trial"))
            require(i in panel and order.setdefault(i, pos) == pos, "Mismatched development item")
            cell = cells[r["model"], r["policy"], i]
            score, cost = float(r["score"]), int(r["output"]) + int(r["input"])/6
            require(t not in cell and 0 <= score <= 100 and cost > 0, "Invalid development trial")
            cell[t] = (score, cost, int(r["calls"]), int(r["reasoning_chars"]), int(r["answer_chars"]),
                       int(r["max_turn"]), int(r["capped"]))
    require(sorted(order.values()) == list(range(sum(sizes.values()))), "Missing stage item")
    groups = {repo: sorted((i for i in panel if panel[i]["repo"] == repo), key=order.get) for repo in sizes}
    means, draws = {}, {}
    for arm in ("base", "sheet", "distill5", "adapter", "full"):
        raw, by_repo = defaultdict(list), {}
        for repo, items in groups.items():
            scores, costs = [], []
            for policy, limit in zip(POLICIES, (0, 5, 20)):
                trials = [cells.pop((arm, policy, i), {}) for i in items]
                require(all(set(t) == {0, 1, 2} for t in trials), "Incomplete development trials")
                obs = np.array([[t[j] for j in range(3)] for t in trials])
                require(np.all((obs[:, :, 2] >= 0) & (obs[:, :, 2] <= limit)), "Wrong call count")
                by_item = obs.mean(axis=1)
                if policy == "k5" and arm in MODELS:
                    require(np.allclose(by_item[:, 0], [float(panel[i][arm]) for i in items]),
                            "Stage scores disagree with development panel")
                scores.append(w[repo] @ by_item[:, 0])
                costs.append(w[repo] @ by_item[:, 1])
                raw[policy].append(obs.reshape(-1, obs.shape[-1]))
            by_repo[repo] = dict(zip(POLICIES, scores))
            for n in (2, 3):
                by_repo[repo][f"E{n}"] = expertise(np.column_stack(costs[:n]), np.column_stack(scores[:n]))
        draws[arm] = {k: np.average([by_repo[r][k] for r in sizes], axis=0,
                                    weights=list(sizes.values()) if k in POLICIES else None)
                      for k in (*POLICIES, "E2", "E3")}
        means[arm] = {k: interval(v) for k, v in draws[arm].items()}
        for policy, arrays in raw.items():
            _, cost, calls, reasoning, answer, turn, capped = np.vstack(arrays).T
            means[arm][policy + "_usage"] = dict(cost=cost.mean(), calls=calls.mean(),
                median_reasoning=np.median(reasoning), median_answer=np.median(answer),
                max_turn=int(turn.max()), capped=int(capped.sum()))
    require(not cells, "Extra stage trials")
    effects = {a + " vs " + b: {k: interval(v - draws[b][k]) for k, v in draws[a].items()}
               for a, b in (("adapter", "distill5"), ("full", "adapter"))}
    return dict(means=means, effects=effects)


def development_diagnostics():
    """Development comparisons. The reader experiment is restricted to Commerce."""
    with gzip.open(HERE / "development.csv.gz", "rt") as f:
        panel = {int(row["item"]): row for row in csv.DictReader(f)}
    cells, order = defaultdict(dict), {}
    with gzip.open(HERE / "diagnostics.csv.gz", "rt") as f:
        for r in csv.DictReader(f):
            item, pos, trial = map(int, (r["item"], r["position"], r["trial"]))
            require(item in panel and order.setdefault(item, pos) == pos, "Unmatched development item")
            cell = cells[r["experiment"], r["arm"], item]
            score, prompt, output, calls = float(r["score"]), int(r["input"]), int(r["output"]), int(r["calls"])
            require(trial not in cell and 0 <= score <= 100 and prompt > 0 and output > 0,
                    "Invalid diagnostic trial")
            cell[trial] = (score, prompt, output, calls)
    require(sorted(order.values()) == list(range(162)), "Missing development items")
    result = {}
    for name, arms, repos in (
        ("search", ("code", "notes", "questions", "notes+questions"), ("commerce", "openbot")),
        ("reader", ("own", "content", "base"), ("commerce",)),
        ("guide_direct", ("first", "second", "third"), ("commerce", "openbot")),
        ("guide_k5", ("first", "second", "third"), ("commerce", "openbot")),
    ):
        groups = [sorted((i for i in panel if panel[i]["repo"] == r), key=order.get) for r in repos]
        items = sum(groups, [])
        # Reproduce the original question ordering, keeping each question's three trials together.
        indices = [range(83), range(83, 162)][:len(groups)]
        require(list(map(len, groups)) == list(map(len, indices)), "Unexpected diagnostic panel")
        rng = random.Random(0)
        w = np.ones((4001, len(items)))
        for row in w[1:]:
            sample = [rng.choice(g) for g in indices for _ in g]
            row[:] = np.bincount(sample, minlength=len(items))
        w /= len(items)
        means, scores = {}, {}
        for arm in arms:
            trials = [cells.pop((name, arm, i), {}) for i in items]
            require(all(set(t) == {0, 1, 2} for t in trials), "Incomplete diagnostic trials")
            values = np.array([[t[j] for j in range(3)] for t in trials])
            by_item = values.mean(axis=1)
            if name == "search":
                require(np.all((values[:, :, 3] >= 1) & (values[:, :, 3] <= 5)), "Search call count")
                if arm in ("code", "notes+questions"):
                    key = "base_source" if arm == "code" else "base_expanded"
                    require(np.allclose(by_item[:, 0], [float(panel[i][key]) for i in items]),
                            "Search baseline disagrees with development panel")
            elif name == "reader":
                if arm == "own":
                    opening = values[:, :, [1, 3]]
                require(np.array_equal(values[:, :, [1, 3]], opening), "Different reader histories")
            else:
                limit = 0 if name == "guide_direct" else 5
                require(np.all((values[:, :, 3] >= 0) & (values[:, :, 3] <= limit)), "Guide call count")
                if name == "guide_k5" and arm == "first":
                    require(np.allclose(by_item[:, 0], [float(panel[i]["sheet"]) for i in items]),
                            "Guide baseline disagrees with development panel")
            scores[arm] = w @ by_item[:, 0]
            score, prompt, output, calls = by_item.mean(axis=0)
            means[arm] = dict(score=score, input=prompt, output=output, calls=calls)
            if name != "reader":
                means[arm]["cost"] = output + prompt/6
        effects = {a+" vs "+b: interval(scores[a]-scores[b])
                   for k, a in enumerate(arms) for b in arms[:k]}
        result[name] = dict(means=means, effects=effects)
        if name == "reader":
            result[name]["opening_counts"] = np.bincount(opening[:, :, 1].astype(int).ravel()).tolist()
    require(not cells, "Unexpected diagnostic trials")
    return result


def stratum_draws(rng, groups):
    """Give each observation equal weight, resampling either files or questions."""
    ids = np.unique(groups, return_inverse=True)[1]
    n = int(ids.max()) + 1
    counts = rng.multinomial(n, np.full(n, 1/n), size=10000)[:, ids]
    w = np.vstack([np.ones(len(ids)), counts])
    return w / w.sum(axis=1, keepdims=True)


def continuation_scores():
    """Compare the two extra training runs with their common two-stage parent."""
    models = ("parent", "ordinary", "selected")
    cells, counts = defaultdict(dict), defaultdict(lambda: dict(empty=0, capped=0))
    with gzip.open(HERE / "continuations.csv.gz", "rt") as stream:
        for r in csv.DictReader(stream):
            panel, repo, arm, p = (r[k] for k in ("set", "repo", "model", "policy"))
            key = panel, repo, arm, p, int(r["item"])
            i = int(r["trial"])
            score, cost = float(r["score"]), float(r["cost"])
            require(i not in cells[key] and 0 <= score <= 100 and cost > 0, "Invalid continuation trial")
            cells[key][i] = (score, cost)
            for flag in ("empty", "capped"):
                require(r[flag] in ("0", "1"), "Invalid response flag")
                counts[panel, arm+"/"+p][flag] += int(r[flag])
    require(all(set(v) == {0, 1, 2} for v in cells.values()), "Missing continuation trials")
    result = {}
    for panel, sizes in (("controls", SIZES["controls"]), ("development", {"commerce": 83, "openbot": 79})):
        policies = {a: POLICIES if panel == "controls" or a == "parent" else POLICIES[:2] for a in models}
        rng = np.random.default_rng(20261211)
        pooled = {a: defaultdict(float) for a in models}
        for repo, n in sizes.items():
            items = sorted(k[-1] for k in cells if k[:4] == (panel, repo, "parent", "direct"))
            require(len(items) == n, "Continuation panel size")
            w = stratum_draws(rng, items)
            for a, ps in policies.items():
                scores, costs = [], []
                for p in ps:
                    trials = [cells.pop((panel, repo, a, p, j)) for j in items]
                    y, x = (w @ np.mean([[d[i] for i in range(3)] for d in trials], axis=1)).T
                    pooled[a][p] += n/sum(sizes.values()) * y
                    pooled[a][p+"_cost"] += n/sum(sizes.values()) * x
                    scores.append(y)
                    costs.append(x)
                    if len(scores) >= 2:
                        area = expertise(np.column_stack(costs), np.column_stack(scores))
                        pooled[a]["E"+str(len(scores))] += area/len(sizes)
        for a, b in (("selected", "parent"), ("ordinary", "parent"), ("selected", "ordinary")):
            pooled[a+" vs "+b] = {k: v-pooled[b][k] for k, v in pooled[a].items()}
        result[panel] = {a: {k: interval(x) for k, x in d.items()} for a, d in pooled.items()}
        result[panel]["responses"] = {k: v for (s, k), v in counts.items() if s == panel}
    require(not cells, "Unexpected continuation records")
    return result


def practice_scores():
    """Bootstrap entire source files and average the two repository estimates."""
    with gzip.open(HERE / "practice.csv.gz", "rt") as stream:
        records = list(csv.DictReader(stream))
    sites = {int(r["site"]): r for r in records if r["phase"] == "pretest"}
    require(len(sites) == 444 and len(records) == 1780, "Practice grid")
    out = {"pretest": {"sites": len(sites),
                       "malformed": sum(int(r["malformed"]) for r in sites.values()),
                       "mistakes": sum(int(r["mistake"]) for r in sites.values())}}
    for phase in ("transfer", "retention", "visible"):
        arms = (("none", "single", "ordinary", "selected", "source") if phase == "transfer"
                else ("parent", "ordinary", "selected"))
        for split in (("diagnostic",) if phase == "transfer" else ("study", "diagnostic")):
            fields = ["both", "changed", "unchanged", "format_error", "relation", "prompt", "cost"]
            if phase != "transfer":
                fields.extend(("empty", "capped"))
            if phase == "retention":
                fields.append("accuracy")
            cells = defaultdict(dict)
            for r in records:
                if r["phase"] != phase or r["split"] != split:
                    continue
                j, a = int(r["site"]), r["arm"]
                require(a not in cells[j] and sites[j]["mistake"] == "1" and
                        all(r[k] == sites[j][k] for k in ("file", "split", "repo")), "Wrong practice site")
                both, changed, invalid = (int(r[k]) for k in ("both", "different", "malformed"))
                require(0 <= changed <= 3 and 0 <= both-changed <= 3 and 0 <= invalid <= 6-both,
                        "Impossible exercise counts")
                matches, prompt, output = (int(r[k]) for k in ("relation", "prompt", "output"))
                require(both <= matches <= 6-invalid and prompt > 0 and output >= 0, "Invalid practice outcome")
                v = [100*both/6, 100*changed/3, 100*(both-changed)/3, 100*invalid/6,
                     100*matches/6, prompt/6, (output+prompt/6)/6]
                if phase != "transfer":
                    empty, capped = int(r["empty"]), int(r["capped"])
                    require(0 <= empty <= invalid and 0 <= capped <= 6, "Invalid generation counts")
                    v.extend((100*empty/6, 100*capped/6))
                if phase == "retention":
                    v.append(50*(1+np.sign(float(r["margin"]))))
                cells[j][a] = v
            require(len(cells) == (109 if split == "study" else 62)
                    and all(set(x) == set(arms) for x in cells.values()), "Missing practice exercises")
            rng = np.random.default_rng(20261211)
            pooled = {a: 0. for a in arms}
            for repo in SIZES["controls"]:
                idx = sorted(j for j in cells if sites[j]["repo"] == repo)
                w = stratum_draws(rng, [int(sites[j]["file"]) for j in idx])
                for a in arms:
                    pooled[a] += (w @ np.array([cells[j][a] for j in idx]))/len(SIZES["controls"])
            if phase != "transfer":
                pooled["ordinary vs parent"] = pooled["ordinary"]-pooled["parent"]
            for b in arms:
                if b != "selected":
                    pooled["selected vs "+b] = pooled["selected"]-pooled[b]
            name = phase if phase == "transfer" else phase+"/"+split
            out[name] = {"sites": len(cells), "files": len({sites[j]["file"] for j in cells}),
                         "coincides": sum(int(sites[j]["coincides"]) for j in cells)}
            for i, field in enumerate(fields):
                out[name][field] = {a: interval(v[:, i]) for a, v in pooled.items()}
    return out


def analyze(name, repos, ids):
    w = weights(name)
    draw = {r: {key: {f: w[r] @ x for f, x in cell.items()} for key, cell in cells.items()}
            for r, cells in repos.items()}

    def pooled(key, field="score"):
        return sum(SIZES[name][r] * cells[key][field] for r, cells in draw.items()) / sum(SIZES[name].values())

    def point(repo, model, policies, alpha, search="ordinary"):
        cells = [draw[repo][model, s, p] for s, p in conditions(policies, search)]
        return (np.column_stack([c["output"] + c["input"]*alpha for c in cells]),
                np.column_stack([c["score"] for c in cells]))

    def summarize(policies, alpha=1/6, anchor=3000, cache=False, *, save_gap=None):
        curves = defaultdict(list)
        for r in repos:
            pts = {m: point(r, m, policies, alpha) for m in MODELS}
            if cache:
                for m, (cost, score) in pts.items():
                    ct = np.column_stack([draw[r][m, "ordinary", p]["cached"] for p in policies])
                    pts[m] = cost - .27 * ct, score
            for m in MODELS:
                curves[m].append(expertise(*pts[m], anchor))
            # Swap aligned costs and scores, reconstructing each envelope within each repository.
            curves["costs_first"].append(expertise(pts["adapter"][0], pts["base"][1], anchor))
            curves["scores_first"].append(expertise(pts["base"][0], pts["adapter"][1], anchor))
        # Use equal repository weighting for expertise, even on the unbalanced released set.
        e = {k: np.mean(v, axis=0) for k, v in curves.items()}
        e["gap"] = e["adapter"] - e["base"]
        e["vs_sheet"] = e["adapter"] - e["sheet"]
        e["sheet_vs_base"] = e["sheet"] - e["base"]
        e["cost_part"] = (e["gap"] + e["costs_first"] - e["scores_first"]) / 2
        e["score_part"] = e["gap"] - e["cost_part"]
        if save_gap is not None:
            menu_gaps[save_gap] = e["gap"]
        return {k: interval(v) for k, v in e.items()}

    menu_gaps = {}
    menu = {"default": POLICIES, "tools": POLICIES[1:], "two": POLICIES[:2]}
    if name == "controls":
        menu.update(brief=POLICIES+SHORT[:1], capped=POLICIES+SHORT[:2],
                    visible=POLICIES+SHORT[:3], expanded=POLICIES+SHORT)
    out = {"menus": {key: summarize(ps, save_gap=key) for key, ps in menu.items()},
           "weights": {str(x): summarize(POLICIES, alpha=x) for x in (0, 1/6, .3, 1)},
           "cache": summarize(POLICIES, .3, cache=True),
           "anchors": {str(a): summarize(POLICIES, anchor=a) for a in (1000, 3000, 10000, 30000, 60000, 100000)}}
    # Sensitivity to budget weighting, keeping observed policy means and input charges fixed.
    # Six doublings from 3000 cover every observed repository-level policy mean.
    out["log_budgets"] = {}
    for upper in (48000, 96000, 192000):
        values = {m: np.mean([expertise(*point(r, m, POLICIES, 1/6), log_high=upper)
                              for r in repos], axis=0) for m in MODELS}
        values["gap"] = values["adapter"] - values["base"]
        values["gap_change"] = values["gap"] - menu_gaps["default"]
        out["log_budgets"][str(upper)] = {key: interval(v) for key, v in values.items()}
    out["cells"], out["effects"] = {}, {}
    for key, cell in next(iter(repos.values())).items():
        m, search, p = key
        stats = {f: float(pooled(key, f)[0]) for f in cell}
        stats.pop("topic", None)
        if stats["empty"] < 1:
            stats["nonempty_score"] = stats["score"] / (1-stats["empty"])
        stats["cost"] = stats["output"] + stats["input"]/6
        out["cells"]["/".join(key)] = stats
        if "names" in stats:
            counts = np.concatenate([r[key]["names"] for r in repos.values()])
            recalled = np.concatenate([r[key]["recalled"] for r in repos.values()])
            stats["questions_with_names"] = int((counts > 0).sum())
            stats["name_recall"] = float(100*np.mean(recalled[counts>0] / counts[counts>0]))
        if m == "base":
            continue
        ref = ("base", search, p)
        for field in ("score", "shown", "ran"):
            if field in stats:
                out["effects"]["/".join((*key, field))] = interval(pooled(key, field)-pooled(ref, field))
    if name == "four":
        totals = json.loads((HERE / "preparation.json").read_text())
        out["resources"] = {repo: dict(
            guide_usd=(.15*c["guide_input"] + .50*c["guide_output"])/1e6,
            training_usd=.75*c["training"]/1e6,
            recorded_usd=(.15*c["input"] + .50*c["output"] + .75*c["training"])/1e6,
        ) for repo, c in totals.items()}
    if name == "controls":
        # Paired reduction in the expertise gap on adding all four inexpensive policies.
        default, expanded = menu_gaps["default"], menu_gaps["expanded"]
        require(np.all(default > 0), "Gap must be positive to summarize its fractional reduction")
        out["reduction"] = {"points": interval(default-expanded),
                            "percent": interval(100*(default-expanded)/default)}
        # The manuscript follows one illustrative, post hoc question through two conditions.
        item = ids["commerce"].index(26)
        out["lamp"] = {f"{model}/{search}": {
            k: float(repos["commerce"][model, search, "k5"][k][item]) for k in ("score", "shown")}
            for model in ("base", "adapter") for search in ("ordinary", "expanded")}
        diff = {}
        for m in ("base", "adapter"):
            for p in ("k5", "k20"):
                diff[m, p] = pooled((m, "expanded", p)) - pooled((m, "source", p))
                out["effects"][f"{m}/expansion/{p}"] = interval(diff[m, p])
        for p in ("k5", "k20"):
            for s in ("ordinary", "expanded"):
                for m in ("base", "sheet"):
                    out["effects"][f"adapter/{s}_vs_{m}/{p}"] = interval(
                        pooled(("adapter", s, p)) - pooled((m, "ordinary", p)))
            for s in ("source", "expanded"):
                change = {}
                for m in ("base", "adapter"):
                    change[m] = pooled((m, s, p)) - pooled((m, "ordinary", p))
                    out["effects"][f"{m}/{s}_vs_ordinary/{p}"] = interval(change[m])
                out["effects"][f"interaction/{s}/{p}"] = interval(change["adapter"] - change["base"])
    # Reconstruct every reported repository-level point and stage comparison.
    series = {m: POLICIES for m in MODELS}
    if name == "four":
        series.update(early=POLICIES[:2], recitation=POLICIES[:2], distill5=POLICIES)
    out["repositories"] = {}
    pooled_expertise = defaultdict(list)
    for repo in repos:
        block = out["repositories"][repo] = {"models": {}, "gaps": {}}
        measures = {}
        for m, policies in series.items():
            cost, score = point(repo, m, policies, 1/6)
            measures[m] = {p: score[:, j] for j, p in enumerate(policies)}
            for size in range(2, len(policies)+1):
                values = expertise(cost[:, :size], score[:, :size])
                measures[m][f"E{size}"] = values
                pooled_expertise[m, f"E{size}"].append(values)
            block["models"][m] = {k: interval(v) for k, v in measures[m].items()}
            block["models"][m]["cost"] = {p: float(cost[0, j]) for j, p in enumerate(policies)}
        for m in series:
            if m == "adapter":
                continue
            block["gaps"][m] = {k: interval(measures["adapter"][k]-v) for k, v in measures[m].items()}
        block["anchors"] = {}
        for a in out["anchors"]:
            def anchored(m):
                return expertise(*point(repo, m, POLICIES, 1/6), anchor=int(a))
            block["anchors"][a] = interval(anchored("adapter") - anchored("base"))
    pooled_e = {key: np.mean(samples, axis=0) for key, samples in pooled_expertise.items()}
    out["stages"] = {m: {k: interval(v) for (model, k), v in pooled_e.items() if model == m} for m in series}
    if name == "four":
        out["effects"]["adapter/distill5/E3"] = interval(
            pooled_e["adapter", "E3"] - pooled_e["distill5", "E3"])
        for p in POLICIES:
            out["effects"][f"adapter/distill5/{p}"] = interval(
                pooled(("adapter", "ordinary", p)) - pooled(("distill5", "ordinary", p)))
    if name == "controls":
        out["ceilings"], capped = capped_turns(ids, w)
        out["additional_policies"] = additional_policies(repos, w, point, capped)
        out["claims"] = common_evidence(repos, ids, w)
        out["retrieval"] = index_coverage(ids, w)
        out["development"] = development_comparison(pooled)
        out["development_stages"] = development_stages()
        out["diagnostics"] = development_diagnostics()
        out["self_assessment"] = self_assessment()
        out["continuations"] = continuation_scores()
        out["practice"] = practice_scores()
        out["preparation"] = study_costs(draw)
        out["robustness"] = {"topics": cluster_or_subset(repos, topic=True)}
        for subset in ("all", "blind", "overlap"):
            out["robustness"][subset] = cluster_or_subset(repos, select=subset)
        out["mixtures"], out["indexed_mixtures"], out["heldout_topics"] = {}, {}, {}
        out["mixtures_by_repo"] = {}
        for limit in (10000, 20000, 40000, 80000):
            gaps = {}
            indexed = out["indexed_mixtures"][str(limit)] = {}
            heldout = out["heldout_topics"][str(limit)] = {}
            details = out["mixtures_by_repo"][str(limit)] = {}
            for search in ("ordinary", "source", "expanded"):
                models = MODELS if search == "ordinary" else ("base", "adapter")
                details[search] = {}
                by_repo = defaultdict(list)
                for repo in repos:
                    estimates, allocations = {}, {}
                    for m in models:
                        cost, score = point(repo, m, menu["expanded"], 1/6, search)
                        estimates[m] = matched_budget(cost, score, limit)
                        by_repo[m].append(estimates[m])
                        plan = matched_budget(cost[:1], score[:1], limit, plan=True)[0]
                        allocations[m] = {p: {"probability": float(plan[j]), "cost": float(cost[0,j]),
                                             "score": float(score[0,j])}
                                          for j, p in enumerate(menu["expanded"]) if plan[j]>0}
                    estimates["gap"] = estimates["adapter"] - estimates["base"]
                    details[search][repo] = {**{k: interval(v) for k,v in estimates.items()},
                                             "allocations": allocations}
                scores = {m: np.mean(by_repo[m], axis=0) for m in models}
                scores["gap"] = gaps[search] = scores["adapter"] - scores["base"]
                if search == "ordinary":
                    out["mixtures"][str(limit)] = {m: interval(v) for m, v in scores.items()}
                else:
                    scores["gap_change"] = gaps[search] - gaps["ordinary"]
                    indexed[search] = {m: interval(v) for m, v in scores.items()}
                heldout[search] = heldout_topics(repos, search, limit)
        out["cost_at_score"] = {}
        for target in (30, 40, 50, 60):
            table = out["cost_at_score"][str(target)] = {}
            for search in ("ordinary", "source", "expanded"):
                costs, selections = {}, {}
                estimates = {repo: {} for repo in repos}
                for model in ("base", "adapter"):
                    by_repo = []
                    selections[model] = {}
                    for repo in repos:
                        cost, score = point(repo, model, menu["expanded"], 1/6, search)
                        by_repo.append(cost_for_score(cost, score, target))
                        estimates[repo][model] = by_repo[-1]
                        plan = cost_for_score(cost[:1], score[:1], target, plan=True)[0]
                        selections[model][repo] = {
                            p: float(plan[j]) for j, p in enumerate(menu["expanded"]) if plan[j] > 0}
                    costs[model] = np.mean(by_repo, axis=0)
                for pair in estimates.values():
                    pair["percent_saved"] = 100*(pair["base"]-pair["adapter"])/pair["base"]
                b, a = costs["base"], costs["adapter"]
                table[search] = dict(base=interval(b), adapter=interval(a), savings=interval(b-a),
                                     allocations=selections, percent_saved=interval(100*(b-a)/b),
                                     by_repo={r: {k: interval(v) for k, v in pair.items()}
                                              for r, pair in estimates.items()},
                                     heldout=heldout_topics(repos, search, target, match_score=True))
    return out


def main():
    data, ids = load()
    results = {name: analyze(name, data[name], ids[name]) for name in SIZES}
    for name, result in results.items():
        print(name, " | base, sheet, adapter | gap [95% CI] | cost and score components")
        for key, row in result["menus"].items():
            if key == "two":
                continue
            fmt = lambda x: " ".join(f"{v:.2f}" for v in x)
            print(f"  {key:10s} {fmt(row[m][0] for m in MODELS)} | {fmt(row['gap'])} | "
                  f"{fmt(row[m][0] for m in ('cost_part', 'score_part'))}")
    (HERE / "results.json").write_text(json.dumps(results, indent=1, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
