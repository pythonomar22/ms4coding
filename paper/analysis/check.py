"""Offline checks of the estimators and the supplied numerical results."""
import csv
import gzip
import itertools
import json
import math
import statistics
import unittest
from collections import Counter, defaultdict

import analyze
import numpy as np


def read_records(name):
    with gzip.open(analyze.HERE / name, "rt") as stream:
        return list(csv.DictReader(stream))


def scalar_expertise(pairs, anchor=3000):
    """Independent calculation using score increments at successive cost thresholds."""
    best = value = 0.0
    for cost, score in sorted(pairs):
        if score > best:
            value += (score - best) * min(1.0, anchor / cost)
            best = score
    return value


def scalar_partition(base, adapter, anchor):
    """Enumerate adjacent budget intervals on the union of both sets of costs."""
    edges = sorted({anchor} | {cost for cost, _ in [*base, *adapter] if cost > anchor})
    result = dict.fromkeys(("neither", "base_only", "adapter_only", "both",
                            "shared_gap", "exclusive_gap", "total_gap"), 0.)
    for lo, hi in zip(edges, edges[1:] + [math.inf]):
        mass = anchor/lo - anchor/hi
        b = [s for c, s in base if c <= lo]
        a = [s for c, s in adapter if c <= lo]
        state = ("both" if b else "adapter_only") if a else ("base_only" if b else "neither")
        result[state] += mass
        gap = mass * (max(a, default=0.) - max(b, default=0.))
        result["total_gap"] += gap
        result["shared_gap" if a and b else "exclusive_gap"] += gap
    return result


def exact_log_average(pairs, low, high):
    """Evaluate the score once in each interval between distinct policy costs."""
    breaks = sorted({low, high, *(c for c, _ in pairs if low < c < high)})
    total = 0.0
    for left, right in itertools.pairwise(breaks):
        score = max((s for c, s in pairs if c <= left), default=0)
        total += score * math.log(right / left)
    return total / math.log(high / low)


def scalar_mixture(points, budget):
    """Return the optimal (score, probabilities) for a single repository."""
    choices = []
    for i, (c, s) in enumerate(points):
        if c <= budget:
            choices.append((s, {i: 1.0}))
    for i, j in itertools.combinations(range(len(points)), 2):
        c, s = points[i]
        d, t = points[j]
        if min(c, d) < budget < max(c, d):
            w = (budget-d) / (c-d)
            choices.append((w*s + (1-w)*t, {i: w, j: 1-w}))
    return max(choices, key=lambda pair: pair[0])


def scalar_minimum_cost(points, target):
    """Directly compare feasible individual policies and interpolated costs."""
    options = [(c, {i: 1.}) for i, (c, s) in enumerate(points) if s >= target]
    for i, (c, s) in enumerate(points):
        if s >= target:
            continue
        for j, (d, t) in enumerate(points):
            if t > target:
                w = (target - s) / (t - s)
                options.append((c + w * (d - c), {i: 1-w, j: w}))
    return min(options, key=lambda x: x[0])


class Estimators(unittest.TestCase):
    def test_partition_cases(self):
        # Include equal entry costs, dominance, both entry orders, and costs below the floor.
        left = np.array([[4, 8, 7], [1, 3, 9], [9, 13, 14], [8, 8, 16]], dtype=float)
        right = np.array([[4, 6, 9], [4, 6, 9], [1, 2, 4], [7, 7, 8]], dtype=float)
        a = np.array([[0, 40, 25], [5, 8, 9], [12, 14, 8], [7, 20, 50]])
        b = np.array([[0, 35, 44], [15, 30, 44], [30, 28, 55], [7, 22, 18]])
        for floor in (1., 3., 7., 100.):
            result = analyze.budget_partition((left, a), (right, b), floor)
            for i in range(len(a)):
                expected = scalar_partition(list(zip(left[i], a[i])), list(zip(right[i], b[i])), floor)
                for field in expected:
                    self.assertAlmostEqual(expected[field], result[field][i])

    def test_weighted_area(self):
        # StudyBench example, dominated policy, tie at a cost, two points below the anchor.
        costs = np.array([[5000, 10000, 20000, 100000],
                          [12000, 6000, 9000, 18000],
                          [6000, 6000, 24000, 12000],
                          [3000, 500, 1000, 1500]])
        scores = np.array([[10, 20, 30, 40], [20, 30, 15, 30],
                           [10, 40, 25, 60], [70, 30, 40, 50]])
        np.testing.assert_allclose(analyze.expertise(costs, scores), [10.8, 15, 25, 70])
        for anchor in (1000, 3000, 10000, 30000, 60000):
            expected = [scalar_expertise(zip(c, s), anchor) for c, s in zip(costs, scores)]
            np.testing.assert_allclose(analyze.expertise(costs, scores, anchor), expected)
        for high in (12000, 96000, 192000):
            expected = [exact_log_average(list(zip(c, s)), 3000, high) for c, s in zip(costs, scores)]
            np.testing.assert_allclose(analyze.expertise(costs, scores, log_high=high), expected)
        with self.assertRaises(ValueError):
            analyze.expertise(costs, scores, log_high=3000)

    def test_mixtures(self):
        c = np.array([[1000, 3000, 4000], [4000, 1000, 2000]])
        s = np.array([[20, 30, 80], [30, 80, 50]])
        np.testing.assert_allclose(analyze.matched_budget(c, s, 2500), [50, 80])
        np.testing.assert_allclose(analyze.matched_budget(c, s, 2500, plan=True),
                                   [[.5, 0., .5], [0., 1., 0.]])
        with self.assertRaises(ValueError):
            analyze.matched_budget(c, s, 500)


    def test_target_cost(self):
        costs = np.array([[1000., 3000., 4000.], [5000., 1000., 4000.]])
        scores = np.array([[20., 30., 80.], [40., 80., 50.]])
        np.testing.assert_allclose(analyze.cost_for_score(costs, scores, 50), [2500, 1000])
        np.testing.assert_allclose(analyze.cost_for_score(costs, scores, 80), [4000, 1000])
        np.testing.assert_allclose(analyze.cost_for_score(costs, scores, 50, plan=True),
                                   [[.5, 0., .5], [0., 1., 0.]])
        with self.assertRaisesRegex(ValueError, "Unreachable"):
            analyze.cost_for_score(costs, scores, 81)


class PracticeRecords(unittest.TestCase):
    def test_commerce_edits(self):
        with (analyze.HERE / "commerce_edits.csv").open() as stream:
            data = list(csv.DictReader(stream))
        self.assertEqual([int(r["edit"]) for r in data], list(range(21)))
        for rank in ("rank_a", "rank_b"):
            self.assertEqual(sorted(int(r[rank]) for r in data[:18]), list(range(1, 19)))
            self.assertTrue(all(not r[rank] for r in data[18:]))
        self.assertEqual((data[0]["line"], data[0]["rank_a"], data[0]["rank_b"]), ("83", "3", "8"))
        self.assertEqual([(r["a"], r["b"]) for r in data],
                         [("caught", "crash")] + [("exit 0", "exit 0")] * 17
                         + [("caught", "caught"), ("caught", "exit 0"), ("caught", "exit 0")])

    def test_observed_groups_and_solution_selection(self):
        stats = read_records("source_groups.csv.gz")
        self.assertEqual(len(stats), 4)
        self.assertEqual({r["repo"] for r in stats}, analyze.SIZES["four"].keys())
        with (analyze.HERE / "training.csv").open() as stream:
            used = {(r["repo"], r["task"]): int(r["constructed"])
                    for r in csv.DictReader(stream) if r["stage"] == "1"}
        totals = Counter()
        for row in stats:
            repo = row["repo"]
            r = {k: int(v) for k, v in row.items() if k != "repo"}
            totals.update(r)
            self.assertTrue(0 < r["wide"] <= r["seeds"] <= r["units"])
            self.assertEqual(r["narrow"], r["seeds"])
            self.assertEqual(r["one"] + r["two"] + r["three_plus"], r["questions"])
            self.assertTrue(0 < r["added"] < r["first"])
            kept = r["caught"] + r["changed"] + r["none"]
            self.assertTrue(r["closed"] <= r["tools"] <= kept <= r["attempts"] <= 2*r["eligible"])
            self.assertTrue(0 <= r["main_unaffected"] <= kept)
            self.assertTrue(0 <= r["repaired"] <= kept)
            for task in ("tools", "closed"):
                self.assertEqual(r[task], used[repo, "exam-" + task])
        self.assertEqual(totals["narrow"] + totals["wide"], 1733)
        self.assertEqual(totals["questions"], 28179)
        self.assertEqual([totals[k] for k in ("attempts", "caught", "changed", "none", "repaired")],
                         [10888, 4384, 459, 2, 3627])

    def test_practice_and_exam_overlap(self):
        def key(r):
            return r["set"], r["repo"], r["item"]

        bank = {r["repo"]: r["questions"] for r in read_records("source_groups.csv.gz")}
        lines = {key(r): r["distinct"] for r in read_records("questions.csv.gz")}
        rows = read_records("practice_overlap.csv.gz")
        self.assertEqual(len(rows), 250)
        self.assertEqual({key(r) for r in rows}, lines.keys())
        for r in rows:
            self.assertEqual(r["practice"], bank[r["repo"]])
            self.assertEqual(r["distinct"], lines[key(r)])
            self.assertTrue(0 <= int(r["single"]) <= int(r["pooled"]) <= int(r["distinct"]))
            self.assertTrue(0 <= float(r["text"]) < .07)
        self.assertEqual(Counter(r["set"] for r in rows if 2*int(r["single"]) >= int(r["distinct"])),
                         {"released": 13, "four": 121})
        archived = {key(r): r for r in rows}
        used = read_records("trained_overlap.csv.gz")
        self.assertEqual(len(used), len(rows))
        self.assertEqual({key(r) for r in used}, lines.keys())
        self.assertEqual({(r["repo"], int(r["practice"])) for r in used},
                         {("commerce", 3237), ("openbot", 5832), ("dspy", 3488), ("openclaw", 9528)})
        self.assertEqual(Counter(r["set"] for r in used if 2*int(r["single"]) >= int(r["distinct"])),
                         {"released": 13, "four": 118})
        for r in used:
            a = archived[key(r)]
            self.assertEqual(r["distinct"], a["distinct"])
            self.assertTrue(0 < int(r["practice"]) < int(a["practice"]))
            self.assertTrue(0 <= int(r["single"]) <= int(r["pooled"]) <= int(r["distinct"]))
            self.assertLessEqual(int(r["single"]), int(a["single"]))
            self.assertLessEqual(int(r["pooled"]), int(a["pooled"]))
            self.assertTrue(0 <= float(r["text"]) <= float(a["text"]))


class Reanalysis(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = read_records("measurements.csv.gz")
        cls.saved = json.loads((analyze.HERE / "results.json").read_text())

    def compare(self, a, b, key="results"):
        if isinstance(b, dict):
            self.assertEqual(set(a), set(b), key)
            for k in b:
                self.compare(a[k], b[k], key + "/" + k)
        else:
            np.testing.assert_allclose(a, b, atol=1e-8, rtol=1e-9, err_msg=key)

    def test_full_reanalysis(self):
        # Recompute from all trials, including the paired bootstrap, without writing files.
        data, ids = analyze.load()
        self.compare(analyze.analyze_all(data, ids), self.saved)

    def test_transfer_with_misses_and_ties(self):
        # Two policies on the source exam. First fits at 3k, second at 6k.
        # On the target, first fits at 4k, second at 12k. One half of
        # budgets pay for the chosen policy, the other half miss it.
        cost = np.array([[3000., 6000.], [3000., 3000.], [6000., 3000.]])
        grades = np.array([[20., 40.], [20., 20.], [20., 20.]])
        target = np.array([[4000., 12000.], [3000., 3000.], [3000., 3000.]])
        scores = np.array([[20., 40.], [70., 30.], [70., 30.]])
        result = analyze.transfer_policy(cost, grades, target, scores)
        np.testing.assert_allclose(result["score"], [15, 70, 30])
        np.testing.assert_allclose(result["overrun"], [.5, 0., 0.])
        same = analyze.transfer_policy(cost, grades, cost, grades)
        np.testing.assert_allclose(same["score"], analyze.expertise(cost, grades))
        np.testing.assert_allclose(same["overrun"], 0., atol=1e-10)

    def test_transfer_by_integration(self):
        # Independently enumerate every possible threshold from the original trial rows.
        def thresholds(exam, repo, models):
            result = []
            for p, m in zip(("direct", "k5", "k20"), models):
                rows = [row for row in self.rows if row["set"] == exam and row["repo"] == repo
                        and row["policy"] == p and row["model"] == m and row["search"] == "ordinary"]
                result.append((statistics.mean(int(r["output"])+int(r["input"])/6 for r in rows),
                               statistics.mean(float(r["score"]) for r in rows)))
            return result

        choices = {"base": ["base"]*3, "adapter": ["adapter"]*3, "sheet": ["sheet"]*3,
                   "search_only": ["base", "adapter", "adapter"], "recall_only": ["adapter", "base", "base"]}
        for source, target in (("released", "four"), ("four", "released")):
            tab = self.saved[target]["selection_from_other_exam"]
            for arm, models in choices.items():
                for repo in ("dspy", "openclaw"):
                    a, b = [thresholds(exam, repo, models) for exam in (source, target)]
                    cuts = sorted({max(3000., c) for c, _ in a+b} | {3000., math.inf})
                    score = excess = idle = 0.
                    for low, high in itertools.pairwise(cuts):
                        prob = 3000./low - 3000./high
                        candidates = [(g, -c, -j) for j, (c, g) in enumerate(a) if c <= low]
                        if not candidates:
                            idle += prob
                            continue
                        j = -max(candidates)[2]
                        if b[j][0] <= low:
                            score += prob*b[j][1]
                        else:
                            excess += prob
                    check = tab[repo][arm]
                    self.assertAlmostEqual(check["score"][0], score)
                    self.assertAlmostEqual(check["overrun"][0], excess)
                    self.assertAlmostEqual(check["unused"][0], idle)
                    self.assertAlmostEqual(check["affordable"][0], 1-excess-idle)
                    self.assertAlmostEqual(check["target_expertise"][0], scalar_expertise(b))
                for key in ("score", "unused", "overrun", "affordable", "target_expertise", "loss"):
                    mean = statistics.mean(tab[r][arm][key][0] for r in ("dspy", "openclaw"))
                    self.assertAlmostEqual(tab["pooled"][arm][key][0], mean)

    def test_recorded_completions(self):
        # Compare with a direct count. The denominator includes late and empty trials.
        for name, trials in (("released", 150), ("four", 600)):
            for limit in (3000, 6000):
                stats = self.saved[name]["finished"][str(limit)]
                for model in ("base", "adapter"):
                    rows = [x for x in self.rows if x["set"] == name and x["model"] == model
                            and x["search"] == "ordinary" and x["policy"] == "direct"]
                    self.assertEqual(len(rows), trials)
                    on_time = [x for x in rows if float(x["output"]) + float(x["input"])/6 <= limit
                               and x["empty"] == x["capped"] == "0"]
                    self.assertAlmostEqual(stats["finished"][model][0], len(on_time) / trials)
                    self.assertAlmostEqual(stats["finished_score"][model][0],
                                           sum(float(x["score"]) for x in on_time) / trials)
                for measure in stats.values():
                    self.assertAlmostEqual(measure["gap"][0], measure["adapter"][0] - measure["base"][0])

    def test_loss_history(self):
        # Match each recorded run to three epochs of the separately reconstructed task mix.
        expected = Counter()
        with (analyze.HERE / "training.csv").open() as f:
            for r in csv.DictReader(f):
                if r["stage"] != "2-short":
                    expected[r["repo"], r["stage"]] += 3 * int(r["tokens"])
        history = defaultdict(list)
        for r in read_records("loss.csv.gz"):
            self.assertTrue(math.isfinite(float(r["loss"])) and float(r["loss"]) > 0)
            self.assertGreater(int(r["tokens"]), 0)
            history[r["repo"], r["stage"]].append((int(r["step"]), int(r["tokens"])))
        self.assertEqual(set(history), set(expected))
        for key, entries in history.items():
            self.assertEqual(sorted(s for s, _ in entries), list(range(1, len(entries) + 1)))
            self.assertEqual(sum(n for _, n in entries), expected[key])

    def test_checkpoint_assignments(self):
        # Use raw trials and a scalar sum of score increments. No vectorized
        # row selection or bootstrap weights are shared with the estimator.
        for name in ("released", "four"):
            samples = defaultdict(list)
            for r in self.rows:
                if r["set"] == name and r["model"] in ("base", "adapter"):
                    self.assertEqual(r["search"], "ordinary")
                    samples[r["repo"], r["model"], r["policy"]].append(
                        (float(r["output"])+int(r["input"])/6, float(r["score"])))
            cells = {k: tuple(map(statistics.fmean, zip(*v))) for k, v in samples.items()}
            estimates = self.saved[name]["assignments"]
            for direct, search in itertools.product(("base", "adapter"), repeat=2):
                key = f"{direct}/{search}"
                values = []
                for repo in analyze.SIZES[name]:
                    v = scalar_expertise([cells[repo, direct, "direct"],
                                          cells[repo, search, "k5"], cells[repo, search, "k20"]])
                    self.assertAlmostEqual(v, estimates[repo][key][0])
                    values.append(v)
                self.assertAlmostEqual(statistics.fmean(values), estimates["pooled"][key][0])
                if direct == search:
                    np.testing.assert_allclose(estimates["pooled"][key], self.saved[name]["menus"]["default"][direct])
            for d in estimates.values():
                self.assertAlmostEqual(d["adapter/base"][0] - d["adapter/adapter"][0], d["memory_vs_all"][0])
                self.assertAlmostEqual(d["base/adapter"][0] - d["base/base"][0], d["search_vs_none"][0])
                self.assertAlmostEqual(d["adapter/base"][0] - d["base/base"][0], d["memory_vs_none"][0])

    def test_budget_partition(self):
        for name, results in self.saved.items():
            collected = []
            for repo, cell in results["repositories"].items():
                if repo not in analyze.SIZES[name]:
                    continue
                points = [[(m["cost"][p], m[p][0]) for p in analyze.POLICIES]
                          for m in (cell["models"]["base"], cell["models"]["adapter"])]
                expected = scalar_partition(*points, anchor=3000)
                collected.append(expected)
                for field, value in expected.items():
                    self.assertAlmostEqual(value, results["budget_partition"][repo][field][0])
            means = results["budget_partition"]["pooled"]
            for field in means:
                self.assertAlmostEqual(statistics.fmean(c[field] for c in collected), means[field][0])
            np.testing.assert_allclose(means["total_gap"], results["menus"]["default"]["gap"])

    def test_studybench_policy_order_and_budget_split(self):
        # The analytic expression in Section 6.1 depends on the observed
        # policy order. The general area calculation assumes no such order.
        results = self.saved["released"]
        for repo in ("dspy", "openclaw"):
            models = results["repositories"][repo]["models"]
            base, adapter = models["base"], models["adapter"]
            h = base["cost"]["k5"]
            self.assertLess(h, min(base["cost"][p] for p in ("direct", "k20")))
            self.assertLess(adapter["cost"]["direct"], 3000)
            self.assertLess(3000, h)
            self.assertLess(h, min(adapter["cost"][p] for p in ("k5", "k20")))
            for model in (base, adapter):
                self.assertGreater(base["k5"][0], model["direct"][0])
            for p in analyze.POLICIES:
                self.assertGreater(base[p][0], adapter[p][0])
            split = results["budget_partition"][repo]
            low = adapter["direct"][0] * (1 - 3000 / h)
            self.assertAlmostEqual(low, split["exclusive_gap"][0])
            self.assertGreater(low, split["total_gap"][0])
            self.assertAlmostEqual(low + split["shared_gap"][0], split["total_gap"][0])

    def test_exam_construction(self):
        with (analyze.HERE / "construction.csv").open() as f:
            rows = {r["repo"]: {k: int(v) for k,v in r.items() if k != "repo"} for r in csv.DictReader(f)}
        self.assertEqual(rows.keys(), analyze.SIZES["four"].keys())
        for repo, r in rows.items():
            d = self.saved["four"]["exam"]["repositories"][repo]
            self.assertEqual((r["topics"], r["selected"]), (d["topics"], d["questions"]))
            self.assertTrue(0 <= r["assigned"] <= r["filtered"] <= r["raw"])
            self.assertTrue(0 <= r["anchored"] <= r["selected"] <= r["eligible"])
            self.assertEqual(r["candidates"], r["validated"])
            self.assertEqual(r["eligible"] + r["rejected"] + r["below_full"], r["validated"])
            self.assertEqual(r["swaps"], r["checks_r2s1"])
            for tag in ("r1", "r2", "r2s1"):
                self.assertTrue(0 <= r["reverted_"+tag] <= r["checks_"+tag] <= r["selected"])
        self.assertEqual([sum(r[k] for r in rows.values()) for k in
                          ("candidates", "rejected", "below_full", "eligible", "selected", "anchored", "swaps")],
                         [322, 31, 4, 287, 200, 146, 3])

    def test_exam_structure(self):
        rows = read_records("questions.csv.gz")
        self.assertEqual(len(rows), 250)
        keys = {(r["set"], r["repo"], r["item"], r["topic"]) for r in rows}
        self.assertEqual(len(keys), 250)
        self.assertEqual(keys, {(r["set"], r["repo"], r["item"], r["topic"]) for r in self.rows
                                if r["set"] != "controls"})
        for r in rows:
            self.assertTrue(0 < int(r["core"]) <= int(r["claims"]))
            self.assertTrue(60 <= int(r["core_points"]) <= 100)
            self.assertTrue(1 <= int(r["files"]) <= int(r["spans"]))
            self.assertTrue(1 <= int(r["distinct"]) <= int(r["lines"]))
            if r["overlap"]:
                self.assertTrue(0 <= int(r["overlap"]) <= int(r["distinct"]))
        for tag, expected in [("released", (243, 294, 7637, 50)), ("four", (1308, 1162, 27766, 170))]:
            panel = [r for r in rows if r["set"] == tag]
            self.assertEqual(tuple(sum(int(r[k]) for r in panel) for k in ("claims", "spans", "lines"))
                             + (sum(int(r["files"]) > 1 for r in panel),), expected)

    def test_shared_topic_contrast(self):
        for tag in ("released", "four"):
            for policy in analyze.POLICIES:
                values = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
                for r in self.rows:
                    if (r["set"] == tag and r["repo"] in ("dspy", "openclaw") and r["policy"] == policy
                        and r["model"] in ("base", "adapter")):
                        values[r["repo"]][r["topic"]][r["model"]].append(float(r["score"]))
                self.assertEqual({repo: len(v) for repo, v in values.items()}, {"dspy": 6, "openclaw": 4})
                obtained = statistics.mean(statistics.mean(statistics.mean(v["adapter"])-statistics.mean(v["base"])
                                             for v in group.values()) for group in values.values())
                self.assertAlmostEqual(obtained, self.saved[tag]["exam"]["same_topics"][policy][0])

    def test_grids(self):
        self.assertEqual(Counter(r["set"] for r in self.rows),
                         {"four": 9600, "released": 1350, "controls": 8700})
        self.assertEqual(sum(r["repeat"] != "" for r in self.rows), 200)
        ceilings = read_records("ceilings.csv.gz")
        self.assertEqual(Counter(r["start"] for r in ceilings), {"standard": 1800, "visible": 1800})
        self.assertTrue(all(float(r["cost"]) <= 20000 for r in ceilings))

    def test_closed_book_lengths(self):
        def key(r):
            return r["set"], r["item"], r["model"], r["trial"]

        recorded = {key(r): r for r in self.rows if r["policy"] == "direct" and r["model"] in analyze.MODELS}
        counts = read_records("lengths.csv.gz")
        self.assertEqual(len(counts), 3150)
        self.assertEqual(set(recorded), {key(r) for r in counts})
        for name in analyze.SIZES:
            totals = defaultdict(Counter)
            omit = set()
            for r in counts:
                if r["set"] != name:
                    continue
                t = recorded[key(r)]
                if r["model"] != "sheet":
                    sign = 1 if r["model"] == "base" else -1
                    totals[r["item"]]["reasoning"] += sign * int(r["reasoning"])
                    totals[r["item"]]["output"] += sign * int(t["output"])
                    totals[r["item"]]["visible"] += sign * int(r["visible"])
                    if int(t["capped"]) or int(t["empty"]):
                        omit.add(r["item"])
                error = abs(int(t["output"]) - int(r["reasoning"]) - int(r["visible"]))
                self.assertLessEqual(error, 262)
            saved = self.saved[name]["lengths"]
            self.assertEqual(len(totals), saved["questions"])
            for field in ("output", "reasoning", "visible"):
                reductions = [v[field] / 3 for v in totals.values()]
                summary = saved["by_question"][field]
                self.assertEqual(sum(x > 0 for x in reductions), summary["count"])
                self.assertAlmostEqual(statistics.median(reductions), summary["median_reduction"])
            self.assertEqual(len(totals) - len(omit), saved["complete_questions"])
            for skip, estimate in [(set(), saved["reasoning_share"][0]), (omit, saved["complete_share"])]:
                gap = {k: sum(v[k] for q, v in totals.items() if q not in skip) for k in ("reasoning", "output")}
                self.assertAlmostEqual(100 * gap["reasoning"] / gap["output"], estimate)
            for m in analyze.MODELS:
                cell = self.saved[name]["cells"][m + "/ordinary/direct"]
                for field in ("reasoning", "visible"):
                    self.assertAlmostEqual(cell[field], statistics.mean(
                        int(r[field]) for r in counts if r["model"] == m and r["set"] == name))

    def test_index_interaction(self):
        for policy in ("k5", "k20"):
            scores = defaultdict(list)
            for r in self.rows:
                if r["set"] == "controls" and r["policy"] == policy and r["search"] in ("source", "expanded"):
                    scores[r["model"], r["search"]].append(float(r["score"]))
            gain = {m: statistics.mean(scores[m, "expanded"]) - statistics.mean(scores[m, "source"])
                    for m in ("adapter", "base")}
            saved = self.saved["controls"]["effects"][f"interaction/expanded_vs_source/{policy}"]
            self.assertAlmostEqual(gain["adapter"] - gain["base"], saved[0])

    def test_quotation_records(self):
        panel = {r["item"]: r for r in read_records("development.csv.gz") if r["repo"] == "commerce"}
        before = {(r["item"], r["trial"]): float(r["score"]) for r in read_records("stages.csv.gz")
                  if r["model"] == "adapter" and r["policy"] == "direct" and r["item"] in panel}
        data = self.saved["controls"]["quotations"]
        original = defaultdict(list)
        q = read_records("quotations.csv.gz")
        self.assertEqual((len(q), len(before), len(panel)), (1992, 249, 83))
        for r in q:
            self.assertIn(r["item"], panel)
            if r["model"] == "two" and r["policy"] == "direct":
                self.assertEqual(float(r["score"]), before[r["item"], r["trial"]])
            if r["model"] == "two" and r["policy"] == "k5":
                original[r["item"]].append(float(r["score"]))
        for item, d in panel.items():
            self.assertAlmostEqual(statistics.fmean(original[item]), float(d["adapter_expanded"]))
        for p, conditions in data.items():
            for label, result in conditions.items():
                values = [float(r["score"]) for r in q if r["policy"] == p and r["model"] == label]
                self.assertEqual(len(values), 249)
                self.assertAlmostEqual(statistics.fmean(values), result["score"][0])
                if label != "two":
                    self.assertAlmostEqual(result["score"][0]-conditions["two"]["score"][0], result["change"][0])
        self.assertNotIn("after", data["k20"])
        c = self.saved["controls"]
        self.assertAlmostEqual(statistics.mean(d[0] for d in c["expansion_by_repo"].values()),
                               c["effects"]["adapter/expansion/k5"][0])

    def test_development_stages(self):
        data = self.saved["controls"]["development_stages"]
        rows = read_records("stages.csv.gz")
        panel = {r["item"]: r["repo"] for r in read_records("development.csv.gz")}
        self.assertEqual(len(rows), 7290)
        for arm, results in data["means"].items():
            points = defaultdict(list)
            for policy in analyze.POLICIES:
                cell = [r for r in rows if r["model"] == arm and r["policy"] == policy]
                self.assertEqual(len(cell), 486)
                self.assertAlmostEqual(results[policy][0], statistics.fmean(float(r["score"]) for r in cell))
                usage = results[policy + "_usage"]
                for field in ("reasoning", "answer"):
                    self.assertEqual(usage["median_" + field], statistics.median(int(r[field + "_chars"]) for r in cell))
                for repo in ("commerce", "openbot"):
                    trials = [r for r in cell if panel[r["item"]] == repo]
                    points[repo].append((statistics.fmean(int(r["output"]) + int(r["input"])/6 for r in trials),
                                         statistics.fmean(float(r["score"]) for r in trials)))
            for n in (2, 3):
                self.assertAlmostEqual(results[f"E{n}"][0],
                                       statistics.fmean(scalar_expertise(v[:n]) for v in points.values()))
        excess = [r for r in rows if r["policy"] != "k20" and int(r["max_turn"]) > 65536]
        self.assertEqual([(panel[r["item"]], r["model"], r["policy"], int(r["max_turn"]), float(r["score"]))
                          for r in excess], [("openbot", "distill5", "k5", 74780, 36.5)])
        for arm, lengths in (("adapter", (29271, 6561.5)), ("full", (8853.5, 9654.5))):
            usage = data["means"][arm]["k20_usage"]
            self.assertEqual((usage["median_reasoning"], usage["median_answer"]), lengths)

    def test_development_overlap(self):
        stages = {(r["model"], r["policy"], r["item"], r["trial"]): r for r in read_records("stages.csv.gz")}
        for name, model, count in (("diagnostics", "sheet", 972), ("self_assessment", "distill5", 498),
                                   ("continuations", "adapter", 1458)):
            matched = 0
            for r in read_records(name + ".csv.gz"):
                if name == "diagnostics":
                    if r["arm"] != "first":
                        continue
                    policy = r["experiment"].removeprefix("guide_")
                elif name == "self_assessment":
                    if r["model"] != "distilled":
                        continue
                    policy = r["policy"]
                else:
                    if r["model"] != "parent" or r["set"] != "development":
                        continue
                    policy = r["policy"]
                other = stages[model, policy, r["item"], r["trial"]]
                self.assertEqual(float(r["score"]), float(other["score"]))
                if "cost" in r:
                    self.assertAlmostEqual(float(r["cost"]), int(other["output"]) + int(other["input"])/6, places=5)
                else:
                    for field in ("input", "output"):
                        self.assertEqual(r[field], other[field])
                matched += 1
            self.assertEqual(matched, count)

    def test_development_diagnostics(self):
        results = self.saved["controls"]["diagnostics"]
        rows = read_records("diagnostics.csv.gz")
        self.assertEqual(Counter(r["experiment"] for r in rows),
                         {"search": 1944, "reader": 747, "guide_direct": 1458, "guide_k5": 1458})
        for name, data in results.items():
            for arm, rec in data["means"].items():
                cell = [r for r in rows if r["experiment"] == name and r["arm"] == arm]
                for field in ("score", "input", "output", "calls"):
                    self.assertAlmostEqual(rec[field], statistics.fmean(float(r[field]) for r in cell))
        self.assertEqual(results["reader"]["opening_counts"], [1, 10, 61, 101, 64, 11, 1])
        for name, contrast, expected in (("search", "questions vs notes", [2.55, .30, 4.82]),
                                         ("search", "notes+questions vs questions", [1.45, -.06, 2.96]),
                                         ("reader", "base vs own", [10.82, 8.02, 13.67])):
            self.assertEqual([round(x, 2) for x in results[name]["effects"][contrast]], expected)

    def test_self_assessment(self):
        data = self.saved["controls"]["self_assessment"]
        rows = read_records("self_assessment.csv.gz")
        self.assertEqual(len(rows), 3486)
        responses_per_question = 2 * (3*5 + 2*3)
        self.assertEqual(Counter(r["split"] for r in rows),
                         {"A": 42*responses_per_question, "B": 41*responses_per_question})
        for policy, results in data.items():
            for model, means in results["means"].items():
                trials = [r for r in rows if r["model"] == model and r["policy"] == policy]
                self.assertAlmostEqual(means["score"], statistics.fmean(float(r["score"]) for r in trials))
                self.assertAlmostEqual(means["cost"], statistics.fmean(
                    int(r["output"]) + int(r["input"]) / 6 for r in trials))
        for policy, model, expected in (("k5", "checks", [-.47, -2.85, 2.20]),
                                        ("k5", "weighted", [.17, -2.69, 2.95]),
                                        ("direct", "ranked", [-1.42, -3.56, .82]),
                                        ("k5", "ranked", [-.81, -4.02, 2.42])):
            self.assertEqual([round(x, 2) for x in data[policy]["effects"][model]], expected)

    def test_common_claims(self):
        records = read_records("claims.csv.gz")
        self.assertEqual(len(records), 790*3*2*3*2)
        groups = defaultdict(list)
        for r in records:
            groups[r["policy"], r["search"], r["item"], r["claim"]].append(r)
        blocks = self.saved["controls"]["claims"]
        for key, summary in blocks.items():
            s, p, flag = key.split("/")
            selected = [values for (policy, search, _, _), values in groups.items()
                        if (policy, search) == (p, s) and all(int(r[flag]) for r in values)]
            self.assertEqual(len(selected), summary["claims"])
            self.assertEqual(len({a[0]["item"] for a in selected}), summary["questions"])
            available = sum(int(a[0]["weight"]) for a in selected)
            self.assertAlmostEqual(available / 100, summary["possible"][0])
            for model in ("base", "adapter"):
                earned = sum(float(r["grade"])*int(r["weight"]) for a in selected
                             for r in a if r["model"] == model)/3
                self.assertAlmostEqual(earned / 100, summary[model][0])
                if model+"_percent" in summary:
                    self.assertAlmostEqual(earned*100 / available, summary[model+"_percent"][0])
            total = self.saved["controls"]["effects"][f"adapter/{s}/{p}/score"][0]
            self.assertAlmostEqual(summary["gap"][0] + summary["other_gap"][0], total)
        main = blocks["ordinary/k20/complete"]
        self.assertEqual((main["questions"], main["claims"]), (76, 348))
        self.assertEqual([round(v, 1) for v in main["gap_percent"]], [-3.9, -6.4, -1.3])

    def test_search_replay(self):
        rows = read_records("retrieval.csv.gz")
        self.assertEqual(len(rows), 1600)
        direct = {(r["repo"], r["item"]): r for r in self.rows if r["set"] == "controls"
                  and r["model"] == "base" and r["policy"] == "direct" and r["trial"] == "0"}
        reference = self.saved["controls"]["retrieval"]
        for name, row in reference.items():
            records = [r for r in rows if r["index"] == name]
            self.assertEqual({(r["repo"], r["item"]) for r in records}, set(direct))
            for page in ("page1", "page5"):
                value = statistics.mean(100*int(r[page])/int(r["spans"]) for r in records)
                self.assertAlmostEqual(value, row[page][0])
                self.assertAlmostEqual(value-reference["full"][page][0], row[page+"_vs_full"][0])
        self.assertEqual([round(x, 2) for x in reference["questions"]["page1_vs_full"]],
                         [-.61, -1.57, .21])
        self.assertEqual(reference["file_masked"]["page5"][0], 0.)
        self.assertEqual(sum(int(r["spans"]) for r in rows if r["index"] == "file_masked"), 1619)
        self.assertAlmostEqual(round(reference["file_masked_blend"]["page5"][0], 2), 4.97)
        self.assertAlmostEqual(round(reference["full_blend"]["page5"][0], 2), 58.90)

    def test_first_page_against_all_indexed_trials(self):
        # The automatic first call is shared across agents and call limits.
        names = {"raw": "source", "full": "expanded"}
        expected = {(names[r["index"]], r["repo"], r["item"]):
                    100 * int(r["page1"]) / int(r["spans"])
                    for r in read_records("retrieval.csv.gz") if r["index"] in names}
        self.assertEqual(len(expected), 200)
        counts = Counter()
        for row in self.rows:
            if row["set"] == "controls" and row["search"] != "ordinary":
                key = row["search"], row["repo"], row["item"]
                # The original trial summaries store coverage to five decimals.
                self.assertAlmostEqual(expected[key], float(row["initial"]), delta=0.0000051)
                counts[key] += 1
        self.assertEqual(counts, {k: 2 * 2 * 3 for k in expected})

    def test_development(self):
        rows = read_records("development.csv.gz")
        self.assertEqual(Counter(r["repo"] for r in rows), {"commerce": 83, "openbot": 79})
        history = self.saved["controls"]["development"]
        for k in rows[0].keys() - {"item", "repo", "split"}:
            self.assertAlmostEqual(history[k]["development"][0],
                                   statistics.mean(float(r[k]) for r in rows))
            model, _, search = k.partition("_")
            current = statistics.mean(float(r["score"]) for r in self.rows
                                      if r["set"] == "controls" and r["policy"] == "k5"
                                      and r["model"] == model and r["search"] == (search or "ordinary"))
            self.assertAlmostEqual(history[k]["controls"][0], current)
            self.assertAlmostEqual(history[k]["change"][0], current - history[k]["development"][0])
        self.assertEqual([round(x, 2) for x in history["adapter_expanded"]["change"]],
                         [-17.55, -21.84, -13.37])
        self.assertEqual([round(x, 2) for x in history["adapter_gain"]["change"]],
                         [2.83, -1.35, 6.99])

    def test_training_mix(self):
        # Independent totals from training logs and observed examples per epoch.
        mix = self.saved["four"]["training_mix"]
        counts = {"commerce": (16185, 7288, 7804), "openbot": (36668, 15410, 15961),
                  "dspy": (19532, 8624, 8897), "openclaw": (101569, 37510, 38039)}
        short_tokens = {"commerce": 31651983, "openbot": 51661689, "dspy": 31997826, "openclaw": 75029721}
        inventory = json.loads((analyze.HERE / "preparation.json").read_text())
        with (analyze.HERE / "training.csv").open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 120)
        for repo, expected in counts.items():
            first, short, final = [mix["by_stage"][stage][repo] for stage in ("1", "2-short", "2")]
            self.assertEqual(tuple(c["presentations"] for c in (first, short, final)), expected)
            self.assertEqual(3*short["tokens"], short_tokens[repo])
            self.assertEqual(3*(first["tokens"]+final["tokens"]), inventory[repo]["training"])
        self.assertEqual(sum(short_tokens.values()), 190341219)
        self.assertEqual(3*mix["second"]["tokens"], 298240248)
        self.assertEqual(mix["second"]["targets"], 24258960)
        self.assertEqual(mix["by_target"]["teacher-search"]["presentations"], 2663)
        self.assertEqual(mix["by_target"]["teacher-prefix"]["constructed"], 1499)
        self.assertEqual(mix["by_target"]["teacher-prefix"]["overlength"], 3)
        self.assertEqual(mix["teacher"]["presentations"], 4159)
        for k, value in mix["teacher_share"].items():
            other = sum(int(r[k]) for r in rows if r["stage"] == "2" and r["task"].startswith(("exam-", "note-")))
            self.assertAlmostEqual(100*(1-other/mix["second"][k]), value)
        self.assertEqual([round(mix["teacher_share"][k], 1) for k in
                          ("presentations", "tokens", "targets")], [5.9, 53.9, 9.0])

    def test_logged_preparation(self):
        logs = json.loads((analyze.HERE / "preparation.json").read_text())
        resources = self.saved["four"]["resources"]
        self.assertEqual(len(logs), 4)
        self.assertEqual(set(logs), set(resources))
        self.assertEqual(sum(v["training"] for v in logs.values()), 740152863)
        for field, expected in (("training_usd", 555.11), ("recorded_usd", 798.78), ("guide_usd", 1.07)):
            self.assertEqual(round(sum(v[field] for v in resources.values()), 2), expected)
        for repo, row in logs.items():
            study = .15*row["input"] + .50*row["output"] + .75*row["training"]
            guide = .15*row["guide_input"] + .50*row["guide_output"]
            self.assertAlmostEqual(study/1e6, resources[repo]["recorded_usd"])
            self.assertAlmostEqual(guide/1e6, resources[repo]["guide_usd"])
        # Independent check against the rounded counts in the original cost analysis.
        costs = self.saved["controls"]["preparation"]
        for repo, expected in (("commerce", (12676, 76210, None, 16605)),
                               ("openbot", (17312, 119410, 167536, 30653))):
            for policy, count in zip(("direct", "brief", "k5", "k20"), expected):
                data = costs[repo][policy]
                by_model = [statistics.mean(.00015*int(r["input"])+.00050*int(r["output"])
                                             for r in self.rows if r["set"] == "controls"
                                             and r["repo"] == repo and r["search"] == "ordinary"
                                             and r["policy"] == policy and r["model"] == model)
                            for model in ("base", "adapter")]
                self.assertAlmostEqual(by_model[0]-by_model[1], data["usd_saved_per_1000"][0])
                if count is None:
                    self.assertNotIn("requests", data)
                else:
                    self.assertEqual(round(data["requests"]), count)

    def test_recovery_intervals(self):
        for prices in self.saved["controls"]["preparation"].values():
            cost = prices["recorded_usd"]
            for label, data in prices.items():
                if label == "recorded_usd":
                    continue
                _, low, high = data["usd_saved_per_1000"]
                if low <= 0:
                    self.assertNotIn("requests_interval", data)
                    continue
                left, right = data["requests_interval"]
                self.assertLess(left, data["requests"])
                self.assertLess(data["requests"], right)
                self.assertAlmostEqual(left*high/1000, cost)
                self.assertAlmostEqual(right*low/1000, cost)

    def test_project_repository_groups(self):
        panel = self.saved["four"]
        for policy in ("direct", "k5", "k20"):
            estimates = []
            for tag, repo_ids in (("shared", ("dspy", "openclaw")), ("additional", ("commerce", "openbot"))):
                estimate, low, high = panel["repository_groups"][tag][policy]
                means = []
                for m in ("base", "adapter"):
                    obs = [float(row["score"]) for row in self.rows if row["set"] == "four"
                           and row["repo"] in repo_ids and row["search"] == "ordinary"
                           and row["policy"] == policy and row["model"] == m]
                    self.assertEqual(len(obs), 300)
                    means.append(statistics.mean(obs))
                self.assertAlmostEqual(estimate, means[1]-means[0])
                self.assertLess(low, estimate)
                self.assertLess(estimate, high)
                estimates.append(estimate)
            self.assertAlmostEqual(statistics.mean(estimates), panel["effects"][f"adapter/ordinary/{policy}/score"][0])

    def test_cost_recovery_at_common_score(self):
        panels = defaultdict(list)
        for r in self.rows:
            if r["set"] == "controls" and r["model"] in ("adapter", "base"):
                key = r["repo"], r["model"], r["search"], r["policy"]
                charge = (.15*int(r["input"]) + .50*int(r["output"]))/1000
                panels[key].append((charge, float(r["score"])))
        for repo, bill in self.saved["controls"]["preparation"].items():
            for search in ("ordinary", "source"):
                prices = bill["target50_" + search]
                totals = []
                for model in ("base", "adapter"):
                    arms = [(search, "k5"), (search, "k20")]
                    arms.extend(("ordinary", p) for p in ("direct", "brief", "cap", "predict", "text"))
                    samples = [panels[repo, model, s, p] for s, p in arms]
                    self.assertTrue(all(len(arm) == 150 for arm in samples))
                    points = [tuple(map(statistics.mean, zip(*arm))) for arm in samples]
                    minimum, _ = scalar_minimum_cost(points, 50)
                    self.assertAlmostEqual(prices[model][0], minimum)
                    totals.append(minimum)
                gain = totals[0] - totals[1]
                self.assertAlmostEqual(prices["usd_saved_per_1000"][0], gain)
                if gain > 0:
                    self.assertAlmostEqual(prices["requests"], bill["recorded_usd"]*1000/gain)
                else:
                    self.assertNotIn("requests", prices)
                self.assertEqual(prices["usd_saved_per_1000"][1] > 0, search == "ordinary")
            count = {"commerce": 12738, "openbot": 10602}[repo]
            self.assertEqual(round(bill["target50_ordinary"]["requests"]), count)

    def test_primary_means_and_areas(self):
        # An independent path from individual trials to the headline numbers.
        grouped = defaultdict(list)
        for row in self.rows:
            if row["search"] == "ordinary" and row["model"] in analyze.MODELS:
                key = row["set"], row["model"], row["policy"], row["repo"]
                cost = int(row["output"]) + int(row["input"]) / 6
                grouped[key].append((cost, float(row["score"])))
        for name, repos in analyze.SIZES.items():
            for model in analyze.MODELS:
                curves = defaultdict(list)
                for policy in analyze.POLICIES:
                    pooled = []
                    for repo, n in repos.items():
                        block = grouped[name, model, policy, repo]
                        self.assertEqual(len(block), 3*n)
                        pooled.extend(block)
                        curves[repo].append(tuple(map(statistics.mean, zip(*block))))
                    cell = self.saved[name]["cells"][f"{model}/ordinary/{policy}"]
                    for k, col in zip(("cost", "score"), zip(*pooled)):
                        self.assertAlmostEqual(statistics.mean(col), cell[k])
                e = statistics.mean(map(scalar_expertise, curves.values()))
                self.assertAlmostEqual(e, self.saved[name]["menus"]["default"][model][0])
                for high, row in self.saved[name]["log_budgets"].items():
                    score = statistics.mean(exact_log_average(points, 3000, int(high))
                                            for points in curves.values())
                    self.assertAlmostEqual(score, row[model][0])
                self.assertLess(max(c for pts in curves.values() for c, _ in pts), 192000)

    def test_indexed_budgets_and_heldout_topics(self):
        # Independent scalar calculation directly from individual trial records.
        grouped = defaultdict(lambda: defaultdict(list))
        for row in self.rows:
            if row["set"] == "controls" and row["model"] in ("base", "adapter"):
                k = row["repo"], row["model"], row["search"], row["policy"]
                cost = int(row["output"]) + int(row["input"]) / 6
                grouped[k][row["topic"]].append((cost, float(row["score"])))
        controls = self.saved["controls"]
        for search in ("ordinary", "source", "expanded"):
            for model in ("base", "adapter"):
                in_sample, held_out = defaultdict(list), defaultdict(list)
                target_costs, target_trials = defaultdict(list), defaultdict(list)
                for repo in ("commerce", "openbot"):
                    groups = [grouped[repo, model, "ordinary", p] for p in
                              ("brief", "cap", "direct", "predict", "text")]
                    groups += [grouped[repo, model, search, p] for p in ("k5", "k20")]
                    topics = sorted(groups[0])
                    self.assertEqual(len(topics), 12)
                    for test in [None] + topics:
                        train = [[pair for topic in topics if topic != test for pair in cell[topic]]
                                 for cell in groups]
                        means = [tuple(map(statistics.mean, zip(*pairs))) for pairs in train]
                        for target in controls["cost_at_score"]:
                            cost, plan = scalar_minimum_cost(means, int(target))
                            if test is None:
                                target_costs[target].append(cost)
                                saved = controls["cost_at_score"][target][search]["allocations"][model][repo]
                                policies = ("brief", "cap", "direct", "predict", "text", "k5", "k20")
                                self.assertAlmostEqual(sum(saved.values()), 1.)
                                self.assertLessEqual(len(saved), 2)
                                total_cost, total_score = [
                                    sum(saved.get(p, 0.) * point[k] for p, point in zip(policies, means))
                                    for k in (0, 1)]
                                self.assertAlmostEqual(total_cost, cost)
                                fitted = controls["cost_at_score"][target][search]["by_repo"][repo]
                                self.assertAlmostEqual(total_cost, fitted[model][0])
                                saved_pct = 100 * (1 - fitted["adapter"][0] / fitted["base"][0])
                                self.assertAlmostEqual(saved_pct, fitted["percent_saved"][0])
                                self.assertGreaterEqual(total_score + 1e-8, int(target))
                            else:
                                for i in range(len(groups[0][test])):
                                    target_trials[target].append([
                                        sum(w * groups[j][test][i][k] for j, w in plan.items())
                                        for k in (0, 1)])
                        for limit in controls["mixtures"]:
                            value, plan = scalar_mixture(means, int(limit))
                            if test is None:
                                result = controls["mixtures_by_repo"][limit][search][repo]
                                self.assertAlmostEqual(value, result[model][0])
                                joint = result["allocations"][model].values()
                                self.assertAlmostEqual(sum(v["probability"] for v in joint), 1.)
                                self.assertAlmostEqual(sum(v["probability"]*v["score"] for v in joint), value)
                                self.assertLessEqual(sum(v["probability"]*v["cost"] for v in joint),
                                                     int(limit) + 1e-6)
                                in_sample[limit].append(value)
                            else:
                                for i in range(len(groups[0][test])):
                                    held_out[limit].append([sum(w*groups[j][test][i][k] for j, w in plan.items())
                                                             for k in (0, 1)])
                for target, row in controls["cost_at_score"].items():
                    result = row[search]
                    self.assertAlmostEqual(statistics.mean(target_costs[target]), result[model][0])
                    self.assertEqual(len(target_trials[target]), 300)
                    for k, col in zip(("cost", "score"), zip(*target_trials[target])):
                        self.assertAlmostEqual(statistics.mean(col), result["heldout"][model][k])
                    b, a = result["base"][0], result["adapter"][0]
                    self.assertAlmostEqual(b-a, result["savings"][0])
                    self.assertAlmostEqual(100*(b-a)/b, result["percent_saved"][0])
                for limit in controls["mixtures"]:
                    result = (controls["mixtures"][limit] if search == "ordinary"
                              else controls["indexed_mixtures"][limit][search])
                    self.assertAlmostEqual(statistics.mean(in_sample[limit]), result[model][0])
                    self.assertEqual(len(held_out[limit]), 300)
                    test = controls["heldout_topics"][limit][search][model]
                    for key, col in zip(("cost", "score"), zip(*held_out[limit])):
                        self.assertAlmostEqual(statistics.mean(col), test[key])

    def test_additional_policies(self):
        """Independently optimize the nine observed policies using scalar means."""
        control = self.saved["controls"]
        grouped = defaultdict(list)
        for r in self.rows:
            if r["set"] == "controls":
                key = r["repo"], r["model"], r["search"], r["policy"]
                grouped[key].append((int(r["output"]) + int(r["input"])/6, float(r["score"])))
        for r in read_records("ceilings.csv.gz"):
            key = r["repo"], r["model"], r["search"], r["start"]
            grouped[key].append((float(r["cost"]), float(r["score"])))
        for search, results in control["additional_policies"].items():
            for model in ("base", "adapter"):
                pairs = []
                for repo in ("commerce", "openbot"):
                    points = []
                    for policy in ("direct", "k5", "k20", "brief", "cap", "text", "predict", "standard", "visible"):
                        access = search if policy in ("k5", "k20", "standard", "visible") else "ordinary"
                        trials = grouped[repo, model, access, policy]
                        self.assertEqual(len(trials), 150)
                        points.append(tuple(map(statistics.fmean, zip(*trials))))
                    pairs.append(points)
                for label, select in (("tools", slice(1, 3)), ("original", slice(3)),
                                      ("seven", slice(7)), ("nine", slice(9))):
                    result = statistics.mean(scalar_expertise(x[select]) for x in pairs)
                    self.assertAlmostEqual(result, results["expertise"][label][model][0])
                for key, solve in (("targets", scalar_minimum_cost), ("budgets", scalar_mixture)):
                    for limit, rec in results[key].items():
                        value = statistics.mean(solve(x, int(limit))[0] for x in pairs)
                        self.assertAlmostEqual(value, rec[model][0])
            if search == "ordinary":
                for new, old in (("original", "default"), ("seven", "expanded"), ("tools", "tools")):
                    np.testing.assert_allclose(results["expertise"][new]["gap"], control["menus"][old]["gap"])
        data = control["additional_policies"]
        self.assertEqual([round(x, 2) for x in data["expanded"]["expertise"]["seven"]["gap"]],
                         [2.06, .73, 3.98])
        self.assertEqual([round(x, 2) for x in data["source"]["budgets"]["10000"]["gap"]],
                         [-3.40, -5.38, -.79])
        self.assertEqual([round(x, 1) for x in data["expanded"]["targets"]["60"]["percent_saved"]],
                         [-4.3, -31.8, 27.4])

    def test_continuations(self):
        rows = read_records("continuations.csv.gz")
        self.assertEqual(Counter((r["set"], r["model"]) for r in rows),
                         {("controls", a): 900 for a in ("parent", "selected", "ordinary")} |
                         {("development", a): 972 for a in ("selected", "ordinary")} |
                         {("development", "parent"): 1458})
        def key(r):
            return r["repo"], r["item"], r["policy"], r["trial"]
        original = {key(r): r for r in self.rows if r["set"] == "controls" and
                    r["model"] == "adapter" and r["search"] == "ordinary" and r["policy"] in analyze.POLICIES}
        older = defaultdict(list)
        for r in rows:
            if r["model"] != "parent":
                continue
            if r["set"] == "controls":
                t = original.pop(key(r))
                self.assertEqual((r["empty"], r["capped"]), (t["empty"], t["capped"]))
                self.assertAlmostEqual(float(r["score"]), float(t["score"]))
                self.assertAlmostEqual(float(r["cost"]), int(t["output"])+int(t["input"])/6)
            elif r["policy"] == "k5":
                older[r["repo"], r["item"]].append(float(r["score"]))
        self.assertFalse(original)
        for r in read_records("development.csv.gz"):
            self.assertAlmostEqual(statistics.fmean(older.pop((r["repo"], r["item"]))), float(r["adapter"]))
        self.assertFalse(older)
        for name, saved in self.saved["controls"]["continuations"].items():
            for model in ("parent", "ordinary", "selected"):
                group = [r for r in rows if r["set"] == name and r["model"] == model]
                points = defaultdict(list)
                for p in analyze.POLICIES:
                    chosen = [r for r in group if r["policy"] == p]
                    if not chosen:
                        self.assertEqual((name, p), ("development", "k20"))
                        continue
                    for field, k in (("cost", p+"_cost"), ("score", p)):
                        self.assertAlmostEqual(statistics.fmean(float(r[field]) for r in chosen),
                                               saved[model][k][0])
                    for repo in ("commerce", "openbot"):
                        points[repo].append(tuple(statistics.fmean(float(r[k]) for r in chosen if r["repo"] == repo)
                                                  for k in ("cost", "score")))
                    n = len(points["commerce"])
                    if n >= 2:
                        self.assertAlmostEqual(statistics.fmean(scalar_expertise(ps) for ps in points.values()),
                                               saved[model]["E"+str(n)][0])
        result = self.saved["controls"]["continuations"]["controls"]
        self.assertEqual([round(x, 2) for x in result["selected vs parent"]["direct"]], [-5.31, -7.3, -3.22])
        self.assertEqual(result["responses"]["selected/direct"]["empty"], 33)

    def test_practice(self):
        rows = read_records("practice.csv.gz")
        self.assertEqual(Counter(r["phase"] for r in rows),
                         {"pretest": 444, "transfer": 310, "retention": 513, "visible": 513})
        files = {s: {r["file"] for r in rows if r["split"] == s} for s in ("diagnostic", "study")}
        self.assertFalse(files["study"] & files["diagnostic"])
        pre = [r for r in rows if r["phase"] == "pretest"]
        self.assertEqual(Counter((r["mistake"], r["malformed"]) for r in pre),
                         {("1", "0"): 172, ("0", "0"): 165, ("0", "1"): 107})
        def counts(phase, arm):
            return {r["site"]: (r["both"], r["different"], r["malformed"]) for r in rows
                    if r["phase"] == phase and r["split"] == "diagnostic" and r["arm"] == arm}
        self.assertEqual(counts("transfer", "none"), counts("retention", "parent"))
        data = self.saved["controls"]["practice"]
        for k, d in data.items():
            if k == "pretest":
                continue
            phase, split = k.split("/") if "/" in k else ("transfer", "diagnostic")
            for arm, estimate in d["both"].items():
                if " vs " in arm:
                    continue
                scores = defaultdict(list)
                for r in rows:
                    if (r["phase"], r["split"], r["arm"]) == (phase, split, arm):
                        scores[r["repo"]].append(int(r["both"])*100/6)
                self.assertEqual(set(map(len, scores.values())), {39, 70} if split == "study" else {35, 27})
                self.assertAlmostEqual(statistics.fmean(map(statistics.fmean, scores.values())), estimate[0])
        self.assertEqual([round(x, 2) for x in data["transfer"]["both"]["selected vs single"]],
                         [10.24, 4.47, 14.79])
        self.assertEqual([round(x, 2) for x in data["transfer"]["both"]["selected vs ordinary"]],
                         [4.94, -.76, 10.04])
        for field, expected in (("both", [16.0, 7.3]), ("capped", [1.1, 61.2]), ("format_error", [32., 78.7])):
            measured = data["visible/diagnostic"][field]
            self.assertEqual([round(measured[m][0], 1) for m in ("parent", "selected")], expected)

    def test_offline_execution(self):
        counts = defaultdict(Counter)
        for r in self.rows:
            if r["ran"] == "":
                continue
            self.assertEqual(r["set"], "controls")
            key = "/".join(r[f] for f in ("model", "search", "policy"))
            c = counts[key]
            c["n"] += 1
            c["ran"] += int(r["ran"])
            if float(r["score"]) == 100:
                c["perfect"] += 1
                c["eligible_perfect"] += int(r["eligible"])
                c["passed_perfect"] += int(r["ran"])
            c["passed_credit"] += int(r["ran"])*float(r["score"])
        self.assertEqual(len(counts), 17)
        self.assertEqual(sum(c["ran"] for c in counts.values()), 522)
        self.assertEqual(sum(c["perfect"] for c in counts.values()), 152)
        self.assertEqual(sum(c["eligible_perfect"] for c in counts.values()), 47)
        self.assertEqual(sum(c["passed_perfect"] for c in counts.values()), 33)
        for key, c in counts.items():
            self.assertEqual(c["n"], 300)
            for field in ("ran", "passed_perfect", "passed_credit"):
                self.assertAlmostEqual(c[field]/300, self.saved["controls"]["cells"][key][field])

    def test_reported_effects(self):
        a, b, c = (self.saved[n] for n in ("four", "released", "controls"))
        for block, expected in [(a, [22.2, 20.0, 24.7]), (b, [14.9, 11.8, 17.2]),
                                (c, [20.5, 18.0, 22.8])]:
            for menu in block["menus"].values():
                self.assertAlmostEqual(menu["cost_part"][0] + menu["score_part"][0], menu["gap"][0])
            self.assertEqual([round(x, 1) for x in block["menus"]["default"]["gap"]], expected)
        self.assertEqual([round(x) for x in c["reduction"]["percent"]], [81, 72, 88])
        self.assertEqual([round(x, 1) for x in a["effects"]["adapter/distill5/E3"]], [-.6, -3.2, 2.1])
        self.assertEqual([round(x, 1) for x in c["effects"]["adapter/ordinary_vs_sheet/k20"]],
                         [-5.6, -8.1, -3.1])
        for key, expected in [("adapter/ordinary/k5/score", 13.56), ("adapter/source/k5/score", .06),
                              ("adapter/expansion/k5", 10.14), ("interaction/source/k5", -13.50)]:
            self.assertEqual(round(c["effects"][key][0], 2), expected)
        for model, expected in [("base", 33.2), ("adapter", 21.4)]:
            old, new = [a["cells"][model + "/ordinary/" + p]["score"] for p in ("k5", "k20")]
            self.assertEqual(round(new-old, 1), expected)
        for model, expected in [("base", 18.6), ("sheet", 12.7)]:
            self.assertEqual(round(b["weights"]["0"][model][0], 1), expected)
        for field, expected in [("input", 28010), ("output", 6094)]:
            base, guide = [b["cells"][m + "/ordinary/k5"][field] for m in ("base", "sheet")]
            self.assertEqual(round(guide-base), expected)
        for model, expected in [("base", 20), ("adapter", 57)]:
            self.assertTrue(math.isclose(c["cells"][model + "/ordinary/k20"]["ran"]*300, expected))
        for key, expected in [("base/ordinary", (5.9, 17.3)), ("adapter/ordinary", (37.3, 45.5)),
                              ("base/expanded", (41.2, 61.8)), ("adapter/expanded", (39.2, 31.8))]:
            self.assertEqual(tuple(round(c["lamp"][key][f], 1) for f in ("shown", "score")), expected)


if __name__ == "__main__":
    unittest.main(verbosity=2)
