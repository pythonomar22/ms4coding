"""Offline checks of the estimators and the supplied numerical results."""
from collections import Counter, defaultdict
import csv
import gzip
import itertools
import json
import math
import statistics
import unittest

import numpy as np

import analyze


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


def exact_log_average(pairs, low, high):
    """Evaluate the score once in each interval between distinct policy costs."""
    breaks = sorted({low, high, *(c for c, _ in pairs if low < c < high)})
    total = 0.0
    for left, right in zip(breaks, breaks[1:]):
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
        for name in analyze.SIZES:
            self.compare(analyze.analyze(name, data[name], ids[name]), self.saved[name], name)

    def test_grids(self):
        self.assertEqual(Counter(r["set"] for r in self.rows),
                         {"four": 9600, "released": 1350, "controls": 8700})
        self.assertEqual(sum(r["repeat"] != "" for r in self.rows), 200)
        ceilings = read_records("ceilings.csv.gz")
        self.assertEqual(Counter(r["start"] for r in ceilings), {"standard": 1800, "visible": 1800})
        self.assertTrue(all(float(r["cost"]) <= 20000 for r in ceilings))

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
        self.assertEqual(len(rows), 1300)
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
