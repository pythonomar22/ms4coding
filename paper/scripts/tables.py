"""Generate paper tables from the numerical supplement, saved summaries and local logs.

All writes are relative to this script. No model or grading service is invoked.
"""
import collections
import csv
import gzip
import json
import math
import pathlib
import statistics

PAPER = pathlib.Path(__file__).resolve().parents[1]
ROOT = PAPER.parent
OUT = PAPER / "generated"
EXAMS = (("commerce", "Commerce"), ("openbot", "OpenBot"), ("dspy", "DSPy"), ("openclaw", "OpenClaw"))
SYSTEMS = (("no study", "Base"), ("cheatsheet", "Cheatsheet"), ("recipe, long rows", "Adapter"))
SHORT_NAMES = ("base", "sheet", "adapter")
BUDGETS = ("direct", "k5", "k20")
# Contiguous runs of (loss weight, length) after the causal shift.
# replay_training.py checks these against the archived Commerce conversations.
EXAMPLE_MASKS = {
    key: list(map(tuple, counts))
    for key, counts in json.loads((PAPER / "analysis/masks.json").read_text()).items()
}
TRAININGS = (("commerce", "study-recite2", "study-recite2-long"), ("openbot", "study-recite", "study-recite-ob-long"),
             ("dspy", "study-recite", "study-long"), ("openclaw", "study-recite", "study-long"))
SHORT_TRAININGS = {"commerce": "study-recite2-taught7", "openbot": "study-recite-ob-taught3",
                   "dspy": "study-recipe", "openclaw": "study-recipe"}


def load(name):
    return json.loads((ROOT / "docs" / "pooled" / name).read_text())


def confirm(name):
    return json.loads((ROOT / "docs" / "confirmation" / (name + ".json")).read_text())


def signed(values, digits=1):
    def f(v):
        if v == 0:
            return f"{0:.{digits}f}"
        # Preserve the side of zero when an interval endpoint is very small.
        places = digits
        while places < 3 and abs(v) < .5 * 10**(-places):
            places += 1
        return f"{v:+.{places}f}"
    est, lo, hi = map(f, values)
    return rf"${est}$ [${lo}$, ${hi}$]"


def between(v, digits=1):
    return f"{v[0]:.{digits}f} [{v[1]:.{digits}f}, {v[2]:.{digits}f}]"


def row(*fields):
    return " & ".join(map(str, fields)) + r" \\"


def write(name, lines):
    (OUT / f"tab_{name}.tex").write_text("\n".join(lines) + "\n")


def paired(a, b):
    """Place rubric points and thousands of weighted tokens in adjacent columns."""
    return f"{a:.1f} & {b/1000:.1f}"


def summary(results):
    groups = [("released", "StudyBench, 50 questions on DSPy and OpenClaw"),
              ("four", "Project exams, 50 questions per repository")]
    lines, exams, subjects, savings, contributions, matching = [], [], [], [], [], []
    for name, label in [*groups, ("controls", "Controls, 100 questions on Commerce and OpenBot")]:
        r = results[name]
        block = [rf"\multicolumn{{10}}{{@{{}}l}}{{\itshape {label}}} \\"]
        for m, (_, title) in zip(SHORT_NAMES, SYSTEMS):
            cells = [r["cells"][f"{m}/ordinary/{p}"] for p in BUDGETS]
            values = [paired(cell["score"], cell["cost"]) for cell in cells]
            e, lower, upper = r["menus"]["default"][m]
            values.append(f"{r['menus']['tools'][m][0]:.1f}")
            if name != "controls":
                values.append(f"{r['weights']['0'][m][0]:.1f}")
            block.append(row(title, *values, f"{e:.1f} [{lower:.1f}, {upper:.1f}]"))
        if name == "controls":
            write("additional", block[1:])
            continue
        if lines:
            lines.append(r"\addlinespace")
        lines.extend(block)
        scope = "StudyBench" if name == "released" else "Project"
        stats = r["exam"]["repositories"]
        if exams:
            exams.append(r"\addlinespace")
        for j, (repo,title) in enumerate(EXAMS[2:] if name == "released" else EXAMS):
            d = stats[repo]
            quotas = str(d["low"]) if d["low"] == d["high"] else f'{d["low"]}--{d["high"]}'
            exams.append(row(scope if j == 0 else "", title, d["questions"], d["topics"], quotas,
                             d["claims"], d["core"], d["spans"], f'{d["multi"]}/{d["questions"]}'))
        for j, (repo, title) in enumerate(EXAMS[2:]):
            d = stats[repo]
            matching.append(row(scope if not j else "", title, f'{d["lines"]:,}', d["questions"],
                                rf'{100*d["median_overlap"]:.1f}\%', d["half_overlap"]))
        subjects.append(row(scope, *(signed(r["exam"]["same_topics"][policy]) for policy in BUDGETS)))
        lengths = r["lengths"]
        share, lo, hi = lengths["reasoning_share"]
        shorter = [
            f'{lengths["by_question"][k]["count"]}/{lengths["questions"]}'
            for k in ("reasoning", "visible")
        ]
        base, trained = (r["cells"][f"{m}/ordinary/direct"]["output"] for m in ("base","adapter"))
        savings.append(row(scope, f"{base:,.0f}", f"{trained:,.0f}", *shorter,
                           rf"{share:.1f}\% [{lo:.1f}, {hi:.1f}]"))
        if contributions:
            contributions.append(r"\addlinespace")
        contributions.append(rf"\multicolumn{{5}}{{@{{}}l}}{{\itshape {label}}} \\")
        repos = EXAMS[2:] if name == "released" else EXAMS
        for repo, title in [*repos, ("pooled", "Mean")]:
            part = r["budget_partition"][repo]
            both = between([x * 100 for x in part["both"]])
            contributions.append(row(title, both, *(signed(part[k], 2) for k in
                                     ("exclusive_gap", "shared_gap", "total_gap"))))
    write("main", lines)
    write("exams", exams)
    write("overlap", matching)
    write("shared", subjects)
    subsets = results["four"]["repository_groups"]
    write("repo_groups", [
        row(title, *(signed(subsets[key][p]) for p in BUDGETS))
        for key, title in (("shared", "DSPy and OpenClaw"), ("additional", "Commerce and OpenBot"))
    ])
    write("savings", savings)
    write("partition", contributions)


def individual_responses(results):
    """Answers that completed within the minimum budget and its first doubling."""
    lines = []
    for suite, name in (("released", "StudyBench"), ("four", "Project")):
        if lines:
            lines.append(r"\addlinespace")
        trials = 3 * results[suite]["lengths"]["questions"]
        for i, (limit, stats) in enumerate(results[suite]["finished"].items()):
            totals = [round(stats["finished"][m][0] * trials) for m in ("base", "adapter")]
            estimates = stats["finished_score"]
            lines.append(row(name if i == 0 else "", f"{int(limit):,}",
                             *(f"{n}/{trials}" for n in totals),
                             *(f"{estimates[m][0]:.1f}" for m in ("base", "adapter")),
                             signed(estimates["gap"])))
    write("finished", lines)


def checkpoint_assignments(results):
    """Compare four fixed choices of checkpoints for answering and searching."""
    groups = [("released", "StudyBench", EXAMS[2:]), ("four", "Project exams", EXAMS)]
    choices = ("base/base", "base/adapter", "adapter/adapter", "adapter/base")
    lines, detail = [], []
    for group, title, repos in groups:
        if detail:
            detail.append(r"\addlinespace")
        detail.append(rf"\multicolumn{{7}}{{@{{}}l}}{{\itshape {title}}} \\")
        for repo, label in [*repos, ("pooled", "Mean")]:
            scores = results[group]["assignments"][repo]
            values = [f"{scores[tag][0]:.1f}" for tag in choices]
            if repo == "pooled":
                lines.append(row(title, *values, signed(scores["memory_vs_none"]),
                                 signed(scores["memory_vs_all"])))
            detail.append(row(label, *values, signed(scores["memory_vs_all"]),
                              signed(scores["search_vs_none"])))
    write("switch", lines)
    write("swapdetail", detail)


def exam_transfer(results):
    """Score each fixed budget-to-call rule on the other exam, including misses."""
    lines = []
    for target, title in (("released", "Select on project exams, evaluate on StudyBench"),
                          ("four", "Select on StudyBench, evaluate on project exams")):
        tab = results[target]["selection_from_other_exam"]["pooled"]
        if lines:
            lines.append(r"\addlinespace")
        lines.append(rf"\multicolumn{{7}}{{@{{}}l}}{{\itshape {title}}} \\")
        for key, name in (("base", "Base"), ("sheet", "Cheatsheet"), ("adapter", "Adapter"),
                          ("search_only", "Search only"), ("recall_only", "Recall only")):
            record = tab[key]
            gaps = (signed(record["vs_"+arm]) if key != arm else "--" for arm in ("base", "adapter"))
            fractions = (between([100*v for v in record[metric]]) for metric in ("unused", "overrun"))
            lines.append(row(name, f'{record["target_expertise"][0]:.1f}', *fractions,
                             between(record["score"]), *gaps))
    write("transfer", lines)


def exam_construction():
    with (PAPER / "analysis/construction.csv").open() as f:
        counts = {r["repo"]: {k: int(v) for k,v in r.items() if k != "repo"} for r in csv.DictReader(f)}
    lines = []
    for k, title in [
        ("raw", "Issues collected"), ("filtered", "After filtering"), ("assigned", "Assigned to a topic"),
        ("proposed", "Topics considered"), ("topics", "Topics used"),
        ("candidates", "Candidate questions"), ("validated", "Passed offline checks"),
        ("rejected", "Rejected by critic"), ("below_full", "Reference below full credit"),
        ("eligible", "Eligible for selection"), ("selected", "Final questions"),
        ("anchored", "With a recorded issue"),
        ("checks_r1", "First review, regraded"), ("reverted_r1", "Reverted"),
        ("checks_r2", "Second review, regraded"), ("reverted_r2", "Reverted"),
        ("swaps", "Replaced within topic"), ("checks_r2s1", "Replacements regraded"),
    ]:
        if k in ("proposed", "candidates", "checks_r1"):
            lines.append(r"\addlinespace")
        numbers = [counts[r][k] for r, _ in EXAMS]
        lines.append(row(title, *(f"{v:,}" for v in [*numbers, sum(numbers)])))
    write("construction", lines)


def generation_lengths(results):
    lengths, shares = [], []
    for key, label in (("released", "StudyBench"), ("four", "Project"), ("controls", "Controls")):
        r = results[key]
        n = r["lengths"]["questions"]
        for i, (model, (_, title)) in enumerate(zip(SHORT_NAMES, SYSTEMS)):
            cell = r["cells"][model + "/ordinary/direct"]
            counts = (f"{cell[name]:,.0f}" for name in ("output", "reasoning", "visible"))
            lengths.append(row(label if i == 0 else "", title, 3*n, *counts,
                               f"{cell['absolute_residual']:.1f}"))
        lengths.append(r"\addlinespace")
        stats = r["lengths"]
        pct, lo, hi = stats["reasoning_share"]
        question_stat = stats["by_question"]["reasoning"]
        shares.append(row(label, n, question_stat["count"], f"{question_stat['median_reduction']:,.0f}", rf"{pct:.1f}\% [{lo:.1f}, {hi:.1f}]",
                          stats["complete_questions"], rf"{stats['complete_share']:.1f}\%"))
    write("lengths", lengths[:-1])
    write("shares", shares)


def detailed(exams, original, results):
    rows, diffs = [], []
    for key, label, scope in (("released", "StudyBench", EXAMS[2:]),
                              ("four", "Project", EXAMS), ("controls", "Controls", EXAMS[:2])):
        for cb, title in scope:
            n = original["questions"][cb] if key == "released" else 50
            group = f"{label}, {title} ({n} questions)"
            rows.append(rf"\multicolumn{{9}}{{@{{}}l}}{{\itshape {group}}} \\")
            for m, (_, name) in zip(SHORT_NAMES, SYSTEMS):
                a = results[key]["repositories"][cb]["models"][m]
                rows.append(row(name, *(paired(a[p][0], a["cost"][p]) for p in BUDGETS),
                                f"{a['E2'][0]:.1f}", between(a["E3"])))
            rows.append(r"\addlinespace")
    for result, scope in ((exams, EXAMS), (original, EXAMS[2:])):
        for cb, name in (*scope, ("all", "Pooled")):
            entry = result["all"] if cb == "all" else result["codebases"][cb]
            if result is original:
                name = "Released " + name if cb != "all" else "StudyBench"
            diffs.append(rf"\multicolumn{{5}}{{@{{}}l}}{{\itshape {name}}} \\")
            for ref, label in (("no study", "Base"), ("cheatsheet", "Cheatsheet"), ("the recipe", "5-call training")):
                d = entry["differences"].get("recipe, long rows minus " + ref)
                if d:
                    diffs.append(row(label, *(signed(d[p]) for p in (*BUDGETS, "E3"))))
            diffs.append(r"\addlinespace")
    write("full", rows[:-1])
    write("diff", diffs[:-1])


def ladder(four):
    """Use the same response records as the other project-exam tables."""
    lines = []
    stages = (("early", "Less practice, no recitation"), ("recitation", "Stage 1 only"),
              ("distill5", "Stage 2, 5 calls"), ("adapter", "Stage 2, 5 and 20 calls"))
    for model, name in stages:
        values = []
        for policy in BUDGETS:
            cell = four["cells"].get(f"{model}/ordinary/{policy}")
            if cell is None:
                if model not in ("early", "recitation") or policy != "k20":
                    raise ValueError(f"Missing policy for {model}: {policy}")
                values.extend(("--", "--", "--"))
                continue
            values.append(paired(cell["score"], cell["cost"]))
            if policy != "direct":
                values.append(f"{cell['calls']:.2f}")
        summary = four["stages"][model]
        lines.append(row(name, *values, f"{summary['E2'][0]:.1f}",
                         f"{summary['E3'][0]:.1f}" if "E3" in summary else "--"))
    write("ladder", lines)


def tokens(results):
    lines = []
    for model, (_, name) in zip(SHORT_NAMES, SYSTEMS):
        for i, p in enumerate(BUDGETS):
            c = results["four"]["cells"][f"{model}/ordinary/{p}"]
            lines.append(row(name if i == 0 else "", ("0", "5", "20")[i],
                             *(f"{c[k]:,.0f}" for k in ("input", "cached", "output")), f"{c['calls']:.1f}",
                             *(round(600*c[k]) for k in ("empty", "capped")), f"{c['nonempty_score']:.1f}"))
        lines.append(r"\addlinespace")
    write("tokens", lines[:-1])


def study():
    lines, cols, total = [], [], 0.
    for (cb, first, second), (_, label) in zip(TRAININGS, EXAMS):
        for i, (stage, run) in enumerate((("Recitation", first), ("Distillation", second))):
            d = ROOT / "runs" / "train" / run / cb
            log = [json.loads(line) for line in (d / "metrics.jsonl").open()]
            cfg = json.loads((d / "config.json").read_text())
            assert (cfg["epochs"], cfg["rank"], cfg["recite"], cfg["lr"]) == (3, 32, 6, (4e-4, 2e-4)[i])
            count = sum(r["examples"] for r in log if r["epoch"] == 1)
            tok = sum(r["tokens"] for r in log)
            total += tok*.75/1e6
            lines.append(row(label if not i else "", stage, f"{count:,}", f"{len(log):,}",
                             f"{log[-1]['elapsed']/3600:.1f}", f"{tok/1e6:.1f}", f"{tok*.75/1e6:.2f}"))
        lines.append(r"\addlinespace")
        d = ROOT / "runs" / "study" / cb

        def records(filename, directory=d):
            with (directory / (filename + ".jsonl")).open() as f:
                for line in f:
                    yield json.loads(line)

        notes = list(records("notes"))
        rounds = collections.Counter(q.get("round", 1) for q in records("questions"))
        worked = [r["id"] if not r.get("problem") else None for r in records("worked")]
        col = {"Files with notes": len({n["path"] for n in notes}), "Source units with notes": len(notes),
               "Facts in notes": sum(len(n["facts"]) for n in notes),
               "Practice questions, rounds 1--2": rounds[1] + rounds[2],
               "Practice questions, later rounds": sum(n for r, n in rounds.items() if r > 2),
               "Attempted solutions": len(worked), "Passing solutions": sum(map(bool, worked)),
               "Questions with a passing solution": len(set(worked) - {None})}
        missing = 0
        for label, k in (("base", 5), ("long", 20)):
            n = tried = kept = 0
            for item in records("taught-" + label):
                n += 1
                tried += int("teacher" in item)
                if item["kept"]:
                    kept += 1
                    s, t = item["student"]["mark"], item["teacher"]["mark"]
                    assert t >= .5 and (s is None or t >= s)
                    missing += s is None
            col[f"Student openings, {k} calls"] = n
            col[rf"\quad Teacher attempts, {k} calls"] = tried
            col[rf"\quad Retained, {k} calls"] = kept
        for label in ("Student openings", r"\quad Teacher attempts", r"\quad Retained"):
            col[f"{label}, both budgets"] = sum(col[f"{label}, {k} calls"] for k in (5, 20))
        col["Retained without a student grade"] = missing
        cols.append(col)
    print(f"Training across eight runs at the reference rate: USD {total:.2f}")
    write("training", lines[:-1])
    material = []
    for i, name in enumerate(cols[0]):
        if i in (3, 8, 11, 14):
            material.append(r"\addlinespace")
        material.append(row(name, *(f"{c[name]:,}" for c in cols), f"{sum(c[name] for c in cols):,}"))
    write("material", material)


def practice_records():
    with gzip.open(PAPER / "analysis/source_groups.csv.gz", "rt") as stream:
        source = {r["repo"]: {k: int(v) for k, v in r.items() if k != "repo"}
                  for r in csv.DictReader(stream)}
    for table, names in (
        ("groups", ("files", "definitions", "units", "seeds", "narrow", "wide")),
        ("requests", ("questions", "one", "two", "three_plus", "first", "added")),
        ("solutions", ("eligible", "attempts", "caught", "changed", "none", "repaired",
                       "main_unaffected", "tools", "closed")),
    ):
        lines = [row(title, *(f"{source[cb][k]:,}" for k in names)) for cb, title in EXAMS]
        if table == "solutions":
            lines.append(r"\midrule")
            lines.append(row("Total", *(f"{sum(r[k] for r in source.values()):,}" for k in names)))
        write(table, lines)
    with gzip.open(PAPER / "analysis/trained_overlap.csv.gz", "rt") as stream:
        data = list(csv.DictReader(stream))
    lines = []
    for panel, title in (("released", "StudyBench"), ("four", "Project")):
        if lines:
            lines.append(r"\addlinespace")
        for repo, label in EXAMS:
            rows = [r for r in data if (r["set"], r["repo"]) == (panel, repo)]
            if not rows:
                continue
            single = [int(r["single"]) / int(r["distinct"]) for r in rows]
            pooled = [int(r["pooled"]) / int(r["distinct"]) for r in rows]
            used, = {int(r["practice"]) for r in rows}
            lines.append(row(title, label, len(rows), f"{used:,}", f"{max(float(r['text']) for r in rows):.3f}",
                             *(rf"{100 * statistics.median(x):.1f}\%" for x in (single, pooled)),
                             sum(r >= 0.5 for r in single)))
    write("practice_overlap", lines)


def training_resources():
    """Separate model fitting, data collection, and independent guide prices."""
    raw = json.loads((PAPER / "analysis/preparation.json").read_text())
    out, totals = [], [0., 0., 0., 0.]
    for repo, label in EXAMS:
        r = raw[repo]
        training = .75 * r["training"] / 1e6
        collection = (.15 * r["input"] + .50 * r["output"]) / 1e6
        guide = (.15 * r["guide_input"] + .50 * r["guide_output"]) / 1e6
        amounts = [training, collection, training+collection, guide]
        totals = [t+x for t,x in zip(totals, amounts)]
        out.append(row(label, *(f"{x:.2f}" for x in amounts)))
    out.extend((r"\midrule", row("Total", *(f"{x:.2f}" for x in totals))))
    write("study_cost", out)

    # Both distillation runs share stage 1. Only the selected stage 2 is
    # included in the cost of producing the final adapter.
    training = PAPER / "analysis/training.csv"
    replay = collections.defaultdict(collections.Counter)
    with training.open() as f:
        for record in csv.DictReader(f):
            key = (record["repo"], record["stage"])
            for field in ("presentations", "tokens", "targets"):
                replay[key][field] += 3 * int(record[field])
    volume, checked_steps, billed = [], 0, 0
    names = (("1", "Stage 1"), ("2-short", "Stage 2, 5 calls"), ("2", "Stage 2, 5 and 20 calls"))
    for stage, label in names:
        tokens = steps = targets = 0
        lengths = set()
        for repo, first, second in TRAININGS:
            run = {"1": first, "2-short": SHORT_TRAININGS[repo], "2": second}[stage]
            path = ROOT / "runs/train" / run / repo
            cfg = json.loads((path / "config.json").read_text())
            # The first configurations predate the CLI length option in train/sft.py.
            lengths.add(cfg.get("max_tokens", 20_000) if stage == "1" else cfg["max_tokens"])
            log = [json.loads(s) for s in (path/"metrics.jsonl").read_text().splitlines()]
            actual = replay[repo, stage]
            assert actual["tokens"] == sum(r["tokens"] for r in log), (repo, stage)
            assert actual["presentations"] == sum(r["examples"] for r in log), (repo, stage)
            tokens += actual["tokens"]
            targets += actual["targets"]
            steps += len(log)
            if stage != "2-short":
                billed += actual["tokens"]
        assert len(lengths) == 1
        checked_steps += steps
        volume.append(row(label, f"{lengths.pop():,}", f"{steps:,}", f"{tokens/1e6:.2f}",
                          f"{targets/1e6:.2f}", rf"{100*targets/tokens:.1f}\%"))
    assert billed == sum(r["training"] for r in raw.values())
    assert checked_steps == 8308
    write("volume", volume)



def example_counts():
    with (PAPER / "analysis/training.csv").open() as f:
        records = {r["task"]: r for r in csv.DictReader(f) if r["stage"] == "1" and r["repo"] == "commerce"}
    lines = []
    total = collections.Counter()
    for label, names in [
        ("Summary to location and reverse", ["note-what", "note-where"]),
        ("Situation or question to fact", ["note-situation", "note-question"]),
        ("First read for a fact", ["note-search"]),
        ("Read and answer about a fact", ["note-tools"]),
        ("First reads for a problem", ["exam-search"]),
        ("Recall without a solution", ["exam-recall"]),
        ("Solution without tools", ["exam-closed"]),
        ("Solution with tools", ["exam-tools"]),
    ]:
        fields = ("constructed", "presentations", "tokens", "targets")
        data = {k: sum(int(records[n][k]) for n in names) for k in fields}
        total.update(data)
        if names == ["exam-search"]:
            lines.append(r"\addlinespace")
        count = data["constructed"]
        lines.append(row(label, f"{count:,}", data["presentations"]//count,
                         *(f"{data[k]:,}" for k in fields[1:])))
    lines.append(r"\midrule")
    lines.append(row("Total", f"{total['constructed']:,}", "--", *(f"{total[k]:,}" for k in fields[1:])))
    write("first_stage", lines)


def control_tables(r):
    lines = []
    for key, title in (("default", "Default"), ("brief", "+ Brief"),
                       ("capped", "+ Cap"), ("visible", "+ Visible"), ("expanded", "+ Predict")):
        a = r["menus"][key]
        lines.append(row(title, *(f"{a[m][0]:.1f}" for m in SHORT_NAMES), signed(a["gap"])))
    write("cheap", lines)
    lines = []
    for key, title in zip(("direct", "brief", "cap", "text", "predict"),
                          ("Default", "Brief", "Capped", "Visible start", "Predict")):
        cells = [r["cells"][f"{m}/ordinary/{key}"] for m in SHORT_NAMES]
        lines.append(row(title, *(f"{c['score']:.1f} & {c['cost']:,.0f} & {round(300*c['empty'])}" for c in cells)))
    write("policies", lines)
    lines = []
    for p in ("k5", "k20"):
        for i, (s, title) in enumerate((("ordinary", "Standard"), ("source", "Source"), ("expanded", "Expanded"))):
            a, b = (r["cells"][f"{m}/{s}/{p}"] for m in ("base", "adapter"))
            lines.append(row(p[1:] if not i else "", title,
                             f"{a['score']:.1f}", f"{b['score']:.1f}",
                             f"{a['cost']/1000:.1f}", f"{b['cost']/1000:.1f}",
                             f"{a['shown']:.1f}", f"{b['shown']:.1f}",
                             signed(r["effects"][f"adapter/{s}/{p}/score"])))
        lines.append(r"\addlinespace")
    write("index", lines[:-1])
    lines = []
    for p in BUDGETS[1:]:
        for i, (search, label) in enumerate((("ordinary", "Standard"), ("source", "Source"), ("expanded", "Expanded"))):
            cell = r["claims"][f"{search}/{p}/complete"]
            lines.append(row(p[1:] if not i else "", label, cell["questions"], cell["claims"],
                             *(f"{cell[k][0]:.2f}" for k in ("possible", "base", "adapter")), signed(cell["gap"], 2)))
        lines.append(r"\addlinespace")
    write("claims", lines[:-1])
    coverage = []
    for search, name, rule in (("ordinary", "Standard", "complete"), ("source", "Source", "complete"),
                               ("expanded", "Expanded", "complete"), ("ordinary", "Standard", "covered")):
        cell = r["claims"][f"{search}/k20/{rule}"]
        coverage.append(row(name, "All" if rule == "complete" else "At least half", cell["claims"],
                            *(f"{cell[m+'_percent'][0]:.1f}" for m in ("base", "adapter")),
                            signed(cell["gap_percent"])))
    write("claim_shares", coverage)
    lines = []
    for p, label in zip(BUDGETS, ("0", "5", "20")):
        for search, name in (("ordinary", "Standard"), ("source", "Source"), ("expanded", "Expanded")):
            if p == "direct" and search != "ordinary":
                continue
            for m, (_, title) in zip(SHORT_NAMES, SYSTEMS):
                if m == "sheet" and search != "ordinary":
                    continue
                a = r["cells"][f"{m}/{search}/{p}"]
                lines.append(row(label if m == "base" and search == "ordinary" else "",
                                 name if m == "base" else "", title, f"{a['score']:.1f}",
                                 *(round(300*a[f]) for f in ("perfect", "eligible", "ran", "passed_perfect")),
                                 f"{a['passed_credit']:.2f}"))
            lines.append(r"\addlinespace")
    write("exec", lines[:-1])
    lines = []
    for key, label in (("raw", "Source"), ("production", "Production files only"),
                       ("raw_in_noted_files", "Files with notes, code only"),
                       ("notes", "Source + notes"), ("questions", "Source + practice questions"),
                       ("through_round_2", "Notes + first two rounds"), ("full", "Full expansion"),
                       ("rotated", "Rotated within files"), ("shuffled", "Shuffled across locations"),
                       ("full_blend", "Expanded and source, 3 to 1"),
                       ("file_masked", "File descriptions withheld"),
                       ("file_masked_blend", "Withheld and source, 3 to 1")):
        block = r["retrieval"][key]
        gap = signed(block["page1_vs_full"]) if key != "full" else "--"
        lines.append(row(label, f"{block['commerce'][0]:.1f}", f"{block['openbot'][0]:.1f}",
                         f"{block['page1'][0]:.1f}", gap, f"{block['page5'][0]:.1f}"))
    write("retrieval", lines)
    continuation = r["continuations"]["controls"]
    practice = r["practice"]
    lines = []
    for arm, label in (("parent", "Two stages"), ("ordinary", "+ preselected pair"),
                       ("selected", "+ pair targeting a prior error")):
        d = continuation[arm]
        exact = [practice["retention/"+split]["both"][arm][0] for split in ("study", "diagnostic")]
        lines.append(row(label, *(f"{x:.1f}" for x in exact),
                         *(f"{d[k][0]:.1f}" for k in ("direct", "k5", "k20")),
                         f"{d['direct_cost'][0]:,.0f}", continuation["responses"][arm+"/direct"]["empty"],
                         f"{d['E3'][0]:.1f}"))
    write("corrections", lines)
    transfer = practice["transfer"]
    lines = []
    for arm, label in (("none", "None"), ("single", "One example"), ("ordinary", "Two chosen in advance"),
                       ("selected", "Two targeting a prior error"), ("source", "Relevant source code")):
        lines.append(row(label, between(transfer["both"][arm]),
                         *(f"{transfer[k][arm][0]:.1f}" for k in ("changed", "unchanged", "relation", "format_error")),
                         f"{transfer['cost'][arm][0]:,.0f}"))
    write("prompts", lines)
    bills = r["preparation"]
    lines = []
    for policy, label in [("direct", "Closed book"), ("brief", "Closed book, brief"),
                          ("k5", "5 calls"), ("k20", "20 calls"),
                          ("target50_ordinary", "50 points, standard"),
                          ("target50_source", "50 points, source")]:
        if policy == "target50_ordinary":
            lines.append(r"\midrule")
        fields = []
        for repo in ("commerce", "openbot"):
            record = bills[repo][policy]
            savings = record["usd_saved_per_1000"]
            recovery = "--"
            if "requests_interval" in record:
                lower, upper = record["requests_interval"]
                recovery = f"{record['requests']/1000:.1f} [{lower/1000:.1f}, {upper/1000:,.1f}]"
            fields.extend((signed(savings, 2), recovery))
        lines.append(row(label, *fields))
    write("preparation", lines)
    primary = r["robustness"]["all"]["expansion"]
    write("primary", [row("Pooled expansion gain (question resampling)", f"{primary[0]:.2f}",
                          f"[{primary[1]:.2f}, {primary[2]:.2f}]")])
    lines = []
    for comparator, label in (("base", "Base"), ("sheet", "Cheatsheet")):
        for repo, title in EXAMS[:2]:
            est, lo, hi = r["repositories"][repo]["gaps"][comparator]["k5"]
            lines.append(row("5" if not lines else "", "Standard", f"{label}, {title}",
                             "$" + f"{est:+.2f}$", f"$[{lo:+.2f}, {hi:+.2f}]$"))
    write("controls_by_repo", lines)
    lines = []
    for start in ("standard", "visible"):
        for search in ("ordinary", "source", "expanded"):
            prefix = f"{start}/{search}"
            a, b = (r["ceilings"][prefix + "/" + m] for m in ("base", "adapter"))
            lines.append(row(start.title() if search == "ordinary" else "",
                             "Standard" if search == "ordinary" else search.title(),
                             *(paired(v["score"], v["cost"]) for v in (a, b)),
                             signed(r["ceilings"][prefix+"/gap"])))
        lines.append(r"\addlinespace")
    write("ceiling", lines[:-1])
    mixtures, heldout = [], []
    for limit, ordinary in r["mixtures"].items():
        for search, name in (("ordinary", "Standard"), ("source", "Source"), ("expanded", "Expanded")):
            label = f"{int(limit):,}" if search == "ordinary" else ""
            result = ordinary if search == "ordinary" else r["indexed_mixtures"][limit][search]
            reduced = signed(result["gap_change"], 2) if "gap_change" in result else "--"
            sheet = f"{result['sheet'][0]:.2f}" if search=="ordinary" else "--"
            mixtures.append(row(label, name, sheet, f"{result['base'][0]:.2f}", f"{result['adapter'][0]:.2f}",
                                signed(result["gap"], 2), reduced))
            transfer = r["heldout_topics"][limit][search]
            heldout.append(row(label, name, *(f"{transfer[m]['score']:.2f} & {transfer[m]['cost']:,.0f}"
                                              for m in ("base", "adapter")), f"${transfer['gap']:+.2f}$"))
        mixtures.append(r"\addlinespace")
        heldout.append(r"\addlinespace")
    write("mixture", mixtures[:-1])
    write("heldout", heldout[:-1])
    lines = []
    details = r["mixtures_by_repo"]["20000"]
    for repo, label in EXAMS[:2]:
        for search, title in (("ordinary", "Standard"), ("source", "Source"), ("expanded", "Expanded")):
            a = details[search][repo]
            lines.append(row(label if search == "ordinary" else "", title,
                             f"{a['base'][0]:.2f}", f"{a['adapter'][0]:.2f}", signed(a["gap"], 2)))
        lines.append(r"\addlinespace")
    write("budget_by_repo", lines[:-1])
    costs = []
    for target, values in r["cost_at_score"].items():
        for search, title in (("ordinary", "Standard"), ("source", "Source"), ("expanded", "Expanded")):
            cell = values[search]
            test = cell["heldout"]
            costs.append(row(target if search == "ordinary" else "", title,
                             *(f"{cell[m][0]:,.0f}" for m in ("base","adapter")),
                             signed(cell["percent_saved"]),
                             *(f"{test[m]['cost']:,.0f} & {test[m]['score']:.2f}"
                               for m in ("base", "adapter"))))
        costs.append(r"\addlinespace")
    write("cost_at_score", costs[:-1])


def development_search(r):
    search = r["diagnostics"]["search"]
    labels = (("code", "Source"), ("notes", "Source + notes"), ("questions", "Source + practice questions"),
              ("notes+questions", "Full expansion"))
    rows = []
    for arm, label in labels:
        means = search["means"][arm]
        delta = "--" if arm == "code" else signed(search["effects"][arm + " vs code"], 2)
        rows.append(row(label, f"{means['score']:.2f}", f"{means['cost']:,.0f}", delta))
    write("dev_retrieval", rows)


def log_budgets(data):
    table = []
    for key, name in (("four", "Four repositories"), ("released", "StudyBench"), ("controls", "Controls")):
        for i, (upper, a) in enumerate(data[key]["log_budgets"].items()):
            table.append(row(name if i == 0 else "", f"{int(upper):,}", *(f"{a[m][0]:.1f}" for m in SHORT_NAMES),
                             signed(a["gap"]), signed(a["gap_change"])))
        table.append(r"\addlinespace")
    write("log_budgets", table[:-1])


def policy_sensitivity(r):
    """Cross the search condition with the policies offered to both agents."""
    options = (("tools", "Tools only"), ("original", "Original three"),
               ("seven", "Seven"), ("nine", "Nine"))
    expertise_rows, mixture_rows = [], []
    for search, name in (("ordinary", "Standard"), ("source", "Source"), ("expanded", "Expanded")):
        extra = r["additional_policies"][search]
        for key, label in options:
            e = extra["expertise"][key]
            expertise_rows.append(row(name if key == "tools" else "", label,
                                      *(f"{e[m][0]:.2f}" for m in ("base", "adapter")), signed(e["gap"], 2)))
        expertise_rows.append(r"\addlinespace")
        for n in (7, 9):
            if n == 7:
                budgets = r["mixtures"] if search == "ordinary" else {
                    b: v[search] for b, v in r["indexed_mixtures"].items()}
                targets = {t: v[search] for t, v in r["cost_at_score"].items()}
            else:
                budgets, targets = extra["budgets"], extra["targets"]
            mixture_rows.append(row(name if n == 7 else "", n,
                                    *(signed(budgets[b]["gap"], 2) for b in ("10000", "20000")),
                                    *(signed(targets[t]["percent_saved"]) for t in ("50", "60"))))
        mixture_rows.append(r"\addlinespace")
    write("access_expertise", expertise_rows[:-1])
    write("access_mixtures", mixture_rows[:-1])


def development(r):
    """Use the anonymous trials, with the historical estimates as an independent check."""
    data = r["development_stages"]
    archive = load("2026-12-10-dev-verified-stage.json")["all"]
    prior = load("2026-12-10-dev-long-stage.json")["all"]
    names = (("base", "no study", "Base"), ("sheet", "cheatsheet", "Cheatsheet"),
             ("distill5", "the recipe", "5-call training"), ("adapter", "long rows", "Adapter"),
             ("full", "verified answers", "Full answers"))

    def check(actual, expected):
        for field, value in expected.items():
            values = value if isinstance(value, list) else [value]
            observed = actual[field] if isinstance(value, list) else actual[field][:1]
            if len(observed) != len(values) or any(not math.isclose(a, b, abs_tol=1e-8)
                                                   for a, b in zip(observed, values)):
                raise ValueError(f"Development analysis disagrees with the original {field} estimate")

    lines = []
    for key, original, label in names:
        scores = data["means"][key]
        check(scores, archive["arms"][original])
        lines.append(row(label, *(f"{scores[p][0]:.1f}" for p in BUDGETS),
                         between(scores["E2"]), between(scores["E3"])))
    check(data["effects"]["adapter vs distill5"], prior["differences"]["the long stage minus the recipe"])
    check(data["effects"]["full vs adapter"], archive["differences"]["verified answers minus long rows"])
    write("dev", lines)


def policy_pilots():
    """List the saved Commerce checkpoints and check rewards on logged training samples."""
    logs = ROOT / "runs" / "train"

    def checkpoints(run):
        with (logs / run / "commerce" / "checkpoints.jsonl").open() as stream:
            return list(map(json.loads, stream))

    starts = {x["state"]: label for name, label in
              (("study-core", "No recitation"), ("study-recite2", "Recitation"))
              for x in checkpoints(name) if x.get("state")}
    runs = [
        ("study-core-pg", "Opening", "Evidence, characters"),
        ("study-recite2-pg", "Opening", "Evidence, characters"),
        ("study-recite2-pg2", "Read", "New evidence, tokens"),
        ("study-recite2-exam", "Answer", r"$g-0.70c/3450$"),
        ("study-recite2-rl", "Answer", r"$g+0.5h-0.26c/3450$"),
        ("rl-expertise", "Answer", r"$g\,w(c)$"),
    ]
    lines, counts = [], []
    for name, action, reward in runs:
        path = logs / name / "commerce"
        cfg = json.loads((path / "config.json").read_text())
        saved = max(x["step"] for x in checkpoints(name))
        with (path / "metrics.jsonl").open() as stream:
            steps = [m["step"] for m in map(json.loads, stream)]
        if steps[:saved] != list(range(1, saved+1)):
            raise ValueError(f"Incomplete log for {name}")
        if action == "Answer":
            # The logger stores a sample of complete groups. Exclude ungraded
            # answers and any training after the last saved checkpoint.
            verified = 0
            with (path / "rollouts.jsonl").open() as stream:
                for group in map(json.loads, stream):
                    if group["step"] > saved:
                        continue
                    for a in group["answers"]:
                        g, c = a["mark"], a["cost"]
                        if g is None or a["reward"] is None:
                            continue
                        if name == "study-recite2-exam":
                            expected = g - .70*c/3450
                        elif name == "study-recite2-rl":
                            checks = ("program", "parses", "imports", "depends", "catches")
                            h = sum(a["rungs"][k] for k in checks)/len(checks)
                            expected = g + .5*h - .26*c/3450
                        else:
                            expected = g*min(1., 3000/c)
                        if not math.isclose(expected, a["reward"], abs_tol=1e-9):
                            raise ValueError(f"Reward mismatch in {name} at step {group['step']}")
                        verified += 1
            counts.append(verified)
        # The first two runs predate the budget option. Both use a five-call prompt.
        limits = cfg.get("budgets", "5").replace(",", ", ")
        batch = rf"${cfg['batch']}\times {cfg['group']}$"
        rate = rf"${cfg['lr']*1e5:.0f}\times 10^{{-5}}$"
        lines.append(row(starts[cfg["from_state"]], action, reward, limits, batch, rate, saved))
    if counts != [783, 2529, 2547]:
        raise ValueError("Unexpected number of logged rewards")
    print(f"Verified {sum(counts):,} graded training samples across the three whole-answer runs.")
    write("pilots", lines)


def reader_table(r):
    reader = r["diagnostics"]["reader"]
    labels = (("own", "Recitation", "Recitation"), ("content", "Recitation", "Base"), ("base", "Base", "Base"))
    rows = []
    for arm, reasoning, answer in labels:
        means = reader["means"][arm]
        delta = "--" if arm == "own" else signed(reader["effects"][arm + " vs own"], 2)
        rows.append(row(reasoning, answer, f"{means['output']:,.0f}", f"{means['score']:.2f}", delta))
    write("reader", rows)
    rows = []
    logged = r["diagnostics"]["reader"]["opening_counts"]
    assert (logged[0], sum(logged[1:6]), logged[6]) == (1, 247, 1)
    for arm, label in (("recitation","Recitation"), ("checks","+ grade and checks"),
                       ("weighted","+ weighted grade"), ("distilled","5-call training"),
                       ("ranked","+ selected answers")):
        if arm == "distilled":
            rows.append(r"\midrule")
        values = [label]
        for policy in ("direct", "k5"):
            cell = r["self_assessment"][policy]
            effect = cell["effects"].get(arm)
            values.extend((f"{cell['means'][arm]['cost']:,.0f}", signed(effect, 2) if effect else "--"))
        rows.append(row(*values))
    write("self_changes", rows)


def topic_counts():
    """Short labels for the topic identifiers shared by the two evaluations."""
    labels = {
        "gepa_optimizer_usage": "GEPA",
        "prompt_optimization_workflows": "Prompt optimization",
        "rag_and_retrieval_pipelines": "Retrieval",
        "react_agents_and_tools": "ReAct and tools",
        "signature_schema_and_pydantic_types": "Signatures and types",
        "evaluation_metrics_and_custom_eval": "Evaluation",
        "model_fallback_and_failover_logic": "Model fallback",
        "cross_session_channel_context_and_session_behavior_requests": "Sessions and channels",
        "memory_core_dreaming_and_promotion_pipeline": "Memory promotion",
        "new_plugin_provider_and_channel_integration_requests": "Integrations",
        "shopping_workflows": "Shopping",
        "merchant_operations": "Merchant operations",
        "agent_context_and_memory": "Context and memory",
        "runtime_and_session_orchestration": "Runtime and sessions",
        "streaming_and_generative_interfaces": "Streaming and interfaces",
        "agent_runtime_and_automation": "Runtime and automation",
        "conversations_and_content": "Conversations",
        "tools_skills_and_components": "Tools and skills",
        "identity_policy_and_audit": "Identity and policy",
    }
    rows, covered = [], set()
    for repo, label in EXAMS:
        def counts(folder, filename=repo + ".jsonl"):
            src = folder / filename
            return collections.Counter(json.loads(r)["topic"] for r in src.read_text().splitlines())
        project = counts(ROOT / "testsets")
        covered.update(project)
        if repo in ("dspy", "openclaw"):
            original = counts(ROOT / "testsets/original")
            assert set(original) == set(project) and set(original.values()) == {5}
        topics = [f"{labels[k]} ({n})" for k,n in project.most_common()]
        rows.append(row(label, ", ".join(topics)))
    assert covered == set(labels)
    write("topic_counts", rows)



def supplementary_comparisons(data):
    """Populate worked examples and sensitivity checks directly from measurements."""
    r = data["controls"]
    demo = data["four"]["repositories"]["commerce"]["models"]
    lines = []
    for model, label in (("base", "Base"), ("adapter", "Adapter")):
        agent = demo[model]
        costs = agent["cost"]
        best = integral = 0.0
        for j, key in enumerate(sorted(costs, key=costs.get)):
            score = agent[key][0]
            tail = min(1, 3000/costs[key])
            increment = max(score-best, 0)
            integral += increment * tail
            best = max(best,score)
            lines.append(row(label if not j else "", {"direct":"Closed book","k5":"5 calls","k20":"20 calls"}[key],
                             f"{costs[key]:,.0f}", f"{score:.1f}", f"{tail:.3f}",
                             f"{increment:.1f}", f"{increment*tail:.2f}"))
        assert math.isclose(integral, agent["E3"][0], abs_tol=1e-6)
        lines.append(row(r"\multicolumn{6}{@{}r}{"+label+r" expertise}", f"{integral:.2f}"))
        lines.append(r"\midrule")
    write("commerce_area", lines[:-1])

    guides = []
    for i, name in enumerate(("first", "second", "third"), 1):
        fields = [i]
        for budget in ("guide_direct", "guide_k5"):
            stat = r["diagnostics"][budget]
            change = "--" if i == 1 else signed(stat["effects"][name+" vs first"],2)
            fields.extend([f"{stat['means'][name]['score']:.2f}", change])
        guides.append(row(*fields))
    write("guides", guides)
    diffs = [row(label, *(signed(data[key]["effects"][f"sheet/ordinary/{b}/score"]) for b in BUDGETS))
             for key, label in (("released","StudyBench"), ("four", "Project"))]
    write("guide_effects", diffs)
    topic_counts()

    commerce = r["mixtures_by_repo"]["20000"]["ordinary"]["commerce"]
    allocations = []
    for agent, title in zip(SHORT_NAMES, ("Base", "Cheatsheet", "Adapter")):
        plan = commerce["allocations"][agent]
        mixed_cost = sum(v["cost"]*v["probability"] for v in plan.values())
        mixed_score = sum(v["score"]*v["probability"] for v in plan.values())
        assert math.isclose(mixed_score, commerce[agent][0]) and math.isclose(mixed_cost, 20_000)
        for i, k in enumerate(sorted(plan, key=lambda k: plan[k]["cost"])):
            a = plan[k]
            policy = {"k5": "5 calls", "predict": "Predict", "direct": "Closed book"}[k]
            allocations.append(row(title if not i else "", policy, f"{a['cost']:,.0f}", f"{a['score']:.2f}",
                                   f"{100*a['probability']:.1f}", f"{mixed_score:.2f}" if i else ""))
    write("cost_plan", allocations)

    target = r["cost_at_score"]["50"]
    lines = []
    for search, label in (("ordinary","Standard"), ("source","Source"), ("expanded","Expanded")):
        item = target[search]
        for i, (repo, title) in enumerate(EXAMS[:2]):
            d = item["by_repo"][repo]
            a = item["allocations"]
            lines.append(row(label if not i else "", title, *(f"{d[m][0]:,.0f}" for m in ("base","adapter")),
                             signed(d["percent_saved"]),
                             *(f"{100*a[m][repo].get('k20',0):.1f}" for m in ("base","adapter"))))
    write("target_by_repo", lines)

    capped = []
    for start, label in (("standard","Standard"), ("visible","Visible")):
        cells = [r["ceilings"][f"{start}/{search}/{model}"] for search in ("ordinary","source","expanded")
                 for model in ("base","adapter")]
        capped.append(row(r"\multicolumn{4}{@{}l}{"+label+"}", f"{len(cells)*300:,}", *(f"{sum(c[key] for c in cells):,}"
                          for key in ("empty","capped"))))
    write("capped_counts", capped)

    tests = []
    for search, label in (("ordinary","Standard"), ("source","Source"), ("expanded","Expanded")):
        for limit in ("10000", "20000"):
            held = r["heldout_topics"][limit][search]
            refit = r["additional_policies"][search]["budgets"][limit]["heldout"]
            tests.append(row(label if limit == "10000" else "", f"{int(limit):,}",
                             *(f"${case['gap']:+.2f}$" for case in (held,refit))))
    write("heldout_gaps",tests)



def main():
    OUT.mkdir(exist_ok=True)
    results = json.loads((PAPER / "analysis/results.json").read_text())
    exams = load("2026-12-12-exam12.json")
    summary(results)
    policy_pilots()
    exam_transfer(results)
    checkpoint_assignments(results)
    individual_responses(results)
    supplementary_comparisons(results)
    exam_construction()
    generation_lengths(results)
    log_budgets(results)
    policy_sensitivity(results["controls"])
    detailed(exams, load("2026-12-12-original-studybench.json"), results)
    ladder(results["four"])
    tokens(results)
    study()
    practice_records()
    training_resources()
    example_counts()
    control_tables(results["controls"])
    development_search(results["controls"])
    development(results["controls"])
    reader_table(results["controls"])


if __name__ == "__main__":
    main()
