"""Generate paper tables from the numerical supplement, saved summaries and local logs.

All writes are relative to this script. No model or grading service is invoked.
"""
import collections
import json
import math
import pathlib
import statistics

PAPER = pathlib.Path(__file__).resolve().parents[1]
ROOT = PAPER.parent.parent
OUT = PAPER / "generated"
EXAMS = (("commerce", "Commerce"), ("openbot", "OpenBot"), ("dspy", "DSPy"), ("openclaw", "OpenClaw"))
SYSTEMS = (("no study", "Base"), ("cheatsheet", "Cheatsheet"), ("recipe, long rows", "Adapter"))
SHORT_NAMES = ("base", "sheet", "adapter")
BUDGETS = ("direct", "k5", "k20")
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
        return f"{0:.{digits}f}" if abs(v) < .5 * 10**(-digits) else f"{v:+.{digits}f}"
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


def best(value, candidates):
    text = f"{value:.1f}"
    return r"\textbf{" + text + "}" if value == max(candidates) else text


def summary(results):
    lines = []
    for name, label in (("four", "Four repositories, 200 project questions"),
                        ("released", "StudyBench, 50 released questions on DSPy and OpenClaw"),
                        ("controls", "Controls, 100 new questions on Commerce and OpenBot")):
        r = results[name]
        lines.append(rf"\multicolumn{{9}}{{@{{}}l}}{{\itshape {label}}} \\")
        for m, (_, title) in zip(SHORT_NAMES, SYSTEMS):
            data = [r["cells"][f"{m}/ordinary/{p}"] for p in BUDGETS]
            metric = r["menus"]["default"]
            e, lower, upper = metric[m]
            estimates = []
            for policy, cell in zip(BUDGETS, data):
                scores = [r["cells"][f"{ref}/ordinary/{policy}"]["score"] for ref in SHORT_NAMES]
                estimates.extend([best(cell["score"], scores), f"{cell['cost']/1000:.1f}"])
            tools = r["menus"]["tools"]
            lines.append(row(title, *estimates, best(tools[m][0], [tools[ref][0] for ref in SHORT_NAMES]),
                             best(e, [metric[ref][0] for ref in SHORT_NAMES])
                             + f" [{lower:.1f}, {upper:.1f}]"))
        lines.append(r"\addlinespace")
    write("main", lines[:-1])


def detailed(exams, original):
    rows, diffs = [], []
    for result, scope in ((exams, EXAMS), (original, EXAMS[2:])):
        for cb, title in scope:
            entry = result["codebases"][cb]
            group = title if result is exams else "Released " + title
            rows.append(rf"\multicolumn{{9}}{{@{{}}l}}{{\itshape {group} ({result['questions'][cb]} questions)}} \\")
            for system, name in SYSTEMS:
                a = entry["arms"][system]
                rows.append(row(name, *(paired(a[p], a["cost"][p]) for p in BUDGETS),
                                f"{a['E2'][0]:.1f}", between(a["E3"])))
            rows.append(r"\addlinespace")
        for cb, name in (*scope, ("all", "Pooled")):
            entry = result["all"] if cb == "all" else result["codebases"][cb]
            if result is original:
                name = "Released " + name if cb != "all" else "StudyBench"
            diffs.append(rf"\multicolumn{{5}}{{@{{}}l}}{{\itshape {name}}} \\")
            for ref, label in (("no study", "Base"), ("cheatsheet", "Cheatsheet"), ("the recipe", "5-call teacher")):
                d = entry["differences"].get("recipe, long rows minus " + ref)
                if d:
                    diffs.append(row(label, *(signed(d[p]) for p in (*BUDGETS, "E3"))))
            diffs.append(r"\addlinespace")
    write("full", rows[:-1])
    write("diff", diffs[:-1])


def ladder(early, exams):
    lines = []
    for model, name in (("study-f2", "Early supervision"), ("recitation", "Recitation"),
                        ("the recipe", "Distillation, 5"), ("recipe, long rows", "Distillation, 5 and 20")):
        r = early if model in ("recitation", "study-f2") else exams
        a = r["all"]["arms"][model]
        sub = [r["codebases"][cb]["arms"][model] for cb, _ in EXAMS]
        costs = [statistics.fmean(c[b][0] if r is early else c["cost"][b] for c in sub)
                 for b in BUDGETS if b in a]
        values = [paired(a[p], c) for p, c in zip(BUDGETS, costs)]
        if len(values) == 2:
            values.append("-- & --")
        lines.append(row(name, *values, f"{a['E2'][0]:.1f}", f"{a['E3'][0]:.1f}" if "E3" in a else "--"))
    write("ladder", lines)


def tokens(results):
    lines = []
    for model, (_, name) in zip(SHORT_NAMES, SYSTEMS):
        for i, p in enumerate(BUDGETS):
            c = results["four"]["cells"][f"{model}/ordinary/{p}"]
            lines.append(row(name if i == 0 else "", ("0", "5", "20")[i],
                             *(f"{c[k]:,.0f}" for k in ("input", "cached", "output")), f"{c['calls']:.1f}",
                             *(round(600*c[k]) for k in ("empty", "capped"))))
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

        def records(filename):
            with (d / (filename + ".jsonl")).open() as f:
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
        col["Retained without a student grade"] = missing
        cols.append(col)
    print(f"Training across eight runs at the reference rate: USD {total:.2f}")
    write("training", lines[:-1])
    material = []
    for i, name in enumerate(cols[0]):
        if i in (3, 8, 11):
            material.append(r"\addlinespace")
        material.append(row(name, *(f"{c[name]:,}" for c in cols)))
    write("material", material)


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
            lines.append(row(p[1:] if not i else "", title, paired(a["score"], a["cost"]),
                             f"{a['initial']:.1f}", f"{a['shown']:.1f}", paired(b["score"], b["cost"]),
                             f"{b['initial']:.1f}", f"{b['shown']:.1f}",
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
                       ("notes", "Source + notes"), ("questions", "Source + practice questions"),
                       ("through_round_2", "Notes + first two rounds"), ("full", "Full expansion"),
                       ("rotated", "Rotated within files"), ("shuffled", "Shuffled across locations"),
                       ("file_masked", "File descriptions withheld")):
        block = r["retrieval"][key]
        gap = signed(block["page1_vs_full"]) if key != "full" else "--"
        lines.append(row(label, f"{block['commerce'][0]:.1f}", f"{block['openbot'][0]:.1f}",
                         f"{block['page1'][0]:.1f}", gap, f"{block['page5'][0]:.1f}"))
    write("retrieval", lines)
    continuation = r["continuations"]["controls"]
    practice = r["practice"]
    lines = []
    for arm, label in (("parent", "Two stages"), ("ordinary", "+ pair chosen in advance"),
                       ("selected", "+ pair with a missed case")):
        d = continuation[arm]
        exact = [practice["retention/"+split]["both"][arm][0] for split in ("study", "diagnostic")]
        lines.append(row(label, *(f"{x:.1f}" for x in exact),
                         *(f"{d[k][0]:.1f}" for k in ("direct", "k5", "k20")),
                         f"{d['direct_cost'][0]:,.0f}", continuation["responses"][arm+"/direct"]["empty"],
                         f"{d['E3'][0]:.1f}"))
    write("corrections", lines)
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
            fields.extend((signed(savings, 2), f"{record['requests']:,.0f}" if savings[1] > 0 else "--"))
        lines.append(row(label, *fields))
    write("preparation", lines)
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
            mixtures.append(row(label, name, f"{result['base'][0]:.2f}", f"{result['adapter'][0]:.2f}",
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
             ("distill5", "the recipe", "5-call teacher"), ("adapter", "long rows", "Adapter"),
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


def reader_table(r):
    reader = r["diagnostics"]["reader"]
    labels = (("own", "Recitation", "Recitation"), ("content", "Recitation", "Base"), ("base", "Base", "Base"))
    rows = []
    for arm, reasoning, answer in labels:
        means = reader["means"][arm]
        delta = "--" if arm == "own" else signed(reader["effects"][arm + " vs own"], 2)
        rows.append(row(reasoning, answer, f"{means['output']:,.0f}", f"{means['score']:.2f}", delta))
    write("reader", rows)


def main():
    OUT.mkdir(exist_ok=True)
    results = json.loads((PAPER / "analysis/results.json").read_text())
    exams = load("2026-12-12-exam12.json")
    summary(results)
    log_budgets(results)
    policy_sensitivity(results["controls"])
    detailed(exams, load("2026-12-12-original-studybench.json"))
    ladder(load("2026-12-08-exam10.json"), exams)
    tokens(results)
    study()
    control_tables(results["controls"])
    development_search(results["controls"])
    development(results["controls"])
    reader_table(results["controls"])


if __name__ == "__main__":
    main()
