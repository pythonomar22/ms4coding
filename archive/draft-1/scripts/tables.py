"""The paper's tables, written as LaTeX from the saved results (nothing is answered or graded here).

usage (from the repository root): python archive/draft-1/scripts/tables.py
-> archive/draft-1/generated/*.tex, one file a table body, read by main.tex and appendix.tex with \\input.

Sources: docs/pooled/*.json (the exam tables' numbers, written by studybench.experiments.staged.exam_table and
the development tables), each run's grades/<judge>/trials.csv, runs/train/*/metrics.jsonl, runs/study/*,
docs/confirmation/results.json (the fresh-question controls).
"""
import collections
import csv
import json
import pathlib
import statistics

ROOT = pathlib.Path(__file__).resolve().parents[3]
OUT = ROOT / "archive/draft-1" / "generated"
POOLED = ROOT / "docs" / "pooled"
JUDGE = "codex_gpt-6.1-terra"
EXAMS = (("commerce", "Commerce"), ("openbot", "OpenBot"), ("dspy", "DSPy"), ("openclaw", "OpenClaw"))
SYSTEMS = (("no study", "No study"), ("cheatsheet", "Cheatsheet"), ("recipe, long rows", "Studied (ours)"))
BUDGETS = ("direct", "k5", "k20")


def load(name: str) -> dict:
    return json.loads((POOLED / name).read_text())


def k(tokens: float) -> str:
    return f"{tokens / 1000:.1f}"


def signed(v) -> str:
    return f"${v[0]:+.1f}$ {{\\footnotesize[${v[1]:+.1f}$, ${v[2]:+.1f}$]}}"


def between(v, digits: int = 1) -> str:
    return f"{v[0]:.{digits}f} {{\\footnotesize[{v[1]:.{digits}f}, {v[2]:.{digits}f}]}}"


def bold(text: str, on: bool) -> str:
    return f"\\textbf{{{text}}}" if on else text


def write(name: str, lines: list[str]) -> None:
    (OUT / name).write_text("\n".join(lines) + "\n")
    print(f"wrote generated/{name} ({len(lines)} lines)")


def mean_cost(result: dict, system: str, budget: str, exams) -> float:
    return statistics.fmean(result["codebases"][cb]["arms"][system]["cost"][budget] for cb, _ in exams)


def blocks(result: dict, exams, systems, total: str) -> list[str]:
    """Rows of the main table: per exam and over all, a system's accuracy and cost at each budget, and E3."""
    lines = []
    scopes = [(label, result["codebases"][cb]["arms"], lambda s, b, cb=cb: result["codebases"][cb]["arms"][s]["cost"][b])
              for cb, label in exams]
    scopes.append((total, result["all"]["arms"], lambda s, b: mean_cost(result, s, b, exams)))
    for label, arms, cost in scopes:
        lines.append(f"\\multicolumn{{8}}{{l}}{{\\textit{{{label}}}}} \\\\")
        best = {b: max(arms[s][b] for s, _ in systems) for b in BUDGETS}
        top = max(arms[s]["E3"][0] for s, _ in systems)
        for s, name in systems:
            cells = [f"{bold(f'{arms[s][b]:.1f}', arms[s][b] == best[b])} & {k(cost(s, b))}" for b in BUDGETS]
            e3 = arms[s]["E3"][0]
            lines.append(f"\\quad {name} & " + " & ".join(cells) + f" & {bold(f'{e3:.1f}', e3 == top)} \\\\")
        lines.append("\\addlinespace")
    return lines[:-1]


def main_table(e12: dict) -> None:
    write("tab_main.tex", blocks(e12, EXAMS, SYSTEMS, "All four exams (200 questions)"))


def original_table(orig: dict) -> None:
    exams = (("dspy", "Study-DSPy (30 questions)"), ("openclaw", "Study-OpenClaw (20 questions)"))
    write("tab_original.tex", blocks(orig, exams, SYSTEMS, "Both (50 questions)"))


def original_generated(orig: dict, gen: dict) -> None:
    lines = []
    for scope, label in (("dspy", "Study-DSPy"), ("openclaw", "Study-OpenClaw"), ("all", "Both")):
        for s, name in SYSTEMS:
            a = (gen["all"] if scope == "all" else gen["codebases"][scope])["arms"][s]
            b = (orig["all"] if scope == "all" else orig["codebases"][scope])["arms"][s]
            lines.append(f"{label if s == 'no study' else ''} & {name} & {between(b['E3'])} & {between(a['E2'])} & {between(a['E3'])} \\\\")
        d = (gen["all"] if scope == "all" else gen["codebases"][scope])["differences"]
        for ref, name in (("no study", "Studied $-$ no study"), ("cheatsheet", "Studied $-$ cheatsheet")):
            v = d[f"recipe, long rows minus {ref}"]
            o = (orig["all"] if scope == "all" else orig["codebases"][scope])["differences"][f"recipe, long rows minus {ref}"]
            lines.append(f" & \\textit{{{name}}} & {signed(o['E3'])} & {signed(v['E2'])} & {signed(v['E3'])} \\\\")
        lines.append("\\addlinespace")
    write("tab_original_generated.tex", lines[:-1])


def differences(result: dict, exams, name: str, total: str, refs=(("no study", "no study"), ("cheatsheet", "cheatsheet"))) -> None:
    lines = []
    scopes = [(label, result["codebases"][cb]["differences"]) for cb, label in exams] + [(total, result["all"]["differences"])]
    for label, d in scopes:
        for ref, shown in refs:
            v = d.get(f"recipe, long rows minus {ref}")
            if v is None:
                continue
            lines.append(f"{label if ref == refs[0][0] else ''} & {shown} & " + " & ".join(signed(v[b]) for b in BUDGETS) +
                         f" & {signed(v['E2'])} & {signed(v['E3'])} \\\\")
        lines.append("\\addlinespace")
    write(name, lines[:-1])


def full_table(result: dict, exams, systems, name: str) -> None:
    """Every system on every exam: accuracy @ cost at each budget, E2 and E3 with their intervals."""
    lines = []
    for cb, label in exams:
        arms = result["codebases"][cb]["arms"]
        for i, (s, shown) in enumerate(systems):
            a = arms[s]
            cells = [f"{a[b]:.1f} @ {a['cost'][b]:,.0f}" for b in BUDGETS]
            lines.append(f"{label if i == 0 else ''} & {shown} & " + " & ".join(cells) + f" & {between(a['E2'], 2)} & {between(a['E3'], 2)} \\\\")
        lines.append("\\addlinespace")
    arms = result["all"]["arms"]
    for i, (s, shown) in enumerate(systems):
        a = arms[s]
        lines.append(f"{'All' if i == 0 else ''} & {shown} & " + " & ".join(f"{a[b]:.1f}" for b in BUDGETS) +
                     f" & {between(a['E2'], 2)} & {between(a['E3'], 2)} \\\\")
    write(name, lines)


def gains(result: dict) -> None:
    lines = []
    names = (("no study", "No study"), ("cheatsheet", "Cheatsheet"), ("the recipe", "Studied, five-call examples only"),
             ("recipe, long rows", "Studied (ours)"))
    for s, shown in names:
        cells = [signed(result["codebases"][cb]["gains"][f"{s}, k5 to k20"]) for cb, _ in EXAMS]
        lines.append(f"{shown} & " + " & ".join(cells) + f" & {signed(result['all']['gains'][f'{s}, k5 to k20'])} \\\\")
    write("tab_gains.tex", lines)


def ladder(e10: dict, e12: dict) -> None:
    """What each stage adds on the four exams: accuracy and thousands of tokens at each budget, E2, E3.

    The earlier recipe and recitation alone were examined closed book and at five calls only (exam looks 9, 10)."""
    def early(s: str) -> dict:
        arms = [e10["codebases"][cb]["arms"][s] for cb, _ in EXAMS]
        return {"acc": {b: e10["all"]["arms"][s][b] for b in BUDGETS[:2]},
                "tok": {b: statistics.fmean(a[b][0] for a in arms) for b in BUDGETS[:2]}, "E2": e10["all"]["arms"][s]["E2"][0]}

    def late(s: str) -> dict:
        a = e12["all"]["arms"][s]
        return {"acc": {b: a[b] for b in BUDGETS}, "tok": {b: mean_cost(e12, s, b, EXAMS) for b in BUDGETS},
                "E2": a["E2"][0], "E3": a["E3"][0]}

    rows = (("No study", late("no study")), ("Cheatsheet", late("cheatsheet")), None,
            ("Earlier recipe, no recitation", early("study-f2")), ("Stage 1 alone: recitation", early("recitation")),
            ("+ stage 2, five-call examples", late("the recipe")), ("+ twenty-call examples (the recipe)", late("recipe, long rows")))
    lines = []
    for row in rows:
        if row is None:
            lines.append("\\midrule")
            continue
        name, r = row
        cells = [f"{r['acc'][b]:.1f} & {k(r['tok'][b])}" if b in r["acc"] else "-- & --" for b in BUDGETS]
        lines.append(f"{name} & " + " & ".join(cells) + f" & {r['E2']:.1f} & " + (f"{r['E3']:.1f}" if "E3" in r else "--") + " \\\\")
    write("tab_ladder.tex", lines)


def trials(run: str) -> list[dict]:
    with open(ROOT / "runs" / run / "grades" / JUDGE / "trials.csv") as f:
        return list(csv.DictReader(f))


def tokens() -> None:
    """Per system and budget over the four exams: tokens read and written, tool calls, empty and cut-off answers."""
    rows = collections.defaultdict(list)
    for run, system in (("test-base-e90", None), ("test-base-k20-e90", None), ("test-long-e90", "recipe, long rows"),
                        ("test-long-k20-e90", "recipe, long rows")):
        for r in trials(run):
            rows[system or {"nostudy": "no study", "cheatsheet": "cheatsheet"}[r["condition"]], r["budget"]].append(r)
    lines = []
    for s, shown in SYSTEMS:
        for i, b in enumerate(BUDGETS):
            rs = rows[s, b]
            mean = lambda key: statistics.fmean(float(r[key]) for r in rs)
            empty = sum(int(float(r["answer_chars"])) == 0 for r in rs)
            cut = sum(r["truncated"] == "True" for r in rs)
            lines.append(f"{shown if i == 0 else ''} & {dict(direct='Direct', k5='$k{=}5$', k20='$k{=}20$')[b]} & {len(rs)} & "
                         f"{mean('input_tokens'):,.0f} & {mean('output_tokens'):,.0f} & {mean('tool_calls'):.1f} & "
                         f"{empty} & {cut} \\\\")
        lines.append("\\addlinespace")
    write("tab_tokens.tex", lines[:-1])


TRAININGS = (("commerce", "study-recite2", "study-recite2-long"), ("openbot", "study-recite", "study-recite-ob-long"),
             ("dspy", "study-recite", "study-long"), ("openclaw", "study-recite", "study-long"))


def training() -> None:
    lines, total = [], 0.0
    for (cb, first, second), (_, label) in zip(TRAININGS, EXAMS):
        for i, (stage, run) in enumerate((("Recitation", first), ("Distillation", second))):
            rows = [json.loads(line) for line in open(ROOT / "runs" / "train" / run / cb / "metrics.jsonl")]
            one = [r for r in rows if r["epoch"] == 1]
            tok = sum(r["tokens"] for r in rows)
            total += tok * 0.75 / 1e6
            lines.append(f"{label if i == 0 else ''} & {stage} & {sum(r['examples'] for r in one):,} & "
                         f"{sum(r['tokens'] for r in one) / 1e6:.1f} & {len(rows):,} & {rows[-1]['elapsed'] / 3600:.1f} & "
                         f"{tok / 1e6:.0f} & {tok * 0.75 / 1e6:.0f} \\\\")
        lines.append("\\addlinespace")
    write("tab_training.tex", lines[:-1])
    print(f"   training at list price, four codebases: ${total:.0f}")


def material() -> None:
    cols = []
    for cb, _ in EXAMS:
        d = ROOT / "runs" / "study" / cb
        notes = [json.loads(line) for line in open(d / "notes.jsonl")]
        questions = collections.Counter(json.loads(line).get("round", 1) for line in open(d / "questions.jsonl"))
        worked = [json.loads(line) for line in open(d / "worked.jsonl")]
        passed = [r for r in worked if not r.get("problem")]
        taught = {lab: [json.loads(line) for line in open(d / f"taught-{lab}.jsonl")] for lab in ("base", "long")}
        cols.append({
            "Source units with notes": f"{len(notes):,}",
            "Note facts": f"{sum(len(n.get('facts', [])) for n in notes):,}",
            "Practice questions": f"{sum(questions.values()):,}",
            "\\quad rounds 1 and 2 (studied in stage 1)": f"{questions[1] + questions[2]:,}",
            "\\quad later rounds (held out of stage 1)": f"{sum(n for r, n in questions.items() if r > 2):,}",
            "\\quad rounds written": f"{len(questions)}",
            "Worked answers attempted": f"{len(worked):,}",
            "Worked answers that pass every check": f"{len(passed):,}",
            "\\quad distinct questions among them": f"{len({r['id'] for r in passed}):,}",
            "Teacher examples written, five calls": f"{len(taught['base']):,}",
            "\\quad kept": f"{sum(bool(r.get('kept')) for r in taught['base']):,}",
            "Teacher examples written, twenty calls": f"{len(taught['long']):,}",
            "\\quad kept ": f"{sum(bool(r.get('kept')) for r in taught['long']):,}",
        })
    write("tab_material.tex", [f"{key} & " + " & ".join(c[key] for c in cols) + " \\\\" for key in cols[0]])


def development(dev: dict) -> None:
    names = (("no study", "No study"), ("cheatsheet", "Cheatsheet"), ("the recipe", "Studied, five-call examples only"),
             ("long rows", "Studied (the recipe)"), ("verified answers", "Recipe + verified final answers"))
    a = dev["all"]["arms"]
    lines = [f"{shown} & " + " & ".join(f"{a[s][b]:.1f}" for b in BUDGETS) + f" & {between(a[s]['E2'])} & {between(a[s]['E3'])} \\\\"
             for s, shown in names]
    write("tab_dev.tex", lines)


FRESH = (("base", "No study"), ("sheet", "Cheatsheet"), ("long", "Studied"))


def at(cell: dict) -> str:
    return f"{cell['score']:.1f} @ {cell['cost']:,.0f}"


def fresh() -> None:
    """The replication on 100 fresh development questions (docs/confirmation/results.json, written by
    studybench.experiments.confirm): the ordinary table, the closed-book policies, expertise with those policies
    available, the search controls and the programs that run."""
    r = json.loads((ROOT / "docs" / "confirmation" / "results.json").read_text())
    cell = lambda name: r["cells"][name]["both"]
    e = r["expertise"]
    write("tab_fresh.tex", [f"{shown} & " + " & ".join(at(cell(f"{s}/{b}")) for b in BUDGETS) +
                            f" & {e['direct'][s]['E2'][0]:.1f} & {e['direct'][s]['E3'][0]:.1f} \\\\" for s, shown in FRESH])
    policies = (("direct", "Ordinary"), ("brief", "Brief"), ("cap", "Brief, capped"), ("text", "Brief, capped, answer first"),
                ("predict", "Brief, capped, answer first, predict"))
    share = lambda x: f"{x:.0%}".replace("%", "\\%") if x >= 0.005 else "under 1\\%"
    empty = lambda c: f" ({share(c['empty'])} empty)"
    write("tab_policies.tex", [f"{shown} & " + " & ".join(at(cell(f"{s}/{pol}")) + (empty(cell(f"{s}/{pol}")) if pol == "cap" else "")
                                                         for s, _ in FRESH) + " \\\\" for pol, shown in policies])
    rows = (("Ordinary only ($\\E{3}$ as defined)", "direct", "E3"), ("+ brief, capped at 3K, answer-first", "all", "E3"),
            ("+ asked to predict when unsure", "extended", "E3"), ("None (tool budgets only)", "direct", "tools"))
    write("tab_cheap.tex", [f"{shown} & " + " & ".join(f"{e[key][s][col][0]:.1f}" for s, _ in FRESH) +
                            f" & {signed(e[key]['long vs base'][col])} \\\\" for shown, key, col in rows])
    lines = []
    for budget, title in (("k5", "Five calls"), ("k20", "Twenty calls")):
        lines.append(f"\\multicolumn{{4}}{{l}}{{\\textit{{{title}}}}} \\\\")
        for shown, base, trained in (("\\quad Ordinary tools", "base", "long"), ("\\quad + raw index, searched first", "base-code", "code"),
                                     ("\\quad + studied index, searched first", "base-book", "book")):
            d = r["contrasts"][f"{trained} vs {base}/{budget}"]["questions"]
            lines.append(f"{shown} & {cell(f'{base}/{budget}')['score']:.1f} & {cell(f'{trained}/{budget}')['score']:.1f} & {signed(d)} \\\\")
        lines.append("\\addlinespace")
    write("tab_index.tex", lines[:-1])
    lines = []
    for s, shown in FRESH:
        for budget, title in (("k5", "five calls"), ("k20", "twenty calls")):
            counts = collections.Counter()
            for cb in ("commerce", "openbot"):
                counts.update(r["execution_counts"][f"{s}/{budget}/{cb}"])
            eligible = counts["ran"] + counts["execution failed"] + counts["timeout"]
            lines.append((budget, f"{shown}, {title} & {eligible} & {counts['ran']} \\\\"))
    write("tab_exec.tex", [line for b in ("k5", "k20") for budget, line in lines if budget == b])


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    e12, e10 = load("2026-12-12-exam12.json"), load("2026-12-08-exam10.json")
    orig, gen = load("2026-12-12-original-studybench.json"), load("2026-12-12-original-studybench-generated.json")
    main_table(e12)
    original_table(orig)
    original_generated(orig, gen)
    differences(e12, EXAMS, "tab_diff.tex", "All four",
                (("no study", "no study"), ("cheatsheet", "cheatsheet"), ("the recipe", "five-call examples only")))
    differences(orig, (("dspy", "Study-DSPy"), ("openclaw", "Study-OpenClaw")), "tab_diff_original.tex", "Both")
    full = SYSTEMS[:2] + (("the recipe", "Studied, five-call examples"), ("recipe, long rows", "Studied (ours)"))
    full_table(e12, EXAMS, full, "tab_full.tex")
    gains(e12)
    ladder(e10, e12)
    tokens()
    training()
    material()
    development(load("2026-12-10-dev-verified-stage.json"))
    fresh()
