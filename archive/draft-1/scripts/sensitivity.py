"""Two comparisons the paper needs that the saved exam tables do not hold (nothing is answered or graded here).

usage (from the repository root): PYTHONPATH=. uv run python archive/draft-1/scripts/sensitivity.py [--boots 4000]
-> archive/draft-1/generated/sensitivity.json, tab_sheet.tex, tab_weights.tex, tab_anchor.tex, tab_anchor_cb.tex

1. The cheatsheet minus no study, at each budget and in expertise, paired over questions (the exam tables pair
   the studied model with each baseline, never the baselines with each other).
2. Expertise when an input token is charged at 0 (the original paper), 1/6 (ours), 0.3 (Tinker's price of a
   prompt token over a sampled one) and 1 of an output token.
3. Expertise when the anchor of the weight (3K tokens in the benchmark) is 1K, 3K, 10K or 30K, at our cost.
"""
import argparse
import functools
import json
import pathlib

from studybench import report
from studybench.expertise import expertise
from studybench.experiments.staged import exam_table
from studybench.experiments.staged.exam_table import ORIGINAL, RUNS, cells, table

OUT = pathlib.Path(__file__).resolve().parents[1] / "generated"
SYSTEMS = ("no study", "cheatsheet", "recipe, long rows")
BUDGETS = ("direct", "k5", "k20")
SETS = {"exams": (RUNS, ("commerce", "openbot", "dspy", "openclaw")), "original": (ORIGINAL, ("dspy", "openclaw"))}
WEIGHTS = (("0", 0.0, "0 (generated tokens only)"), ("1/6", 1 / 6, "1/6 (this paper)"), ("0.3", 0.3, "0.3 (price ratio)"),
           ("1", 1.0, "1 (every token alike)"))
ANCHORS = ((1000, "1K"), (3000, "3K (the benchmark)"), (10000, "10K"), (30000, "30K"))
SCOPES = (("Commerce", "exams", "commerce"), ("OpenBot", "exams", "openbot"), ("DSPy", "exams", "dspy"),
          ("OpenClaw", "exams", "openclaw"), ("Four exams", "exams", None), None,
          ("Original, DSPy", "original", "dspy"), ("Original, OpenClaw", "original", "openclaw"),
          ("Original, both", "original", None))  # (row label, set, codebase or None for all); None: a rule


def measured(boots: int) -> dict:
    out = {}
    for label, weight, _ in WEIGHTS:
        report.INPUT_TOKEN_WEIGHT = weight  # (report.cost reads it at each call)
        for name, (runs, codebases) in SETS.items():
            data = cells(SYSTEMS, BUDGETS, codebases, runs)
            result = table(data, codebases, BUDGETS, ("cheatsheet", "recipe, long rows"), ("no study", "cheatsheet"), boots)
            out[f"{name} @ {label}"] = {"all": result["all"], "codebases": result["codebases"]}
    return out


def anchored(boots: int) -> dict:
    """The same tables with the weight's anchor moved (the exam table takes the benchmark's by default)."""
    report.INPUT_TOKEN_WEIGHT = 1 / 6
    out = {}
    try:
        for anchor, label in ANCHORS:
            exam_table.expertise = functools.partial(expertise, anchor=anchor)
            for name, (runs, codebases) in SETS.items():
                data = cells(SYSTEMS, BUDGETS, codebases, runs)
                result = table(data, codebases, BUDGETS, ("cheatsheet", "recipe, long rows"), ("no study", "cheatsheet"), boots)
                out[f"{name} @ anchor {label}"] = {"all": result["all"], "codebases": result["codebases"]}
    finally:
        exam_table.expertise = expertise
    return out


def signed(v) -> str:
    return f"${v[0]:+.1f}$ {{\\footnotesize[${v[1]:+.1f}$, ${v[2]:+.1f}$]}}"


def sheet_rows(m: dict) -> list[str]:
    lines = []
    for scope in SCOPES:
        if scope is None:
            lines.append("\\midrule")
            continue
        label, name, cb = scope
        part = m[f"{name} @ 1/6"]["codebases"][cb] if cb else m[f"{name} @ 1/6"]["all"]
        d = part["differences"]["cheatsheet minus no study"]
        lines.append(f"{label} & " + " & ".join(signed(d[b]) for b in BUDGETS) + f" & {signed(d['E3'])} \\\\")
    return lines


def weight_rows(m: dict) -> list[str]:
    lines = []
    for name, title in (("exams", "Four exams"), ("original", "Original StudyBench questions")):
        lines.append(f"\\multicolumn{{6}}{{l}}{{\\textit{{{title}}}}} \\\\")
        for label, _, shown in WEIGHTS:
            part = m[f"{name} @ {label}"]["all"]
            arms, d = part["arms"], part["differences"]
            lines.append(f"\\quad {shown} & " + " & ".join(f"{arms[s]['E3'][0]:.1f}" for s in SYSTEMS) +
                         f" & {signed(d['recipe, long rows minus no study']['E3'])}"
                         f" & {signed(d['cheatsheet minus no study']['E3'])} \\\\")
        lines.append("\\addlinespace")
    return lines[:-1]


def anchor_rows(m: dict) -> list[str]:
    lines = []
    for name, title in (("exams", "Four exams"), ("original", "Original StudyBench questions")):
        lines.append(f"\\multicolumn{{6}}{{l}}{{\\textit{{{title}}}}} \\\\")
        for _, label in ANCHORS:
            part = m[f"{name} @ anchor {label}"]["all"]
            arms, d = part["arms"], part["differences"]
            lines.append(f"\\quad {label} & " + " & ".join(f"{arms[s]['E3'][0]:.1f}" for s in SYSTEMS) +
                         f" & {signed(d['recipe, long rows minus no study']['E3'])}"
                         f" & {signed(d['cheatsheet minus no study']['E3'])} \\\\")
        lines.append("\\addlinespace")
    return lines[:-1]


def anchor_codebase_rows(m: dict) -> list[str]:
    """The studied model minus no study in E3, by codebase (rows) and anchor (columns)."""
    lines = []
    for scope in SCOPES:
        if scope is None:
            lines.append("\\midrule")
            continue
        label, name, cb = scope
        cols = []
        for _, anchor in ANCHORS:
            part = m[f"{name} @ anchor {anchor}"]
            cols.append(signed((part["codebases"][cb] if cb else part["all"])
                               ["differences"]["recipe, long rows minus no study"]["E3"]))
        lines.append(f"{label} & " + " & ".join(cols) + " \\\\")
    return lines


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--boots", type=int, default=4000)  # the exam tables' own number of draws
    boots = p.parse_args().boots
    m = {**measured(boots), **anchored(boots)}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "sensitivity.json").write_text(json.dumps(m, indent=1))
    (OUT / "tab_sheet.tex").write_text("\n".join(sheet_rows(m)) + "\n")
    (OUT / "tab_weights.tex").write_text("\n".join(weight_rows(m)) + "\n")
    (OUT / "tab_anchor.tex").write_text("\n".join(anchor_rows(m)) + "\n")
    (OUT / "tab_anchor_cb.tex").write_text("\n".join(anchor_codebase_rows(m)) + "\n")
    print((OUT / "tab_sheet.tex").read_text())
    print((OUT / "tab_weights.tex").read_text())
