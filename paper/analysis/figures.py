"""Redraw the manuscript figures from the numerical supplement.

Run with no arguments for every figure or give one or more figure names.
Matplotlib's PGF backend uses pdfLaTeX and Helvetica for embedded Type 1 text.
Dimensions are in PDF points at the ICML column and page widths.
"""

import argparse
import csv
import gzip
import json
import math
import os
import statistics
from collections import defaultdict
from itertools import accumulate
from pathlib import Path

import matplotlib as mpl
import numpy as np

DATA = Path(__file__).resolve().parent
EXAMS = (
    ("commerce", "Commerce"),
    ("openbot", "OpenBot"),
    ("dspy", "DSPy"),
    ("openclaw", "OpenClaw"),
)
BUDGETS = ("direct", "k5", "k20")
# Consecutive token counts by loss mask in the two examples. See masks.json.
EXAMPLE_MASKS = json.loads((DATA / "masks.json").read_text())

os.environ.setdefault("SOURCE_DATE_EPOCH", "946684800")
mpl.use("pgf")
mpl.rcParams.update(
    {
        "pgf.texsystem": "pdflatex",
        "pgf.rcfonts": False,
        "pgf.preamble": (
            r"\usepackage[T1]{fontenc}\usepackage{helvet}"
            r"\renewcommand\familydefault{\sfdefault}"
            r"\pdfminorversion=5\pdfinfoomitdate=1\pdftrailerid{}"
        ),
        "font.family": "sans-serif",
        "font.size": 9.3,
        "axes.unicode_minus": False,
        "axes.linewidth": 0.65,
        "axes.axisbelow": True,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.major.size": 3,
        "ytick.major.size": 3,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.pad": 3.2,
        "ytick.major.pad": 3.2,
        "xtick.labelsize": 8.7,
        "ytick.labelsize": 8.7,
        "axes.labelsize": 9.1,
        "legend.fontsize": 8.9,
        "legend.frameon": False,
        "legend.borderpad": 0.1,
        "axes.labelpad": 3,
        "lines.linewidth": 1.5,
        "patch.linewidth": 0.55,
        "grid.color": "#bdbdc9",
        "grid.linewidth": 0.5,
        "grid.linestyle": (0, (3, 3)),
    }
)
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle

WIDE, COL = 486, 234
BASE, TRAIN, BLUE = "#483e8c", "#e78b56", "#176dc2"
LIGHT_VIOLET, LIGHT_BLUE, LIGHT_PEACH = "#e9e6f8", "#daedff", "#ffeadc"
NEUTRAL, GREEN = "#e1f1e6", "#237354"
AGENTS = (("base", "Base", BASE, "o"), ("adapter", "Adapter", TRAIN, "s"))
SETS = (("released", "StudyBench"), ("four", "Project exams"))

PLOTS = {}


def plot(fn):
    PLOTS[fn.__name__] = fn
    return fn


def canvas(width, height):
    return plt.figure(figsize=(width / 72, height / 72))


def panel(fig, x, y, w, h):
    width, height = fig.get_size_inches() * 72
    return fig.add_axes([x / width, y / height, w / width, h / height])


def diagram(h, w=WIDE):
    fig = canvas(w, h)
    a = panel(fig, 0, 0, w, h)
    a.set_xlim(0, w)
    a.set_ylim(h, 0)
    a.set_axis_off()
    return fig, a


def label(a, x, y, text, *, size=9.2, align="center", color="black", **kw):
    return a.text(
        x,
        y,
        text,
        ha=align,
        va="center",
        color=color,
        fontsize=size,
        linespacing=1.22,
        clip_on=False,
        **kw,
    )


def box(a, x, y, w, h, fill, *, edge="black", lw=0.58):
    a.add_patch(
        Rectangle(
            (x, y),
            w,
            h,
            facecolor=fill,
            edgecolor=edge,
            linewidth=lw,
            joinstyle="miter",
            clip_on=False,
        )
    )


def arrow(a, x, y, xx, yy):
    a.add_patch(
        FancyArrowPatch(
            (x, y),
            (xx, yy),
            color="black",
            arrowstyle="-|>",
            lw=0.78,
            mutation_scale=9,
            shrinkA=0,
            shrinkB=0,
            clip_on=False,
        )
    )


def key(a, x, y, color, text):
    box(a, x, y - 3.8, 11, 7.6, color)
    label(a, x + 15, y, text, align="left", size=8.9)


def score_at_budget(model, lower=3000):
    """Budget quantile, best affordable score. The area equals expertise."""
    pairs = sorted((model["cost"][p], model[p][0]) for p in BUDGETS)
    xx, yy = [0], [0]
    for cost, score in pairs:
        if score > yy[-1]:
            xx.append(max(0, 1 - lower / cost))
            yy.append(score)
    xx.append(1)
    yy.append(yy[-1])
    total = np.dot(np.diff(xx), yy[:-1])
    if lower == 3000:
        assert math.isclose(total, model["E3"][0], abs_tol=1.0e-7)
    return np.array(xx), np.array(yy), float(total)


@plot
def opening(d):
    """Align each call policy's score with its measured cost per question."""
    r = d["released"]
    fig = canvas(COL, 145)
    a = panel(fig, 28, 34, COL - 30, 91)
    a.set_ylabel("Points", labelpad=2)
    x = np.array([0.0, 1.0, 2.0, 3.18])
    a.axvspan(2.63, 3.75, color=LIGHT_BLUE, lw=0, zorder=-1)
    for i, (m, legend, color, _) in enumerate(AGENTS):
        values = [r["cells"][f"{m}/ordinary/{p}"]["score"] for p in BUDGETS]
        values.append(r["menus"]["default"][m][0])
        bars = a.bar(
            x + (0.212 if i else -0.212),
            values,
            width=0.403,
            align="center",
            fc=color,
            edgecolor="black",
            linewidth=0.52,
            label=legend,
        )
        a.bar_label(
            bars, labels=[f"{v:.1f}" for v in values], padding=2.1, fontsize=8.35
        )
        for pos, policy in zip(x[:3], BUDGETS):
            cost = r["cells"][f"{m}/ordinary/{policy}"]["cost"] / 1000
            xpos = pos + (0.217 if i else -0.217)
            a.add_patch(
                Rectangle(
                    (xpos - 0.214, -0.36),
                    0.428,
                    0.145,
                    transform=a.get_xaxis_transform(),
                    facecolor=LIGHT_PEACH if i else LIGHT_VIOLET,
                    lw=0,
                    clip_on=False,
                )
            )
            a.text(
                xpos,
                -0.29,
                f"{cost:.1f}",
                transform=a.get_xaxis_transform(),
                ha="center",
                va="center",
                fontsize=8.35,
            )
    a.text(
        -0.56,
        -0.29,
        "Cost",
        transform=a.get_xaxis_transform(),
        ha="right",
        va="center",
        fontsize=8.35,
    )
    a.text(
        x[-1],
        -0.29,
        r"---",
        transform=a.get_xaxis_transform(),
        ha="center",
        va="center",
        fontsize=8.35,
    )
    a.set(
        xticks=x,
        xticklabels=["No tools", "5 calls", "20 calls", "Expertise"],
        yticks=[0, 20, 40, 60, 80],
        ylim=(0, 86),
        xlim=(-0.55, 3.75),
    )
    a.tick_params(axis="x", length=0, pad=5)
    a.spines["left"].set_visible(False)
    a.tick_params(axis="y", length=0)
    a.grid(axis="y")
    a.legend(
        loc="lower center",
        bbox_to_anchor=(0.47, 1.02),
        ncol=2,
        handlelength=1.25,
        handletextpad=0.5,
        columnspacing=2,
    )
    return fig


@plot
def method(d):
    fig, a = diagram(153)
    label(a, 1, 7, "Stage 1.  Recitation and retrieval", align="left", size=9.7)
    key(a, 313, 7, LIGHT_BLUE, "Context")
    key(a, 389, 7, BASE, "Training target")
    x, w = 1, 119
    box(a, x, 23, w, 60, LIGHT_BLUE)
    label(
        a,
        x + w / 2,
        53,
        "Does the carrier keep the\ndefault protected fields\nwhen it adds a fee?",
        size=9.2,
    )
    for y, title, text in [
        (23, "Closed book", "Recite the default fields and their locations."),
        (55.5, "With tools", "Request the defaults and the builder."),
    ]:
        arrow(a, 121.5, 53, 138, y + 13.7)
        box(a, 140, y, 207, 27.5, BASE)
        label(a, 243.5, y + 13.7, title + "\n" + text, color="white", size=9)
        arrow(a, 348.5, y + 13.7, 362.5, 53)
    box(a, 364, 23, 121, 60, BASE)
    label(
        a,
        424.5,
        53,
        "Check that the list starts\nwith the default fields.\nExplain the result.",
        color="white",
        size=9,
    )
    label(
        a,
        1,
        100,
        "Stage 2.  Search distillation on a new exercise",
        align="left",
        size=9.7,
    )
    for x, w, text, fill in [
        (1, 106, "Student's initial reads", LIGHT_BLUE),
        (123, 119, "Teacher's next call", BASE),
        (258, 88, "Tool output", LIGHT_BLUE),
        (362, 123, "Final reasoning prefix", BASE),
    ]:
        box(a, x, 111, w, 24, fill)
        label(
            a,
            x + w / 2,
            123,
            text,
            color="white" if fill == BASE else "black",
            size=9.1,
        )
        if x > 1:
            arrow(a, x - 14.5, 123, x - 1.8, 123)
    label(
        a,
        484,
        146,
        "The teacher's final answer determines which trajectories to retain. Its tokens are masked.",
        align="right",
        size=8.9,
    )
    return fig


@plot
def exam_case(d):
    fig, a = diagram(112)
    for x, y, h, body, col in (
        (
            1,
            1,
            55,
            "Two requests each try to add eight units of the\nsame item. The cart limit is ten. How many\nunits does each request add?",
            LIGHT_VIOLET,
        ),
        (
            1,
            61,
            50,
            "Start with an empty cart. The product is known\nand the customer has chosen all options.",
            LIGHT_BLUE,
        ),
    ):
        box(a, x, y, 210, h, col)
        label(
            a,
            x + 7,
            y + 8,
            "Initial request (abridged)" if y == 1 else "Clarification",
            align="left",
            size=8.5,
        )
        label(
            a, x + 7, y + (0.64 if y == 1 else 0.62) * h, body, align="left", size=9.05
        )
    for j, (title, added, used, col) in enumerate(
        (("First write", 8, 0, BLUE), ("Second write", 2, 8, TRAIN))
    ):
        y = 4 + j * 56
        label(a, 230, y + 6, title, align="left", size=9.35)
        label(a, 350, y + 6, f"{used} + {added} = {used + added}", align="right")
        for k in range(10):
            box(
                a,
                230 + 12 * k,
                y + 18,
                10.2,
                11,
                BLUE if k < used else col if k < used + added else "white",
            )
        label(
            a,
            230,
            y + 39,
            "Two units below the limit" if not j else "Limit reached",
            align="left",
            size=8.8,
        )
    box(a, 367, 1, 118, 110, NEUTRAL)
    label(a, 374, 10, "Selected claims (points)", align="left")
    for i, (v, t) in enumerate(
        (
            ("30", "Serialized writes\nadd 8 and then 2."),
            ("10", "Cart events show\n8 and 10 units."),
            ("5", "The second write\nreports a cap."),
        )
    ):
        label(a, 386, 32 + 29 * i, v, align="right", size=9.4)
        label(a, 395, 32 + 29 * i, t, align="left", size=8.9)
    return fig


def axes_row(n, height=146, left=35, right=6, bottom=32, top=22, gap=20):
    fig = canvas(WIDE, height)
    width = (WIDE - left - right - (n - 1) * gap) / n
    axes = [
        panel(fig, left + i * (width + gap), bottom, width, height - bottom - top)
        for i in range(n)
    ]
    return fig, axes


def intervals(a, x, values, color, marker, *, rotate=False, ms=4.9):
    mean, low, high = values
    ext = [[mean - low], [high - mean]]
    args, err = ((mean, x), {"xerr": ext}) if rotate else ((x, mean), {"yerr": ext})
    a.errorbar(
        *args,
        **err,
        color="black",
        linewidth=1.05,
        capsize=2.3,
        capthick=0.75,
        fmt=marker,
        mfc=color,
        mec="black",
        mew=0.6,
        markersize=ms,
        zorder=3,
    )


@plot
def overview(d):
    """A unit of horizontal distance represents the same mass at every budget."""
    fig, axes = axes_row(2, height=157, top=33, bottom=33, left=32, right=146, gap=23)
    for j, (a, (repo, title)) in enumerate(zip(axes, EXAMS[2:])):
        models = d["released"]["repositories"][repo]["models"]
        base_start = 1 - 3000 / min(models["base"]["cost"][p] for p in BUDGETS)
        a.axvspan(0, 100 * base_start, color=LIGHT_PEACH, lw=0)
        a.axvline(100 * base_start, c="black", lw=0.6, ls=(0, (3, 3)))
        for m, name, color, mark in AGENTS:
            x, y, _ = score_at_budget(models[m])
            a.step(
                x * 100,
                y,
                where="post",
                label=name,
                color=color if m == "base" else "#bb4b00",
                lw=1.7,
                ls="-" if m == "adapter" else (0, (3, 1.3)),
                zorder=3,
            )
        a.set(
            xlim=(0, 100),
            ylim=(-1, 83),
            xticks=[0, 25, 50, 75, 100],
            yticks=[0, 20, 40, 60, 80],
        )
        a.grid(axis="y")
        a.text(
            0.02,
            0.87,
            title,
            transform=a.transAxes,
            ha="left",
            va="center",
            fontsize=9.6,
        )
        a.text(
            0.03,
            0.58,
            "Only the adapter fits\n" + f"{100 * base_start:.0f}" + "% of budgets",
            transform=a.transAxes,
            ha="left",
            va="center",
            fontsize=9,
            linespacing=1.29,
        )
        if j == 0:
            a.set_ylabel("Best affordable score")
        else:
            a.tick_params(axis="y", labelleft=False)
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="upper center",
        bbox_to_anchor=(0.38, 0.98),
        handlelength=2.4,
        columnspacing=2,
        ncol=2,
    )
    fig.text(0.375, 0.018, "Budget percentile on StudyBench", ha="center")
    # The two right-hand areas explain the aggregate ranking in the opening figure.
    area = d["released"]["budget_partition"]["pooled"]
    a = panel(fig, 361, 33, 124, 91)
    a.set(xlim=(0, 124), ylim=(91, 0))
    a.set_axis_off()
    label(a, 62, 5, "Expertise difference", size=9.7)
    box(a, 0, 18, 124, 21, LIGHT_PEACH, edge="none")
    for y, name, key in (
        (28.5, "Only adapter fits", "exclusive_gap"),
        (50, "Both fit", "shared_gap"),
        (79, "StudyBench", "total_gap"),
    ):
        label(a, 5, y, name, align="left")
        label(a, 118, y, f"{area[key][0]:+.1f}", align="right")
    a.plot([0, 124], [64, 64], lw=0.6, color="black")
    return fig


@plot
def effects(d):
    fig, axes = axes_row(3, height=157, left=104, bottom=31, right=6, top=19, gap=13)
    for j, (a, p, title) in enumerate(
        zip(axes, BUDGETS, ("No tools", "5 calls", "20 calls"))
    ):
        a.set(
            xlim=(-22, 24), ylim=(-0.57, 7.95), xticks=[-20, -10, 0, 10, 20], yticks=[]
        )
        a.axhspan(4.65, 7.95, color=LIGHT_BLUE, lw=0)
        a.grid(axis="x")
        a.axvline(0, lw=0.8, c="black")
        a.spines["left"].set_visible(False)
        a.tick_params(axis="x", pad=2)
        a.text(0.5, 1.08, title, ha="center", transform=a.transAxes, fontsize=9.5)
        for (group, _), group_title, repos, start in (
            (SETS[0], "StudyBench", ((None, "Pooled"), *EXAMS[2:]), 7.30),
            (SETS[1], "Project", ((None, "Pooled"), *EXAMS[2:], *EXAMS[:2]), 4.0),
        ):
            if j == 0:
                a.text(
                    -62.8,
                    start - (len(repos) - 1) / 2,
                    group_title,
                    va="center",
                    ha="left",
                    fontsize=8.85,
                )
            for i, (repo, name) in enumerate(repos):
                if repo is None:
                    v = d[group]["effects"][f"adapter/ordinary/{p}/score"]
                else:
                    v = d[group]["repositories"][repo]["gaps"]["base"][p]
                intervals(
                    a,
                    start - i,
                    v,
                    BASE if v[0] < 0 else TRAIN,
                    "o" if v[0] < 0 else "D",
                    rotate=True,
                    ms=6.5 if repo is None else 4.6,
                )
                if not j:
                    a.text(-24, start - i, name, va="center", ha="right", fontsize=8.9)
    fig.text(
        0.59,
        0.011,
        "Rubric points gained or lost with the adapter",
        ha="center",
        fontsize=9.2,
    )
    return fig


@plot
def lengths(d):
    counts = defaultdict(list)
    with gzip.open(DATA / "lengths.csv.gz", "rt") as f:
        for r in csv.DictReader(f):
            if r["set"] == "released" and r["model"] in ("base", "adapter"):
                for field in ("reasoning", "visible"):
                    counts[int(r["item"]), r["model"], field].append(int(r[field]))
    assert len(counts) == 200 and all(len(v) == 3 for v in counts.values())
    v = {k: statistics.mean(arr) / 1000 for k, arr in counts.items()}
    ids = sorted({q for q, m, f in v}, key=lambda q: (v[q, "base", "reasoning"], q))
    x = np.arange(1, len(ids) + 1)
    fig, axes = axes_row(2, 144, top=30, bottom=31, left=31, gap=22, right=6)
    for j, (a, field, title, limit, step) in enumerate(
        zip(
            axes,
            ("reasoning", "visible"),
            ("Reasoning", "Visible answer"),
            (45, 9),
            (15, 3),
        )
    ):
        ys = [[v[q, m, field] for q in ids] for m, _, _, _ in AGENTS]
        assert np.max(ys) < limit
        a.set(
            xlim=(-0.4, 51.4),
            ylim=(-0.05 * limit, limit * 1.03),
            yticks=np.arange(0, limit + 1, step),
            xticks=[1, 10, 20, 30, 40, 50],
        )
        a.grid(axis="y")
        a.vlines(x, ys[0], ys[1], color="#aaa6b9", lw=0.57)
        for (_, name, color, mark), arr in zip(AGENTS, ys):
            a.scatter(
                x,
                arr,
                c=color,
                s=11,
                marker=mark,
                lw=0.4,
                ec="black",
                label=name,
                zorder=3,
            )
        a.text(0.5, 1.065, title, ha="center", transform=a.transAxes, fontsize=9.3)
        if j == 0:
            a.set_ylabel("Tokens (thousands)")
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="upper center",
        ncol=2,
        bbox_to_anchor=(0.5, 1.051),
        handletextpad=0.1,
        markerscale=1.35,
    )
    fig.text(
        0.52,
        0.006,
        "StudyBench questions sorted by the base model's reasoning length",
        ha="center",
        fontsize=9.2,
    )
    return fig


@plot
def affordability(d):
    fig, a = diagram(155)
    label(a, 1, 9, "Exam", align="left")
    label(a, 166, 8, "Share of budgets (%)", size=9.5)
    key(a, 78, 23, LIGHT_BLUE, "Neither")
    key(a, 131, 23, TRAIN, "Adapter only")
    key(a, 207, 23, BASE, "Both")
    label(a, 373, 8, "Contribution to expertise difference (points)", size=9.5)
    for x, txt in ((301, "Adapter only"), (378, "Both"), (456, "Net")):
        label(a, x, 23, txt)
    y = 40
    for idx, (suite, title) in enumerate(SETS):
        rows = d[suite]["budget_partition"]
        for k, name in [("pooled", title), *(EXAMS[2:] if not idx else EXAMS)]:
            item = rows[k]
            assert abs(item["base_only"][0]) < 1.0e-8
            if k == "pooled":
                box(a, 0, y - 7.8, 486, 15.6, "#f0f5fd", edge="none")
            label(a, 2 if k == "pooled" else 12, y, name, align="left", size=9)
            x = 78
            for part, color in (
                ("neither", LIGHT_BLUE),
                ("adapter_only", TRAIN),
                ("both", BASE),
            ):
                mass = item[part][0]
                if mass < 1.0e-8:
                    continue
                w = 175 * mass
                box(a, x, y - 5.9, w, 11.8, color, lw=0.45)
                label(
                    a,
                    x + w / 2,
                    y,
                    f"{100 * mass:.0f}",
                    size=8.7,
                    color="white" if color == BASE else "black",
                )
                x += w
            for x, part in (
                (301, "exclusive_gap"),
                (378, "shared_gap"),
                (456, "total_gap"),
            ):
                val = item[part][0]
                label(a, x, y, f"{val:+.1f}", size=9.5)
            y += 16 if k == "pooled" else 14
        y += 4
    return fig


@plot
def anchor(d):
    fig, axes = axes_row(2, 137, left=34, right=13, gap=20, top=17, bottom=32)
    for j, (a, (name, tag)) in enumerate(zip(axes, SETS)):
        suite = d[name]

        def gap(minimum, repos=suite["repositories"]):
            return statistics.mean(
                score_at_budget(r["models"]["adapter"], minimum)[2]
                - score_at_budget(r["models"]["base"], minimum)[2]
                for r in repos.values()
            )

        grid = list(np.geomspace(1000, 100000, 221))
        for r in suite["repositories"].values():
            for m in ("base", "adapter"):
                grid.extend(r["models"][m]["cost"].values())
        grid = sorted(x for x in grid if 1000 <= x <= 100000)
        a.set_xscale("log")
        a.minorticks_off()
        a.set(
            xlim=(900, 112000),
            ylim=(-16, 29),
            yticks=[-10, 0, 10, 20],
            xticks=[1000, 3000, 10000, 30000, 100000],
            xticklabels=["1k", "3k", "10k", "30k", "100k"],
        )
        a.grid(axis="y")
        a.axhline(0, color="black", lw=0.67)
        a.axvline(3000, color="black", lw=0.65, ls=(0, (3, 3)))
        a.plot(grid, [gap(z) for z in grid], c=BLUE, lw=1.45)
        for z, stats in suite["anchors"].items():
            assert math.isclose(gap(int(z)), stats["gap"][0], abs_tol=1.0e-7)
            bold = z == "3000"
            intervals(
                a,
                int(z),
                stats["gap"],
                TRAIN if bold else BASE,
                "D" if bold else "o",
                ms=5 if bold else 4.3,
            )
        a.text(0.5, 1.06, tag, ha="center", transform=a.transAxes, fontsize=9.4)
        if j == 0:
            a.set_ylabel("Expertise difference")
        else:
            a.tick_params(axis="y", labelleft=False)
    fig.text(0.52, 0.017, "Minimum budget (weighted tokens, log scale)", ha="center")
    return fig


@plot
def cart(d):
    """Trace one update. The extracts and partial grades are checked in sensitivity.py."""
    fig, a = diagram(112)
    for x, w, cap, content in [
        (1, 83, "Request", "quantity = 0"),
        (100, 133, "Executor", "Use 1 for a zero input"),
        (249, 124, "Gate", "Enforce a minimum of 1"),
        (389, 96, "Backend", "Receive 1"),
    ]:
        if x > 1:
            arrow(a, x - 14, 16, x - 2, 16)
        box(a, x, 1, w, 31, LIGHT_BLUE if x in (100, 249) else LIGHT_VIOLET)
        label(a, x + w / 2, 10, cap)
        label(a, x + w / 2, 23, content, size=9)
    for x, t in (
        (3, "Agent"),
        (115, "Explanation of the observed result"),
        (439, "Credit"),
    ):
        label(a, x, 45, t, align="left", size=9.1)
    for i, (agent, claim, pts) in enumerate(
        [
            ("Adapter, no tools", "The backend raises the quantity to one.", "2.5 / 5"),
            (
                "Adapter, 20 calls",
                "The gate enforces the minimum before sending the update.",
                "2.5 / 5",
            ),
            (
                "Base, 20 calls",
                "The executor supplies one. The gate also enforces a minimum.",
                "5 / 5",
            ),
        ]
    ):
        y = 62 + 20 * i
        box(a, 1, y - 8.9, 484, 17.8, NEUTRAL if i == 2 else LIGHT_PEACH, edge="none")
        label(a, 4, y, agent, align="left")
        label(a, 115, y, claim, align="left")
        label(a, 452, y, pts)
    return fig


@plot
def neighborhood(d):
    fig, a = diagram(139)
    for x, heading in [
        (64, "Other neighbors"),
        (242, "Starting unit"),
        (417, "Selected neighbors"),
    ]:
        label(a, x, 7, heading, size=9.9)
    # Undirected weights aggregate both directions. Each file fits in one unit.
    for x, y, xx, yy, weight in [
        (125, 35, 174, 63, 3),
        (125, 77, 174, 77, 3),
        (125, 119, 174, 91, 2),
        (310, 68, 350, 45, 4),
        (310, 86, 350, 109, 4),
    ]:
        a.plot([x, xx], [y, yy], color="black", lw=0.8)
        label(
            a,
            (x + xx) / 2,
            (y + yy) / 2,
            str(weight),
            size=9.5,
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.75},
        )
    for y, name, purpose in [
        (35, "main.py", "Starts the shopping agent"),
        (77, "merchant.py", "Creates the merchant router"),
        (119, "host.py", "Sets host approval"),
    ]:
        box(a, 2, y - 16, 123, 32, "white")
        label(a, 63.5, y - 5.8, name)
        label(a, 63.5, y + 6.2, purpose, size=8.8)
    box(a, 174, 50, 136, 54, LIGHT_VIOLET)
    label(a, 242, 64, r"telecom/api/agent\_config.py")
    label(a, 242, 77, "Lines 1--89")
    label(a, 242, 90, "Builds both configurations", size=8.9)
    for y, path, end in [(45, r"shopping\_agent", 135), (109, r"merchant\_agent", 220)]:
        box(a, 350, y - 20, 134, 40, LIGHT_BLUE)
        label(a, 417, y - 6, path + "/config.py")
        label(a, 417, y + 7, f"Lines 1--{end}")
    return fig


@plot
def mutations(d):
    with (DATA / "commerce_edits.csv").open() as stream:
        edits = list(csv.DictReader(stream))
    fig, a = diagram(167)
    label(a, 1, 7, "Selection", size=9.9, align="left")
    label(a, 208, 7, "Up to six edits in sampled order", size=9.3)
    label(a, 369, 7, "Replay only", size=9.3)
    label(a, 435, 7, "Decision", size=9.3)
    for idx, k in enumerate(("a", "b")):
        y = 32 + idx * 23
        label(a, 2, y, "Program " + k.upper(), align="left")
        seq = sorted(edits[:18], key=lambda r: int(r["rank_" + k]))
        stopped = False
        for j, entry in enumerate(seq[:8]):
            x = 95 + j * 38 + (9 if j >= 6 else 0)
            attempted = j < 6 and not stopped
            detected = entry[k] != "exit 0"
            if attempted:
                fill = LIGHT_PEACH if detected else NEUTRAL
                box(a, x, y - 9, 36, 18, fill)
                label(a, x + 18, y, "Fail" if detected else "Pass", size=9.1)
                stopped |= detected
            elif stopped:
                label(a, x + 18, y, "---", size=9.2)
            else:
                box(a, x, y - 9, 36, 18, "white", edge="#777777", lw=0.48)
                label(a, x + 18, y, "Fail" if detected else "Pass", size=9.1)
        label(a, 435, y, "Keep" if stopped else "Drop")
    a.plot([326, 326], [17, 68], lw=0.7, color="black", linestyle=(0, (2, 2)))
    label(a, 1, 83, "Same change for both programs", size=9.9, align="left")
    label(a, 273, 83, "Program A", size=9.5)
    label(a, 414, 83, "Program B", size=9.5)
    for j, (entry, change) in enumerate(
        [
            (edits[0], r"Return None from the builder"),
            (edits[18], "Drop the default fields"),
            (edits[19], r"Drop activation\_fee"),
        ]
    ):
        y = j * 23 + 106
        label(a, 2, y, change, align="left")
        for x, k in [(273, "a"), (414, "b")]:
            value = entry[k]
            box(
                a,
                x - 67,
                y - 10,
                134,
                20,
                NEUTRAL if value == "exit 0" else LIGHT_PEACH,
            )
            label(
                a,
                x,
                y,
                {
                    "caught": "Assertion fails",
                    "crash": "Attribute error",
                    "exit 0": "Pass",
                }[value],
            )
    return fig


@plot
def masks(d):
    fig, a = diagram(97)
    left, right = 73, 485
    longest = max(sum(n for _, n in row) for row in EXAMPLE_MASKS.values())
    key(a, 291, 7, LIGHT_BLUE, "Context")
    key(a, 363, 7, BASE, "Supervised tokens")
    for y, title, tag, names in [
        (33, "No tools", "exam-closed", ("Prompt", "Recall and solution")),
        (
            66,
            "With tools",
            "exam-tools",
            ("Prompt", "Calls", "Returned code", "Solution"),
        ),
    ]:
        label(a, 1, y, title, align="left")
        x = left
        for i, (name, (w, n)) in enumerate(zip(names, EXAMPLE_MASKS[tag], strict=True)):
            span = (right - left) * n / longest
            box(a, x, y - 10, span, 20, BASE if w else LIGHT_BLUE)
            label(
                a, x + span / 2, y, f"{n:,}", size=8.55, color="white" if w else "black"
            )
            label(
                a,
                x + span / 2 + (-3 if y > 40 and i == 0 else 0),
                y + (-17 if y < 40 else 18),
                name,
                size=8.9,
            )
            x += span
    return fig


@plot
def teacher(d):
    mix = d["four"]["training_mix"]
    fig, a = diagram(98)
    for x, heading in [
        (1, "Stage 2"),
        (125, "Share from teacher examples"),
        (376, "Teacher"),
        (451, "Total"),
    ]:
        label(a, x, 7, heading, align="left" if x < 300 else "center")
    for i, (k, t) in enumerate(
        [
            ("presentations", "Examples"),
            ("tokens", "Processed tokens"),
            ("targets", "Supervised tokens"),
        ]
    ):
        y = 29 + 26 * i
        label(a, 1, y, t, align="left")
        p = mix["teacher_share"][k]
        box(a, 125, y - 7, 195, 14, LIGHT_BLUE)
        box(a, 125, y - 7, 195 * p / 100, 14, BASE)
        label(a, 130 + 195 * p / 100, y, f"{p:.1f}%", align="left")
        for x, tag in ((376, "teacher"), (451, "second")):
            n = mix[tag][k]
            label(a, x, y, f"{n:,}" if not i else f"{n / 1e6:.2f}M")
    return fig


@plot
def loss(d):
    fig, axes = axes_row(4, 150, top=32, bottom=32, left=33, right=6, gap=12)
    history = defaultdict(list)
    with gzip.open(DATA / "loss.csv.gz", "rt") as f:
        for row in csv.DictReader(f):
            history[row["repo"], int(row["stage"])].append(
                (int(row["step"]), int(row["tokens"]), float(row["loss"]))
            )
    for j, ((repo, name), a) in enumerate(zip(EXAMS, axes, strict=True)):
        offset = 0
        for n, (txt, color) in enumerate(
            (("Stage 1   Recitation", BASE), ("Stage 2   Self-distillation", "#ba480f"))
        ):
            rows = sorted(history[repo, n + 1])
            xs = list(
                accumulate((tokens / 1e6 for _, tokens, _ in rows), initial=offset)
            )[1:]
            ys = [val for _, _, val in rows]
            smooth = [
                statistics.mean(ys[max(i - 14, 0) : i + 1]) for i in range(len(ys))
            ]
            if n:
                a.axvline(offset, lw=0.73, ls=(0, (3, 2)), color="black")
            a.plot(xs, smooth, c=color, label=txt, lw=0.91)
            offset = xs[-1]
        a.set_yscale("log")
        a.minorticks_off()
        step = 100 if j in (1, 3) else 50
        a.set(
            xlim=(0, offset * 1.045),
            ylim=(0.04, 1.7),
            xticks=range(0, round(offset) + 1, step),
            yticks=[0.05, 0.1, 0.2, 0.5, 1],
            yticklabels=["0.05", "0.1", "0.2", "0.5", "1"],
        )
        a.grid(axis="y")
        a.text(0.5, 1.065, name, transform=a.transAxes, ha="center", fontsize=9.2)
        if j:
            a.tick_params(labelleft=False)
    axes[0].set_ylabel("Loss (nats per token)")
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        ncol=2,
        loc="upper center",
        bbox_to_anchor=(0.51, 1.041),
    )
    fig.text(0.51, 0.014, "Cumulative training tokens (millions)", ha="center")
    return fig


@plot
def area(d):
    fig, axes = axes_row(3, height=142, left=33, right=10, gap=21, top=22, bottom=34)
    models = d["four"]["repositories"]["commerce"]["models"]
    for i, (a, (m, name, color)) in enumerate(
        zip(
            axes,
            [
                ("base", "Base", BASE),
                ("sheet", "Cheatsheet", GREEN),
                ("adapter", "Adapter", TRAIN),
            ],
        )
    ):
        x, y, v = score_at_budget(models[m])
        a.fill_between(
            100 * x,
            y,
            0,
            step="post",
            facecolor=[LIGHT_VIOLET, NEUTRAL, LIGHT_PEACH][i],
        )
        a.step(100 * x, y, where="post", color=color, lw=1.6)
        a.text(0.5, 1.08, name, transform=a.transAxes, ha="center", fontsize=9.4)
        a.text(
            0.03,
            0.73,
            f"Expertise   {v:.1f}",
            transform=a.transAxes,
            ha="left",
            fontsize=9.1,
        )
        a.set(
            xlim=(0, 100), ylim=(0, 84), xticks=[0, 50, 100], yticks=[0, 20, 40, 60, 80]
        )
        a.grid(axis="y")
        if i:
            a.tick_params(labelleft=False)
    axes[0].set_ylabel("Best affordable score")
    fig.text(0.515, 0.02, "Budget percentile on Commerce", ha="center")
    return fig


@plot
def budget(d):
    c = d["controls"]
    fig, axes = axes_row(3, height=138, left=33, right=6, top=19, bottom=33, gap=14)
    for j, (a, (src, txt)) in enumerate(
        zip(
            axes,
            [
                ("ordinary", "Standard tools"),
                ("source", "Source index"),
                ("expanded", "Expanded index"),
            ],
        )
    ):
        a.set(
            ylim=(-7, 14),
            xlim=(-0.55, 3.55),
            yticks=[-5, 0, 5, 10],
            xticks=range(4),
            xticklabels=["10k", "20k", "40k", "80k"],
        )
        a.grid(axis="y")
        a.axhline(0, c="black", lw=0.65)
        for i, limit in enumerate(("10000", "20000", "40000", "80000")):
            v = c["mixtures"][limit] if not j else c["indexed_mixtures"][limit][src]
            intervals(
                a,
                i,
                v["gap"],
                BASE if v["gap"][0] < 0 else TRAIN,
                "o" if v["gap"][0] < 0 else "D",
            )
        a.text(0.5, 1.07, txt, transform=a.transAxes, ha="center", fontsize=9.4)
        if j:
            a.tick_params(labelleft=False)
    axes[0].set_ylabel("Rubric point difference")
    fig.text(0.51, 0.008, "Mean budget (weighted tokens per answer)", ha="center")
    return fig


@plot
def allocations(d):
    values = d["controls"]["cost_at_score"]["50"]
    fig, a = diagram(143)
    colors = (LIGHT_BLUE, TRAIN, BASE)
    for x, col, t in zip([135, 222, 301], colors, ["No tools", "5 calls", "20 calls"]):
        key(a, x, 6, col, t)
    for j, (repo, tag) in enumerate(EXAMS[:2]):
        left = 1 + j * 247
        label(a, left, 22, tag, align="left", size=9.6)
        for i, (src, b) in enumerate(
            (("ordinary", "Standard"), ("source", "Source"), ("expanded", "Expanded"))
        ):
            y = 39 + i * 37
            label(a, left, y + 7.7, b, align="left")
            for k, (m, name) in enumerate((("base", "Base"), ("adapter", "Adapter"))):
                plan = values[src]["allocations"][m][repo]
                k5, k20 = plan.get("k5", 0), plan.get("k20", 0)
                start = left + 84
                center = y + k * 15
                label(a, left + 79, center, name, align="right", size=8.8)
                for h, (frac, col) in enumerate(zip((1 - k5 - k20, k5, k20), colors)):
                    if frac < 1.0e-9:
                        continue
                    w = 153 * frac
                    box(a, start, center - 6.65, w, 13.3, col, lw=0.5)
                    if frac >= 0.18:
                        label(
                            a,
                            start + w / 2,
                            center,
                            f"{100 * frac:.1f}%",
                            color="white" if h == 2 else "black",
                            size=8.3,
                        )
                    start += w
                assert math.isclose(start, left + 237)
    return fig


@plot
def transfer(d):
    """For the mixed assignment, reconstruct the choice at every budget on each exam."""
    fig, a = diagram(145)
    x0, x1 = 116.0, 413.0
    limit = 20000

    def project(value):
        return x0 + (x1 - x0) * math.log(value / 3000) / math.log(100000 / 3000)

    for x, shade, text in (
        (19, LIGHT_VIOLET, "No policy"),
        (104, TRAIN, "Recall with adapter"),
        (238, LIGHT_BLUE, "5 calls with base"),
        (369, BASE, "20 calls with base"),
    ):
        key(a, x, 6, shade, text)
    label(a, 1, 26, "Repository", align="left", size=9)
    label(a, 55, 26, "Select on", align="left", size=9)
    label(a, (x0 + x1) / 2, 26, "Policy selected at each budget", size=9.3)
    label(a, 454, 26, "At 20k", size=9)
    for i, (repo, title) in enumerate(EXAMS[2:]):
        label(a, 1, 54 + i * 44, title, align="left")
        for j, (suite, source) in enumerate(
            (("released", "StudyBench"), ("four", "Project"))
        ):
            y = 44 + i * 44 + j * 20
            models = d[suite]["repositories"][repo]["models"]
            recall = models["adapter"]
            search = models["base"]
            costs = (
                recall["cost"]["direct"],
                search["cost"]["k5"],
                search["cost"]["k20"],
            )
            grades = (recall["direct"][0], search["k5"][0], search["k20"][0])
            # This depiction of all three decision boundaries requires every option
            # to improve on cheaper options. The numerical estimator is unrestricted.
            assert costs[0] < costs[1] < costs[2] < 100000
            assert grades[0] < grades[1] < grades[2]
            bounds = [3000, max(3000, costs[0]), *costs[1:], 100000]
            label(a, 55, y, source, align="left", size=8.95)
            for start, end, fill in zip(
                bounds, bounds[1:], (LIGHT_VIOLET, TRAIN, LIGHT_BLUE, BASE)
            ):
                if end > start:
                    box(
                        a,
                        project(start),
                        y - 7.6,
                        project(end) - project(start),
                        15.2,
                        fill,
                        lw=0.52,
                    )
            action = ("None", "Recall", "5 calls", "20 calls")[
                sum(c <= limit for c in costs)
            ]
            label(a, 454, y, action, size=9.2)
    a.plot([project(limit)] * 2, [34, 117], lw=0.9, linestyle=(0, (3, 2)), c="black")
    for t in (3000, 5000, 10000, 20000, 50000, 100000):
        a.plot([project(t)] * 2, [116, 119], lw=0.62, c="black")
        label(a, project(t), 125, f"{t // 1000}k", size=8.9)
    label(a, (x0 + x1) / 2, 139, "Budget (weighted tokens, log scale)", size=9.1)
    return fig


@plot
def outcomes(d):
    practice = d["controls"]["practice"]
    fig, a = diagram(191)
    for x, c, text in [
        (80, BASE, "Both correct"),
        (186, LIGHT_BLUE, "Parsed, incorrect"),
        (310, TRAIN, "Unparseable"),
    ]:
        key(a, x, 7, c, text)
    for i, (phase, label_text) in enumerate(
        [
            ("retention", "Standard generation"),
            ("visible", "Visible start with a cap of 3,000 weighted tokens"),
        ]
    ):
        y = 26 + 86 * i
        cell = practice[phase + "/diagnostic"]
        label(a, 1, y, label_text, align="left", size=9.45)
        for x, title in [(404, "Empty (%)"), (463, "Cost")]:
            label(a, x, y, title, size=8.9)
        for j, (arm, tag) in enumerate(
            (
                ("parent", "Two stages"),
                ("ordinary", "Preselected pair"),
                ("selected", "Pair targeting a prior error"),
            )
        ):
            cy = y + 19 + 22 * j
            label(a, 1, cy, tag, align="left")
            good = cell["both"][arm][0]
            invalid = cell["format_error"][arm][0]
            x = 111
            for pct, fill in (
                (good, BASE),
                (100 - good - invalid, LIGHT_BLUE),
                (invalid, TRAIN),
            ):
                width = pct * 2.55
                box(a, x, cy - 8, width, 16, fill, lw=0.5)
                label(
                    a,
                    x + width / 2,
                    cy,
                    f"{pct:.1f}",
                    size=8.6,
                    color="white" if fill == BASE else "black",
                )
                x += width
            label(a, 404, cy, f"{cell['empty'][arm][0]:.1f}")
            label(a, 463, cy, f"{cell['cost'][arm][0]:,.0f}")
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "figures", nargs="*", help="Figure names to update. The default is all."
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("figures"),
        help="Output directory for the vector PDFs.",
    )
    args = parser.parse_args()
    unknown = set(args.figures) - PLOTS.keys()
    if unknown:
        parser.error("Unknown figures: " + ", ".join(sorted(unknown)))
    data = json.loads((DATA / "results.json").read_text())
    args.out.mkdir(exist_ok=True, parents=True)
    for name in args.figures or PLOTS:
        fig = PLOTS[name](data)
        dest = args.out / f"fig_{name}.pdf"
        fig.savefig(
            dest,
            bbox_inches="tight",
            pad_inches=0.012,
            metadata={"CreationDate": None, "Creator": "Matplotlib"},
        )
        plt.close(fig)
        print(name, flush=True)


if __name__ == "__main__":
    main()
