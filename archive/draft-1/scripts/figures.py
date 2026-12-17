"""The paper's figures, drawn from the saved results (nothing is answered or graded here).

usage (from the repository root): uv run --no-project --with matplotlib python archive/draft-1/scripts/figures.py
-> archive/draft-1/figures/*.pdf

Sources: docs/pooled/*.json and runs/train/*/metrics.jsonl. Every plotted number is also in a table of the paper.

Style, after the figures of papers we looked at (Hoffmann et al. 2022, Kaplan et al. 2020, Brown et al. 2020,
Nakkiran et al. 2019, Jimenez et al. 2024, Hubinger et al. 2024, Kwa et al. 2025): thin dark axes on the left and
bottom, a light grid, sans-serif labels, the legend inside the axes, and a note on the plot where it carries the
point. Colour is by system and the same in every figure: the Okabe-Ito blue, vermillion and green, which pass the
colour-vision checks pairwise. Budgets are marker shapes, so no figure relies on colour alone.
"""
import json
import pathlib
import statistics

import matplotlib

matplotlib.use("pdf")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[3]
OUT = ROOT / "archive/draft-1" / "figures"
POOLED = ROOT / "docs" / "pooled"

BLUE, VERMILLION, GREEN, NAVY = "#0072b2", "#d55e00", "#009e73", "#00344f"
INK, MUTED, GRID, BAND, DOT = "#1a1a1a", "#6e6e6e", "#e4e4e4", "#f1f1f1", "#b4b4b4"
OURS = "recipe, long rows"
SYSTEMS = (("no study", "No study", VERMILLION), ("cheatsheet", "Cheatsheet", GREEN), (OURS, "Studied (ours)", BLUE))
BUDGETS = (("direct", "Closed book", "o"), ("k5", "5 calls", "s"), ("k20", "20 calls", "^"))
EXAMS = (("commerce", "Commerce"), ("openbot", "OpenBot"), ("dspy", "DSPy"), ("openclaw", "OpenClaw"))
ANCHOR = 3000
DASH = (0, (3, 2))

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic", "mathtext.bf": "Arial:bold",
    "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8.5, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "legend.fontsize": 7.5, "legend.title_fontsize": 7.5, "axes.edgecolor": INK, "axes.linewidth": 0.6,
    "axes.labelcolor": INK, "text.color": INK, "xtick.color": INK, "ytick.color": INK, "xtick.major.size": 3,
    "ytick.major.size": 3, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.5,
    "legend.frameon": False, "legend.handletextpad": 0.5, "legend.labelspacing": 0.32, "legend.borderaxespad": 0.2,
    "pdf.fonttype": 42,
})


def load(name: str) -> dict:
    return json.loads((POOLED / name).read_text())


def figure(width: float, height: float):
    """A figure of exactly this size in inches: the paper includes it unscaled, so type is one size everywhere."""
    fig = plt.figure(figsize=(width, height), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.035, h_pad=0.035, wspace=0.03, hspace=0.03)
    return fig


def save(fig, name: str) -> None:
    fig.savefig(OUT / name, metadata={"CreationDate": None})  # no date: a rebuild is byte-identical
    plt.close(fig)
    print(f"wrote figures/{name}")


def token_axis(ax, lo=2000, hi=160000, ticks=(3000, 10000, 30000, 100000)) -> None:
    ax.set_xscale("log")
    ax.set_xlim(lo, hi)
    ax.set_xticks(list(ticks))
    ax.set_xticklabels([f"{t // 1000}K" for t in ticks])
    ax.minorticks_off()


def shared_xlabel(fig, axes, text: str) -> None:
    """One x label centred under a row of panels, at the height each panel's own label would have."""
    for ax in axes:
        ax.set_xlabel(" ")  # keeps the room in the layout
    fig.draw_without_rendering()
    boxes = [ax.xaxis.label.get_window_extent() for ax in axes]
    x, y = fig.transFigure.inverted().transform(((boxes[0].x0 + boxes[-1].x1) / 2, boxes[0].y0))
    fig.text(x, y, text, ha="center", va="bottom", fontsize=plt.rcParams["axes.labelsize"])


def points(result: dict, cb: str) -> dict:
    """{system: [(tokens per answer, accuracy) at each budget]} for one exam, or the mean of the exams for 'all'."""
    exams = result["codebases"]
    if cb != "all":
        return {s: [(exams[cb]["arms"][s]["cost"][b], exams[cb]["arms"][s][b]) for b, _, _ in BUDGETS] for s, _, _ in SYSTEMS}
    return {s: [(statistics.fmean(exams[c]["arms"][s]["cost"][b] for c in exams), result["all"]["arms"][s][b])
                for b, _, _ in BUDGETS] for s, _, _ in SYSTEMS}


def trajectories(ax, pts: dict, scale: float = 1.0, anchor: bool = False) -> None:
    """One line a system through its three budgets (closed book, five calls, twenty), one marker shape a budget."""
    ax.axvline(ANCHOR, color=MUTED, lw=0.6, ls=DASH, zorder=1)
    if anchor:
        ax.text(ANCHOR * 0.93, 98, "3K anchor", rotation=90, ha="right", va="top", fontsize=6.8, color=MUTED)
    ax.grid(axis="y")
    for s, _, colour in SYSTEMS:
        xs, ys = zip(*pts[s])
        ax.plot(xs, ys, color=colour, lw=(1.6 if s == OURS else 1.1) * scale, zorder=3 if s == OURS else 2,
                solid_capstyle="round", solid_joinstyle="round")
        for (_, _, marker), x, y in zip(BUDGETS, xs, ys):
            ax.plot(x, y, marker=marker, ms=5.2 * scale, color=colour, mec="white", mew=0.5, zorder=4)
    token_axis(ax)
    ax.set_ylim(0, 100)


def key(ax, **where) -> None:
    handles = [Line2D([], [], color=c, lw=1.6 if s == OURS else 1.1, label=name) for s, name, c in SYSTEMS]
    handles += [Line2D([], [], color=MUTED, lw=0, marker=m, ms=4.6, mec="white", mew=0.5, label=name) for _, name, m in BUDGETS]
    ax.legend(handles=handles, handlelength=1.5, **where)


def curves(result: dict) -> None:
    """Accuracy against the tokens an answer costs: the four exams together, with notes, and then each exam."""
    fig = figure(6.5, 2.65)
    outer = fig.add_gridspec(1, 2, width_ratios=[1.1, 1])
    big = fig.add_subplot(outer[0])
    pts = points(result, "all")
    trajectories(big, pts, anchor=True)
    big.set_yticks([0, 20, 40, 60, 80, 100])
    big.set_ylabel("Accuracy (%)")
    big.set_xlabel("Tokens per answer (input / 6 + output)")
    big.set_title("All four exams", pad=4)
    key(big, loc="upper left", bbox_to_anchor=(0.115, 1.0))
    line = dict(arrowstyle="-", lw=0.5, color=MUTED, shrinkA=1.5, shrinkB=3.5)
    note = dict(fontsize=7, color=INK, linespacing=1.15, va="center")
    x, y = pts[OURS][0]
    big.annotate(f"closed book for\n{x / 1000:.1f}K tokens", xy=(x, y), xytext=(4400, 12), ha="left", arrowprops=line, **note)
    big.annotate("closed book costs\nmore than 5 calls", xy=pts["no study"][0], xytext=(62000, 10), ha="center",
                 arrowprops=line, **note)
    big.annotate("", xy=pts["cheatsheet"][0], xytext=(62000, 16.5), arrowprops=line)
    inner, small = outer[1].subgridspec(2, 2), []
    for i, (cb, label) in enumerate(EXAMS):
        ax = fig.add_subplot(inner[i // 2, i % 2])
        small.append(ax)
        trajectories(ax, points(result, cb), scale=0.8)
        ax.set_yticks([0, 50, 100])
        ax.tick_params(labelbottom=i >= 2, labelleft=i % 2 == 0)
        ax.set_title(label, pad=3)
    shared_xlabel(fig, small[2:], "Tokens per answer")
    save(fig, "fig_curves.pdf")


def original(result: dict) -> None:
    """The original StudyBench questions: the same axes as the main figure, one panel a codebase."""
    exams = (("dspy", "Study-DSPy (30 questions)"), ("openclaw", "Study-OpenClaw (20 questions)"))
    fig = figure(5.0, 2.15)
    axes = fig.subplots(1, 2, sharey=True)
    for i, (ax, (cb, label)) in enumerate(zip(axes, exams)):
        trajectories(ax, points(result, cb), anchor=i == 0)
        ax.set_yticks([0, 20, 40, 60, 80, 100])
        ax.set_title(label, pad=4)
    axes[0].set_ylabel("Accuracy (%)")
    key(axes[1], loc="upper left", bbox_to_anchor=(0.115, 1.0))  # (the panel whose upper left is empty)
    fig.supxlabel("Tokens per answer (input / 6 + output)", fontsize=plt.rcParams["axes.labelsize"])
    save(fig, "fig_original.pdf")


def staircase(pts: list[tuple[float, float]]) -> tuple[list[float], list[float], float]:
    """A system's best accuracy so far against the share of expertise weight below each cost, and the area under it."""
    xs, ys, best, area = [0.0], [0.0], 0.0, 0.0
    pts = sorted(pts)
    for i, (cost, score) in enumerate(pts):
        u = 1 - min(1.0, ANCHOR / cost)
        nxt = 1 - min(1.0, ANCHOR / pts[i + 1][0]) if i + 1 < len(pts) else 1.0
        best = max(best, score)
        xs += [u, u, nxt]
        ys += [ys[-1], best, best]
        area += best * (nxt - u)
    return xs, ys, area


def area(result: dict) -> None:
    """Expertise as an area: the x axis is the weight spent by the time an answer of that cost arrives."""
    fig = figure(5.2, 2.2)
    axes = fig.subplots(1, 2, sharey=True)
    ticks = [3000, 4000, 6000, 12000, 30000]
    for ax, (cb, label) in zip(axes, (("commerce", "Commerce"), ("openclaw", "OpenClaw"))):
        ax.grid(axis="y")
        pts, handles = points(result, cb), []
        for s, shown, colour in SYSTEMS:
            xs, ys, e = staircase(pts[s])
            ax.fill_between(xs, ys, color=colour, alpha=0.16, lw=0, zorder=1)
            ax.plot(xs, ys, color=colour, lw=1.6 if s == OURS else 1.1, zorder=3 if s == OURS else 2, solid_joinstyle="miter")
            handles.append(Patch(facecolor=colour + "33", edgecolor=colour, lw=1.0, label=f"{shown}: {e:.1f}"))
        ax.legend(handles=handles, title="$E_3$ = area under the steps", loc="upper left", bbox_to_anchor=(0.03, 1.0),
                  handlelength=1.1, handleheight=0.8, alignment="left")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 100)
        ax.set_xticks([1 - ANCHOR / t for t in ticks])
        ax.set_xticklabels([f"{t // 1000}K" for t in ticks])
        ax.set_yticks([0, 20, 40, 60, 80, 100])
        ax.set_title(label, pad=4)
    axes[0].set_ylabel("Best accuracy so far (%)")
    fig.supxlabel("Tokens per answer, spaced by the expertise weight below that cost",
                  fontsize=plt.rcParams["axes.labelsize"])
    save(fig, "fig_area.pdf")


def forest(result: dict) -> None:
    """The studied model minus each baseline, in points, with 95% intervals: one panel a budget, one row an exam."""
    rows = [(cb, label) for cb, label in EXAMS] + [("all", "All four")]
    fig = figure(6.5, 2.05)
    axes = fig.subplots(1, 3, sharey=True, sharex=True)
    refs = (("no study", "no study", VERMILLION, -0.17, "o"), ("cheatsheet", "cheatsheet", GREEN, 0.17, "s"))
    for ax, (b, shown, _) in zip(axes, BUDGETS):
        ax.axhspan(len(rows) - 1.5, len(rows) - 0.5, color=BAND, lw=0, zorder=0)
        ax.grid(axis="x")
        ax.axvline(0, color=INK, lw=0.6, zorder=1)
        for i, (cb, _) in enumerate(rows):
            d = (result["all"] if cb == "all" else result["codebases"][cb])["differences"]
            for ref, _, colour, dy, marker in refs:
                v, lo, hi = d[f"{OURS} minus {ref}"][b]
                ax.errorbar(v, i + dy, xerr=[[v - lo], [hi - v]], color=colour, marker=marker, ms=4.2, mec="white", mew=0.5,
                            elinewidth=1.1, capsize=1.8, capthick=1.1, zorder=3)
        ax.set_title(shown, pad=4)
        ax.set_xlim(-27, 27)
        ax.set_xticks([-20, -10, 0, 10, 20])
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
    axes[0].set_yticks(range(len(rows)))
    axes[0].set_yticklabels([label for _, label in rows])
    axes[0].set_ylim(len(rows) - 0.5, -0.5)
    axes[1].set_xlabel("Studied model minus baseline (points of accuracy)")
    handles = [Line2D([], [], color=c, lw=1.1, marker=m, ms=4.2, mec="white", mew=0.5, label=name) for _, name, c, _, m in refs]
    axes[2].legend(handles=handles, title="Studied minus", loc="center left", bbox_to_anchor=(0.6, 0.42), handlelength=1.6,
                   alignment="left")  # (at twenty calls every interval lies left of +2, so this half of the panel is free)
    save(fig, "fig_diff.pdf")


def tradeoff() -> None:
    """Every variant trained for Commerce on the development sets: accuracy at five calls against what it costs."""
    seen = {}
    for path in sorted(POOLED.glob("2026-12-0[4-7]-*.json")) + [POOLED / "2026-11-30-f2-recitation.json"]:
        data = json.loads(path.read_text())
        for name, arm in data.get("arms", {}).items():
            p = arm.get("points", {})
            if "commerce k5" in p and set(data.get("cells", [])) >= {"commerce a", "commerce b"}:
                e2 = arm["e2"].get("commerce", arm["e2"]["mean"])[0]
                seen.setdefault(name, (p["commerce k5"]["cost"], p["commerce k5"]["accuracy"], e2))
    # (the same run appears under several names across the files: one dot a run; decoding variants are left out)
    named = {"no study": ("No study", VERMILLION, (0, -9), "center"),
             "cheatsheet, three sheets": ("Cheatsheet, mean of three", GREEN, (0, -9), "center"),
             "f2": ("Earlier recipe", BLUE, (4, 10), "center"), "recitation": ("Recitation", BLUE, (-4, -11), "center"),
             "taught7": ("Recitation + distillation", BLUE, (-14, 13), "center")}
    skip = ("temperature", " at 0.", " at 1.", "steady", "cheatsheet")
    fig = figure(4.4, 2.45)
    ax = fig.subplots()
    ax.grid()
    spots = {(round(c), round(a, 1)) for n, (c, a, _) in seen.items() if n in named}
    plotted = 0
    for name, (cost, acc, _) in seen.items():
        spot = (round(cost), round(acc, 1))
        if name in named or spot in spots or any(word in name for word in skip):
            continue
        spots.add(spot)
        plotted += 1
        ax.plot(cost, acc, marker="o", ms=3.8, color=DOT, mec="white", mew=0.5, zorder=2)
    for name, (shown, colour, offset, align) in named.items():
        cost, acc, e2 = seen[name]
        ax.plot(cost, acc, marker="o", ms=5.6, color=colour, mec="white", mew=0.6, zorder=3)
        ax.annotate(f"{shown} ($E_2$ {e2:.0f})", (cost, acc), textcoords="offset points", xytext=offset,
                    ha=align, va="center", fontsize=7.2, color=INK)
    token_axis(ax, 1500, 62000, ticks=(3000, 10000, 30000))
    ax.set_ylim(40, 72)
    ax.set_xlabel("Tokens per answer at five calls")
    ax.set_ylabel("Accuracy at five calls (%)")
    ax.legend(handles=[Line2D([], [], color=DOT, lw=0, marker="o", ms=3.8, mec="white", mew=0.5, label="Other variants")],
              loc="upper left", handletextpad=0.2)
    print(f"   other variants plotted: {plotted}")
    save(fig, "fig_tradeoff.pdf")


TRAININGS = (("commerce", "study-recite2", "study-recite2-long"), ("openbot", "study-recite", "study-recite-ob-long"),
             ("dspy", "study-recite", "study-long"), ("openclaw", "study-recite", "study-long"))


def loss() -> None:
    """Training loss of the two stages, one panel a codebase, against the tokens trained so far."""
    fig = figure(6.5, 1.8)
    axes = fig.subplots(1, 4, sharey=True)
    for ax, (cb, first, second), (_, label) in zip(axes, TRAININGS, EXAMS):
        done = 0.0
        ax.grid(axis="y")
        for stage, run in enumerate((first, second)):
            rows = [json.loads(line) for line in open(ROOT / "runs" / "train" / run / cb / "metrics.jsonl")]
            xs, ys, window = [], [], []
            for r in rows:
                done += r["tokens"] / 1e6
                window = (window + [r["loss"]])[-15:]
                xs.append(done)
                ys.append(sum(window) / len(window))
            ax.plot(xs, ys, color=BLUE if stage == 0 else NAVY, lw=1.0, zorder=2)
            if stage == 0:
                ax.axvline(done, color=MUTED, lw=0.6, ls=DASH, zorder=1)
        ax.set_title(label, pad=4)
        ax.set_ylim(0, 0.62)
        ax.set_xlim(left=0)
    axes[0].set_ylabel("Training loss")
    axes[0].legend(handles=[Line2D([], [], color=BLUE, lw=1.2, label="Stage 1: recitation"),
                            Line2D([], [], color=NAVY, lw=1.2, label="Stage 2: distillation")],
                   loc="upper right", handlelength=1.3)
    fig.supxlabel("Tokens trained (millions)", fontsize=plt.rcParams["axes.labelsize"])
    save(fig, "fig_loss.pdf")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    e12 = load("2026-12-12-exam12.json")
    curves(e12)
    original(load("2026-12-12-original-studybench.json"))
    area(e12)
    forest(e12)
    tradeoff()
    loss()
