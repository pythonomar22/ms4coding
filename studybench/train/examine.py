"""Examine studied adapters: answer an exam, grade, and compare with the baselines.

usage: python -m studybench.train.examine <name> --exam dev|dev-b|test <codebase>=<tinker://checkpoint> ...
           [--efforts 0.9] [--budgets direct,k5] [--rollouts 3]
-> runs/<exam>-<name>-e<effort>/ (one run per effort, every codebase in it), then the expertise table

Each codebase is answered by its own adapter (one LoRA per codebase), with no notes, at the server's default effort
(0.9), and compared with no study and the cheatsheet at that effort (the runs BASELINES names for the exam, default
effort first). With more efforts (--efforts 0.9,0.2) a second view is printed for every system: its best effort,
all its runs joined into one accuracy-cost curve.
"""
import argparse
import asyncio
import sys

from ..config import CODEBASES, EXAMS, MODEL, ROOT

# exam -> the baseline runs (both conditions in each), default effort first
BASELINES = {"dev": ["dev-base-e90", "dev-base-e00", "dev-base-e10", "dev-base-e20", "dev-base-e50"],
             "dev-b": ["devb-base-e90", "devb-base-e20", "devb-base-e50"],
             "test": ["test-base-e90", "test-base-e20"]}


def tag(effort: float) -> str:
    return f"e{round(effort * 100):02d}"


async def python(*args: str) -> None:
    proc = await asyncio.create_subprocess_exec(sys.executable, "-m", *args, cwd=ROOT)
    if await proc.wait():
        raise RuntimeError(f"failed: {' '.join(args)}")


async def main(a) -> None:
    adapters = dict(item.split("=", 1) for item in a.adapters)
    runs = {e: f"{a.exam}-{a.name}-{tag(e)}" for e in a.efforts}
    await asyncio.gather(*(python(
        "studybench.run", "--run", runs[e], "--exam", a.exam, "--codebases", cb, "--conditions", "nostudy",
        "--budgets", a.budgets, "--rollouts", str(a.rollouts), "--model", f"{MODEL};{ckpt}",
        "--concurrency", str(a.concurrency),
        *([] if e == 0.9 else ["--effort", str(e)])) for e in a.efforts for cb, ckpt in adapters.items()))
    for run in runs.values():
        await python("studybench.grade", f"runs/{run}", "--concurrency", "48")
    base = [r for r in BASELINES[a.exam] if (ROOT / "runs" / r / "trials").exists()]
    mine, joined = f"{a.name} @0.9", lambda rs, cond: ",".join(f"runs/{r}:{cond}" for r in rs)  # noqa: E731
    arms = [f"no study @0.9=runs/{base[0]}:nostudy", f"cheatsheet @0.9=runs/{base[0]}:cheatsheet",
            f"{mine}=runs/{runs[a.efforts[0]]}:nostudy"]
    versus = [mine]
    if len(a.efforts) > 1:
        arms += ["no study, best effort=" + joined(base, "nostudy"), "cheatsheet, best effort=" + joined(base, "cheatsheet"),
                 f"{a.name}, best effort=" + joined(runs.values(), "nostudy")]
        versus.append(f"{a.name}, best effort")
    await python("studybench.frontier", *(x for arm in arms for x in ("--arm", arm)),
                 *(x for v in versus for x in ("--versus", v)), "--out", f"runs/{runs[a.efforts[0]]}/frontier.json")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("name", help="the recipe's name, e.g. study-v4")
    p.add_argument("adapters", nargs="+", metavar="codebase=checkpoint",
                   help=f"one of {', '.join(CODEBASES)} and its sampler checkpoint (tinker://...)")
    p.add_argument("--exam", choices=list(EXAMS), default="dev")
    p.add_argument("--efforts", type=lambda s: [float(x) for x in s.split(",")], default=[0.9],
                   help="default effort (0.9) first; more efforts add the best-effort view")
    p.add_argument("--budgets", default="direct,k5")
    p.add_argument("--rollouts", type=int, default=3)
    p.add_argument("--concurrency", type=int, default=150, help="trials in flight per codebase and effort")
    asyncio.run(main(p.parse_args()))
