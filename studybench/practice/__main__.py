"""Practice environments: contracts the studied model writes about a codebase and the interpreter verifies.

usage: python -m studybench.practice <stage> <codebase> [<codebase> ...] [options]

  prepare      graph, units and splits, kit inventory, catalog sites           deterministic, no model
  kit-write    K offline recipes per tested source directory                    model
  kit-verify   mutation: which recipes check real behaviour                     CPU
  kit-note     the strongest verified recipes, whole -> kit.md (every later prompt carries it)   deterministic
  probe        the catalog: a fact + program + two questions per site           model   (--limit N sites in use order)
  mutate       which probes observe their decision                              CPU
  candidates   probe / composed / deep candidates from the verified catalog     deterministic
  write        contracts for the sampled candidates                             model   (--plan, --families, --limit)
  validate     source definitions and site dependence by mutation               CPU
  screen       clock dependence (reference rerun with the clock frozen), long outputs, hand-written labels   CPU
  prompts      the student exercises of the kept contracts                      deterministic
  report       counts per stage and tokens per stage -> contracts/report.md
  all          every stage above, in order

Every stage is resumable (rerun it: finished items are skipped). Outputs: runs/practice/<codebase>/. Model calls use
the free Inkling 2 Mini; programs run in the macOS sandbox (practice/sandbox.sb), PRACTICE_SLOTS at a time.
--dry-run prints the first prompt of a model stage and calls nothing.
"""
import argparse
import asyncio
import time

from . import candidates, catalog, graph, kit, pool, units, writer
from .corpus import CORPORA
from .mutation import Copies

STAGES = ["prepare", "kit-write", "kit-verify", "kit-note", "probe", "mutate", "candidates", "write", "validate",
          "screen", "prompts", "report"]


def prepare(name: str):
    t = time.time()
    g = graph.write(name)
    us = units.write(name)
    inv = kit.inventory(name)
    sites = catalog.sites(name)
    print(f"{name}: graph {sum(n['kind'] == 'file' for n in g['nodes'].values())} files, {len(us)} units, "
          f"{len(inv['dirs'])} tested source directories, {len(sites)} catalog sites ({time.time() - t:.0f}s)", flush=True)


async def stage(s: str, name: str, a):
    if s == "prepare":
        prepare(name)
    elif s == "kit-write":
        await kit.write(name, a.concurrency, a.limit, a.dry_run)
    elif s == "kit-verify":
        await kit.verify(name, a.workers)
    elif s == "kit-note":
        kit.make_note(name)
    elif s == "probe":
        await catalog.probe(name, a.concurrency, a.limit, a.dry_run, a.order)
    elif s == "mutate":
        await catalog.mutate(name, a.workers)
    elif s == "candidates":
        cs = candidates.write(name)
        print(f"{name}: {len(cs)} candidates", {f: sum(c["family"] == f for c in cs) for f in writer.FAMILIES})
    elif s == "write":
        await writer.write(name, a.plan, a.families.split(","), a.concurrency, a.limit, a.dry_run)
    elif s == "validate":
        await pool.validate(name, a.workers)
    elif s == "screen":
        await pool.screen(name, a.workers * 4)
    elif s == "prompts":
        pool.prompts(name)
    elif s == "report":
        print(pool.report(name))


async def main(a):
    try:
        for name in a.codebases:
            for s in (STAGES if a.stage == "all" else [a.stage]):
                print(f"== {name}: {s}", flush=True)
                await stage(s, name, a)
    finally:
        Copies.remove_all()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=STAGES + ["all"])
    p.add_argument("codebases", nargs="+", choices=list(CORPORA))
    p.add_argument("--concurrency", type=int, default=32, help="model calls in flight")
    p.add_argument("--workers", type=int, default=8, help="contracts or probes checked at once (CPU stages)")
    p.add_argument("--limit", type=int, default=0, help="at most N items (probe: N sites in use order)")
    p.add_argument("--order", choices=["use", "hash"], default="use",
                   help="probe: sites in use order (the full pass) or hash order (an unbiased pilot sample)")
    p.add_argument("--plan", default="train:all,rl:all,dev:40,probe:20", help="write: candidates per split of each family")
    p.add_argument("--families", default="probe,composed,deep")
    p.add_argument("--dry-run", action="store_true")
    asyncio.run(main(p.parse_args()))
