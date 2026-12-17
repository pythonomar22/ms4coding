"""Train Inkling 2 Mini on a codebase's practice tasks by on-policy self-distillation (one LoRA per codebase).

usage: ./run.sh train <codebase> --run <name> [--steps N --batch B --group G --rank R --lr LR --max-tokens T ...]
-> runs/train/<run>/<codebase>/ (metrics.jsonl, watch.jsonl, rollouts.jsonl, checkpoints.jsonl, summary.md)
Exit status 2 when an alarm stopped the run.
"""
import argparse
import asyncio
import sys
from dataclasses import fields

from .opsd import Config, Run

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("codebase", choices=["dspy", "openclaw", "commerce", "openbot"])
    defaults = Config(codebase="", run="")
    for f in fields(Config):
        if f.name not in ("codebase",):
            p.add_argument(f"--{f.name.replace('_', '-')}", type=type(getattr(defaults, f.name)) if f.name != "run" else str,
                           default=getattr(defaults, f.name), required=f.name == "run")
    a = vars(p.parse_args())
    sys.exit(asyncio.run(Run(Config(**a)).main()))
