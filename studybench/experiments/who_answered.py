"""Which system really answered in a run, by its trials' own records (run this before reading a run's numbers).

usage: python -m studybench.experiments.who_answered runs/NAME [runs/NAME ...]
-> per run: for each codebase and budget, how many trials an adapter answered (A) and how many the unstudied model
   (U); the grades written; and the notebook, first-search and temperature settings the trials record

Why (NOTES.md, 12-11, "CORRECTION"): a wrapper script ran the unstudied model under run names that said an
adapter, and five hours of figures were read before a trial's `model` field was. Only that field and the run's
flags are read: no question, answer or grade is printed, so it is safe on exam runs too.
"""
import collections
import glob
import json
import sys

for run in sys.argv[1:]:
    who, flags = collections.Counter(), set()
    for f in glob.glob(f"{run.rstrip('/')}/trials/*/*/*/*.json"):
        t = json.load(open(f))
        who[t["codebase"], t["budget"], "A" if "tinker://" in t["model"] else "U"] += 1
        flags.add((t.get("notebook"), t.get("notebook_first"), t.get("temperature")))
    grades = len(glob.glob(f"{run.rstrip('/')}/grades/*/*/*/*/*.json"))
    print(f"{run}: " + ", ".join(f"{cb} {b} {w} {n}" for (cb, b, w), n in sorted(who.items())) +
          f" | grades {grades} | notebook, first search, temperature: {sorted(flags, key=str)}")
