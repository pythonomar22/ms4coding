"""Markdown tables from a frontier JSON: accuracy @ cost at direct and k5, expertise with intervals, paired differences."""
import json, sys
r = json.load(open(sys.argv[1]))
names = {"commerce": "Commerce", "openbot": "OpenBot", "dspy": "DSPy", "openclaw": "OpenClaw"}
order = [c for c in ("commerce", "openbot", "dspy", "openclaw") if c in r["codebases"]]
arms = list(r["arms"])
print("| Codebase | System | Direct | k5 | Expertise (E2) |\n|---|---|--:|--:|--:|")
for cb in order:
    for arm in arms:
        a = r["codebases"][cb]["arms"][arm]
        pts = {k.split()[-1]: v for k, v in a["points"].items()}
        cell = lambda b: f"{pts[b]['accuracy']:.1f}% @ {pts[b]['cost']:,.0f}"
        lo, hi = a["interval"]
        print(f"| {names[cb]} | {arm.split(' @')[0]} | {cell('direct')} | {cell('k5')} | {a['expertise']:.2f} [{lo:.2f}, {hi:.2f}] |")
print("\n| | " + " | ".join(names[c] for c in order) + " | Mean |\n|---|" + "--:|" * (len(order) + 1))
for arm in arms:
    m = r["mean"][arm]
    print(f"| {arm.split(' @')[0]} | " + " | ".join(f"{r['codebases'][c]['arms'][arm]['expertise']:.2f}" for c in order)
          + f" | {m['expertise']:.2f} [{m['interval'][0]:.2f}, {m['interval'][1]:.2f}] |")
for a, others in r["versus"].items():
    for b, d in others.items():
        print(f"| {a.split(' @')[0]} minus {b.split(' @')[0]} (paired) | " + " | ".join(f"{d[c][0]:+.2f} [{d[c][1]:+.2f}, {d[c][2]:+.2f}]" for c in order)
              + f" | {d['mean'][0]:+.2f} [{d['mean'][1]:+.2f}, {d['mean'][2]:+.2f}] |")
if r["missing"]: print("\nIncomplete cells:", *r["missing"], sep="\n- ")
