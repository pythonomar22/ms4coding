"""Report source-review and topic-weight sensitivity on the frozen explanatory grid."""

import json

import numpy as np

from ..run import write_json
from . import agreement
from . import explanation_eval as ev
from . import memory_replica_report as stats

FLAGGED = {
    "commerce": {"4ba9510e58adfa0715d4", "d10e0143b839d240accb"},
    "openbot": set(),
}


def main():
    evidence = {n: ev.data_for_report(n) for n in agreement.REPOS}
    report = {}
    for label, omit, equal in (
        ("omit_ambiguous", True, False),
        ("equal_definition", False, True),
        ("both", True, True),
    ):
        estimates, boot, results = {}, {}, {}
        for n in agreement.REPOS:
            arr, defs, _ = evidence[n]
            ids = sorted(ev.pool.read(ev.OUT / n / "questions.json"))
            if not FLAGGED[n] <= set(ids):
                raise ValueError("Flagged question missing")
            ix = [i for i, k in enumerate(ids) if not omit or k not in FLAGGED[n]]
            ds = [defs[i] for i in ix]
            arrays = {a: x[ix] for a, x in arr.items()}
            if equal:
                names = sorted(set(ds))
                arrays = {
                    a: np.stack(
                        [
                            x[[i for i, d in enumerate(ds) if d == name]].mean(axis=0)
                            for name in names
                        ]
                    )
                    for a, x in arrays.items()
                }
                ds = names
            estimates[n], boot[n] = stats.distribution(
                arrays, ds, agreement.seed("explanatory-interval", n)
            )
            results[n] = ev.drop_unused(stats.interval_report(estimates[n], boot[n]))
            results[n].update(tasks=len(ix), definitions=len(set(ds)))
        pt = {a: np.mean([x[a] for x in estimates.values()], axis=0) for a in ev.ARMS}
        bs = {
            g: {a: np.mean([x[g][a] for x in boot.values()], axis=0) for a in ev.ARMS}
            for g in ("task", "definition")
        }
        results["equal_repository"] = ev.drop_unused(stats.interval_report(pt, bs))
        report[label] = results
    write_json(ev.OUT / "analysis" / "sensitivity.json", report)
    print(
        json.dumps(
            {
                k: r["equal_repository"]["contrasts"]["replica minus base"]["E2"]
                for k, r in report.items()
            }
        )
    )


if __name__ == "__main__":
    main()
