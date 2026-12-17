"""Compare enrolled practice sources to previously registered development frames."""

from . import agreement, checkpoint_effort, paired_api_source, rule_dspy, rule_guides
from .explanation_pool import read
from .opening_query import freeze


def main():
    for n in paired_api_source.REPOS:
        root = paired_api_source.OUT / n
        cfg = read(root / "config.json")
        r = read(root / "summary.json")
        manual = read(
            (rule_guides.OUT if n in agreement.REPOS else rule_dspy.OUT)
            / n
            / "study.json"
        )["sources"]
        manual_files = {x["path"] for x in manual.values()}
        manual_names = {(x["path"], x["symbol"]) for x in manual.values()}
        practical = (
            [
                e
                for v in checkpoint_effort.design(n, "secondary", "controls")[1][
                    0
                ].values()
                for e in v["evidence"]
            ]
            if n in agreement.REPOS
            else []
        )
        results = {}
        for label, keys in (("selected", cfg["selected"]), ("enrolled", r["roles"])):
            f = [cfg["selected"][k] for k in keys]
            results[label] = {
                "n": len(f),
                "previous_manual_file": sum(x["path"] in manual_files for x in f),
                "previous_manual_symbol": sum(
                    (x["path"], x["symbol"]) in manual_names for x in f
                ),
                "practical_source_span": sum(
                    any(
                        x["path"] == e["path"]
                        and x["start"] <= e["end_line"]
                        and x["end"] >= e["start_line"]
                        for e in practical
                    )
                    for x in f
                )
                if practical
                else None,
            }
        freeze(root / "overlap.json", results)
        print(n, results, flush=True)


if __name__ == "__main__":
    main()
