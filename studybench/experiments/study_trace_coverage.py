"""Measure what source the original 50-tool study observed on the public development questions."""

import json
import re
from collections import defaultdict

from ..agent import _view
from ..config import CODEBASES, ROOT
from ..run import write_json
from . import agreement, checkpoint_effort, paired_passages
from ..train import dependence, evidence
from .explanation_pool import read

OUT = ROOT / "runs/train/study-trace-coverage-v1"


def line_map(messages):
    visible = defaultdict(set)
    for m in messages:
        if m["role"] != "tool":
            continue
        content = m["content"]
        if re.search(
            r"\n\.\.\. \[truncated \d+ characters; narrow the request\]$", content
        ):
            # We know only a prefix of the last displayed source line.
            content = content.rsplit("\n", 2)[0]
        for path, a, b in evidence.spans([{**m, "content": content}]):
            visible[path].update(range(a, b + 1))
    return visible


def coverage(lines, v):
    spans = v["evidence"]
    matched = [
        any(
            i in lines.get(e["path"], ())
            for i in range(e["start_line"], e["end_line"] + 1)
        )
        for e in spans
    ]
    return {
        "any_file": any(e["path"] in lines for e in spans),
        "all_files": all(e["path"] in lines for e in spans),
        "any_span": any(matched),
        "all_spans_touched": all(matched),
        "all_lines": all(
            all(
                i in lines.get(e["path"], ())
                for i in range(e["start_line"], e["end_line"] + 1)
            )
            for e in spans
        ),
    }


def main():
    for n in (*agreement.REPOS, "dspy"):
        record = read(ROOT / "runs/direct-k5/cheatsheets" / f"{n}.json")
        if record["tool_calls"] != 50 or record["commit"] != CODEBASES[n].commit:
            raise ValueError("Historical source changed")
        observations = record["messages"][:-1]
        if record["messages"][-1]["role"] != "assistant":
            raise ValueError("Study did not conclude")
        elided = record["calls"][-1]["elided_tool_outputs"]
        maps = {
            "study": line_map(observations),
            "final_context": line_map(_view(observations, elided)),
        }
        populations = (
            {"prior": paired_passages.design(n)[0]}
            if n == "dspy"
            else {
                p: checkpoint_effort.design(n, p, "controls")[1][0]
                for p in checkpoint_effort.COHORTS
            }
        )
        res = {
            "trace_sha256": dependence.digest(json.dumps(record, sort_keys=True)),
            "elided": elided,
            "source_files": len(maps["study"]),
            "numbered_lines": sum(map(len, maps["study"].values())),
            "populations": {},
        }
        for pop, q in populations.items():
            groups = {}
            for view, m in maps.items():
                items = {k: coverage(m, v) for k, v in q.items()}
                fields = next(iter(items.values()))
                groups[view] = {
                    "counts": {
                        f: sum(row[f] for row in items.values()) for f in fields
                    },
                    "tasks": items,
                }
            res["populations"][pop] = groups
            print(n, pop, len(q), groups["study"]["counts"])
        write_json(OUT / n / "result.json", res)


if __name__ == "__main__":
    main()
