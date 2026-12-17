"""From verified logs to per-rollout measurements. No question, answer or chain-of-thought text exported."""
import argparse
import csv
import json
from statistics import fmean

from ...config import RUNS_DIR
from ..publication.claims import visible
from ..publication.identifiers import identifiers, target_names
from ..publication.retrieval import hit
from .audit import result, trials, verify_grade
from .evaluate import GRID
from .freeze import DOC, PANEL, WORK, digest, freeze, rows
from .panel import verify
from .status import JUDGE, TRAIN


def retrieval(name):
    """Repeat the old analysis and add one source-only control combining file and window ranks."""
    from ..publication.fallback import source_indexes
    from ..publication.retrieval import material, run, scored, summarize
    questions = list(rows(PANEL / f"{name}.jsonl"))
    files, code = source_indexes(name, material(name)[0])

    def fuse(query):
        by_file = {files.chunks[i]["path"]: 1 / (60 + j) for j, i in enumerate(files.rank(query), 1)}
        scores = {i: 1 / (60 + j) + by_file.get(code.chunks[i]["path"], 0)
                  for j, i in enumerate(code.rank(query), 1)}
        return sorted(scores, key=scores.get, reverse=True)

    return {**run(name, panel=questions), "production": summarize(scored(code, questions)),
            "file_window": summarize(scored(code, questions, fuse))}


def evidence(t, q, grade):
    initial, seen = 0, {}
    for i, (seen, _) in enumerate(visible(t["messages"])):
        if not i:
            initial = 100 * fmean(hit(e, seen) for e in q["evidence"])
    shown = {e["span_id"] for e in q["evidence"] if hit(e, seen)}
    complete = {e["span_id"] for e in q["evidence"]
                if all(i in seen.get(e["path"], ()) for i in range(e["start_line"], e["end_line"] + 1))}
    marks = {c["claim_id"]: float(c["score"]) for c in grade["claims"]}
    names = target_names(q)

    def loss(spans, partial=False):
        return sum(c["weight"] * (1 - marks.get(c["claim_id"], 0))
                   for c in q["rubric"] if spans.issuperset(c["span_ids"])
                   and (not partial or marks.get(c["claim_id"]) == .5))
    return {"initial": round(initial, 5), "shown": round(100 * len(shown)/len(q["evidence"]), 5),
            "full_claims": sum(c["weight"] for c in q["rubric"] if marks.get(c["claim_id"]) == 1),
            "lost_shown": loss(shown), "lost_complete": loss(complete), "lost_partial": loss(complete, True),
            "names": len(names), "recalled": len(names & identifiers(t["answer"]))}


def measurements():
    guesses = {}
    for name in TRAIN:
        panel = {q["id"]: q for q in rows(PANEL / f"{name}.jsonl")}
        for f in rows(WORK / name / "forecasts.jsonl"):
            verify_grade(f, panel[f["id"]], f["answer"])
            if f["id"] in guesses:
                raise ValueError("Duplicate blind forecast")
            guesses[f["id"]] = f["score"]
    repeat = {(r["arm"], r["id"]): r for r in rows(WORK / "repeat.jsonl")}
    executions = {r["path"]: r for name in TRAIN for r in rows(WORK / name / "executions.jsonl")}
    if len(guesses) != 100:
        raise ValueError("Missing blind forecasts")
    if len(repeat) != 200 or len(executions) != 300 * sum(len(GRID[b]) for b in ("direct", "k5", "k20")):
        raise ValueError("Incomplete program or repeat checks")
    for budget, arms in GRID.items():
        for arm in arms:
            for path, t, q in trials("confirm", arm, budget):
                g = result(path, t, q)
                second = ""
                if arm in ("book", "code") and budget == "k5" and t["rollout"] == 0:
                    r = repeat[arm, q["id"]]
                    if r["judge"] != JUDGE or r["answer_hash"] != digest(t["answer"]):
                        raise ValueError("Inconsistent regrade")
                    verify_grade(r, q, t["answer"])
                    second = r["score"]
                status = "unmeasured"
                if budget in ("direct", "k5", "k20"):
                    check = executions[str(path.relative_to(RUNS_DIR))]
                    if check["digest"] != digest(t["answer"]):
                        raise ValueError("Execution on a different answer")
                    status = check["status"]
                yield dict(repo=t["codebase"], topic=q["topic"], question=q["id"], trial=t["rollout"],
                           arm=arm, budget=budget, score=g["score"], prompt=t["input_tokens"],
                           output=t["output_tokens"], cached=t["cached_tokens"], tools=t["tool_calls"],
                           empty=int(not t["answer"].strip()), capped=int(t["calls"][-1]["finish_reason"] == "length"),
                           elided=t["calls"][-1].get("elided_tool_outputs", 0), guess=guesses[q["id"]],
                           execution=status, repeated=second, **evidence(t, q, g))


def export(filename, data):
    with (DOC / filename).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(data)


def historical():
    from ..publication.records import read
    from ..publication.tables import mean
    old = read(arms=["long_book", "long_code", "base", "sheet", "long", "base_book", "base_code"])
    data = []
    for q in sorted(old["long_book"]["k5"]):
        scores = {f"{a}/{b}": mean(cell, q) for a in old for b, cell in old[a].items()
                  if b in ("direct", "k5", "k20")}
        data.append(dict(split=q[0], repo=q[1], topic=q[2], question=q[3], **scores))
    export("historical.csv", data)
    print(len(data), "verified development questions")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--retrieval", action="store_true", help="Replay search with alternative study keys")
    parser.add_argument("--historical", action="store_true", help="Export prior A/B averages per question")
    args = parser.parse_args()
    freeze()
    verify()
    if args.historical:
        return historical()
    if args.retrieval:
        replays = {n: retrieval(n) for n in TRAIN}
        (DOC / "retrieval.json").write_text(json.dumps(replays, indent=1, allow_nan=False) + "\n")
        return
    data = list(measurements())
    if len(data) != 300 * sum(map(len, GRID.values())):
        raise ValueError("Missing trials")
    replays = json.loads((DOC / "retrieval.json").read_text())
    for n in TRAIN:
        for a, kind in (("book", "full"), ("code", "raw")):
            actual = fmean(t["initial"] for t in data if t["repo"] == n and t["arm"] == a and t["budget"] == "k5")
            if abs(replays[n][kind]["1"] - actual) > 1e-5:
                raise ValueError(f"Replay disagrees with first observation on {n} for {a}")
    export("measurements.csv", data)
    print(len(data), "verified observations")


if __name__ == "__main__":
    main()
