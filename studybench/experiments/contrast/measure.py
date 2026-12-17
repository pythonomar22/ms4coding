"""Check every logged prediction and export only costs, identifiers and outcome indicators."""
import argparse
import csv
import json
from collections import Counter

from ...practice.contracts import canon
from .acquire import accepted
from .exercise import get, misconception, same
from .predict import jobs, key, prompt_key, read_answer, sampler
from .source import ADAPTERS, DOC, OUT, rows
from .validate import identity


def verified(name, phase, stage):
    path = OUT / name / f"{phase}-{stage}.jsonl"
    logged = list(rows(path))
    pending = {key(r): r for r in logged}
    if len(pending) != len(logged):
        raise ValueError("Duplicate predictions")
    pretest = stage == "pretest"
    model = sampler(name)
    for row, arm, i, rep, prompt in jobs(name, phase, stage):
        t = pending.pop((row["id"], arm, i, rep))
        if (t["model"] != model or t["effort"] != (.99 if pretest else None)
                or t["decision"] != identity(row) or t["prompt"] != prompt_key(phase, prompt)):
            raise ValueError("Wrong decision, model or prompt")
        prediction = read_answer(t["answer"], pretest, phase)
        data = dict(repo=name, file=row["path"], line=row["line"], id=row["id"], split=row["partition"],
                    prompt=t["prompt_tokens"], output=t["completion_tokens"], format_error=int(prediction is None))
        if pretest:
            j = misconception(row, prediction)
            relation = j is not None and same(get(row, row["practice"][j])) != same(prediction[j])
            yield dict(**data, mistake=int(j is not None), relation_error=int(relation),
                       selects_ordinary=int(j == row["ordinary"]), outcomes=len(set(map(canon, row["outputs"]))))
        else:
            gold = get(row, row["reserved"][i])
            valid = prediction is not None
            yield dict(**data, arm=arm, pair=i, repeat=rep, changed=int(not same(gold)),
                       both=int(canon(gold) == canon(prediction)), relation=int(valid and same(gold) == same(prediction)),
                       selects_ordinary=int(row["selected"] == row["ordinary"]))
    if pending:
        raise ValueError("Unexpected predictions")


def inventory(name, phase):
    root = OUT / name
    log = list(rows(root / f"{phase}-calls.jsonl"))
    outcomes = list(rows(root / f"{phase}.jsonl"))
    rejected = Counter(row["issue"].splitlines()[0][:60] for row in outcomes if row["issue"])
    return dict(setups=len(outcomes), proposals=len(log), accepted=sum(not r["issue"] for r in outcomes),
                distinct=len(accepted(root / f"{phase}.jsonl")), input=sum(r["prompt_tokens"] for r in log),
                output=sum(r["completion_tokens"] for r in log), rejected=dict(rejected))


def export(phase):
    names = ("pretest", "transfer")
    for stage in names:
        data = [r for n in ADAPTERS for r in verified(n, phase, stage)]
        if not data:
            print(stage, "No predictions")
            continue
        if phase == "main":
            with (DOC / f"{stage}.csv").open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator="\n")
                writer.writeheader()
                writer.writerows(data)
        print(stage, len(data), "predictions", sum(r["format_error"] for r in data), "format failures")
    if phase == "main":
        counts = {n: inventory(n, phase) for n in ADAPTERS}
        (DOC / "acquisition.json").write_text(json.dumps(counts, indent=1) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("pilot", "format", "main"))
    export(p.parse_args().phase)
