"""Count reasoning and visible tokens in the default closed-book runs.

This independent check needs the private records and the published tokenizer.
It reads local files only. Only counts and anonymous trial keys are exported.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import statistics

from tokenizers import Tokenizer

from check_records import evaluation_runs
from export import PAPER

REVISION = "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9"
SHA256 = "7f332727f9a3f093dd452a39cc978e6757627e5dad1b0673aa4e75174f236dd6"


def records():
    for panel, run, arm, search, option in evaluation_runs():
        if (arm not in ("base", "adapter", "sheet") or search != "ordinary" or option or "k20" in run.name):
            continue
        for path in sorted((run / "trials").glob("*/*/direct/*.json")):
            yield panel, arm, path


def count(tokenizer, entry):
    panel, arm, path = entry
    t = json.loads(path.read_bytes())
    assert t["budget"] == "direct" and not t["tool_calls"] and len(t["calls"]) == 1
    last = t["messages"][-1]
    assert last["role"] == "assistant" and (last.get("content") or "").strip() == t["answer"].strip()
    text = [last.get("reasoning_content") or "", last.get("content") or ""]
    reasoning, visible = [len(tokenizer.encode(x, add_special_tokens=False).ids) for x in text]
    model = "sheet" if t["condition"] == "cheatsheet" else arm
    key = (t["codebase"], t["topic"] if panel == "controls" else "", t["question_id"])
    return panel, key, model, t["rollout"], reasoning, visible, t["output_tokens"]


def run(filename, output):
    if hashlib.sha256(filename.read_bytes()).hexdigest() != SHA256:
        raise ValueError("Expected the Inkling 2 Mini tokenizer at revision " + REVISION)
    tokenizer = Tokenizer.from_file(str(filename))
    tokenizer.no_truncation()
    tokenizer.no_padding()
    with ThreadPoolExecutor(max_workers=5) as pool:
        raw = sorted(pool.map(lambda entry: count(tokenizer, entry), records()))
    keys = {name: sorted({k for p, k, *_ in raw if p == name}) for name in ("released", "four", "controls")}
    data = [(p, keys[p].index(k), m, trial, r, v, o) for p, k, m, trial, r, v, o in raw]
    with gzip.open(PAPER / "analysis/measurements.csv.gz", "rt") as f:
        original = {(t["set"], int(t["item"]), t["model"], int(t["trial"])): int(t["output"])
                    for t in csv.DictReader(f) if t["policy"] == "direct"
                    and t["model"] in ("base", "sheet", "adapter") and t["search"] == "ordinary"}
    assert len(data) == len(original) == 3150
    assert {(p, k, m, trial): o for p, k, m, trial, r, v, o in data} == original
    table = io.StringIO()
    writer = csv.writer(table, lineterminator="\n")
    writer.writerow(["set", "item", "model", "trial", "reasoning", "visible"])
    writer.writerows(row[:-1] for row in data)
    output.write_bytes(gzip.compress(table.getvalue().encode(), mtime=0))
    error = [abs(o-r-v) for _, _, _, _, r, v, o in data]
    print(f"{len(data):,} matched responses. Absolute token difference from logs "
          f"(mean, median, max): {statistics.mean(error):.2f}, {statistics.median(error):g}, {max(error)}.")


if __name__ == "__main__":
    home = Path(os.environ.get("HF_HOME", Path.home()/".cache/huggingface"))
    cache = Path(os.environ.get("HF_HUB_CACHE", home/"hub"))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer", type=Path, default=cache /
                        "models--thinkingmachines--Inkling-2-Mini/snapshots" / REVISION / "tokenizer.json")
    parser.add_argument("--output", type=Path, default=PAPER/"analysis/lengths.csv.gz")
    args = parser.parse_args()
    run(args.tokenizer, args.output)
