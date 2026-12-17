"""Reconcile the paper with private raw records. Offline and read-only.

Run from any directory with Python 3.11+. This is separate from the anonymous
supplement because the correspondence between trial files and items stays local.
Use --filters in the project's training environment to replay the example selectors.
"""
import argparse
import csv
import gzip
import hashlib
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

from export import JUDGE, PAPER, ROOT, SYSTEMS
from tables import SHORT_TRAININGS, TRAININGS

RUNS = ROOT / "runs"
CONFIRM = RUNS / "devset" / "confirm"
MODEL = "thinkingmachines/Inkling-2-Mini"


def require(ok, label):
    if not ok:
        raise ValueError(label)


def rows(path):
    with path.open() as f:
        yield from map(json.loads, f)


def read(path):
    return json.loads(path.read_bytes())


def digest(s):
    return hashlib.sha256(s.encode()).hexdigest()


def anonymous(name):
    with gzip.open(PAPER / "analysis" / name, "rt") as f:
        yield from csv.DictReader(f)


def systems():
    """Determine the intended sampler, guide and commit independently of the trial records."""
    samplers, guides, snapshots = {}, {}, {}
    for repo, first, last in TRAININGS:
        snapshots[repo] = subprocess.check_output(
            ["git", "-C", str(ROOT / "codebases" / repo), "rev-parse", "HEAD"], text=True).strip()
        guide = read(RUNS / "test-base-e90/cheatsheets" / (repo + ".json"))
        require(guide["tool_calls"] == 50 and guide["commit"] == snapshots[repo], "Guide conditions")
        guides[repo] = guide["answer"]
        for label, stage in (("early", "study-f2"), ("recitation", first),
                             ("distill5", SHORT_TRAININGS[repo]), ("adapter", last)):
            folder = RUNS / "train" / stage / repo
            checkpoint = list(rows(folder / "checkpoints.jsonl"))[-1]
            samplers[repo, label] = checkpoint["sampler"]
            if label == "recitation":
                parent = checkpoint["state"]
            if label in ("distill5", "adapter"):
                require(read(folder / "config.json")["from_state"] == parent, "Wrong parent checkpoint")
    return samplers, guides, snapshots


def evaluation_runs():
    for panel, prefix in (("four", "test"), ("released", "orig")):
        for stage, label in (("base", "base"), ("long", "adapter"),
                             ("recipe", "distill5"), ("recite", "recitation"), ("f2", "early")):
            if panel == "released" and stage not in ("base", "long"):
                continue
            for suffix in (("",) if stage in ("recite", "f2") else ("", "-k20")):
                yield panel, RUNS / f"{prefix}-{stage}{suffix}-e90", label, "ordinary", ""
    for arm, (model, search) in SYSTEMS.items():
        for option in (("", "brief", "cap", "text", "predict") if search == "ordinary" else ("",)):
            run = "confirm-" + arm + ("-" + option if option else "")
            yield "controls", CONFIRM / "evaluation/confirm" / run, model, search, option


def measurements():
    samplers, guides, snapshots = systems()
    requests, first_page, data, hashed = {}, {}, {}, Counter()
    expected = {"four": "test", "released": "original", "controls": "confirm"}
    for panel, run, arm, search, option in evaluation_runs():
        for path in (run / "trials").rglob("*.json"):
            rel = path.relative_to(run / "trials")
            t = read(path)
            g = read(run / "grades" / JUDGE / rel)
            repo, prompt, question = t["codebase"], t["messages"], t["question_id"]
            model = "sheet" if t["condition"] == "cheatsheet" else arm
            key = (panel, repo, t["topic"] if panel == "controls" else "", question)
            trial = (key, model, search, option or t["budget"], t["rollout"])
            require(trial not in data and t["exam"] == expected[panel], "Repeated or misfiled trial")
            require(t["commit"] == snapshots[repo] and t["harness"] == 2, "Different checkout or harness")
            require(not t.get("opener") and not t.get("answerer"), "Alternate opening or answering model")
            require(all(t.get(k) is None for k in ("effort", "top_k", "top_p", "temperature")), "Sampling override")
            long = t["budget"] == "k20"
            endpoint = MODEL if long else MODEL + ":peft:65536:free"
            if model not in ("base", "sheet"):
                endpoint += ";" + samplers[repo, model]
            require(t["model"] == endpoint, "Wrong checkpoint or endpoint")
            if long:
                require((t["context"], t["max_output"]) == (1000000, 65536), "Long-context settings")
            else:
                require(t.get("context") in (65536, None), "Short-context settings")
                require(all(c["prompt_tokens"] + c["completion_tokens"] <= 65536 for c in t["calls"]),
                        "Short-context window exceeded")
            if model == "sheet":
                require(guides[repo] in prompt[0]["content"], "Guide mismatch")
            request = digest(prompt[1]["content"])
            require(requests.setdefault(key, request) == request, "Changed request")
            if search != "ordinary":
                page = digest(prompt[3]["content"])
                require(first_page.setdefault((key, search), page) == page, "Different initial search result")
            require(g["judge"] == "codex:gpt-6.1-terra" and all(
                c["score"] in (0, .5, 1) for c in g["claims"]), "Invalid grade")
            if "answer_hash" in g:
                require(g["answer_hash"] == digest(t["answer"]), "Unmatched grade")
                hashed[panel] += 1
            require(t["answer"].strip() or g["score"] == 0, "Credit on empty answer")
            require(t["tool_calls"] <= t["max_tool_calls"], "Tool budget exceeded")
            require(not any(c.get("elided_tool_outputs") for c in t["calls"]), "Evidence elided")
            counts = [sum(c[k] for c in t["calls"]) for k in ("prompt_tokens", "completion_tokens", "cached_tokens")]
            require(counts == [t[k] for k in ("input_tokens", "output_tokens", "cached_tokens")], "Cost mismatch")
            data[trial] = (t["topic"], g["score"], *counts, t["tool_calls"], int(not t["answer"].strip()),
                           int(t["calls"][-1]["finish_reason"] == "length"))
    items = {p: sorted(k for k in requests if k[0] == p) for p in expected}
    topics = {p: sorted({(key[0][1], value[0]) for key, value in data.items() if key[0][0] == p})
              for p in expected}
    for r in anonymous("measurements.csv.gz"):
        p = r["set"]
        item = items[p][int(r["item"])]
        trial = (item, r["model"], r["search"], r["policy"], int(r["trial"]))
        topic, *observed = data.pop(trial)
        require((item[1], topic) == topics[p][int(r["topic"])] == (r["repo"], topic), "Topic mismatch")
        fields = ("score", "input", "output", "cached", "calls", "empty", "capped")
        require(observed == [float(r[f]) for f in fields], "Wrong measurement")
    require(not data and [len(x) for x in items.values()] == [200, 50, 100], "Incomplete panel")
    require(hashed["controls"] == 8700, "Missing answer hashes in control grades")
    print("All main measurements matched. Grades linked by answer hash:", dict(hashed))
    return {item[3]: i for i, item in enumerate(items["controls"])}


def ceilings(items):
    data = {}
    for style, folder in (("standard", "allowance"), ("visible", "allowance-visible")):
        for arm, (model, search) in SYSTEMS.items():
            if model == "sheet":
                continue
            source = CONFIRM / "evaluation/confirm" / ("confirm-" + arm)
            run = CONFIRM / folder / "confirm" / arm
            for path in (run / "trials").rglob("*.json"):
                rel = path.relative_to(run / "trials")
                x, g = read(path), read(run / "grades" / JUDGE / rel)
                t = read(source / "trials" / rel)
                require(x["prefix"] == digest(json.dumps(t["messages"][:-1])) and x["model"] == t["model"],
                        "Changed trajectory or model")
                require(g["answer_hash"] == digest(x["answer"]), "Ceiling grade mismatch")
                prior = sum(c["prompt_tokens"] + 6*c["completion_tokens"] for c in t["calls"][:-1])
                call = x["call"]
                require(prior == x["previous"] and x["prompt"] == call["prompt_tokens"], "Prior cost mismatch")
                require(call["completion_tokens"] <= x["cap"] == (120000-prior-x["prompt"])//6, "Bad ceiling")
                cost = (prior + x["prompt"] + 6*call["completion_tokens"])/6
                key = style, search, model, items[t["question_id"]], t["rollout"]
                require(key not in data, "Repeated ceiling trial")
                data[key] = (g["score"], cost, int(not x["answer"].strip()), int(call["finish_reason"] == "length"))
    require(len(data) == 3600, "Missing ceiling trials")
    for r in anonymous("ceilings.csv.gz"):
        key = r["start"], r["search"], r["model"], int(r["item"]), int(r["trial"])
        actual = data.pop(key)
        require(all(abs(x - float(r[f])) < 1e-6 for x, f in zip(actual, ("score", "cost", "empty", "capped"))),
                "Ceiling export mismatch")
    require(not data, "Incomplete ceiling export")
    print("Matched 3,600 regenerated answers to their original histories, charges and grades.")


def training(filters=False):
    """Check the counts before masking, the grades used for selection and both training budgets."""
    if filters:
        sys.path.insert(0, str(ROOT))
        from studybench.train import study_teach, study_verify
    practice, pairs, dose, targets = Counter(), Counter(), Counter(), Counter()
    for repo, _, long in TRAININGS:
        folder = RUNS / "study" / repo
        for example in rows(folder / "worked.jsonl"):
            require(example["runs"] == (not example["problem"]), "Inconsistent practice check")
            practice["attempts"] += 1
            if example["runs"]:
                practice[example["mutants"]] += 1
        used = {r["id"] for r in rows(folder / "questions.jsonl") if r.get("round", 1) <= 2}
        for name in ("base", "long"):
            verified = {}
            if filters and repo in ("commerce", "openbot"):
                verified = {v["id"]: v for v in rows(folder / f"verified-{name}.jsonl")}
            for example in rows(folder / f"taught-{name}.jsonl"):
                require(example["id"] not in used, "Reused teaching problem")
                used.add(example["id"])
                pairs["openings"] += 1
                if "teacher" not in example:
                    require(not example["kept"], "Missing retained teacher")
                    continue
                pairs["attempts"] += 1
                student, teacher = example["student"], example["teacher"]
                grade, mark = student["mark"], teacher["mark"]
                eligible = teacher["whole"] and mark is not None and mark >= .5 and (grade is None or mark >= grade)
                require(eligible == example["kept"], "Inconsistent teacher selection")
                if not example["kept"]:
                    continue
                pairs["missing" if grade is None else "tie" if mark == grade else "win"] += 1
                pairs["teacher_pass"] += teacher["rungs"]["runs"]
                pairs["student_pass"] += student["rungs"]["runs"]
                messages = example["messages"]
                pairs["early"] += sum(m["role"] == "user" for m in messages) == 1
                pairs["teacher_long"] += len(messages[-1]["content"] or "") > 16000
                pairs["student_long"] += len(student["answer"] or "") > 16000
                if filters:
                    examples = study_teach.examples(example)
                    targets["neither"] += not examples
                    for _, tools, reasoning_only in examples:
                        require(reasoning_only == (tools is None), "Unexpected answer supervision")
                        targets["reasoning" if reasoning_only else "search"] += 1
                        v = verified.get(example["id"])
                        if reasoning_only and v and study_verify.kept(v, example, repo):
                            require(v["repairs"] > 0 and v["copied"], "Expected a repaired and rewritten answer")
                            targets[repo] += 1
        for stage, limit in ((SHORT_TRAININGS[repo], 40000), (long, 60000)):
            run = RUNS / "train" / stage / repo
            require(read(run / "config.json")["max_tokens"] == limit, "Unexpected example length limit")
            for step in rows(run / "metrics.jsonl"):
                dose[limit, "tokens"] += step["tokens"]
                dose[limit, "steps"] += 1
    require(practice == dict(attempts=10888, caught=4384, changed=459, none=2), "Practice counts changed")
    require(pairs == dict(openings=4662, attempts=4584, missing=47, tie=1072, win=2456,
                          teacher_pass=302, student_pass=511, early=227, teacher_long=346, student_long=1),
            "Distillation counts changed")
    require(dose == {(40000, "tokens"): 190341219, (60000, "tokens"): 298240248,
                     (40000, "steps"): 1613, (60000, "steps"): 2612}, "Training totals changed")
    print("Checked 10,888 practice records, 4,584 teacher attempts and both second-stage training runs.")
    if filters:
        require(targets == dict(search=2663, reasoning=1499, neither=574, commerce=72, openbot=62),
                "Reconstructed supervision counts changed")
        print("Reconstructed search and reasoning examples and the 134 repaired final-answer targets.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--filters", action="store_true", help="Replay filtering with the project's train dependencies")
    training(parser.parse_args().filters)
    ceilings(measurements())
