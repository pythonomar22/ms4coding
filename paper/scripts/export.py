"""Export numeric outcomes only, preserving the ordering of the original paired analyses."""
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path

from tables import SHORT_TRAININGS, TRAININGS

PAPER = Path(__file__).resolve().parents[1]
ROOT = PAPER.parent
CONTROL = ROOT / "docs" / "confirmation"
JUDGE = "codex_gpt-6.1-terra"
KEY = ("set", "repo", "item", "topic", "trial", "model", "search", "policy")
FIELDS = KEY + ("score", "input", "output", "cached", "calls", "empty", "capped", "shown", "names",
                "recalled", "eligible", "ran", "repeat", "initial", "prior_overlap", "blind")
SYSTEMS = {"base": ("base", "ordinary"), "sheet": ("sheet", "ordinary"),
           "long": ("adapter", "ordinary"), "base-code": ("base", "source"),
           "code": ("adapter", "source"), "base-book": ("base", "expanded"),
           "book": ("adapter", "expanded")}


def saved(run):
    """For runs without a CSV, read the same numeric fields as studybench.report."""
    directory = ROOT / "runs" / run
    grades = directory / "grades" / JUDGE
    archive = grades / "trials.csv"
    if archive.exists():
        with archive.open() as f:
            yield from csv.DictReader(f)
        return
    for f in sorted((directory / "trials").rglob("*.json")):
        item = json.loads(f.read_text())
        grade = json.loads((grades / f.relative_to(directory / "trials")).read_text())
        yield {k: item[k] for k in ("codebase", "condition", "budget", "question_id", "topic",
                                    "rollout", "input_tokens", "output_tokens", "cached_tokens", "tool_calls")} | {
            "score": grade["score"], "answer_chars": len(item["answer"]),
            "truncated": item["calls"][-1]["finish_reason"] == "length"}


def rows():
    for name, prefix in [("four", "test"), ("released", "orig")]:
        checkpoints = {"base": "base", "long": "adapter"}
        if name == "four":
            checkpoints.update(f2="early", recite="recitation", recipe="distill5")
        for weights, label in checkpoints.items():
            for suffix in (("",) if label in ("early", "recitation") else ("", "-k20")):
                for r in saved(f"{prefix}-{weights}{suffix}-e90"):
                    model = "sheet" if r["condition"] == "cheatsheet" else label
                    yield dict(set=name, repo=r["codebase"], item=r["question_id"], topic=r["topic"],
                               trial=r["rollout"], model=model, search="ordinary", policy=r["budget"],
                               score=r["score"], input=r["input_tokens"], output=r["output_tokens"],
                               cached=r["cached_tokens"], calls=r["tool_calls"],
                               empty=int(int(r["answer_chars"]) == 0), capped=int(str(r["truncated"]) == "True"))
    panel = json.loads((CONTROL / "panel.json").read_text())
    with (CONTROL / "measurements.csv").open() as f:
        for r in csv.DictReader(f):
            model, search = SYSTEMS[r["arm"]]
            fraction = panel[r["repo"]]["selected"][r["question"]]["prior_lines"]
            row = dict(set="controls", repo=r["repo"], item=r["question"], topic=r["topic"],
                       trial=r["trial"], model=model, search=search, policy=r["budget"],
                       score=r["score"], input=r["prompt"], output=r["output"], cached=r["cached"],
                       calls=r["tools"], empty=r["empty"], capped=r["capped"], shown=r["shown"],
                       names=r["names"], recalled=r["recalled"], repeat=r["repeated"],
                       initial=r["initial"], prior_overlap=fraction, blind=r["guess"])
            if r["execution"] != "unmeasured":
                row["eligible"] = int(r["execution"] in ("ran", "execution failed", "timeout"))
                row["ran"] = int(r["execution"] == "ran")
            yield row


def ceiling_rows(items, topics):
    for start, suffix in [("standard", ""), ("visible", "-visible")]:
        with (CONTROL / f"allowance{suffix}.csv").open() as f:
            for r in csv.DictReader(f):
                model, search = SYSTEMS[r["arm"]]
                yield dict(repo=r["repo"], item=items[(r["repo"], r["topic"], r["question"])],
                           topic=topics[r["repo"], r["topic"]], trial=r["trial"], model=model, search=search,
                           start=start, **{k: r[k] for k in ("score", "cost", "empty", "capped")})


def claims(items):
    """Match the control questions' rubric evidence against actual output lines."""
    import sys
    sys.path.insert(0, str(ROOT))
    from studybench.experiments.publication.claims import visible
    from studybench.experiments.publication.retrieval import hit

    run = ROOT / "runs/devset/confirm/evaluation/confirm"
    by_id = {}
    for repo in ("commerce", "openbot"):
        with (ROOT / f"devsets/confirm/{repo}.jsonl").open() as stream:
            for line in stream:
                q = json.loads(line)
                by_id[q["id"]] = q
    with (CONTROL / "measurements.csv").open() as f:
        for rec in csv.DictReader(f):
            arm, repo, budget = rec["arm"], rec["repo"], rec["budget"]
            if arm == "sheet" or budget not in ("k5", "k20"):
                continue
            model, search = SYSTEMS[arm]
            folder = run / ("confirm-" + arm)
            question, trial = rec["question"], int(rec["trial"])
            q = by_id[question]
            item = items[repo, q["topic"], question]
            rel = Path(repo) / "nostudy" / budget / f"{question}__r{trial}.json"
            record = json.loads((folder / "trials" / rel).read_text())
            grade = json.loads((folder / "grades" / JUDGE / rel).read_text())
            if (record["messages"][1]["content"] != q["question"] or record["rollout"] != trial
                    or record["calls"][-1].get("elided_tool_outputs") or record["exam"] != "confirm"
                    or grade["answer_hash"] != hashlib.sha256(record["answer"].encode()).hexdigest()):
                raise ValueError(f"Unexpected trial, elided history or unmatched grade for item {item}")
            seen = {}
            initial = 0.
            for i, (seen, _) in enumerate(visible(record["messages"])):
                if i == 0:
                    initial = 100*sum(hit(e, seen) for e in q["evidence"])/len(q["evidence"])
            if round(initial, 5) != float(rec["initial"]):
                raise ValueError("Mismatch with archived first-call coverage")
            spans = {e["span_id"]: e for e in q["evidence"]}
            full = {k for k, e in spans.items() if all(i in seen.get(e["path"], ())
                    for i in range(e["start_line"], e["end_line"]+1))}
            half = {k for k, e in spans.items() if hit(e, seen)}
            if round(100*len(half)/len(spans), 5) != float(rec["shown"]):
                raise ValueError("Mismatch with archived span coverage")
            values = {r["claim_id"]: float(r["score"]) for r in grade["claims"]}
            if record["answer"].strip() and values.keys() != {c["claim_id"] for c in q["rubric"]}:
                raise ValueError("Claim mismatch")
            earned = lost = partial = 0
            for k, c in enumerate(q["rubric"]):
                ids = set(c["span_ids"])
                if not ids or not ids <= spans.keys():
                    raise ValueError("Claim has no valid evidence")
                mark = values.get(c["claim_id"], 0.)
                earned += c["weight"]*mark
                if ids <= full:
                    lost += c["weight"]*(1-mark)
                    partial += c["weight"]*.5*(mark == .5)
                yield dict(repo=repo, item=item, claim=k, model=model, search=search, policy=budget,
                           trial=trial, weight=c["weight"], grade=mark,
                           complete=int(ids <= full), covered=int(ids <= half))
            for v, name in ((earned, "score"), (lost, "lost_complete"), (partial, "lost_partial")):
                if v != float(rec[name]):
                    raise ValueError("Mismatch with archived " + name)


def write(name, data, fields):
    csv_text = io.StringIO()
    out = csv.DictWriter(csv_text, fields, lineterminator="\n")
    out.writeheader()
    out.writerows(sorted(data, key=lambda r: tuple(str(r.get(k, "")) for k in fields[:8])))
    dest = PAPER / "analysis" / name
    dest.write_bytes(gzip.compress(csv_text.getvalue().encode(), mtime=0))
    print(f"Exported {len(data):,} numerical records to {dest.name}.")


def development():
    """Earlier, selected five-call scores. Store one mean per question and condition."""
    with (CONTROL / "historical.csv").open() as stream:
        data = sorted(csv.DictReader(stream), key=lambda r: (
            r["split"], r["repo"], r["topic"], r["question"]))
    fields = {"base": "base", "adapter": "long", "sheet": "sheet",
              "base_source": "base_code", "adapter_source": "long_code",
              "base_expanded": "base_book", "adapter_expanded": "long_book"}
    records = []
    for i, row in enumerate(data):
        item = dict(item=i, repo=row["repo"], split={"dev": "A", "dev-b": "B"}[row["split"]])
        item.update({k: float(row[f"{v}/k5"]) for k,v in fields.items()})
        records.append(item)
    if len({(r["repo"], r["question"]) for r in data}) != len(data) or len(records) != 162:
        raise ValueError("Incomplete or duplicated development panel")
    write("development.csv.gz", records, tuple(records[0]))
    self_assessment({(r["split"], r["question"]): i for i, r in enumerate(data) if r["repo"] == "commerce"})
    diagnostics(data)
    development_stages(data)
    quotations(data)


def quotations(panel):
    """Three ways to train the Commerce agent. All search conditions here use the expanded index."""
    items = {r["question"]: i for i, r in enumerate(panel) if r["repo"] == "commerce"}
    order = {q: j for j, q in enumerate(sorted(items))}
    requests, records = {}, []
    versions = [
        ("two", "study-recite2-long", ("long", "nbf-long", "nbf-long-k20")),
        ("before", "study-recite2-code-long", ("codelong", "codelong", "codelong-k20")),
        ("after", "study-recite2-long-code", ("longcode", "longcode")),
    ]
    for label, name, runs in versions:
        log = ROOT / "runs/train" / name / "commerce/checkpoints.jsonl"
        endpoint = json.loads(log.read_text().splitlines()[-1])["sampler"]
        for prefix, split in (("dev", "dev"), ("devb", "dev-b")):
            for p, limit, run in zip(("direct", "k5", "k20"), (0, 5, 20), runs):
                directory = ROOT / "runs" / f"{prefix}-{run}-e90"
                for path in (directory / "trials/commerce/nostudy" / p).glob("*.json"):
                    t = json.loads(path.read_bytes())
                    grade = json.loads((directory / "grades" / JUDGE / path.relative_to(
                        directory / "trials")).read_bytes())
                    q = t["question_id"]
                    i = items[q]
                    if (panel[i]["split"] != split or t["exam"] != split or t["codebase"] != "commerce"
                            or not t["model"].endswith(";" + endpoint) or t["harness"] != 2
                            or t["budget"] != p or t["max_tool_calls"] != limit or t["effort"] is not None
                            or t.get("opener") or t.get("answerer") or t.get("notebook_scripted")
                            or (limit and (t.get("notebook") != "notes+questions" or t.get("notebook_first") != 1))
                            or requests.setdefault(i, t["messages"][1]["content"]) != t["messages"][1]["content"]
                            or grade["judge"] != "codex:gpt-6.1-terra"):
                        raise ValueError(f"Unexpected quotation configuration in {directory.name} ({p})")
                    records.append(dict(item=i, position=order[q], model=label, policy=p, trial=t["rollout"],
                                        score=grade["score"], input=t["input_tokens"], output=t["output_tokens"]))
    if len(records) != 1992 or len(requests) != 83:
        raise ValueError("Incomplete quotation comparison")
    write("quotations.csv.gz", records, tuple(records[0]))


def stage_runs(repo, long):
    """Locations and expected model identifiers of the early development comparisons."""
    short = SHORT_TRAININGS[repo]
    trains = {"distill5": short, "adapter": long, "full": long.replace("-long", "-whole")}
    endpoints = {}
    for arm, training in trains.items():
        log = ROOT / "runs/train" / training / repo / "checkpoints.jsonl"
        endpoints[arm] = json.loads(log.read_text().splitlines()[-1])["sampler"]
    for arm, name in (("base", "base"), ("sheet", "base"), ("distill5", "recipe"),
                      ("adapter", "long"), ("full", "whole")):
        for split in ("dev", "dev-b"):
            for policy, limit in (("direct", 0), ("k5", 5), ("k20", 20)):
                run = f"{split.replace('-', '')}-{name}" + ("-k20" if limit == 20 else "")
                model = "thinkingmachines/Inkling-2-Mini"
                if limit < 20:
                    if arm == "distill5":  # Paid endpoint with the shorter client window, December 6–7.
                        run = f"{split}-{short.removeprefix('study-')}"
                    else:
                        model += ":peft:65536:free"
                if arm in endpoints:
                    model += ";" + endpoints[arm]
                yield ROOT / "runs" / f"{run}-e90", arm, split, policy, limit, model


def development_stages(panel):
    """Retain only numerical outcomes, final-turn lengths and the largest single request."""
    known = {(r["repo"], r["question"]): i for i, r in enumerate(panel)}
    order = {k: j for j, k in enumerate(sorted(known))}
    requests, records = {}, []
    for repo, _, long in TRAININGS[:2]:
        guide = json.loads((ROOT / "runs/test-base-e90/cheatsheets" / f"{repo}.json").read_bytes())
        for folder, arm, split, policy, limit, model in stage_runs(repo, long):
            condition = "cheatsheet" if arm == "sheet" else "nostudy"
            for path in (folder / "trials" / repo / condition / policy).glob("*.json"):
                t = json.loads(path.read_bytes())
                rel = path.relative_to(folder / "trials")
                grade = json.loads((folder / "grades" / JUDGE / rel).read_bytes())
                key = repo, t["question_id"]
                i = known[key]
                msg, final = t["messages"], t["messages"][-1]
                if (panel[i]["split"] != split or t["exam"] != split or t["codebase"] != repo
                        or t["commit"] != guide["commit"] or t["model"] != model or t["harness"] != 2
                        or t["budget"] != policy or t["max_tool_calls"] != limit or t["effort"] is not None
                        or t["condition"] != condition or t.get("opener") or t.get("answerer")
                        or (arm == "sheet" and guide["answer"] not in msg[0]["content"])
                        or requests.setdefault(i, msg[1]["content"]) != msg[1]["content"]
                        or final["role"] != "assistant" or final["content"] != t["answer"]
                        or grade["judge"] != "codex:gpt-6.1-terra"):
                    raise ValueError(f"Unexpected development setting in {folder.name} ({repo}, {policy})")
                records.append(dict(item=i, position=order[key], model=arm, policy=policy, trial=t["rollout"],
                                    score=grade["score"], input=t["input_tokens"], output=t["output_tokens"],
                                    calls=t["tool_calls"], reasoning_chars=len(final["reasoning_content"] or ""),
                                    answer_chars=len(t["answer"]), capped=int(t["calls"][-1]["finish_reason"] == "length"),
                                    max_turn=max(c["prompt_tokens"]+c["completion_tokens"] for c in t["calls"])))
    if len(records) != 7290 or len(requests) != 162:
        raise ValueError("Incomplete development stages")
    write("stages.csv.gz", records, tuple(records[0]))


def guide_trials(panel, known, order, base):
    """Verify three separate guide pairs and the original guide used in evaluation."""
    guides, requests = {}, {}
    for draw, suffix in (("first", ""), ("second", "2"), ("third", "3")):
        for split in ("dev", "devb"):
            folder = ROOT / "runs" / f"{split}-base{suffix}-e90"
            for repo in ("commerce", "openbot"):
                guide = json.loads((folder / "cheatsheets" / f"{repo}.json").read_bytes())
                text = guide["answer"]
                if (not text or guide["tool_calls"] != 50 or guides.setdefault((draw, repo), text) != text):
                    raise ValueError("Mismatch between guides on the two development splits")
                if draw == "first":
                    ref = ROOT / "runs/test-base-e90/cheatsheets" / f"{repo}.json"
                    if json.loads(ref.read_bytes())["answer"] != text:
                        raise ValueError("Different evaluation guide")
                for policy, limit in (("direct", 0), ("k5", 5)):
                    for path in (folder / "trials" / repo / "cheatsheet" / policy).glob("*.json"):
                        t = json.loads(path.read_bytes())
                        grade = json.loads((folder / "grades" / JUDGE / path.relative_to(folder / "trials")).read_bytes())
                        key = repo, t["question_id"]
                        item = known[key]
                        request = t["messages"][1]["content"]
                        if (t["commit"] != guide["commit"] or t["codebase"] != repo or t["model"] != base
                                or t["exam"] != panel[item]["split"] or t["harness"] != 2 or t["effort"] is not None
                                or t["condition"] != "cheatsheet" or t["budget"] != policy
                                or t["max_tool_calls"] != limit or text not in t["messages"][0]["content"]
                                or requests.setdefault(item, request) != request or grade["judge"] != "codex:gpt-6.1-terra"):
                            raise ValueError("Unexpected guide trial")
                        yield dict(experiment="guide_" + policy, item=item, position=order[key], arm=draw,
                                   trial=t["rollout"], score=grade["score"], input=t["input_tokens"],
                                   output=t["output_tokens"], calls=t["tool_calls"])
    if len(set(guides.values())) != 6 or len(requests) != 162:
        raise ValueError("Missing guide or request")


def diagnostics(panel):
    """Check what was held fixed in the search and final-turn diagnostics before anonymizing."""
    known = {(r["repo"], r["question"]): i for i, r in enumerate(panel)}
    # Historical resampling used the question ID order within each repository.
    order = {k: j for j, k in enumerate(sorted(known))}
    prompts, reasoning, records = {}, {}, []
    runs = []
    for index, label in (("nbcode", "code"), ("nbnotes", "notes"), ("nbq", "questions"),
                         ("nbf", "notes+questions")):
        runs.extend((f"{split}-{index}-base-e90", "search", label) for split in ("dev", "devb"))
    runs.extend((f"swap-recite2-{arm}", "reader", arm) for arm in ("own", "content", "base"))
    base = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
    checkpoint = ROOT / "runs/train/study-recite2/commerce/checkpoints.jsonl"
    recitation = json.loads(checkpoint.read_text().splitlines()[0])["sampler"]
    for run, experiment, arm in runs:
        folder = ROOT / "runs" / run
        for f in (folder / "trials").glob("*/nostudy/k5/*.json"):
            t = json.loads(f.read_bytes())
            grade = json.loads((folder / "grades" / JUDGE / f.relative_to(folder / "trials")).read_bytes())
            q = t["codebase"], t["question_id"]
            i = known[q]
            key = experiment, i, t["rollout"]
            messages = t["messages"]
            if (grade["judge"] != "codex:gpt-6.1-terra" or t["exam"] != panel[i]["split"]
                    or t["effort"] is not None or f.name != f"{q[1]}__r{t['rollout']}.json"):
                raise ValueError(f"Inconsistent development trial in {run}")
            if experiment == "search":
                if (t["notebook"] != arm or t["notebook_first"] != 1 or t["max_tool_calls"] != 5
                        or t["harness"] != 2 or t["model"] != base or t.get("opener") or t.get("answerer")):
                    raise ValueError(f"Unexpected base-model search settings in {run}")
                call, = messages[2]["tool_calls"]
                if call["function"]["name"] != "search_notebook":
                    raise ValueError("Expected an automatic search")
                prefix = [*messages[:2], call["function"]]
            else:
                if (q[0] != "commerce" or t["harness"] != "swap-"+arm or t["max_tool_calls"] != t["tool_calls"]
                        or t["model"] != (recitation if arm == "own" else base)):
                    raise ValueError(f"Unexpected reader settings in {run}")
                prefix = messages[:-1]
                if arm in ("content", "own"):
                    text = messages[-1].get("reasoning_content")
                    if reasoning.setdefault(key, text) != text:
                        raise ValueError("Visible rewrite changed the reasoning")
            digest = hashlib.sha256(json.dumps(prefix, sort_keys=True).encode()).digest()
            if prompts.setdefault(key, digest) != digest:
                raise ValueError(f"Unmatched opening in {run}")
            records.append(dict(experiment=experiment, item=i, position=order[q], arm=arm, trial=t["rollout"],
                                score=grade["score"], input=t["input_tokens"], output=t["output_tokens"],
                                calls=t["tool_calls"]))
    if len(records) != 2691 or len(prompts) != 735 or len(reasoning) != 249:
        raise ValueError("Incomplete diagnostic comparisons")
    records.extend(guide_trials(panel, known, order, base))
    if len(records) != 5607:
        raise ValueError("Incomplete guide trials")
    write("diagnostics.csv.gz", records, tuple(records[0]))


def self_assessment(items):
    """Preserve the pilot resampling order as well as the link to the development panel."""
    models = {"recite2": "recitation", "recite2-rl40": "checks", "recite2-rlx": "weighted",
              "recite2-taught7": "distilled", "recite2-taught7-best": "ranked"}
    records = []
    for run, split in (("dev", "A"), ("dev-b", "B")):
        order = {q: j for j, q in enumerate(sorted(q for s, q in items if s == run))}
        for variant, model in models.items():
            for r in saved(f"{run}-{variant}-e90"):
                if r["codebase"] != "commerce" or r["condition"] != "nostudy":
                    raise ValueError("Unexpected pilot condition")
                q = r["question_id"]
                records.append(dict(item=items[run, q], split=split, position=order[q],
                                    model=model, policy=r["budget"], trial=int(r["rollout"]),
                                    score=float(r["score"]), input=int(r["input_tokens"]),
                                    output=int(r["output_tokens"])))
    write("self_assessment.csv.gz", records, tuple(records[0]))


def learning_curves():
    """Export only ordinal step, processed token count and mean loss."""
    records = []
    for repo, first, second in TRAININGS:
        for stage, run in enumerate((first, second), start=1):
            with (ROOT / "runs" / "train" / run / repo / "metrics.jsonl").open() as stream:
                for step, item in enumerate(map(json.loads, stream), start=1):
                    if step != item["step"]:
                        raise ValueError(f"Training step mismatch at {repo}/{stage}/{step}")
                    records.append(dict(repo=repo, stage=stage, step=step,
                                        tokens=item["tokens"], loss=item["loss"]))
    write("loss.csv.gz", records, ("repo", "stage", "step", "tokens", "loss"))


def main():
    data = list(rows())
    # Rank the original keys, so the resampling order is reproducible without any question text.
    for name in ("four", "released", "controls"):
        sub = [r for r in data if r["set"] == name]
        order = (lambda r: (r["repo"], r["topic"], r["item"])) if name == "controls" else (
            lambda r: (r["repo"], r["item"]))
        items = {q: i for i, q in enumerate(sorted({order(r) for r in sub}))}
        topics = {q: i for i, q in enumerate(sorted({(r["repo"], r["topic"]) for r in sub}))}
        for r in sub:
            r["item"] = items[order(r)]
            r["topic"] = topics[r["repo"], r["topic"]]
        if name == "controls":
            if items[("commerce", "first_lookup_precedence", "commerce_dev_baef5efeb159")] != 26:
                raise ValueError("Recheck the anonymous ID of the example question")
            matched = list(claims(items))
            write("claims.csv.gz", matched, tuple(matched[0]))
            ceiling = list(ceiling_rows(items, topics))
            write("ceilings.csv.gz", ceiling, tuple(ceiling[0]))
    write("measurements.csv.gz", data, FIELDS)
    development()
    learning_curves()


if __name__ == "__main__":
    main()
