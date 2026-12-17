"""Match lesson sites, verify authorship, render recall-only targets and sample identical parent replay."""
from collections import defaultdict

from ...config import MODEL, RUNS_DIR
from ...practice import model
from ...practice.contracts import canon
from ...train import sft, study_set
from ...train.study_work import primary
from ..confirm.freeze import sha
from .lessons import ARMS, REVIEW, SCHEMA, decisions, review, saved, signature
from .source import ADAPTERS, DOC, OUT, order, partition, rows
from .validate import checked


def match(name):
    records = saved(name)
    calls = defaultdict(dict)
    for c in rows(OUT / name / "lesson-calls.jsonl"):
        slot = c["key"], c["attempt"]
        if c["model"] != MODEL or c["effort"] != .99 or c["role"] in calls[slot]:
            raise ValueError("Wrong author or duplicate call")
        calls[slot][c["role"]] = c
    used, sites = set(), []
    for site in decisions(name):
        ready = {}
        for arm, task in site.items():
            used.add(task.key)
            r = records[task.key]
            if r["prompt"] != signature(task) or task.row["partition"] != "study":
                raise ValueError("Wrong exercise or task")
            if r["draft"] is None:
                continue
            turn = calls[task.key, r["attempt"]]
            draft, _, errors = model.parse(turn["writer"]["content"], SCHEMA)
            if errors or draft != r["draft"]:
                raise ValueError("Changed lesson")
            task.validate(draft)
            assessment, _, errors = model.parse(turn["reader"]["content"], REVIEW)
            expected = [{"role": "user", "content": review(task, draft)}]
            if (errors or assessment["verdict"].strip().lower() != "pass"
                    or turn["reader"]["prompt"] != order(canon(expected))):
                raise ValueError("Unverified exercise")
            ready[arm] = (task, draft)
        if set(ready) == set(ARMS):
            sites.append(ready)
    if not sites or used != set(records):
        raise ValueError("Missing or extra lessons")
    return sites


def views(task, draft):
    """Ask jointly, singly and in reverse. Never expose a reserved input or a source quote in a prompt."""
    draft_text = f"{task.row['path']} lines {draft['start']}-{draft['end']}\n{task.quote(draft)}\n{draft['rule']}"
    cases = task.cases()
    reasons = draft["first"], draft["second"]
    for i, indices in enumerate(((0, 1), (0,), (1,), (1, 0))):
        inputs = [dict(value=cases[j]["value"]) for j in indices]
        lead = draft["setup"] if i < 3 else "I need to predict the behavior of this program."
        question = (f"{lead}\n\n{task.row['program']}\n\n"
                    f"Call solve independently in fresh state for each argument in this list.\n{canon(inputs)}\n"
                    "What does each call return and which rule explains the result? Show a small offline example.")
        observations = [f"{canon(cases[j])}  {reasons[j]}" for j in indices]
        recall = "\n".join([draft_text, *observations])
        yield study_set.Example(f"{task.key}/view{i}", "contrast",
                                study_set.conversation(task.name, question, recall, "."),
                                task.row["path"], "", thinking_only=True)


def group(e):
    if e.kind == "exam-taught":
        budget = e.id.split(":taught:")[1].split(":")[0]
        return ("reason" if e.thinking_only else "act") + budget
    if e.kind in ("exam-closed", "exam-search", "note-situation"):
        return e.kind


async def replay(name, count, cfg):
    """Rebuild the parent examples, selecting by metadata before tokenization."""
    if (cfg.taught != "base,long" or cfg.rounds != 2 or cfg.sources != "notes,exam"
            or not cfg.worked or not cfg.wide_answers or not cfg.tidy or cfg.recite != 6
            or not cfg.taught_moves or cfg.dose != "exam-taught=1"):
        raise ValueError("Unexpected parent recipe")
    candidates = await study_set.examples(name, ("notes", "exam"), wide_answers=True,
                                          recite=6, rounds=2, worked=True, tidy=True, taught=cfg.taught)
    excluded = {r["id"] for r in checked(name, "main")}
    # The parent builds only rounds 1 and 2 of recitation. Its round-3 teacher examples therefore
    # carry no path metadata. Recover the same primary-file definition used for our pretest.
    paths = {q["id"]: primary(q["evidence"])[0]["path"]
             for q in rows(RUNS_DIR / "study" / name / "questions.jsonl") if q.get("evidence")}
    bins = defaultdict(list)
    for e in candidates:
        k = group(e)
        if not k or e.kind not in cfg.kinds.split(",") or e.held_out:
            continue
        path = e.path
        if e.kind.startswith("exam-"):
            key = e.id.split(":taught:")[0] if e.kind == "exam-taught" else e.id.rsplit(":", 2 if k == "exam-closed" else 1)[0]
            if key in excluded:
                continue
            path = paths[key]
        if path and partition(path) == "study":
            bins[k].append(e)
    quotas = {k: count for k in ("exam-closed", "exam-search", "note-situation")}
    for i in range(count):
        for j, k in enumerate(("act", "reason")):
            label = k + ("5" if (i + j) % 2 == 0 else "20")
            quotas[label] = quotas.get(label, 0) + 1
    picked = []
    for k, target in quotas.items():
        used = 0
        for e in sorted(bins[k], key=lambda x: order("replay/" + x.id)):
            d = sft.datum(e, cfg.effort, cfg.max_tokens)
            if d is not None:
                picked.append(d)
                used += 1
            if used == target:
                break
        if used != target:
            raise ValueError(f"Too few eligible {k} examples, got {used} of {target}")
    return picked, quotas


async def build(name, arm, cfg):
    sites = match(name)
    old, quotas = await replay(name, len(sites), cfg)
    fresh = [sft.datum(e, cfg.effort, cfg.max_tokens) for site in sites for e in views(*site[arm])]
    if any(d is None or not sft.trained(d) for d in fresh):
        raise ValueError("Unexpected loss mask or lesson length")
    repeated = fresh * 2
    src = RUNS_DIR / "train" / ADAPTERS[name] / name
    root = OUT / name
    checks = [src / "config.json", src / "checkpoints.jsonl", root / "lessons.jsonl",
              root / "lesson-calls.jsonl", DOC / "continuation.md", DOC / "pretest.csv", DOC / "results.json"]
    return repeated + old, dict(
        decisions=len(sites), files=len({d[arm][0].row["path"] for d in sites}),
        shared=sum(d["selected"][0].key == d["ordinary"][0].key for d in sites),
        examples_by_kind={"contrast": len(repeated), **quotas}, replay_digest=sft.digest(old),
        replay_targets=round(sum(map(sft.trained, old))), lesson_targets=round(sum(map(sft.trained, repeated))),
        sha256={p.name: sha(p) for p in checks})
