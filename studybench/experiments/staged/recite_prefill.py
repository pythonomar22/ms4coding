"""Diagnostic (development sets, measuring only; 2026-12-05): what would the right recalled facts be worth? A studied
adapter's saved answers are taken again with the thinking of the answer turn begun for it, from the question's
evidence (privileged: no student has it), and the adapter goes on from there to its answer.

usage: python -m studybench.experiments.staged.recite_prefill <codebase> --model tinker://<sampler> --run NAME
           --from RUN [RUN ...] [--arms lead,oracle6,k5-unread6,k5-all6] [--notes notes-dense.jsonl] [--rollouts 3]
           [--concurrency 16]
-> runs/<NAME>-<arm>/ (exam-style trials; grade with ./run.sh grade)

Closed book (the saved `direct` trials):
    lead        the thinking opens with where the deciding code is, as the study material writes it; the adapter
                recites what it recalls about those places and answers
    oracleN     the same, followed by the facts about the deciding lines (study_set.recited, at most N, as the
                closed-book study examples have them with N = 6)
    selfN       the saved answer's own first line (the places the adapter named, right or wrong), followed by the
                facts about those places: what the facts are worth with the adapter's own aim, not the evidence
    nearN       no use of the evidence: the practice questions nearest to the question in words (the notebook's
                BM25 over the questions' own text), where their code is, and the first N of the points their own
                answers were to make (12-10: what a memory of the practice exam, found by likeness, would be worth
                closed book; the points of 5,300-6,800 practice questions have never been study material)
With five calls (the saved `k5` trials, their reads kept):
    k5-unreadN  the answer turn's thinking begins with the facts about deciding lines its reads did not show (at
                most N; a trial whose reads showed everything stands as it was)
    k5-allN     with the facts about all the deciding lines (at most N)
    k5-head     the answer turn begun with the opening of its own saved thinking (HEAD characters, to a paragraph's
                end) and nothing else: the control for the next arm
    k5-unread-headN  the facts about deciding lines its reads did not show (at most N), then that same opening: for an
                adapter that reasons at length, whose thinking a bare recital turns into its short closed-book
                manner (stage 3's lost 9 points that way), this keeps it in the manner it was going to use
    k5-calleesN with the facts about the definitions that the code its reads showed refers to and that no read
                showed (the code graph's references; at most N): no use of the evidence, a rule a student could
                follow from what is on its screen (92% of the deciding files a move misses are such neighbours)
The facts are the notes the adapter studied, or with `--notes` those of another file of the study folder that it
has not studied (study_dense.py's, chosen with `--spread`): what such notes would be worth once learned and
recalled, before training.

Why: at closed book a claim earns 0.24 when the answer recited no studied fact about its lines, 0.36 with one about
some of them and 0.50 about all, on both codebases; but an answer recites five facts, half of them about the deciding
lines, so only 10-22% of the weight has all its lines recalled. That is a correlation (the claims it recalls may be
the easy ones). Here the recall is set by hand: if the right facts raise the score, choosing and reciting them is
worth teaching (closed book, and at k5 for what the reads missed); if they do not, the facts lack what the exam asks.
Cost is the exam's, the thinking given counted as output, since a student would have to write it.
"""
import argparse
import asyncio
import collections
import hashlib
import json
import re

import tinker
from dotenv import load_dotenv
from tinker import types

from ... import notebook
from ...config import DEVSET_DIR, MODEL, ROOT
from ...practice import graph
from ...tools import SCHEMAS
from ...train import render, search_probe, study_exam, study_set

T = render.TOKENIZER
ARM = re.compile(r"(lead|oracle|self|near|k5-unread-head|k5-unread|k5-all|k5-callees|k5-head)(\d*)$")
HEAD = 700  # characters of its own saved thinking an adapter is given back to go on from
PLACE = re.compile(r"(\S+) \(lines (\d+)-(\d+)\)")
budget_of = lambda arm: "k5" if arm.startswith("k5") else "direct"  # noqa: E731


def facts_of(text: str) -> str:
    """The recited facts of a thinking written by study_set.recited (its lines after the lead)."""
    return text.split("\n", 1)[1] if "\n" in text else ""


def callees(name: str, reads: list[tuple[str, int, int]]) -> list[dict]:
    """The definitions (not tests) that definitions on screen refer to and that no read shows, as line ranges, most
    referred to first."""
    G = graph.load(name)
    on = lambda n: any(p == n["path"] and s <= n["end"] and n["start"] <= e for p, s, e in reads)  # noqa: E731
    shown = {k for k, n in G["nodes"].items() if n["kind"] != "file" and on(n)}
    count = collections.Counter(t for s, t, *_ in G["edges"]["refs"] if s in shown and t not in shown
                                and G["nodes"].get(t, {"kind": "file"})["kind"] != "file" and not G["nodes"][t]["test"])
    return [{"path": G["nodes"][t]["path"], "start": G["nodes"][t]["start"], "end": G["nodes"][t]["end"]}
            for t, _ in count.most_common()]


def begun(arm: str, name: str, evidence: list[dict], known: dict, trial: dict, recited=study_set.recited) -> str | None:
    """The thinking given to the adapter (None: nothing to give, the trial stands)."""
    kind, most = ARM.match(arm).group(1), int(ARM.match(arm).group(2) or 6)
    if kind == "self":
        lead = (trial["messages"][-1].get("reasoning_content") or "").split("\n", 1)[0]
        named = [{"path": p, "start": int(a), "end": int(b)} for p, a, b in PLACE.findall(lead)]
        return recited(lead, named, known, most) if named else None
    if budget_of(arm) == "direct":
        lead = study_exam.first_turn(name, evidence, tidy=True)["reasoning_content"]
        return lead if kind == "lead" else recited(lead, evidence, known, most)
    reads = [r for m in trial["messages"] if m["role"] == "assistant" for r in search_probe.requested(m)]
    if kind in ("k5-head", "k5-unread-head"):  # go on from the opening of its own thinking
        own = trial["messages"][-1].get("reasoning_content") or ""
        cut = own[:HEAD].rfind("\n\n")
        head = own[:cut if cut > HEAD // 3 else max(own[:HEAD].rfind(". ") + 1, HEAD // 3)].rstrip()
        if kind == "k5-head":
            return head or None
        shown = search_probe.returned(trial["messages"])
        unread = [e for e in evidence if not search_probe.shown([search_probe.span(e)], shown)[1]]
        facts = facts_of(recited("", unread, known, most))
        return (facts + "\n" + head) if facts and head else None
    if kind == "k5-callees":
        evidence = callees(name, reads)
    if kind == "k5-unread":
        evidence = [e for e in evidence if not search_probe.shown([search_probe.span(e)], reads)[1]]
    return facts_of(recited("", evidence, known, most)) or None


class Near:
    """The practice exam as a memory found by likeness: the questions ranked by BM25 against a question's words."""

    def __init__(self, name: str):
        self.questions = study_set.rows(name, "questions.jsonl")
        self.index = notebook.Notebook([{"path": q["id"], "start": 1, "lines": [q["question"]]} for q in self.questions], [])

    def begun(self, name: str, question: str, most: int) -> str | None:
        """Where the nearest practice questions' code is, and the first `most` of their points."""
        points, spans = [], []
        for i in self.index.rank(question):
            q = self.questions[i]
            fresh = [p for p in q["points"] if p not in points]
            if not fresh:
                continue
            points.extend(fresh)
            spans.extend(e for e in q["evidence"] if e not in spans)
            if len(points) >= most:
                break
        if not points:
            return None
        lead = study_exam.first_turn(name, spans[:8], tidy=True)["reasoning_content"]
        return lead + "".join(f"\n- {p}" for p in points[:most])


def noted(name: str, file: str) -> dict[str, list[dict]]:
    """path -> the facts of a notes file of the study folder (as study_set.studied_facts gives the studied ones)."""
    known: dict[str, list[dict]] = {}
    for unit in study_set.rows(name, file):
        for f in unit["facts"]:
            known.setdefault(unit["path"], []).append({**f, "path": unit["path"]})
    return known


async def main(a) -> None:
    load_dotenv(ROOT / ".env")
    adapter = await tinker.ServiceClient().create_sampling_client(model_path=a.model, base_model=a.base_model)
    known = noted(a.codebase, a.notes) if a.notes else study_set.studied_facts(a.codebase)
    questions = {(q := json.loads(line))["id"]: q for d in ("a", "b") for line in open(DEVSET_DIR / d / f"{a.codebase}.jsonl")}
    gate = asyncio.Semaphore(a.concurrency)
    opening = [T.encode_special("message_model"), render.THINKING]
    near = Near(a.codebase) if any(arm.startswith("near") for arm in a.arms.split(",")) else None

    async def one(path, arm: str) -> None:
        out = ROOT / "runs" / f"{a.run}-{arm}" / "trials" / a.codebase / "nostudy" / budget_of(arm) / path.name
        if out.exists():
            return
        trial = json.loads(path.read_text())
        messages, final = trial["messages"], trial["messages"][-1]
        evidence = [{"path": e["path"], "start": e["start_line"], "end": e["end_line"]}
                    for e in questions[trial["question_id"]]["evidence"]]
        if final.get("tool_calls") or not (trial.get("answer") or "").strip():
            text = None
        elif arm.startswith("near"):
            text = near.begun(a.codebase, questions[trial["question_id"]]["question"], int(ARM.match(arm).group(2) or 20))
        else:
            text = begun(arm, a.codebase, evidence, known, trial, study_set.by_range if a.spread else study_set.recited)
        if text is None:
            new = trial | {"given_tokens": 0}
        else:
            closed = budget_of(arm) == "direct" or sum(m["role"] == "user" for m in messages) > 1
            tools = None if closed else SCHEMAS
            prompt, parser = render.conversation(messages[:-1], tools)
            whole, _ = render.sft(messages, tools)
            given = opening + T.encode_ordinary(text + "\n")
            seed = int.from_bytes(hashlib.sha256(f"{path.name}|{arm}".encode()).digest()[:4], "big") % 2**30
            async with gate:
                res = await adapter.sample(prompt=types.ModelInput.from_ints(prompt + given), num_samples=1,
                                           sampling_params=types.SamplingParams(max_tokens=a.max_tokens, temperature=1.0,
                                                                                stop=render.STOP, seed=seed))
            seq = res.sequences[0]
            message = render.reply(parser, given + list(seq.tokens), turn=trial["model_calls"])
            new = trial | {"harness": f"recite-{arm}", "answer": message["content"] or "", "messages": messages[:-1] + [message],
                           "output_tokens": trial["output_tokens"] - (len(whole) - len(prompt)) + len(given) + len(seq.tokens),
                           "given_tokens": len(given),
                           "calls": [{"finish_reason": "stop" if getattr(seq, "stop_reason", "stop") == "stop" else "length"}]}
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(new))

    arms = a.arms.split(",")
    work = [(p, arm) for arm in arms for run in a.source
            for p in sorted((ROOT / "runs" / run / "trials" / a.codebase / "nostudy" / budget_of(arm)).glob("*.json"))
            if int(p.stem.rsplit("__r", 1)[1]) < a.rollouts]
    await asyncio.gather(*(one(p, arm) for p, arm in work))
    print(f"RECITE-PREFILL-DONE {a.run}: {len(work)} trials over {arms}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("codebase", choices=["commerce", "openbot"])
    p.add_argument("--model", required=True, help="the adapter's sampler checkpoint (tinker://...)")
    p.add_argument("--run", required=True)
    p.add_argument("--from", dest="source", nargs="+", required=True, help="runs whose saved trials are taken again")
    p.add_argument("--arms", default="lead,oracle6,k5-unread6,k5-all6")
    p.add_argument("--notes", default="", help="a notes file of the study folder to take the facts from instead of "
                   "the studied notes (notes-dense.jsonl)")
    p.add_argument("--spread", action="store_true", help="choose the facts range by range in turn (study_set.by_range), as "
                   "dense notes need, not by lines of overlap (study_set.recited)")
    p.add_argument("--rollouts", type=int, default=3)
    p.add_argument("--max-tokens", type=int, default=8_000, help="of the answer turn taken again (an adapter that "
                   "reasons at length needs 30,000: at 8,000 a sixth of stage 3's answers were cut off or empty)")
    p.add_argument("--base-model", default=MODEL, help="the model id the adapter is sampled under")
    p.add_argument("--concurrency", type=int, default=16)
    asyncio.run(main(p.parse_args()))
