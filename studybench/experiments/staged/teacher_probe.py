"""Before any on-policy distillation (2026-12-04): is the studied adapter, shown the lines that decide a practice
question, a better answerer than itself without them in the form it already writes, and where, token by token,
does it then disagree with its own unprivileged answer?

usage: python -m studybench.experiments.staged.teacher_probe <codebase> --model tinker://<sampler> [--label NAME]
           [--round 4] [--questions 48] [--budgets 0,5] [--topk 20] [--concurrency 24]
-> runs/validate/probes/teacher-<label>-<codebase>.jsonl (one row a question and budget), then a summary

The student is the adapter as the exam sits it (closed book, or under a tool budget with its own reads). The teacher
is the same adapter with the question's deciding lines appended to the system prompt (episode.opening's
`system_extra`): the same model with privileged context, the only kind of teacher machine studying allows. Two
things are measured on practice questions the adapter never studied:

1. The teacher answering by itself: its mark (the stage-2 marker, exam_rl.marked) and what the sandbox says of its
   program (reward.checks), beside the student's. If the privileged lines do not make this adapter better in this
   form, there is nothing to distil.
2. The teacher reading the student's own answer: at every token the student sampled, the teacher's top-k next
   tokens and the student's probability of each. The forward KL over those k (teacher to student) is the size of
   the label a distillation step would give at that token; the row keeps the tokens where it is largest, decoded
   with the text before them, so a reader can see whether the labels are facts of the code or habits of style.
3. Which of those labels are about this question's code. A second teacher is shown another question's deciding
   lines (the placebo): a token the true teacher prefers because a block of code is in view at all, or because it
   words a sentence differently, the placebo prefers too. A correction is a token where the teacher's first choice
   is not the student's, is likely to the teacher (p > LIKELY), unlikely to the student (GAP nats less) and, to
   count as `specific`, unlikely to the placebo by the same margin (the gate of hybrid-policy self-editing, 2026,
   plus a contrast after CREDIT, 2026). Every correction is written out for reading against the source.
"""
import argparse
import asyncio
import json
import math
import random
import statistics

import tinker
from dotenv import load_dotenv
from tinker import types

from ...config import MODEL, ROOT
from ...train import episode, exam_rl, render, reward, study_exam

PRIVILEGED = "\n\nFor this question you are also shown the code that decides it:\n\n"
KEPT = 40  # tokens a call whose labels are written out, largest first
LIKELY, GAP = 0.5, 2.0  # a correction: the teacher's first choice at p > LIKELY, GAP nats under it for the student


async def scored(sampler, prompt: list[int], tokens: list[int], k: int) -> dict:
    """The model's view of `tokens` after `prompt`: each token's own log-probability and the top-k next tokens at
    its position (the API scores at most 20 named ids a request, so the other model's choices are looked up in
    this top-k and, where absent, taken at its k-th log-probability: an upper bound)."""
    n = len(tokens)
    res = await sampler.sample(prompt=types.ModelInput.from_ints(prompt + tokens), num_samples=1,
                               sampling_params=types.SamplingParams(max_tokens=1), include_prompt_logprobs=True,
                               topk_prompt_logprobs=k, prompt_logprobs_last_n=n)
    return {"own": [float(x) for x in res.prompt_logprobs[-n:]], "top": res.topk_prompt_logprobs[-n:]}


def before(tokens: list[int], t: int, width: int = 24) -> str:
    return render.TOKENIZER.decode(tokens[max(0, t - width):t])


async def labels(sampler, ep: episode.Episode, name: str, q: dict, budget: int, extra: str, other: str,
                 k: int) -> list[dict]:
    """For each call of the student's episode: per token, the forward KL from the teacher's top-k to the student;
    the KEPT tokens where it is largest, decoded; and every correction (the module's third point), `specific` when
    the placebo teacher (shown `other`, another question's lines) does not make it too."""
    prompts = episode.teacher_prompts(ep, name, q["question"], budget, extra, window=65_536)
    placebos = episode.teacher_prompts(ep, name, q["question"], budget, other, window=65_536)
    out = []
    for c, teacher_prompt, placebo_prompt in zip(ep.calls, prompts, placebos):
        if not c.tokens:
            continue
        teacher, placebo, student = await asyncio.gather(
            scored(sampler, teacher_prompt, c.tokens, k), scored(sampler, placebo_prompt, c.tokens, k),
            scored(sampler, c.prompt, c.tokens, k))
        forward, rows, corrections = [], [], []
        for t, row in enumerate(teacher["top"]):
            own, sham = dict(student["top"][t]), dict(placebo["top"][t])
            floor, sham_floor = min(own.values()), min(sham.values())
            kl = sum(math.exp(lp) * (lp - own.get(tok, floor)) for tok, lp in row)
            forward.append(kl)
            best, best_lp = row[0]
            shown = {"t": t, "kl": kl, "before": before(c.tokens, t), "student": render.TOKENIZER.decode([c.tokens[t]]),
                     "after": render.TOKENIZER.decode(c.tokens[t + 1:t + 9]),
                     "p_teacher_of_student": math.exp(teacher["own"][t]), "p_student_of_own": math.exp(student["own"][t]),
                     "teacher": [(render.TOKENIZER.decode([tok]), round(math.exp(lp), 3),
                                  round(math.exp(own.get(tok, floor)), 3), round(math.exp(sham.get(tok, sham_floor)), 3))
                                 for tok, lp in row[:3]]}
            rows.append(shown)
            if best != c.tokens[t] and math.exp(best_lp) > LIKELY and best_lp - own.get(best, floor) > GAP:
                corrections.append(shown | {"specific": best_lp - sham.get(best, sham_floor) > GAP})
        cut = render.split_point(c.tokens)
        out.append({"tools": c.tools, "tokens": len(c.tokens), "thinking_tokens": cut, "ids": c.tokens,
                    "forward": forward, "reverse": [s - t for s, t in zip(student["own"], teacher["own"])],
                    "largest": sorted(rows, key=lambda r: -r["kl"])[:KEPT], "corrections": corrections})
    return out


async def main(a) -> None:
    load_dotenv(ROOT / ".env")
    every = list(map(json.loads, open(study_exam.OUT / a.codebase / "questions.jsonl")))
    pool = [q for q in every if q.get("round", 1) == a.round]
    pool = random.Random(1).sample(pool, min(a.questions, len(pool)))
    files = lambda q: {e["path"] for e in q["evidence"]}  # noqa: E731
    apart = {q["id"]: next((o for o in pool[i + 1:] + pool[:i] if not files(o) & files(q)), pool[i - 1])
             for i, q in enumerate(pool)}  # the placebo: the next question that rests on other files
    service = tinker.ServiceClient()
    sampler = await service.create_sampling_client(model_path=a.model, base_model=MODEL)
    marker = await service.create_sampling_client(base_model=MODEL)
    path = ROOT / "runs" / "validate" / "probes" / f"teacher-{a.label}-{a.codebase}.jsonl"
    done = {(r["id"], r["budget"]) for r in map(json.loads, open(path))} if path.exists() else set()
    gate = asyncio.Semaphore(a.concurrency)

    async def side(q: dict, budget: int, extra: str, seed: int) -> tuple[episode.Episode, dict]:
        ep = await episode.play(sampler, a.codebase, q["question"], budget, 16_000, 65_536, system_extra=extra,
                                seed=seed, record_api_errors=True)
        answered = bool(ep.answer.strip()) and not ep.failed and not ep.truncated
        mark, got = None, dict.fromkeys(reward.RUNGS, False)
        if answered:
            mark, got = await asyncio.gather(exam_rl.marked(marker, a.codebase, q, ep.answer, 200, seed),
                                             reward.checks(a.codebase, ep.answer, q["evidence"]))
        return ep, {"answered": answered, "mark": mark, "rungs": got, "cost": ep.cost, "calls": ep.tool_calls,
                    "output_tokens": ep.output_tokens, "answer": ep.answer}

    async def one(i: int, q: dict, budget: int) -> None:
        extra = PRIVILEGED + exam_rl.decisive(a.codebase, q)
        other = PRIVILEGED + exam_rl.decisive(a.codebase, apart[q["id"]])
        async with gate:
            (ep, student), (_, teacher) = await asyncio.gather(side(q, budget, "", 7919 * i + budget),
                                                               side(q, budget, extra, 7919 * i + budget + 1))
            calls = await labels(sampler, ep, a.codebase, q, budget, extra, other, a.topk) if student["answered"] else []
        with open(path, "a") as f:
            f.write(json.dumps({"id": q["id"], "budget": budget, "question": q["question"], "points": q["points"],
                                "student": student, "teacher": teacher, "calls": calls}) + "\n")
        print(f"[{a.label}] {q['id']} k{budget}: student {student['mark']}, teacher {teacher['mark']}", flush=True)

    budgets = [int(b) for b in a.budgets.split(",")]
    await asyncio.gather(*(one(i, q, b) for i, q in enumerate(pool) for b in budgets if (q["id"], b) not in done))
    summary(path)


def summary(path) -> None:
    rows = list(map(json.loads, open(path)))
    mean = lambda xs: statistics.fmean(xs) if xs else float("nan")  # noqa: E731
    for budget in sorted({r["budget"] for r in rows}):
        under = [r for r in rows if r["budget"] == budget]
        print(f"\nbudget {budget}: {len(under)} questions")
        for who in ("student", "teacher"):
            got = [r[who] for r in under]
            marks = [g["mark"] for g in got if g["mark"] is not None]
            print(f"  {who}: mark {mean(marks):.3f} ({len(marks)} marked), " + ", ".join(
                f"{rung} {mean([g['rungs'][rung] for g in got]):.0%}" for rung in ("parses", "imports", "runs", "catches"))
                + f", cost {mean([g['cost'] for g in got]):,.0f}, output {mean([g['output_tokens'] for g in got]):,.0f}")
        both = [(r["student"]["mark"], r["teacher"]["mark"]) for r in under
                if r["student"]["mark"] is not None and r["teacher"]["mark"] is not None]
        print(f"  teacher above student on {mean([t > s for s, t in both]):.0%} of questions, below on "
              f"{mean([t < s for s, t in both]):.0%} ({len(both)} with both marks)")
        for name, pick in (("turns with tools offered", lambda c: c["tools"]), ("turns without", lambda c: not c["tools"])):
            calls = [c for r in under for c in r["calls"] if pick(c)]
            if not calls:
                continue
            tokens = sum(c["tokens"] for c in calls)
            made = [x for c in calls for x in c["corrections"]]
            print(f"  {name}: {len(calls)} turns, {tokens:,} tokens; corrections {len(made)} "
                  f"({1000 * len(made) / tokens:.1f} per 1,000 tokens), specific to the question's code "
                  f"{sum(x['specific'] for x in made)} ({1000 * sum(x['specific'] for x in made) / tokens:.1f} per 1,000)")
            for part, cut in (("thinking", lambda c: c["forward"][:c["thinking_tokens"]]),
                              ("answer", lambda c: c["forward"][c["thinking_tokens"]:])):
                kls = [x for c in calls for x in cut(c)]
                if not kls:
                    continue
                kls.sort(reverse=True)
                top = kls[:max(1, len(kls) // 20)]
                print(f"  {name}, {part}: {len(kls):,} tokens, forward KL a token {mean(kls):.3f}; above 1 nat "
                      f"{mean([x > 1 for x in kls]):.1%}; the top 5% of tokens hold {sum(top) / max(sum(kls), 1e-9):.0%} of it")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("codebase")
    p.add_argument("--model", required=True)
    p.add_argument("--label", default="recite2")
    p.add_argument("--round", type=int, default=4)
    p.add_argument("--questions", type=int, default=48)
    p.add_argument("--budgets", default="0,5")
    p.add_argument("--topk", type=int, default=20)
    p.add_argument("--concurrency", type=int, default=24)
    asyncio.run(main(p.parse_args()))
