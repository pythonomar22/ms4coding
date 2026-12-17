"""Policy-gradient study of whole practice answers, marked by the model itself.

usage: python -m studybench.train.exam_rl <codebase> --run NAME --from-state tinker://... [--steps 25] [--batch 40]
           [--group 4] [--price 0.7] [--lr 3e-5] [--rounds 3,5,6]
-> runs/train/<run>/<codebase>/{config.json, metrics.jsonl, rollouts.jsonl, checkpoints.jsonl}

search_rl rewards the opening move with something known exactly, the evidence it shows. What an examination pays
for is the answer, and that can be marked without any other model too: a practice question was written together
with the points a full answer makes and the lines that decide it, so the base model, shown those lines and points,
marks an answer point by point (no reference answer exists or is needed). On development answers such marks, at
low effort, follow the judge's within a question (r 0.68; evidence shown held fixed, 0.55), and the answer marked
highest of five scores 56 where a random one scores 47 and the judge's own best 63 (NOTES.md, 2026-11-29).
Each step the current student sits --batch unseen practice questions --group times each as the exam is sat (closed
book or under one of the exam's tool budgets, --budgets, so that nothing is learned as the habit of one and no
way of answering is left to drift; default effort; its own reads), every answer is marked, and

    reward = mark (share of the points' weight, 0-1)  +  ladder * rungs  -  price * cost / 3,450     (no answer: --idle)

where cost is the exam's (input/6 + output tokens) and 3,450 a k5 answer's typical cost: above 3,000 tokens
expertise is accuracy over cost, so a tenth more cost must buy a tenth more marks, and the price is the mean mark
(0.73 on a studied adapter's answers to unseen practice questions: the marker is more lenient than the judge).
`rungs` (reward.py) is what the sandbox says exactly of the answer's program, as a share of six: it has one, it
parses, its imports run, it runs clean, it stops passing when the code asked about is changed, it fails there at one
of its own checks. The first run of this stage (25 steps, marks and price only) moved cost and not the mark; the
staged plan of 2026-12-04 runs it as stage 2 after supervised study with --price 0 (accuracy is what is missing, and
a cost term is learned before a noisy mark), --ladder, groups of 8 and a real dose, with --shuffle as its control
(every step's rewards dealt out at random among its episodes: what the same updates do without their reason).
The advantage of an answer is its reward less the mean of the question's other answers; every token the student
sampled in the episode carries it (the opening move as much as the answer: within a question the judge's score
follows what the move happened to read), each episode weighing the same; Tinker's importance-sampling loss, the
batch sent in parts of --chunk tokens whose gradients add up, then one Adam step.
The sampling weights are refreshed every --refresh steps (a step's answers take minutes to sample and mark; with
--refresh above 1 the answers of the coming steps are sampled together from one snapshot). The questions must be
ones the adapter has not studied (--rounds).
Dearer than search_rl by the length of an answer and a marking call; run it after that stage, not instead of it.
"""
import argparse
import asyncio
import json
import random
import statistics
import time
from dataclasses import asdict, dataclass

import tinker
from dotenv import load_dotenv
from tinker import types

from ..config import CODEBASES, EXPERTISE_ANCHOR_TOKENS, MODEL, ROOT
from ..practice import units
from ..practice.corpus import CORPORA
from . import episode, search_probe, search_rl, study_exam
from . import reward as rungs


@dataclass
class Config:
    codebase: str
    run: str
    from_state: str            # a studied adapter's saved training state
    steps: int = 25
    batch: int = 40            # practice questions per step
    group: int = 4             # answers sampled per question
    price: float = 0.7         # marks that a typical answer's whole cost is worth (the mean mark: see above)
    idle: float = -0.5         # the reward of an episode that ends without an answer
    lr: float = 3e-5
    rounds: str = "3"          # which writings of the practice exam to sample questions from (not studied ones)
    budgets: str = "0,5,20"    # how a question may be sat: closed book (0) or under a tool budget (one drawn per
                               # question; a stage that practises only with tools unlearns the closed-book answer)
    max_tokens: int = 6000     # of one model call of an episode
    concurrency: int = 32      # episodes in flight
    markers: int = 12          # marking calls in flight
    mark_effort: int = 200     # the marker's reasoning effort, in thousandths
    judge: str = "points"      # how an answer is marked: "points" (MARK: each point against the deciding lines) or
                               # "exam" (the exam's own grader prompt and rubric rule, put to the base model: judged)
    expertise: bool = False    # the reward is the episode's own expertise, mark x min(1, 3,000 / cost): the metric's
                               # weight of its cost and nothing else (--price, --prices and --ladder are not used)
    chunk: int = 400_000       # tokens of episodes per forward-backward call (their gradients accumulate)
    seed: int = 0
    ttl_days: int = 7
    save_state: bool = True    # also save the training state at the end, for a further stage to start from
    anchor: str = ""           # a supervised run (runs/train/<run>/<codebase>): each step also trains on `anchors`
    anchors: int = 64          # of its examples, so that what the stage does not practise stays as it was
    ladder: float = 0.0        # what reaching every rung of reward.py is worth, in marks (0: the mark alone)
    shuffle: bool = False      # the control: each step's rewards are dealt out at random among its episodes
    save_every: int = 0        # also keep sampler weights and the training state every this many steps
    base_model: str = ""       # the model id training goes on under ("": the state's own). The free id's training
                               # calls are rate-limited (a few minutes served in twenty); the paid id of the same
                               # weights (config.PAID_MODEL, $0.75 a million trained tokens) is not
    sample_model: str = ""     # the model id the student's answers are sampled under ("": the snapshot's own)
    mark_model: str = MODEL    # the model id the marker runs under (the base model: free by default)
    prices: str = ""           # a price per budget, "5=0.26,20=0" (budgets not named: --price). What expertise itself
                               # trades: above the 3,000-token anchor a k5 answer adds (k5 - direct) x 3000 / cost, so
                               # a tenth more cost must buy a tenth of (k5 - direct): 0.37 of the mark on commerce
                               # (48.8 against 30.7), 0.26 at a mean mark of 0.71. A 20-call answer adds only what it
                               # scores above the 5-call one, at a weight that is small anyway: no price there
    spread: bool = False       # the advantage divided by the answer's length, each episode weighing the same (the
                               # runs before 2026-12-04). Off: the advantage on every sampled token, as the policy
                               # gradient has it; length-normalising makes wrong answers longer (Liu et al. 2025)
    kl: float = 0.0            # weight of the penalty for leaving --reference: each token's advantage gains
                               # kl x (mean KL of the step - that token's log p - log p_reference). 0.05 is the
                               # provider's starting point; it guards against gaming the mark and against forgetting
    reference: str = ""        # sampler weights of the policy --kl holds on to (the adapter the stage starts from)
    subset: int = 0            # only this many questions, the same every step: a test that their reward rises
    watch_round: int = 0       # a writing of the practice exam that is never trained on (0: none): --watch of its
    watch: int = 96            # questions, the same every time, are sat --watch-group times under each of --budgets
    watch_group: int = 2       # before the first update, every --watch-every updates and after the last; their mark,
    watch_every: int = 20      # reward and rungs go to watch.jsonl: whether what is learned carries to new questions
    keep: float = 1.0          # share of a step's answers the update is made of: those whose advantage is largest
                               # either way. The account serves about 2.4M training tokens in twenty minutes, which
                               # is one step of 256 answers (12-04); the half with the largest advantages carries
                               # about three quarters of the summed advantage at half the tokens
    refresh: int = 1           # steps between snapshots of the weights answers are sampled from: the answers of that
                               # many steps are sampled at once, then the updates follow one another (the loss
                               # corrects for the steps a snapshot is behind). The account's training calls are
                               # served a few minutes in twenty: at 1, a step waits out a pause (12-04: 23 minutes)


COST = 3450           # a k5 answer's typical cost: what `price` is the price of
EPISODE_TOKENS = 150  # the weight of one episode, in tokens (search_rl's of one move)
ROLLOUTS = 8          # questions a step whose episodes are written to rollouts.jsonl
MARK = """You are marking an answer to a question about a code repository. The code that decides the question is \
below, with the points a full answer makes. Mark each point against the code: 1 if the answer states it correctly \
(in its explanation or by what its program asserts), 0.5 if partly or vaguely, 0 if it is missing or the answer \
says something the code contradicts.

## Question
{question}

## The code that decides it
{evidence}

## Points
{points}

## Answer to mark
{answer}

Reply with only a JSON list of the marks, one per point in order, e.g. [1, 0.5, 0]."""


def decisive(name: str, q: dict) -> str:
    """The question's evidence as the marker sees it: each range's lines, numbered."""
    out = []
    for e in q["evidence"]:
        lines = units.lines_of(name, e["path"])[e["start"] - 1:e["end"]]
        out.append(f"`{e['path']}` lines {e['start']}-{e['end']}:\n" + "\n".join(
            f"{e['start'] + i:04d}: {line}" for i, line in enumerate(lines)))
    return "\n\n".join(out)


def marks(text: str, points: int) -> list[float] | None:
    """The marker's reply as marks, or None unless it is one mark of 0, 0.5 or 1 per point."""
    try:
        found = json.loads(text[text.index("["):text.rindex("]") + 1])
    except ValueError:
        return None
    ok = isinstance(found, list) and len(found) == points and all(m in (0, 0.5, 1) for m in found)
    return [float(m) for m in found] if ok else None


async def marked(marker, name: str, q: dict, answer: str, effort: int, seed: int) -> float | None:
    """The share of the question's points the answer makes, by the base model with the deciding code in view (two
    tries; None when neither reply is a list of marks)."""
    ask = MARK.format(question=q["question"], evidence=decisive(name, q), answer=answer[:16_000],
                      points="\n".join(f"{i + 1}. {p}" for i, p in enumerate(q["points"])))
    for attempt in range(2):
        reply = await study_exam.say(marker, [{"role": "user", "content": ask}], seed + attempt, effort, 3000)
        if (got := marks((reply or {}).get("content") or "", len(q["points"]))) is not None:
            return sum(got) / len(got)
    return None


def as_exam(name: str, q: dict) -> dict:
    """A practice question in the exam's form, for the exam's grader: its points as the rubric's claims (equal
    weights that sum to 100), its deciding lines as the evidence spans every claim cites, and for the gold answer,
    which a practice question has none of, the points themselves."""
    spans = [{"span_id": f"s{i + 1}", "path": e["path"], "start_line": e["start"], "end_line": e["end"],
              "excerpt": "\n".join(units.lines_of(name, e["path"])[e["start"] - 1:e["end"]])}
             for i, e in enumerate(q["evidence"])]
    return {"id": q["id"], "topic": q.get("group", ""), "question": q["question"],
            "gold_answer": "A full answer makes these points:\n" + "\n".join(f"- {p}" for p in q["points"]),
            "rubric": [{"claim_id": f"c{i + 1}", "claim_type": "core", "weight": 100 / len(q["points"]), "statement": p,
                        "span_ids": [s["span_id"] for s in spans]} for i, p in enumerate(q["points"])],
            "evidence": spans}


async def judged(marker, name: str, q: dict, answer: str, effort: int, seed: int) -> float | None:
    """The answer's score, 0 to 1, as the exam's answers are scored: the exam's own grader prompt and rubric rule
    (studybench.grade), put to the base model in place of the judge of record (two tries; None when neither reply
    scores every claim). `q`: a question in the exam's form, or a practice question (as_exam)."""
    from .. import grade  # the harness's grader (this package has a grade module of its own)
    exam = q if "rubric" in q else as_exam(name, q)
    ask = grade.prompt_of(CODEBASES[name], exam, answer[:16_000])
    for attempt in range(2):
        reply = await study_exam.say(marker, [{"role": "user", "content": ask}], seed + attempt, effort, 24_000)
        claims = grade.parse((reply or {}).get("content") or "", exam["rubric"])
        if claims is not None:
            return grade.scored(claims, exam["rubric"]) / 100
    return None


def expertise(mark: float | None, cost: float) -> float | None:
    """An answered episode's reward as the metric itself pays it (studybench.expertise): its score times the
    weight of its cost, 1 up to the anchor and anchor / cost beyond (None when it could not be judged)."""
    return None if mark is None else mark * min(1.0, EXPERTISE_ANCHOR_TOKENS / cost)


def reward(mark: float | None, cost: float, price: float, rung: float = 0.0, ladder: float = 0.0) -> float | None:
    """An answered episode's reward: its mark, plus `ladder` times the share of rungs its program reaches, less what
    its tokens cost (None when it could not be marked)."""
    return None if mark is None else mark + ladder * rung - price * cost / COST


def datums(ep: episode.Episode, advantage: float, spread: bool = True,
           bonus: list[list[float]] | None = None) -> list[tuple[types.Datum, int]]:
    """(datum, its length in tokens) for each of the episode's sampled turns: the advantage on every sampled token
    (`spread`: divided by the episode's length, the whole episode weighing EPISODE_TOKENS), plus `bonus`, a term for
    each sampled token of each call (the KL penalty)."""
    each = advantage * EPISODE_TOKENS / max(1, ep.output_tokens) if spread else advantage
    out = []
    for i, c in enumerate(ep.calls):
        full, n = c.prompt + c.tokens, len(c.prompt) - 1
        on = [each + b for b in bonus[i]] if bonus else [each] * len(c.tokens)
        out.append((types.Datum(model_input=types.ModelInput.from_ints(full[:-1]), loss_fn_inputs=dict(
            target_tokens=full[1:], logprobs=[0.0] * n + c.logprobs, advantages=[0.0] * n + on)), len(full)))
    return out


async def drift(reference, ep: episode.Episode) -> list[list[float]]:
    """For each sampled token of each call of an episode, log p under the sampling policy less log p under the
    reference: what the policy has moved by there."""
    async def one(c):
        ref = await reference.compute_logprobs(types.ModelInput.from_ints(c.prompt + c.tokens),
                                               prompt_logprobs_last_n=len(c.tokens))
        return [a - float(b) for a, b in zip(c.logprobs, ref[-len(c.tokens):])]
    return list(await asyncio.gather(*map(one, ep.calls)))


def chunks(data: list[tuple], tokens: int) -> list[list]:
    """The datums in order, cut where a chunk would pass `tokens` tokens."""
    out, held = [[]], 0
    for d, n in data:
        if out[-1] and held + n > tokens:
            out.append([])
            held = 0
        out[-1].append(d)
        held += n
    return [c for c in out if c]


async def main(cfg: Config) -> None:
    load_dotenv(ROOT / ".env")
    out = ROOT / "runs" / "train" / cfg.run / cfg.codebase
    out.mkdir(parents=True, exist_ok=True)
    with (out / "config.json").open("x") as f:
        json.dump(asdict(cfg), f, indent=1)
    rounds = {int(r) for r in cfg.rounds.split(",")}
    every = list(map(json.loads, open(study_exam.OUT / cfg.codebase / "questions.jsonl")))
    pool = [q for q in every if q.get("round", 1) in rounds]
    apart = [q for q in every if q.get("round", 1) == cfg.watch_round] if cfg.watch_round else []
    apart = random.Random(1).sample(apart, min(cfg.watch, len(apart)))
    if cfg.subset:
        pool = random.Random(0).sample(pool, cfg.subset)
    price_of = {int(k): float(v) for k, v in (item.split("=") for item in filter(None, cfg.prices.split(",")))}
    rng = random.Random(cfg.seed)
    service = tinker.ServiceClient()
    trainer = await service.create_training_client_from_state(cfg.from_state, base_model=cfg.base_model or None)
    marker = await service.create_sampling_client(base_model=cfg.mark_model)
    reference = await service.create_sampling_client(
        model_path=cfg.reference, base_model=cfg.sample_model or None) if cfg.kl else None
    rest = service.create_rest_client()
    print(f"[{cfg.codebase}] {len(pool)} practice questions (rounds {cfg.rounds}); {cfg.steps} steps of "
          f"{cfg.batch}x{cfg.group} answers, price {cfg.price}, lr {cfg.lr}", flush=True)
    playing, marking = asyncio.Semaphore(cfg.concurrency), asyncio.Semaphore(cfg.markers)
    replay = await search_rl.anchored(cfg.anchor) if cfg.anchor else []

    budgets = [int(b) for b in cfg.budgets.split(",")]

    async def sat(sampler, q: dict, seed: int, budget: int) -> dict:
        async with playing:
            ep = await episode.play(sampler, cfg.codebase, q["question"], budget, cfg.max_tokens, 65_536, seed=seed,
                                    record_api_errors=True)
        answered = bool(ep.answer.strip()) and not ep.failed and not ep.truncated
        mark, got = None, dict.fromkeys(rungs.RUNGS, False)
        if answered:
            async def mark_it():
                async with marking:
                    return await (judged if cfg.judge == "exam" else marked)(
                        marker, cfg.codebase, q, ep.answer, cfg.mark_effort, seed)
            mark, got = await asyncio.gather(mark_it(), rungs.checks(cfg.codebase, ep.answer, q["evidence"]))
        evidence = [search_probe.span(e) for e in q["evidence"]]
        moves = [m for m in ep.messages if m["role"] == "assistant" and m.get("tool_calls")]
        reads = [r for m in moves for r in search_probe.requested(m)]
        return {"ep": ep, "id": q["id"], "budget": budget, "answered": answered, "mark": mark, "cost": ep.cost,
                "reads": len(reads), "moves": len(moves), "calls": ep.tool_calls, "rungs": got,
                "shown": search_probe.shown(evidence, reads)[1] / len(evidence),
                "reward": (expertise(mark, ep.cost) if cfg.expertise else
                           reward(mark, ep.cost, price_of.get(budget, cfg.price), rungs.ladder(got), cfg.ladder))
                if answered else 0.0 if cfg.expertise else cfg.idle}  # no answer: no expertise

    async def watched(sampler, updates: int) -> None:
        """The held-out questions under the weights after `updates` updates: a row of watch.jsonl."""
        sits = await asyncio.gather(*(sat(sampler, q, 7919 * i + 31 * j + k, k) for i, q in enumerate(apart)
                                      for j in range(cfg.watch_group) for k in budgets))
        row = {"updates": updates, "answers": len(sits)}
        for k in budgets:
            under = [s for s in sits if s["budget"] == k]
            got = [s for s in under if s["mark"] is not None]
            row[f"k{k}"] = {"mark": statistics.fmean(s["mark"] for s in got) if got else None,
                            "reward": statistics.fmean(s["reward"] for s in under if s["reward"] is not None),
                            "cost": statistics.fmean(s["cost"] for s in under),
                            "output_tokens": statistics.fmean(s["ep"].output_tokens for s in under),
                            "shown": statistics.fmean(s["shown"] for s in under),
                            "calls": statistics.fmean(s["calls"] for s in under),
                            "no_answer": statistics.fmean(not s["answered"] for s in under),
                            **{r: statistics.fmean(s["rungs"][r] for s in under) for r in rungs.RUNGS}}
        with open(out / "watch.jsonl", "a") as f:
            f.write(json.dumps(row) + "\n")
        print(f"[{cfg.codebase}] held out after {updates} updates: " + "; ".join(
            f"k{k} mark {row[f'k{k}']['mark'] or 0:.3f} reward {row[f'k{k}']['reward']:.3f} imports "
            f"{row[f'k{k}']['imports']:.0%} runs {row[f'k{k}']['runs']:.0%} cost {row[f'k{k}']['cost']:,.0f}"
            for k in budgets), flush=True)

    previous, ahead, watching = None, [], []
    for step in range(1, cfg.steps + 1):
        t0 = time.time()
        if (step - 1) % cfg.refresh == 0:
            saved = await trainer.save_weights_for_sampler(name=f"step-{step - 1}", ttl_seconds=86400)
            sampler = await service.create_sampling_client(model_path=saved.path, base_model=cfg.sample_model or None)
            if previous:  # the last snapshot is not kept (storage is limited)
                try:
                    await rest.delete_checkpoint_from_tinker_path_async(previous)
                except Exception as exc:
                    print(f"[{cfg.codebase}] snapshot not deleted: {type(exc).__name__}", flush=True)
            previous, ahead = saved.path, []
            if apart and (step - 1) % cfg.watch_every == 0:  # beside the step's own answers; awaited before the
                watching.append(asyncio.ensure_future(watched(sampler, step - 1)))  # snapshot it uses is deleted
            for _ in range(min(cfg.refresh, cfg.steps - step + 1)):  # the answers of the steps until the next snapshot
                batch = rng.sample(pool, min(cfg.batch, len(pool)))
                asked = [(q, rng.choice(budgets)) for q in batch]  # a question's answers are compared under one budget
                ahead.append(asyncio.ensure_future(asyncio.gather(*(asyncio.gather(*(
                    sat(sampler, q, rng.randrange(2**30), k) for _ in range(cfg.group))) for q, k in asked))))
        groups = await ahead[(step - 1) % cfg.refresh]
        for task in watching:
            await task
        watching = []
        if cfg.shuffle:  # the control: the same rewards, dealt out at random among the step's episodes
            scored = [s for g in groups for s in g if s["reward"] is not None]
            for s, r in zip(scored, rng.sample([s["reward"] for s in scored], len(scored))):
                s["reward"] = r
        for g in groups:
            scored = [s for s in g if s["reward"] is not None and s["ep"].calls]
            for s, a in zip(scored, search_rl.advantages([s["reward"] for s in scored])):
                s["advantage"] = a
        moved = sorted((s for g in groups for s in g if s.get("advantage")), key=lambda s: -abs(s["advantage"]))
        moved, moves_kl = moved[:max(1, round(cfg.keep * len(moved)))], None
        if reference is not None:  # adjusted advantage = advantage + kl x (the step's mean KL - the token's)
            async def drifted(s):
                async with playing:
                    return await drift(reference, s["ep"])
            moves_kl = await asyncio.gather(*map(drifted, moved))
            mean_kl = statistics.fmean(x for per_call in moves_kl for call in per_call for x in call)
        data = [d for i, s in enumerate(moved) for d in datums(
            s["ep"], s["advantage"], cfg.spread,
            [[cfg.kl * (mean_kl - x) for x in call] for call in moves_kl[i]] if moves_kl else None)]
        t1 = time.time()
        if data:  # gradients add up over the forward-backward calls until the optimizer step: one step a batch
            passes = [trainer.forward_backward(part, "importance_sampling") for part in chunks(data, cfg.chunk)]
            if replay:  # and the anchor's supervised examples, so that what is not practised here stays as it was
                passes.append(trainer.forward_backward(rng.sample(replay, min(cfg.anchors, len(replay))), "cross_entropy"))
            update = trainer.optim_step(types.AdamParams(learning_rate=cfg.lr))
            for forward in passes:
                await forward
            await update
        sits = [s for g in groups for s in g]
        got = [s for s in sits if s["mark"] is not None]
        row = {"step": step, "mark": statistics.fmean(s["mark"] for s in got) if got else None,
               "reward": statistics.fmean(s["reward"] for s in sits if s["reward"] is not None),
               "cost": statistics.fmean(s["cost"] for s in sits), "shown": statistics.fmean(s["shown"] for s in sits),
               "reads": statistics.fmean(s["reads"] for s in sits),
               "no_answer": statistics.fmean(not s["answered"] for s in sits),
               "unmarked": statistics.fmean(s["answered"] and s["mark"] is None for s in sits),
               "trained": len(data), "seconds": time.time() - t0,
               # what the step is billed for under a paid id: tokens trained on, the student's prompt and sampled tokens
               "train_tokens": sum(n for _, n in data), "update_seconds": time.time() - t1,
               "kl": mean_kl if moves_kl else None,
               "prefill_tokens": sum(s["ep"].input_tokens for s in sits),
               "sample_tokens": sum(s["ep"].output_tokens for s in sits),
               "output_tokens": statistics.fmean(s["ep"].output_tokens for s in sits),
               **{r: statistics.fmean(s["rungs"][r] for s in sits) for r in rungs.RUNGS}}
        for k in budgets:  # what each budget is used for: a stage that makes 20 calls worth more than 5 shows here
            under = [s for s in sits if s["budget"] == k]
            if under:
                row |= {f"calls_{k}": statistics.fmean(s["calls"] for s in under), f"moves_{k}": statistics.fmean(
                    s["moves"] for s in under), f"shown_{k}": statistics.fmean(s["shown"] for s in under),
                    f"mark_{k}": statistics.fmean(s["mark"] for s in under if s["mark"] is not None) if any(
                        s["mark"] is not None for s in under) else None,
                    f"runs_{k}": statistics.fmean(s["rungs"]["runs"] for s in under)}
        with open(out / "metrics.jsonl", "a") as f:
            f.write(json.dumps(row) + "\n")
        with open(out / "rollouts.jsonl", "a") as f:  # what was sampled and how it was marked, for reading
            for g in groups[:ROLLOUTS]:
                f.write(json.dumps({"step": step, "id": g[0]["id"], "answers": [
                    {k: s.get(k) for k in ("budget", "mark", "reward", "advantage", "cost", "reads", "moves", "shown", "rungs")}
                    | {"messages": [m if m["role"] != "tool" else {**m, "content": m["content"][:300]}
                                    for m in s["ep"].messages[2:]]} for s in g]}) + "\n")
        print(f"[{cfg.codebase}] step {step}/{cfg.steps}: mark {row['mark'] or 0:.3f}, reward {row['reward']:.3f}, cost "
              f"{row['cost']:,.0f}, evidence shown {row['shown']:.0%} in {row['reads']:.1f} reads, program parses "
              f"{row['parses']:.0%} imports {row['imports']:.0%} runs {row['runs']:.0%} catches {row['catches']:.0%}, "
              + ", ".join(f"k{k}: {row[f'calls_{k}']:.1f} calls in {row[f'moves_{k}']:.2f} moves" for k in budgets
                          if f"calls_{k}" in row)
              + f", no answer {row['no_answer']:.0%}, unmarked {row['unmarked']:.0%}, {row['seconds']:.0f} s", flush=True)
        if cfg.save_every and step % cfg.save_every == 0 and step < cfg.steps:
            ttl = cfg.ttl_days * 86400
            at = await trainer.save_weights_for_sampler(name=f"{cfg.run}-{cfg.codebase}-s{step}", ttl_seconds=ttl)
            state = await trainer.save_state(name=f"{cfg.run}-{cfg.codebase}-state-s{step}", ttl_seconds=ttl)
            with open(out / "checkpoints.jsonl", "a") as f:
                f.write(json.dumps({"step": step, "sampler": at.path, "state": state.path, "ttl_days": cfg.ttl_days}) + "\n")
    kept = await trainer.save_weights_for_sampler(name=f"{cfg.run}-{cfg.codebase}", ttl_seconds=cfg.ttl_days * 86400)
    if apart:
        await watched(await service.create_sampling_client(model_path=kept.path, base_model=cfg.sample_model or None),
                      cfg.steps)
    state = (await trainer.save_state(name=f"{cfg.run}-{cfg.codebase}-state", ttl_seconds=cfg.ttl_days * 86400)).path \
        if cfg.save_state else None
    with open(out / "checkpoints.jsonl", "a") as f:
        f.write(json.dumps({"step": cfg.steps, "sampler": kept.path, "ttl_days": cfg.ttl_days}
                           | ({"state": state} if state else {})) + "\n")
    if previous:
        try:
            await rest.delete_checkpoint_from_tinker_path_async(previous)
        except Exception as exc:
            print(f"[{cfg.codebase}] snapshot not deleted: {type(exc).__name__}", flush=True)
    print(f"[{cfg.codebase}] done; checkpoint {kept.path}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("codebase", choices=list(CORPORA))
    for name, value in asdict(Config(codebase="", run="", from_state="")).items():
        if isinstance(value, bool):
            p.add_argument(f"--{name.replace('_', '-')}", action=argparse.BooleanOptionalAction, default=value)
        elif name != "codebase":
            p.add_argument(f"--{name.replace('_', '-')}", type=type(value), default=value,
                           required=name in ("run", "from_state"))  # --anchor is optional: "" is none
    asyncio.run(main(Config(**vars(p.parse_args()))))
