"""Policy-gradient study of the opening move, from a studied adapter's saved state.

usage: python -m studybench.train.search_rl <codebase> --run NAME --from-state tinker://... [--steps 40]
           [--batch 96] [--group 4] [--price 1.0] [--lr 3e-5] [--rounds 3] [--budgets 5,20]
-> runs/train/<run>/<codebase>/{config.json, metrics.jsonl, rollouts.jsonl, checkpoints.jsonl}

Supervised study teaches the opening move by example: the evidence's windows. What an examination pays for is
something else: how much of the evidence the move shows for what it costs. On a practice question that is known
exactly, with no judge and no teacher: the question's evidence line ranges are in hand. So each step samples
--group opening moves from the current student for each of --batch practice questions under an exam prompt, makes
the move as the exam would, and rewards it with

    reward = share of the evidence shown  -  price * cost / 3,450            (a move that shows no code: --idle)

Everything is counted as the exam counts it. Only the first `budget` calls are made (the exam refuses the rest);
cost is the exam's own, the move's tokens plus a sixth of the tokens its calls return, so a long thinking line is
paid for; a call that shows no code (a path that does not exist, a call past the budget) is charged as a full
read, since it took the place of one (at its own few tokens it was the cheapest way to miss, and the third run
made three times as many); 3,450 is a k5 answer's typical cost.
The evidence is the question's ranges with overlapping ones merged and those that hold no code (imports, a list of
exported names) left out. The price follows from the metric: above 3,000 tokens expertise is accuracy over cost,
a k5 answer is right about 47% of the time and a rollout that shows all the evidence instead of none scores 44
points more (NOTES.md, 2026-11-29), so the whole cost of an answer is worth 47/44 of the evidence: price 1.0 (a
full read, 2,000 tokens returned, costs 0.10).
Who gets the reward (--credit). "read": a move is a thinking line that names places and one call a place, and
which read showed which evidence is known, so each named place is credited with its own read: the share of the
evidence that read was the first to show less the price of what it cost, on the tokens that name it (the calls
copy the line; a move that shows nothing earns --idle on all its tokens). "move": one number for the whole move,
its reward less the mean of the question's other samples, on every token alike. The runs with "move" showed more
evidence by reading more, and the share of reads that show any evidence did not move (42% before, 43% after):
a move with one right read and two wrong ones was reinforced whole. Tinker's importance-sampling loss; one Adam
step. Only the opening move is sampled (a few hundred tokens), so a step is cheap. Nothing tells the student
the answer.
Questions must be ones the adapter has not studied (a later round: --rounds): on studied ones it would only learn
to trim. --budgets 5,20 asks each question under one of the exam's budgets, as supervised study does, so that the
move is not learned as the habit of one budget.
History, each found by reading the sampled moves. The first run, with no --idle and the advantage on every token
alike, taught the student to stop reading: where all four samples missed, the one that read least was rewarded,
and a completion that reads nothing is the longest. The next two (study-core-pg, study-recite2-pg: price 0.06 on
characters read only, every call made, k5 prompt only) showed more evidence mostly by reading more: a failed read
cost nothing and one in sixteen moves made more calls than the exam allows (fifth reading, NOTES.md). A stage that trains one
behaviour moves the others: the second run undid recitation (closed-book thinking stopped at the places, as the
moves it was rewarded for do; direct accuracy -7 points). --anchor names the supervised run the adapter came from:
each step then also trains, by cross-entropy, on --anchors of that run's own examples. Nothing here rehearses
answering: judge a stage by the development sets, not by its own reward.
"""
import argparse
import asyncio
import json
import random
import re
import statistics
import time
from dataclasses import asdict, dataclass, fields

import tinker
from dotenv import load_dotenv
from tinker import types

from ..config import ROOT
from ..practice import units
from ..practice.corpus import CORPORA
from ..tools import SCHEMAS
from . import episode, render, search_probe, study_exam


@dataclass
class Config:
    codebase: str
    run: str
    from_state: str            # the studied adapter's saved training state (sft --save-state)
    steps: int = 40
    batch: int = 96            # practice questions per step
    group: int = 4             # opening moves sampled per question
    price: float = 1.0         # what a typical answer's whole cost is worth, in share of the evidence shown
    idle: float = -1.0         # the reward of a move that shows no code (below any move that reads, however much)
    lr: float = 3e-5
    rounds: str = "3"          # which writings of the practice exam to sample questions from (not studied ones)
    budgets: str = "5,20"      # the tool budgets a question may be asked under (one drawn per question)
    max_tokens: int = 700      # of an opening move (a move that turns into an answer is cut here and earns nothing)
    concurrency: int = 48      # sampling requests in flight
    refresh: int = 4           # steps between snapshots of the weights that moves are sampled from
    seed: int = 0
    ttl_days: int = 7
    save_state: bool = False   # also save the training state at the end, for a further stage to start from
    anchor: str = ""           # a supervised run (runs/train/<run>/<codebase>): each step also trains on `anchors`
    anchors: int = 64          # of its examples, so that what the stage does not practise stays as it was
    credit: str = "read"       # who a reward goes to: each named place for what its own read showed ("read"), or
                               # the whole move for its total against the question's other moves ("move")


HEADER = re.compile(r"\(lines (\d+)-(\d+) of \d+\)")
COST = 3450         # a k5 answer's typical cost in exam tokens (input/6 + output): what `price` is the price of
CHARS = 3.5         # characters of tool output to a token
FULL_READ = 7000    # characters a full read returns
MOVE_TOKENS = 150   # the weight of one sampled move, in tokens
ROLLOUTS = 12       # questions a step whose sampled moves are written to rollouts.jsonl
BARE = re.compile(r"^\s*($|#|//|/?\*|(from\s+\S+\s+)?import\b|export\s+\*|__all__\b|[\])}]+,?\s*$|['\"]?[\w.]+['\"]?,?\s*$)")


PLACE = re.compile(r"([\w./@+\-\[\]]+\.\w+) \(lines (\d+)-(\d+)\)")
PLACE_TOKENS = 50   # the weight of one named place, in tokens


async def made(name: str, message: dict, budget: int) -> list[dict]:
    """What each of the move's calls did, in order: {"asked": the window a read_file call asked for (None for another
    tool), "window": what it really showed (None when it failed or showed no file), "chars": characters returned}.
    The first `budget` calls are made, as the exam makes them; a call past the budget is refused."""
    out = []
    for i, call in enumerate(message.get("tool_calls") or []):
        output = await episode.repo(name).call(call["function"]["name"], call["function"]["arguments"]) \
            if i < budget else "Not executed: the tool-call budget is exhausted."
        reads = call["function"]["name"] == "read_file"
        asked = (search_probe.requested({"tool_calls": [call]}) or [None])[0] if reads else None
        m = HEADER.search(output[:300]) if reads and asked and i < budget and not output.startswith("Error:") else None
        out.append({"asked": asked, "chars": len(output),
                    "window": (asked[0], int(m.group(1)), int(m.group(2))) if m else None})
    return out


def parts(tokens: list[int]) -> list[tuple[int, int]]:
    """(start, end) of each message of a sampled completion: the thinking, then one message a tool call."""
    out, start = [], 0
    for i, t in enumerate(tokens):
        if t == render.END_MESSAGE:
            out.append((start, i + 1))
            start = i + 1
    return out


def places(tokens: list[int]) -> list[tuple[str, int, int, int, int]]:
    """The places a thinking line names, in order: (path, first line, last line, and the tokens that name it as
    start, end). A place's tokens run from the end of the place before it (the first one's from the start)."""
    texts = [render.TOKENIZER.decode([t]) if t < render.SPECIAL_FROM else "" for t in tokens]
    ends, total = [], 0
    for text in texts:
        total += len(text)
        ends.append(total)
    out, before = [], 0
    for m in PLACE.finditer("".join(texts)):
        first = next(i for i, e in enumerate(ends) if e > before)
        last = next(i for i, e in enumerate(ends) if e >= m.end())
        out.append((m.group(1).removeprefix("./"), int(m.group(2)), int(m.group(3)), first, last + 1))
        before = m.end()
    return out


def credits(evidence: list[tuple[str, int, int]], calls: list[dict], tokens: list[int], price: float) -> list[float] | None:
    """A reward for every sampled token, each named place credited with what its own read did: the share of the
    evidence that read was the first to show, less the price of what it cost (the tokens that name it, the call's
    tokens, a sixth of what the call returned); shared when one read serves several places; a place that was named
    and not read costs its tokens. None when the completion is not a thinking line and its calls."""
    cut = parts(tokens)
    if len(cut) != 1 + len(calls) or not calls:
        return None
    named = places(tokens[cut[0][0]:cut[0][1]])
    if not named:
        return None
    seen, gains = set(), []
    for call, (start, end) in zip(calls, cut[1:]):  # what each call was the first to show, and what it cost
        new = {i for i, e in enumerate(evidence) if call["window"] and search_probe.shown([e], [call["window"]])[1]} - seen
        seen |= new
        paid = call["chars"] if call["window"] else FULL_READ  # a call that shows no code is charged as a full read:
        gains.append(len(new) / len(evidence) - price * (end - start + paid / CHARS / 6) / COST)  # it took a call's place
    served = [next((i for i, c in enumerate(calls) if c["asked"] and c["asked"][0] == path and c["asked"][1] <= hi
                    and lo <= c["asked"][2]), None) for path, lo, hi, _, _ in named]
    out = [0.0] * len(tokens)
    for (path, lo, hi, start, end), i in zip(named, served):
        mine = (gains[i] / served.count(i) if i is not None else 0.0) - price * (end - start) / COST
        for k in range(start, end):
            out[k] = mine * PLACE_TOKENS / (end - start)
    return out


def targets(name: str, q: dict) -> list[tuple[str, int, int]]:
    """What the question's evidence asks a move to show: its ranges, overlapping or abutting ones of a file merged,
    without those that hold no code (blank lines, comments, imports, a list of names); all of them if none does."""
    merged: list[list] = []
    for path, lo, hi in sorted(search_probe.span(e) for e in q["evidence"]):
        if merged and merged[-1][0] == path and lo <= merged[-1][2] + 1:
            merged[-1][2] = max(merged[-1][2], hi)
        else:
            merged.append([path, lo, hi])
    coded = [m for m in merged if not all(BARE.match(line) for line in units.lines_of(name, m[0])[m[1] - 1:m[2]])]
    return [tuple(m) for m in coded or merged]


def reward(evidence: list[tuple[str, int, int]], shown: list[tuple[str, int, int]], cost: float, price: float,
           idle: float = -1.0) -> tuple[float, float]:
    """(reward, share of the evidence the reads showed). A move that shows no code earns `idle`: otherwise, where
    every sampled move misses, the one that read least would be the one reinforced."""
    if not shown:
        return idle, 0.0
    share = search_probe.shown(evidence, shown)[1] / len(evidence)
    return share - price * cost / COST, share


async def anchored(run: str) -> list[types.Datum]:
    """The examples a supervised run trained on (its config.json rebuilds them), to train on again beside a stage."""
    from . import sft  # (the supervised trainer: only needed with --anchor)
    known = {f.name for f in fields(sft.Config)}
    cfg = sft.Config(**{k: v for k, v in json.load(open(ROOT / run / "config.json")).items() if k in known})
    return (await sft.material(cfg))[0]


def advantages(rewards: list[float]) -> list[float]:
    """Each sample's reward less the mean of the others of its question (zero for a question sampled once)."""
    n, total = len(rewards), sum(rewards)
    return [r - (total - r) / (n - 1) if n > 1 else 0.0 for r in rewards]


async def main(cfg: Config) -> None:
    load_dotenv(ROOT / ".env")
    out = ROOT / "runs" / "train" / cfg.run / cfg.codebase
    out.mkdir(parents=True, exist_ok=True)
    with (out / "config.json").open("x") as f:
        json.dump(asdict(cfg), f, indent=1)
    rounds = {int(r) for r in cfg.rounds.split(",")}
    pool = [q for q in map(json.loads, open(study_exam.OUT / cfg.codebase / "questions.jsonl"))
            if q.get("round", 1) in rounds]
    rng = random.Random(cfg.seed)
    service = tinker.ServiceClient()
    trainer = await service.create_training_client_from_state(cfg.from_state)
    print(f"[{cfg.codebase}] {len(pool)} practice questions (rounds {cfg.rounds}); {cfg.steps} steps of "
          f"{cfg.batch}x{cfg.group} moves, price {cfg.price}, budgets {cfg.budgets}, lr {cfg.lr}", flush=True)

    gate = asyncio.Semaphore(cfg.concurrency)
    budgets = [int(b) for b in cfg.budgets.split(",")]
    replay = await anchored(cfg.anchor) if cfg.anchor else []

    async def move(sampler, q: dict, seed: int, budget: int) -> dict:
        ids, parser = render.conversation(episode.opening(cfg.codebase, q["question"], budget), SCHEMAS)
        async with gate:
            res = await sampler.sample(prompt=types.ModelInput.from_ints(ids), num_samples=1, sampling_params=types.SamplingParams(
                max_tokens=cfg.max_tokens, temperature=1.0, stop=render.STOP, seed=seed))
        seq = res.sequences[0]
        tokens = list(seq.tokens)
        reply = render.reply(parser, tokens, turn=1)
        calls, evidence = await made(cfg.codebase, reply, budget), targets(cfg.codebase, q)
        windows = [c["window"] for c in calls if c["window"]]
        chars = sum(c["chars"] if c["window"] else FULL_READ for c in calls)  # as `credits` charges a failed call
        cost = len(tokens) + chars / CHARS / 6  # the exam's: output tokens and a sixth of the input they bring
        r, shown = reward(evidence, windows, cost, cfg.price, cfg.idle)
        return {"ids": ids, "tokens": tokens, "logprobs": [float(x) for x in seq.logprobs], "reads": len(windows),
                "chars": chars, "cost": cost, "wasted": len(calls) - len(windows), "budget": budget, "reward": r,
                "shown": shown, "id": q["id"], "windows": windows, "thinking": reply.get("reasoning_content") or "",
                "each": credits(evidence, calls, tokens, cfg.price) if windows and cfg.credit == "read" else None,
                "calls": [c["function"]["arguments"] for c in reply.get("tool_calls") or []],
                "text": (reply.get("content") or "")[:300]}

    def datum(m: dict, advantage: float) -> types.Datum | None:
        """The move with a reward on its tokens: each named place's own (credits), or failing that the move's
        advantage over the question's other moves spread over all its tokens, so that every sampled move weighs the
        same however long it is (a completion that reads nothing and starts an answer is five times a move's length)."""
        full, n = m["ids"] + m["tokens"], len(m["ids"]) - 1
        each = m["each"] or [advantage * MOVE_TOKENS / len(m["tokens"])] * len(m["tokens"])
        return types.Datum(model_input=types.ModelInput.from_ints(full[:-1]), loss_fn_inputs=dict(
            target_tokens=full[1:], logprobs=[0.0] * n + m["logprobs"], advantages=[0.0] * n + each)) if any(each) else None

    for step in range(1, cfg.steps + 1):
        t0 = time.time()
        if (step - 1) % cfg.refresh == 0:  # the loss corrects for the few steps a snapshot is behind
            sampler = await trainer.save_weights_and_get_sampling_client(name=f"step-{step - 1}")
        batch = rng.sample(pool, min(cfg.batch, len(pool)))
        asked = [(q, rng.choice(budgets) if len(budgets) > 1 else budgets[0]) for q in batch]  # one budget a question
        groups = await asyncio.gather(*(asyncio.gather(*(move(sampler, q, rng.randrange(2**30), k) for _ in range(cfg.group)))
                                        for q, k in asked))
        data = [d for g in groups for m, a in zip(g, advantages([m["reward"] for m in g])) if m["tokens"]
                if (d := datum(m, a)) is not None]
        if data:  # gradients add up until the optimizer step: the stage's own, and the anchor's supervised ones
            passes = [trainer.forward_backward(data, "importance_sampling")]
            if replay:
                passes.append(trainer.forward_backward(rng.sample(replay, min(cfg.anchors, len(replay))), "cross_entropy"))
            update = trainer.optim_step(types.AdamParams(learning_rate=cfg.lr))
            for forward in passes:
                await forward
            await update
        moves = [m for g in groups for m in g]
        row = {"step": step, "reward": statistics.fmean(m["reward"] for m in moves),
               "shown": statistics.fmean(m["shown"] for m in moves), "reads": statistics.fmean(m["reads"] for m in moves),
               "chars": statistics.fmean(m["chars"] for m in moves), "cost": statistics.fmean(m["cost"] for m in moves),
               "wasted": statistics.fmean(m["wasted"] for m in moves),
               "no_read": statistics.fmean(m["reads"] == 0 for m in moves),
               "hits": sum(any(search_probe.shown([e], [w])[1] for e in targets(cfg.codebase, q)) for g, (q, _) in
                           zip(groups, asked) for m in g for w in m["windows"]) / max(1, sum(m["reads"] for m in moves)),
               "by_read": statistics.fmean(m["each"] is not None for m in moves), "trained": len(data),
               "seconds": time.time() - t0}
        with open(out / "metrics.jsonl", "a") as f:
            f.write(json.dumps(row) + "\n")
        with open(out / "rollouts.jsonl", "a") as f:  # what was sampled and how it was rewarded, for reading
            for g in groups[:ROLLOUTS]:
                f.write(json.dumps({"step": step, "id": g[0]["id"], "moves": [
                    {k: m[k] for k in ("reward", "shown", "reads", "wasted", "budget", "cost", "chars", "windows", "calls",
                                       "thinking", "text")} for m in g]}) + "\n")
        print(f"[{cfg.codebase}] step {step}/{cfg.steps}: reward {row['reward']:.3f}, evidence shown {row['shown']:.0%}, "
              f"{row['reads']:.1f} reads of which {row['hits']:.0%} show evidence, {row['wasted']:.2f} calls for nothing, "
              f"cost {row['cost']:,.0f}, no read {row['no_read']:.0%}, {row['seconds']:.0f} s", flush=True)
    saved = await trainer.save_weights_for_sampler(name=f"{cfg.run}-{cfg.codebase}", ttl_seconds=cfg.ttl_days * 86400)
    state = (await trainer.save_state(name=f"{cfg.run}-{cfg.codebase}-state", ttl_seconds=cfg.ttl_days * 86400)).path \
        if cfg.save_state else None
    with open(out / "checkpoints.jsonl", "a") as f:
        f.write(json.dumps({"step": cfg.steps, "sampler": saved.path, "ttl_days": cfg.ttl_days}
                           | ({"state": state} if state else {})) + "\n")
    try:  # the step snapshots are not kept (storage is limited)
        rest = service.create_rest_client()
        mine = saved.path.split("/sampler_weights/")[0]
        for c in (await rest.list_user_checkpoints_async(limit=200)).checkpoints:
            if c.tinker_path.startswith(mine + "/sampler_weights/step-"):
                await rest.delete_checkpoint_from_tinker_path_async(c.tinker_path)
    except Exception as exc:  # a snapshot left behind is not worth failing the run for
        print(f"[{cfg.codebase}] snapshots not cleaned up: {type(exc).__name__}", flush=True)
    print(f"[{cfg.codebase}] done; checkpoint {saved.path}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("codebase", choices=list(CORPORA))
    for name, value in asdict(Config(codebase="", run="", from_state="")).items():
        if isinstance(value, bool):
            p.add_argument(f"--{name.replace('_', '-')}", action="store_true")
        elif name != "codebase":
            p.add_argument(f"--{name.replace('_', '-')}", type=type(value), default=value, required=value == "")
    asyncio.run(main(Config(**vars(p.parse_args()))))
