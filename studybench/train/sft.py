"""Supervised study: fine-tune Inkling 2 Mini on its own study material (one LoRA per codebase).

usage: ./run.sh sft <codebase> --run <name> [--epochs 3 --lr 4e-4 --rank 32 --batch 128 --seed 0 --ttl-days 7]
-> runs/train/<run>/<codebase>/{config.json, metrics.jsonl, eval.jsonl, checkpoints.jsonl}

The defaults are the recipe (study-f2, frozen 2026-11-28): the notes and the practice exam (study_set) as exam
conversations, cross-entropy on the assistant turns only (render.sft), three epochs, one Adam step per batch of 128,
learning rate 4e-4 falling linearly to a tenth. The short examples (where code is, what a fact says: a few hundred
tokens each) are shown three times an epoch (DOSE): nine exposures taught the opening search move to find 47% of a
new question's evidence where three found 32%; the long answer conversations are shown once an epoch.
For a codebase too large to study whole in one run: --units 1500 --per-unit 3 --per-question 1 (OpenClaw).
After every epoch the loss is measured on a fixed sample of training examples (and on the held-out share, if any).
The sampler weights are saved (1.5 GB at rank 32, with a time to live); the training state, to go on from, only
with --save-state (4.4 GB a copy). --from-state starts from such a state instead of a new LoRA.
"""
import argparse
import asyncio
import hashlib
import json
import random
import time
from dataclasses import asdict, dataclass

import tinker
from dotenv import load_dotenv
from tinker import types

from ..config import MODEL, ROOT
from . import render, study_set

MAX_TOKENS = 20_000   # longer examples are skipped (at 12,000, 7% of commerce's practice-exam conversations were)
SHORT = ("exam-search", "note-search", "note-situation", "note-question", "note-what", "note-where")
DOSE = ",".join(f"{kind}=3" for kind in SHORT)  # times an epoch shows each short example
PROBE = 96            # training examples whose loss is tracked each epoch


@dataclass
class Config:
    codebase: str
    run: str
    epochs: int = 3
    lr: float = 4e-4
    rank: int = 32
    batch: int = 128           # examples per optimizer step
    batch_tokens: int = 0      # instead: fill each step up to this many tokens (a step takes ~10 s up to ~250K)
    seed: int = 0
    ttl_days: int = 7          # the saved sampler weights expire after this long
    effort: int = render.EFFORT
    limit: int = 0             # train on only this many examples (a smoke test)
    sources: str = "notes,exam"  # which study material; also: facts, contracts (the practice pipeline's catalog)
    holdout: float = 0.0       # share of the material kept out of training, to measure a held-out loss
    challenge: bool = False    # keep out everything about the challenge practice tasks' definitions
    units: int = 0             # a large codebase: notes' facts from only this many most-referenced units (0: all)
    per_unit: int = 0          # ... and only each unit's first facts (0: all)
    per_question: int = 0      # verified answers studied per practice exam question (0: all)
    kinds: str = ""            # train on only these kinds of example, e.g. "exam-search,note-where" (empty: all)
    dose: str = DOSE           # times an epoch shows each example of a kind, "kind=n,..." (a kind not named: once)
    save_every: int = 0        # also save the sampler weights every this many epochs (0: only at the end)
    think_cap: int = 0         # characters of an answer's thinking that are studied, whole sentences (0: all)
    wide_answers: bool = False  # also study the verified answers of wide practice questions (not in study-f2)
    recite: int = 0            # closed-book thinking recalls up to this many studied facts first (0: study-f2)
    rounds: int = 1            # writings of the practice exam that are studied (study-f2: the first)
    worked: bool = False       # the practice exam's answers are the worked ones (study_work.py), not study_exam's
    tidy: bool = False         # search moves read no window twice
    alternates: str = ""       # label of the student's own sampled moves (study_moves.py): moves read five places
    spread: bool = False       # under --per-unit, facts evenly apart in the unit instead of its first ones
    sieve: bool = False        # with --worked: study only rows study_work.sound accepts; closed-book thinking names
                               # the question's own code only
    flow: bool = False         # an answer's opening move reads what its program ran (study_flow.py), not the lines
                               # the question's writer named
    flows: bool = False        # also study the questions and answers written along flows (study_flow work)
    derived: str = ""          # with --worked: label of the answers whose thinking is the teacher's own reasoning
                               # (study_work --real -> worked-real), studied as the with-tools answers instead
    look: str = ""             # label of second-look examples to study as well (study_look.py)
    moves: bool = False        # with --derived: a worked answer without a derived version is studied as far as its
                               # opening move, so only final turns differ from the recipe without --derived
    settled: bool = False      # with --derived: an answer whose thinking leaves a value to the program is not studied
    answers_file: str = ""     # the verified answers' file in the study folder, when not the recipe's own
                               # (worked.jsonl): e.g. worked-more.jsonl, the round-1 questions answered on 12-05
    dense: int = 0             # the dense notes (study_dense.py) are studied too, and closed-book thinking recalls
                               # up to this many of them about a question's evidence instead of --recite notes
    dense_notes: str = ""      # a dense notes file whose facts are studied with nothing else changed (the recall
                               # stays --recite of the notes' own); with --dense, the file --dense reads
    partial: int = 0           # with --dense: a verified answer also studied after a move that read half its
                               # evidence, its thinking recalling up to this many dense facts about the rest
    taught: str = ""           # label of on-policy teaching to study as well (study_teach.py), as `exam-taught`
    aims: bool = False         # an opening move's thinking goes through what the question asks, a place for each
                               # (study_aim.py), instead of listing the places
    wide_reads: int = 0        # the search practice's opening moves read windows of this many lines (0: 150)
    searched: str = ""         # label of the student's own search phases chosen by what they found
                               # (study_search.py), studied as `exam-searched`
    taught_moves: bool = True  # with --taught: False studies the taught answer turns only, not the teacher's moves
    best_runs: bool = False    # with --best: only answers whose program ran in the sandbox (study_best.chosen)
    best_final: bool = False   # with --best: only the answer turn is trained, the search before it being context
                               # (the form for a long budget: study_best.examples)
    points: int = 0            # with --recite: closed-book thinking recites the question's own points (what the
                               # model wrote a full answer must establish) in place of the notes' facts, and the
                               # questions of the writings after --rounds, up to this one, are studied that way too
                               # (closed book, as thinking; 12-10)
    code: int = 0              # with --recite: closed-book thinking quotes the deciding lines themselves, up to this
                               # many, in place of the notes' facts (12-11) ...
    code_rounds: int = 0       # ... and the questions of the writings after --rounds, up to this one, likewise
    unread: int = 0            # a writing of the practice exam left out of --points and --code-rounds (kept unstudied)
    taught_points: bool = False  # with --taught: a taught final turn opens with the practice question's own points
                               # as a check-list, before the teacher's reasoning (12-11)
    taught_verified: bool = False  # with --taught: the teacher's answers made to run (study_verify.py) are studied
                               # as the text of its final turns, after the taught reasoning
    best: str = ""             # label of the student's own answers scored by Inkling as the exam's are
                               # (study_best.py): of each question the one ranked first, studied as `exam-best`
    steady: str = ""           # label of the student's own low-temperature answers to unstudied questions
                               # (study_steady.py), studied whole as `exam-steady`
    voted: str = ""            # label of the student's sampled opening moves on unstudied questions (study_moves.py):
                               # an opening move that reads the windows they asked for most, as `exam-voted`
    taught_recall: int = 0     # with --taught: a taught answer turn's thinking opens with up to this many studied
                               # facts about deciding lines that no read showed, then the teacher's reasoning
    replay: int = 0            # with --taught: of the recipe's other examples only this many, drawn by the seed
                               # (0: all of them); they hold what the stage is not meant to change
    hold: str = ""             # with --replay: kinds kept whole beside the draw. The first pilot drew 300 of all
                               # kinds, about 20 of them closed-book answers, and the taught long thinking spread
                               # to the closed book (direct 24.0% @ 8,252 against 27.6% @ 2,580 on set a)
    max_tokens: int = MAX_TOKENS  # longer examples are skipped (a taught answer with its thinking runs past 20,000)
    from_state: str = ""       # go on from a saved training state (tinker://...) instead of a new LoRA
    save_state: bool = True    # also save the training state at the end, to go on from (4.4 GB at rank 32). On by
                               # default since 2026-12-04: a later stage (policy gradient, distillation) can only
                               # continue from a state, and the second-look adapter had to be trained again for it
    dry_run: bool = False      # build the material, print its size and digest, train nothing
    base_model: str = MODEL


def datum(example: study_set.Example, effort: int, most: int = MAX_TOKENS) -> types.Datum | None:
    ids, weights = render.sft(example.messages, example.tools, effort, example.thinking_only)
    if len(ids) > most:
        return None
    return types.Datum(model_input=types.ModelInput.from_ints(ids[:-1]),
                       loss_fn_inputs={"target_tokens": ids[1:], "weights": weights[1:]})


def batches(order: list[types.Datum], size: int, tokens: int = 0) -> list[list[types.Datum]]:
    """The examples in order, cut into optimizer steps: `size` examples each, or with `tokens` as many as fit in that
    many tokens (a codebase of short examples then takes fewer, fuller steps: a step's time is the clock's, not
    its tokens')."""
    if not tokens:
        return [order[i:i + size] for i in range(0, len(order), size)]
    out, current, held = [], [], 0
    for d in order:
        n = len(d.loss_fn_inputs["weights"].data)
        if current and held + n > tokens:
            out.append(current)
            current, held = [], 0
        current.append(d)
        held += n
    return out + [current] if current else out


def trained(d: types.Datum) -> float:
    return float(sum(d.loss_fn_inputs["weights"].data))


def loss(batch: list[types.Datum], result) -> float:
    """Mean negative log-likelihood per trained token."""
    total = 0.0
    for d, out in zip(batch, result.loss_fn_outputs, strict=True):
        total -= sum(lp * w for lp, w in zip(out["logprobs"].data, d.loss_fn_inputs["weights"].data, strict=True))
    return total / sum(map(trained, batch))


async def measure(trainer, data: list[types.Datum], size: int = 64) -> float:
    """Loss on examples without training on them."""
    chunks = [data[i:i + size] for i in range(0, len(data), size)]
    results = [await trainer.forward(c, "cross_entropy") for c in chunks]
    return sum(loss(c, r) * sum(map(trained, c)) for c, r in zip(chunks, results)) / sum(map(trained, data))


async def material(cfg: Config) -> tuple[list[types.Datum], list[types.Datum], int]:
    """(what the run trains on, each example as often as its dose; what it holds out; examples too long to use)."""
    examples = await study_set.examples(cfg.codebase, tuple(cfg.sources.split(",")), cfg.holdout, cfg.challenge,
                                        cfg.units, cfg.per_unit, cfg.per_question, cfg.think_cap, cfg.wide_answers,
                                        cfg.recite, cfg.rounds, cfg.worked, cfg.tidy, cfg.alternates, cfg.spread,
                                        cfg.sieve, cfg.flow, cfg.flows, cfg.derived, cfg.look, cfg.moves, cfg.settled,
                                        cfg.taught, cfg.answers_file, cfg.dense, cfg.partial, cfg.dense_notes,
                                        cfg.taught_recall, cfg.aims, cfg.wide_reads, cfg.searched, cfg.taught_moves, cfg.voted, cfg.steady, cfg.best, cfg.best_runs,
                                        cfg.best_final, cfg.taught_verified, cfg.points, cfg.taught_points, cfg.code,
                                        cfg.code_rounds, cfg.unread)
    kinds = set(filter(None, cfg.kinds.split(",")))
    dose = {kind: int(n) for kind, n in (item.split("=") for item in filter(None, cfg.dose.split(",")))}
    examples = [e for e in examples if not kinds or e.kind in kinds]
    if cfg.replay:
        whole = {"exam-taught", *filter(None, cfg.hold.split(","))}
        rest = [e for e in examples if e.kind not in whole and not e.held_out]
        drawn = set(map(id, random.Random(cfg.seed).sample(rest, min(cfg.replay, len(rest)))))
        examples = [e for e in examples if e.kind in whole or e.held_out or id(e) in drawn]
    pairs = [(e, d) for e in examples if (d := datum(e, cfg.effort, cfg.max_tokens)) is not None]
    return ([d for e, d in pairs if not e.held_out for _ in range(dose.get(e.kind, 1))],
            [d for e, d in pairs if e.held_out], len(examples) - len(pairs))


def digest(data: list[types.Datum]) -> str:
    """A fingerprint of the material (tokens and loss weights of every example, in order): two runs that study the
    same thing have the same one."""
    h = hashlib.sha256()
    for d in data:
        h.update(json.dumps([d.model_input.to_ints(), d.loss_fn_inputs["weights"].tolist()]).encode())
    return h.hexdigest()[:16]


async def main(cfg: Config) -> None:
    load_dotenv(ROOT / ".env")
    if cfg.dry_run:
        train, held, too_long = await material(cfg)
        print(json.dumps({"examples": len(train), "tokens": sum(len(d.loss_fn_inputs["weights"].data) for d in train),
                          "trained": round(sum(map(trained, train))), "held_out": len(held), "too_long": too_long,
                          "digest": digest(train)}))
        return
    out = ROOT / "runs" / "train" / cfg.run / cfg.codebase
    out.mkdir(parents=True, exist_ok=True)
    with (out / "config.json").open("x") as f:
        json.dump(asdict(cfg), f, indent=1)

    def log(name: str, row: dict):
        with open(out / name, "a") as f:
            f.write(json.dumps(row) + "\n")

    train, held, too_long = await material(cfg)
    rng = random.Random(cfg.seed)
    if cfg.limit:
        train = rng.sample(train, cfg.limit)
    probe = rng.sample(train, min(PROBE, len(train)))
    plan = [batches(rng.sample(train, len(train)), cfg.batch, cfg.batch_tokens) for _ in range(cfg.epochs)]
    steps = sum(map(len, plan))
    print(f"[{cfg.codebase}] {len(train)} training examples ({sum(len(d.loss_fn_inputs['weights'].data) for d in train):,} "
          f"tokens, {sum(map(trained, train)):,.0f} trained), {len(held)} held out, {too_long} too long; "
          f"{steps} steps of " + (f"{cfg.batch_tokens:,} tokens" if cfg.batch_tokens else str(cfg.batch))
          + f", rank {cfg.rank}, lr {cfg.lr}", flush=True)

    service = tinker.ServiceClient()
    # a state goes on under --base-model (the free id by default, as before; the paid id has no training limit)
    trainer = await (service.create_training_client_from_state(cfg.from_state, base_model=cfg.base_model)
                     if cfg.from_state else
                     service.create_lora_training_client(base_model=cfg.base_model, rank=cfg.rank, seed=cfg.seed))
    t0 = time.time()
    held_loss = lambda: measure(trainer, held) if held else asyncio.sleep(0, result=None)  # noqa: E731
    log("eval.jsonl", {"epoch": 0, "held_out": await held_loss(), "train_probe": await measure(trainer, probe)})
    step = 0
    for epoch, epoch_batches in enumerate(plan, 1):
        for batch in epoch_batches:
            lr = cfg.lr * (1 - 0.9 * step / steps)
            ts = time.time()
            forward = trainer.forward_backward(batch, "cross_entropy")  # queued together: one training-clock cycle
            update = trainer.optim_step(types.AdamParams(learning_rate=lr))
            result = await forward
            await update
            step += 1
            row = {"step": step, "epoch": epoch, "loss": loss(batch, result), "lr": lr, "examples": len(batch),
                   "tokens": sum(len(d.loss_fn_inputs["weights"].data) for d in batch),
                   "seconds": time.time() - ts, "elapsed": time.time() - t0}
            log("metrics.jsonl", row)
            if step % 10 == 0 or step == steps:
                print(f"[{cfg.codebase}] step {step}/{steps} epoch {epoch}: loss {row['loss']:.3f}, lr {lr:.1e}, "
                      f"{row['tokens'] / row['seconds']:,.0f} tok/s", flush=True)
        row = {"epoch": epoch, "held_out": await held_loss(), "train_probe": await measure(trainer, probe)}
        log("eval.jsonl", row)
        print(f"[{cfg.codebase}] epoch {epoch}: training-probe loss {row['train_probe']:.3f}"
              + (f", held-out loss {row['held_out']:.3f}" if held else ""), flush=True)
        if epoch == cfg.epochs or (cfg.save_every and epoch % cfg.save_every == 0):
            name = f"{cfg.run}-{cfg.codebase}" + ("" if epoch == cfg.epochs else f"-e{epoch}")
            saved = await trainer.save_weights_for_sampler(name=name, ttl_seconds=cfg.ttl_days * 86400)
            log("checkpoints.jsonl", {"step": step, "epoch": epoch, "sampler": saved.path,
                                      "exam_model": f"{cfg.base_model};{saved.path}", "ttl_days": cfg.ttl_days})
    if cfg.save_state:
        state = await trainer.save_state(name=f"{cfg.run}-{cfg.codebase}-state", ttl_seconds=cfg.ttl_days * 86400)
        log("checkpoints.jsonl", {"step": step, "epoch": cfg.epochs, "state": state.path, "sampler": saved.path,
                                  "ttl_days": cfg.ttl_days})
    print(f"[{cfg.codebase}] done in {time.time() - t0:.0f}s; checkpoint {saved.path}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("codebase", choices=list(study_set.CODEBASES))
    defaults = Config(codebase="", run="")
    for name, value in asdict(defaults).items():
        if isinstance(value, bool):
            p.add_argument(f"--{name.replace('_', '-')}", action=argparse.BooleanOptionalAction, default=value)
        elif name != "codebase":
            p.add_argument(f"--{name.replace('_', '-')}", type=type(value), default=value, required=name == "run")
    asyncio.run(main(Config(**vars(p.parse_args()))))
