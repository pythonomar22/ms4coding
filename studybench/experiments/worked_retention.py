"""Test behavioral retention and supervised-target likelihood in the saved answer-only adapters."""

import argparse
import asyncio
import fcntl
import gzip
import json
import math

import tinker
from dotenv import load_dotenv
from tinker import types
from tml_renderers.parse_errors import ParseError

from ..config import MODEL, ROOT
from ..practice import mutation
from . import agreement, effort_pool, worked
from ..train import dependence, grade, render
from .opening_query import freeze, ledger

OUT = ROOT / "runs/train/worked-retention-v1"
MODELS = ("base", "verified", "unfiltered")
FORMATS = ("ordinary", "prefill")
DRAWS = 2


def decoded_reply(parser, header, tokens, cut):
    stream = header + tokens
    if not cut or not header:
        return render.reply(parser, stream)
    # Complete the open native part when possible. A single split at the first text
    # header would include later private reasoning in a program graded as visible.
    try:
        messages = parser.parse_tokens(stream).messages
    except ParseError as exc:
        messages = render.partial_messages(parser, stream, exc)
    parts = [
        d
        for m in messages
        for d in render.chat.OpenAIMessage.to_openai_chat_dicts(
            render.chat.OpenAIMessage.from_messages([m])
        )
    ]
    return {
        "content": "".join(render.text_of(d.get("content")) for d in parts),
        "reasoning_content": "".join(
            render.text_of(d.get("reasoning_content")) for d in parts
        ),
        "tool_calls": [tc for d in parts for tc in d.get("tool_calls") or []],
    }


def prepare(name):
    source, tasks, prompts, prefix, witnesses = effort_pool.setup(name)
    pairs, prior = worked.dataset(name)
    tasks = {k: t for k, t in tasks.items() if k in pairs}
    if not tasks or prior["pool_sha256"] != source["pool_sha256"]:
        raise ValueError("Mismatched training source")
    models = {"base": MODEL}
    for arm in MODELS[1:]:
        root = ROOT / "runs/train" / worked.label(arm, 0) / name
        cfg = json.loads((root / "config.json").read_text())
        checkpoint = json.loads((root / "checkpoint.json").read_text())
        if (
            cfg["bundle_sha256"] != prior["bundle_sha256"]
            or cfg["order"] != list(dict.fromkeys(cfg["order"]))
            or set(cfg["order"]) != pairs.keys()
        ):
            raise ValueError(
                "Archived training population differs from the exact token bundle"
            )
        models[arm] = checkpoint["sampler"]
    records = {}
    for k in tasks:
        p = pairs[k]
        for index, b in enumerate((0, 5)):
            context, parser = prompts[k, b, 900]
            if p.contexts[index] != context + worked.HEADER:
                raise ValueError("Forced-answer context differs from SFT")
            for target in p.texts.values():
                text = render.TOKENIZER.decode(target[: -len(worked.END)])
                if render.reply(parser, worked.HEADER + target)["content"] != text:
                    raise ValueError(
                        "Stored answer failed the forced-header parse round trip"
                    )
        records[k] = {
            "identical_targets": p.record["identical_text"],
            "views": source["tasks"][k]["views"],
            "multi": source["tasks"][k]["multi"],
            "verified_target_sha256": effort_pool.token_digest(p.texts["verified"]),
        }
    cfg = {
        "models": models,
        "tasks": records,
        "pool_sha256": source["pool_sha256"],
        "bundle_sha256": prior["bundle_sha256"],
        "formats": list(FORMATS),
        "header": worked.HEADER,
        "draws": DRAWS,
        "effort": 900,
        "temperature": 1,
        "window": agreement.WINDOW,
        "cap": agreement.CAP,
    }
    freeze(OUT / name / "config.json", cfg)
    return cfg, tasks, prompts, prefix, witnesses, pairs


def sample_path(root, k, b, model, fmt, i):
    return root / "samples" / f"{dependence.digest(k)}-{b}-{model}-{fmt}-{i}.json.gz"


async def gather_logged(jobs):
    async def run(key, job):
        try:
            await job
        except Exception as e:
            print(f"{key}: {type(e).__name__}: {e}", flush=True)
            raise

    results = await asyncio.gather(
        *(run(key, job) for key, job in jobs), return_exceptions=True
    )
    for result in results:
        if isinstance(result, BaseException):
            raise result


async def collect(name, service):
    root = OUT / name
    (root / "samples").mkdir(parents=True, exist_ok=True)
    with (root / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        cfg, tasks, prompts, prefix, witnesses, pairs = prepare(name)
        source = effort_pool.OUT / name
        original = {
            (r["task"], r["budget"], r["draw"]): r
            for r in map(json.loads, (source / "scores.jsonl").read_text().splitlines())
            if r["task"] in tasks and r["effort"] == 900 and r["draw"] < DRAWS
        }
        base_keys = {(k, b, i) for k in tasks for b in (0, 5) for i in range(DRAWS)}
        if original.keys() != base_keys:
            raise ValueError("Incomplete ordinary base comparison")
        grid = {
            (k, b, m, f, i) for k, b, i in base_keys for m in MODELS for f in FORMATS
        }
        log_grid = {(k, b, m) for k in tasks for b in (0, 5) for m in MODELS}
        dest = root / "scores.jsonl"
        nll_file = root / "likelihoods.jsonl"
        done = ledger(dest, ["task", "budget", "model", "format", "draw"], grid)
        scored = ledger(nll_file, ["task", "budget", "model"], log_grid)
        needed = {m for _, _, m in log_grid - scored.keys()}
        for k, b, m, f, i in grid - done.keys():
            if (m != "base" or f != "ordinary") and not sample_path(
                root, k, b, m, f, i
            ).exists():
                needed.add(m)
        models = sorted(needed)
        if models and service is None:
            raise ValueError(
                "A saved sample or likelihood is missing in the offline pass"
            )
        samplers = dict(
            zip(
                models,
                await asyncio.gather(
                    *(
                        service.create_sampling_client(base_model=MODEL)
                        if m == "base"
                        else service.create_sampling_client(model_path=cfg["models"][m])
                        for m in models
                    )
                ),
                strict=True,
            )
        )
        local = asyncio.Semaphore(2)

        async def nll(k, b, model):
            context = pairs[k].contexts[0 if b == 0 else 1]
            target = pairs[k].texts["verified"]
            res = await samplers[model].compute_logprobs(
                types.ModelInput.from_ints(context + target),
                prompt_logprobs_last_n=len(target),
            )
            values = [float(x) for x in res[-len(target) :]]
            if len(values) != len(target) or not all(map(math.isfinite, values)):
                raise ValueError("Incomplete supervised-target scores")
            agreement.append(
                nll_file,
                {
                    "task": k,
                    "budget": b,
                    "model": model,
                    "tokens": len(target),
                    "nll_sum": -math.fsum(values),
                    "input_tokens": len(context) + len(target),
                    "target_sha256": effort_pool.token_digest(target),
                },
            )

        async def one(k, b, model, fmt, i):
            base = original[k, b, i]
            ids, parser = prompts[k, b, 900]
            header = worked.HEADER if fmt == "prefill" else []
            context = ids + header
            seed = cfg["tasks"][k]["views"][str(b)]["seeds"][i]
            reused = model == "base" and fmt == "ordinary"
            path = (
                effort_pool.artifact(source, k, b, 900, i)
                if reused
                else sample_path(root, k, b, model, fmt, i)
            )
            if path.exists():
                with gzip.open(path, "rt") as f:
                    saved = json.load(f)
                tokens, cut = saved["tokens"], saved["truncated"]
            else:
                if reused:
                    raise ValueError("Archived base completion missing")
                result = await samplers[model].sample(
                    prompt=types.ModelInput.from_ints(context),
                    num_samples=1,
                    sampling_params=types.SamplingParams(
                        temperature=1,
                        max_tokens=min(agreement.CAP, agreement.WINDOW - len(context)),
                        stop=render.STOP,
                        seed=seed,
                    ),
                )
                seq = result.sequences[0]
                tokens, cut = list(seq.tokens), seq.stop_reason != "stop"
                effort_pool.write_tokens(path, tokens, cut)
            message = decoded_reply(parser, header, tokens, cut)
            answer = message["content"]
            answer_hash = dependence.digest(answer)
            token_hash = effort_pool.token_digest(tokens)
            pi, po = prefix[k, b]
            cost = (pi + len(context)) / 6 + po + len(tokens)
            if reused:
                if (
                    base["answer_sha256"],
                    base["tokens_sha256"],
                    base["cost"],
                    base["seed"],
                    base["truncated"],
                ) != (answer_hash, token_hash, cost, seed, cut):
                    raise ValueError("Archived base result or cost differs from replay")
                g = {
                    key: base[key]
                    for key in ("has_program", "ran", "passed", "exit")
                    if key in base
                }
                audit = base["audit"]
            else:
                async with local:
                    g = await grade.score(
                        name, answer, tasks[k].hidden, tasks[k].expected
                    )
                    audit = await dependence.audit(
                        tasks[k], {**g, "answer": answer}, witnesses[k]
                    )
            r = {
                "task": k,
                "budget": b,
                "model": model,
                "format": fmt,
                "draw": i,
                "seed": seed,
                "reused": reused,
                "input_tokens": len(context),
                "output_tokens": len(tokens),
                "cost": cost,
                "empty": not answer.strip(),
                "truncated": cut,
                "tool_reply": bool(message.get("tool_calls")),
                "normal_end": tokens[-len(worked.END) :] == worked.END,
                "tokens_sha256": token_hash,
                "answer_sha256": answer_hash,
                "calibrated": witnesses[k]["status"] == "calibrated",
                **g,
                "audit": {
                    field: audit[field]
                    for field in ("status", "flags", "verified_credit")
                },
            }
            agreement.append(dest, r)
            done[k, b, model, fmt, i] = r
            if len(done) % 100 == 0 or len(done) == len(grid):
                print(f"{name}: graded {len(done)} of {len(grid)}", flush=True)

        jobs = [(key, nll(*key)) for key in sorted(log_grid - scored.keys())]
        jobs.extend(
            (key, one(*key))
            for key in sorted(
                grid - done.keys(),
                key=lambda k: agreement.seed("retention-order", name, *k),
            )
        )
        print(
            f"{name}: {len(grid)} behavioral comparisons, {len(log_grid)} likelihood replays, {len(tasks)} practiced questions",
            flush=True,
        )
        await gather_logged(jobs)
        if (
            len(ledger(nll_file, ["task", "budget", "model"], log_grid))
            != len(log_grid)
            or done.keys() != grid
        ):
            raise ValueError("Incomplete retention experiment")


async def main(manifest_only, cached_only=False):
    if manifest_only:
        for name in agreement.REPOS:
            cfg, *_ = prepare(name)
            print(name, len(cfg["tasks"]))
        return
    load_dotenv(ROOT / ".env")
    service = None if cached_only else tinker.ServiceClient()
    try:
        await gather_logged([(n, collect(n, service)) for n in agreement.REPOS])
    finally:
        mutation.Copies.remove_all()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest-only", action="store_true")
    p.add_argument(
        "--cached-only",
        action="store_true",
        help="Grade saved replies without contacting Tinker",
    )
    args = p.parse_args()
    asyncio.run(main(args.manifest_only, args.cached_only))
