"""On-policy self-distillation (OPSD) on the practice tasks of one codebase.

Per step: BATCH training tasks x GROUP samples from the current student (the practice prompt alone); the same base
model, shown the task's source code (data.Task.teacher), scores every sampled token; the advantage of a token is
minus its reverse KL, log p_student - log p_teacher (clipped); Tinker's importance-sampling loss; one Adam step.
This is Thinking Machines' on-policy distillation with the studied model as its own teacher: no other model writes
or judges anything (valid machine studying).

Two settings (Config.budget): closed book (budget -1, the practice prompt with no tools), and exam-style (budget
>= 0: the task played as an exam question with that many tool calls, episode.play). Exam-style, each model call of an
episode is one training sequence: its prompt as rendered (tool outputs are prompt, never trained on) and the sampled
completion; the teacher scores every completion token with the same conversation and the task's source added to its
system prompt (episode.teacher_prompts).

Monitors, per step (metrics.jsonl): reverse KL (all, thinking, answer), student and teacher log-probabilities,
completion length (thinking, answer), share cut off at max_tokens, hidden-case pass rate of the sampled programs,
the gap between the sampling and the trained policy's log-probabilities, loss, advantage clipping, seconds. On the
watch tasks (never trained on), at the start, every WATCH_EVERY steps and at the end (watch.jsonl): the same for the
student, and at the start the teacher's own pass rate (whether the privileged context helps at all). Alarms
(ALARMS) stop the run, save a checkpoint and say why.
-> runs/train/<run>/<codebase>/{config.json, metrics.jsonl, rollouts.jsonl, watch.jsonl, alarms.jsonl, checkpoints.jsonl,
   summary.md}; a live view: ./run.sh train-dashboard
"""
import asyncio
import hashlib
import json
import math
import random
import re
import statistics
import time
from dataclasses import asdict, dataclass

import tinker
from dotenv import load_dotenv
from tinker import types

from ..config import MODEL, ROOT
from . import data, episode, evidence, grade, render

mean = lambda xs: statistics.fmean(xs) if xs else float("nan")  # noqa: E731
PRIVILEGED = "\n\nFor this question you are also shown the source code it depends on:\n\n"  # exam-style teacher
TOOL_CALL = re.compile(r'\w+\{"name"|"args"\s*:\s*\{"command"')  # a tool call written out as text (none are offered)


@dataclass
class Config:
    codebase: str
    run: str
    steps: int = 4
    batch: int = 4             # training tasks per step
    group: int = 2             # samples per task
    rank: int = 32             # LoRA rank
    lr: float = 1e-4
    max_tokens: int = 40_000   # per sampled completion (students run 15-17K, teachers up to 27K: smoke-1)
    window: int = 65_536       # the free tier's limit on teacher prompt + completion
    temperature: float = 1.0
    watch: int = 6             # watch tasks evaluated (1 sample each)
    watch_every: int = 2
    clip: float = 5.0          # |advantage| cap per token
    sample_timeout: float = 1800.0  # seconds before a sample is abandoned (counted; an alarm when many)
    heartbeat: float = 60.0    # seconds between progress lines (heartbeat.jsonl)
    seed: int = 0
    base_model: str = MODEL    # the free Inkling 2 Mini: training and sampling at no cost, 64K window
    budget: int = -1           # -1: closed book (practice prompt, no tools); >= 0: exam-style with this many tool calls
    epochs: int = 0            # when positive, use whole epochs with a short final batch
    split: str = "historical"   # grouped also excludes the challenge definitions
    supervision: str = "all"   # final: zero advantages on search turns; same forwards, prompts and teacher calls
    render_order: str = "server"


def alarms(step: int, m: dict, first: dict, w0: dict | None, w: dict | None) -> list[str]:
    """Reasons to stop now (empty: carry on)."""
    out = []
    if not all(math.isfinite(m[k]) for k in ("kl", "loss", "student_lp", "teacher_lp")):
        out.append("a non-finite metric (KL, loss or log-probability)")
    if m["policy_gap"] > 0.25:
        out.append(f"the trained policy disagrees with the sampling policy by {m['policy_gap']:.2f} nats/token "
                   "(a tokenization or bookkeeping bug)")
    if step >= 2 and m["tokens"] > 2 * first["tokens"]:
        out.append(f"answers grew from {first['tokens']:.0f} to {m['tokens']:.0f} tokens (verbosity costs expertise)")
    if step >= 2 and m["kl"] > max(0.5, 3 * first["kl"]):
        out.append(f"reverse KL to the teacher rose from {first['kl']:.3f} to {m['kl']:.3f} (diverging)")
    if step >= 1 and m["empty"] > 0.10:
        out.append(f"{m['empty']:.0%} of answers are empty (no program, not cut off): a degenerate mode such as tool "
                   "calls is taking over")
    if w and w.get("empty", 0) > 0.15:
        out.append(f"{w['empty']:.0%} of held-out answers are empty")
    if m.get("timed_out", 0) > 0.25:
        out.append(f"{m['timed_out']:.0%} of samples timed out (the sampler is stuck or far too slow)")
    if m["truncated"] > 0.5:
        out.append(f"{m['truncated']:.0%} of samples hit max_tokens")
    if w0 and w and w["passed"] < w0["passed"] - 0.25:
        out.append(f"held-out pass rate fell from {w0['passed']:.2f} to {w['passed']:.2f}")
    return out


class Run:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.dir = ROOT / "runs" / "train" / cfg.run / cfg.codebase
        self.dir.mkdir(parents=True, exist_ok=True)
        if cfg.split not in ("historical", "grouped") or cfg.supervision not in ("all", "final"):
            raise ValueError("Unknown training split or supervision mode")
        if cfg.render_order not in ("legacy", "server"):
            raise ValueError("Unknown render order")
        if cfg.epochs < 0 or min(cfg.batch, cfg.steps, cfg.group, cfg.watch_every) < 1:
            raise ValueError("Invalid training schedule")
        if cfg.supervision == "final" and cfg.budget < 0:
            raise ValueError("Turn supervision requires exam-style episodes")
        everything = data.tasks(cfg.codebase)
        self.train = (data.grouped_split(everything)[0] if cfg.split == "grouped"
                      else [t for t in everything if not t.watch])
        self.batches = math.ceil(len(self.train) / cfg.batch)
        if cfg.epochs:
            cfg.steps = cfg.epochs * self.batches
        with (self.dir / "config.json").open("x") as out:
            json.dump(asdict(cfg), out, indent=1)
        self.watch = [t for t in everything if t.watch][:cfg.watch]
        self.rng = random.Random(cfg.seed)
        self.order = self.rng.sample(self.train, len(self.train))  # one shuffle: an epoch sees every task once
        self.flight, self.done, self.phase, self.timeouts, self.unscorable = {}, 0, "setup", 0, 0

    def log(self, file: str, row: dict):
        with open(self.dir / file, "a") as f:
            f.write(json.dumps(row) + "\n")

    def batch_for_step(self, step):
        completed, within = divmod(step - 1, self.batches)
        if within == 0 and completed:
            self.rng.shuffle(self.order)
        at = within * self.cfg.batch
        batch = self.order[at:at + self.cfg.batch]
        return batch, completed + (at + len(batch)) / len(self.order)

    async def rollouts(self, sampler, teacher, task: data.Task, n: int, label: str = "", privileged: bool = False) -> list[dict]:
        """n samples on a task (of the student; with `privileged`, of the teacher answering with its context), each
        scored token by token by the teacher and graded."""
        if self.cfg.budget >= 0:
            async def complete(i):
                for _ in range(2):
                    row = await self.episode(sampler, teacher, task, label, privileged, i)
                    if row is not None:
                        return row
                raise TimeoutError(f"Timed out twice on {label} {task.id} sample {i}")
            return list(await asyncio.gather(*(complete(i) for i in range(n))))
        if privileged:
            task = data.Task(**{**task.__dict__, "prompt": task.teacher})
        t0 = time.time()
        s_ids, parser = render.prompt_tokens(task.prompt)
        t_ids, _ = render.prompt_tokens(task.teacher)
        params = types.SamplingParams(max_tokens=self.cfg.max_tokens, temperature=self.cfg.temperature, stop=render.STOP)
        key = object()
        self.flight[key] = (time.time(), n)
        try:
            res = await asyncio.wait_for(sampler.sample(prompt=types.ModelInput.from_ints(s_ids), num_samples=n,
                                                        sampling_params=params), self.cfg.sample_timeout)
        except asyncio.TimeoutError:
            self.timeouts += n
            print(f"[{self.cfg.codebase}] {label:>8} TIMED OUT after {self.cfg.sample_timeout:.0f}s  {task.id[:60]}", flush=True)
            return []
        finally:
            self.flight.pop(key, None)

        async def one(seq):
            toks, slp = list(seq.tokens), [float(x) for x in seq.logprobs]
            if len(t_ids) + len(toks) > self.cfg.window:  # the teacher cannot read this answer in its window
                self.unscorable += 1
                print(f"[{self.cfg.codebase}] {label:>8} UNSCORABLE: teacher prompt {len(t_ids)} + {len(toks)} tokens "
                      f"> {self.cfg.window}  {task.id[:50]}", flush=True)
                return None
            tlp = await teacher.compute_logprobs(types.ModelInput.from_ints(t_ids + toks), prompt_logprobs_last_n=len(toks))
            tlp = [float(x) for x in tlp[-len(toks):]]
            thinking, answer = render.parse(parser, toks)
            g = await grade.score(task.codebase, answer, task.hidden, task.expected)
            kl = [a - b for a, b in zip(slp, tlp)]
            r = {"task": task.id, "t_len": len(t_ids), "tokens": toks, "slp": slp, "tlp": tlp, "kl": kl,
                 "segments": [{"s_ids": s_ids, "tokens": toks, "slp": slp, "kl": kl}], "split": render.split_point(toks),
                 "truncated": getattr(seq, "stop_reason", "stop") != "stop", "thinking": thinking, "answer": answer, **g}
            self.done += 1
            print(f"[{self.cfg.codebase}] {label:>8} {len(toks):>6} tokens  KL {mean(r['kl']):6.3f}  passed {g['passed']:.2f}  "
                  f"{'cut ' if r['truncated'] else ''}{time.time() - t0:4.0f}s  {task.id[:60]}", flush=True)
            return r
        return [r for r in await asyncio.gather(*(one(s) for s in res.sequences)) if r is not None]

    async def episode(self, sampler, teacher, task: data.Task, label: str, privileged: bool, sample: int) -> dict | None:
        """One exam-style episode, each call's completion scored by the teacher; None when it timed out."""
        cfg, t0, extra, key = self.cfg, time.time(), PRIVILEGED + task.context, object()
        self.flight[key] = (time.time(), 1)
        try:
            ep = await asyncio.wait_for(episode.play(sampler, cfg.codebase, task.question, cfg.budget, cfg.max_tokens,
                                                     cfg.window, cfg.temperature, extra if privileged else "",
                                                     render_order=cfg.render_order, seed=int.from_bytes(hashlib.sha256(
                                                         f"{cfg.seed}|{label}|{task.id}|{sample}".encode()
                                                     ).digest()[:4], "big") % (2**30)),
                                        cfg.sample_timeout)
        except asyncio.TimeoutError:
            self.timeouts += 1
            print(f"[{cfg.codebase}] {label:>8} TIMED OUT after {cfg.sample_timeout:.0f}s  {task.id[:60]}", flush=True)
            return None
        finally:
            self.flight.pop(key, None)
        if ep.failed or not ep.calls:
            raise RuntimeError(f"Incomplete training episode on {task.id}: {ep.failed}")
        kept_chars = []
        tps = ([c.prompt for c in ep.calls] if privileged else
               episode.teacher_prompts(ep, cfg.codebase, task.question, cfg.budget, extra, cfg.window, kept_chars,
                                       render_order=cfg.render_order))

        async def score(c, tp):
            if len(tp) + len(c.tokens) > cfg.window:  # the teacher cannot read this completion in its window
                raise ValueError(f"Teacher window exceeded on {task.id}")
            tlp = await teacher.compute_logprobs(types.ModelInput.from_ints(tp + c.tokens), prompt_logprobs_last_n=len(c.tokens))
            tlp = [float(x) for x in tlp[-len(c.tokens):]]
            return {"s_ids": c.prompt, "tokens": c.tokens, "slp": c.logprobs, "tlp": tlp, "t_len": len(tp),
                    "kl": [a - b for a, b in zip(c.logprobs, tlp)]}
        segs = await asyncio.gather(*(score(c, tp) for c, tp in zip(ep.calls, tps, strict=True)))
        for i, sg in enumerate(segs):
            sg["active"] = cfg.supervision == "all" or i == len(segs) - 1
        final = segs[-1]
        answer_tokens = len(final["tokens"]) - render.split_point(final["tokens"])
        cat = lambda k: [x for sg in segs for x in sg[k]]  # noqa: E731
        g = await grade.score(cfg.codebase, ep.answer, task.hidden, task.expected)
        seen = evidence.seen(task.defs, ep.messages)
        r = {"task": task.id, "t_len": max((sg["t_len"] for sg in segs), default=0), "tokens": cat("tokens"),
             "slp": cat("slp"), "tlp": cat("tlp"), "kl": cat("kl"), "segments": segs,
             "split": len(cat("tokens")) - answer_tokens, "truncated": ep.truncated, "failed": ep.failed,
             "search_tokens": sum(len(sg["tokens"]) for sg in segs[:-1]),
             "thinking": "\n".join(m.get("reasoning_content") or "" for m in ep.messages if m["role"] == "assistant"),
             "answer": ep.answer, "tool_calls": ep.tool_calls, "cost": ep.cost, "seen_main": bool(seen[:1] == [True]),
             "sample_input_tokens": ep.input_tokens,
             "teacher_tokens": sum(len(tp) + len(c.tokens) for c, tp in zip(ep.calls, tps, strict=True)),
             "privileged_extra_tokens": sum(len(tp) - len(c.prompt) for c, tp in zip(ep.calls, tps, strict=True)),
             "shortened_teacher_calls": sum(n < len(extra) for n in kept_chars),
             "tools_used": [tc["function"]["name"] + " " + tc["function"]["arguments"][:160]
                            for m in ep.messages if m["role"] == "assistant" for tc in m.get("tool_calls", [])], **g}
        self.done += 1
        print(f"[{cfg.codebase}] {label:>8} {ep.tool_calls} tools {len(ep.calls)} calls  cost {ep.cost:>6.0f}  KL "
              f"{mean(r['kl']):6.3f}  passed {g['passed']:.2f}  {'cut ' if ep.truncated else ''}{time.time() - t0:4.0f}s  "
              f"{task.id[:60]}", flush=True)
        return r

    def datum(self, sg: dict) -> types.Datum:
        """One training sequence: the prompt (no loss) and the sampled completion (advantage = -KL per token)."""
        full, n, c = sg["s_ids"] + sg["tokens"], len(sg["s_ids"]) - 1, self.cfg.clip

        adv = [max(-c, min(c, -k)) for k in sg["kl"]] if sg.get("active", True) else [0.0] * len(sg["kl"])
        return types.Datum(model_input=types.ModelInput.from_ints(full[:-1]),
                           loss_fn_inputs=dict(target_tokens=full[1:], logprobs=[0.0] * n + sg["slp"],
                                               advantages=[0.0] * n + adv))

    @staticmethod
    def summary(rolls: list[dict]) -> dict:
        kl = [k for r in rolls for k in r["kl"]]
        return {"rollouts": len(rolls), "kl": mean(kl),
                "kl_thinking": mean([k for r in rolls for k in r["kl"][r.get("search_tokens", 0):r["split"]]]),
                "kl_search": mean([k for r in rolls for k in r["kl"][:r.get("search_tokens", 0)]]),
                "kl_answer": mean([k for r in rolls for k in r["kl"][r["split"]:]]),
                "kl_rollout_max": max((mean(r["kl"]) for r in rolls), default=float("nan")),
                "student_lp": mean([x for r in rolls for x in r["slp"]]), "teacher_lp": mean([x for r in rolls for x in r["tlp"]]),
                "tokens": mean([len(r["tokens"]) for r in rolls]),
                "thinking_tokens": mean([r["split"] - r.get("search_tokens", 0) for r in rolls]),
                "search_tokens": mean([r.get("search_tokens", 0) for r in rolls]),
                "answer_tokens": mean([len(r["tokens"]) - r["split"] for r in rolls]),
                "truncated": mean([r["truncated"] for r in rolls]), "has_program": mean([r["has_program"] for r in rolls]),
                "ran": mean([r["ran"] for r in rolls]), "passed": mean([r["passed"] for r in rolls]),
                "solved": mean([r["passed"] == 1.0 for r in rolls]),
                "empty": mean([not r["answer"].strip() and not r["truncated"] for r in rolls]),
                "tool_call": mean([bool(TOOL_CALL.search(r["thinking"] + r["answer"])) for r in rolls]),
                "teacher_prompt_tokens": mean([r["t_len"] for r in rolls]),
                "tool_calls": mean([r["tool_calls"] for r in rolls if "tool_calls" in r]),
                "cost": mean([r["cost"] for r in rolls if "cost" in r]),
                "seen_main": mean([r["seen_main"] for r in rolls if "seen_main" in r]),
                "sequences": sum(len(r["segments"]) for r in rolls)}

    def keep_rollouts(self, step: int, label: str, rolls: list[dict]):
        for r in rolls:
            self.log("rollouts.jsonl", {"step": step, "label": label, "task": r["task"], "tokens": len(r["tokens"]),
                                        "thinking_tokens": r["split"] - r.get("search_tokens", 0),
                                        "search_tokens": r.get("search_tokens", 0), "kl": mean(r["kl"]), "passed": r["passed"],
                                        "ran": r["ran"], "truncated": r["truncated"], "thinking": r["thinking"][:400],
                                        "answer": r["answer"],
                                        **{k: r[k] for k in ("tool_calls", "cost", "seen_main", "tools_used", "failed") if k in r}})

    async def watch_eval(self, step: int, sampler, teacher, with_teacher: bool = False) -> dict:
        rolls = [r for g in await asyncio.gather(*(self.rollouts(sampler, teacher, t, 1, "watch") for t in self.watch))
                 for r in g]
        row = {"step": step, "who": "student", **self.summary(rolls)}
        self.keep_rollouts(step, "watch", rolls)
        self.log("watch.jsonl", row)
        if with_teacher:  # the teacher answering with its privileged context: the ceiling this distillation aims at
            trolls = [r for g in await asyncio.gather(*(self.rollouts(teacher, teacher, t, 1, "teacher", privileged=True)
                                                         for t in self.watch)) for r in g]
            self.log("watch.jsonl", {"step": step, "who": "teacher", **self.summary(trolls)})
            self.keep_rollouts(step, "watch-teacher", trolls)
        return row

    async def heartbeat(self, t0: float):
        """Every cfg.heartbeat seconds: phase, samples in flight and done, the oldest sample's age (heartbeat.jsonl)."""
        while True:
            await asyncio.sleep(self.cfg.heartbeat)
            now = time.time()
            oldest = max((now - start for start, _ in self.flight.values()), default=0.0)
            row = {"time": time.strftime("%H:%M:%S"), "elapsed_min": round((now - t0) / 60, 1), "phase": self.phase,
                   "in_flight": sum(n for _, n in self.flight.values()), "done": self.done, "timed_out": self.timeouts,
                   "oldest_min": round(oldest / 60, 1)}
            self.log("heartbeat.jsonl", row)
            print(f"[{self.cfg.codebase}] heartbeat {row['time']}  {row['phase']}: {row['in_flight']} sampling "
                  f"(oldest {row['oldest_min']} min), {row['done']} done, {row['timed_out']} timed out", flush=True)

    async def main(self) -> int:
        load_dotenv(ROOT / ".env")
        cfg, t0 = self.cfg, time.time()
        beat = asyncio.create_task(self.heartbeat(t0))
        service = tinker.ServiceClient()
        trainer = await service.create_lora_training_client(base_model=cfg.base_model, rank=cfg.rank, seed=cfg.seed)
        teacher = await service.create_sampling_client(base_model=cfg.base_model)
        sampler = await trainer.save_weights_and_get_sampling_client(name="step-0")
        print(f"[{cfg.codebase}] {len(self.train)} training tasks, {len(self.watch)} watch tasks; rank {cfg.rank}, "
              f"lr {cfg.lr}, {cfg.batch}x{cfg.group} rollouts/step, {cfg.steps} steps", flush=True)
        self.phase = "watch at start (student and teacher)"
        w0 = await self.watch_eval(0, sampler, teacher, with_teacher=True)
        print(f"[{cfg.codebase}] watch at start: passed {w0['passed']:.2f}, KL {w0['kl']:.3f}, {w0['tokens']:.0f} tokens", flush=True)
        first, w, stop = None, None, []
        for step in range(1, cfg.steps + 1):
            ts, timeouts_before = time.time(), self.timeouts
            self.phase = f"step {step}/{cfg.steps}: sampling and scoring"
            batch, epoch = self.batch_for_step(step)
            rolls = [r for group in await asyncio.gather(*(self.rollouts(sampler, teacher, t, cfg.group, f"step {step}")
                                                           for t in batch)) for r in group]
            self.phase = f"step {step}/{cfg.steps}: gradient step"
            segs = [sg for r in rolls for sg in r["segments"]]
            if not segs or not all(len(sg["slp"]) == len(sg["kl"]) == len(sg["tokens"]) for sg in segs):
                raise RuntimeError("Incomplete loss inputs before gradient step")
            fb = await trainer.forward_backward([self.datum(sg) for sg in segs], "importance_sampling")
            await trainer.optim_step(types.AdamParams(learning_rate=cfg.lr))
            trained = [o["logprobs"] for o in fb.loss_fn_outputs]
            trained = [(x.tolist() if hasattr(x, "tolist") else list(x.data if hasattr(x, "data") else x)) for x in trained]
            gap = mean([abs(a - b) for sg, tl in zip(segs, trained)
                        for a, b in zip(tl[len(sg["s_ids"]) - 1:], sg["slp"])])
            m = {"step": step, "epoch": epoch, **self.summary(rolls), "policy_gap": gap,
                 "trained_tokens": sum(len(sg["tokens"]) for sg in segs if sg.get("active", True)),
                 "forward_backward_tokens": sum(len(sg["tokens"]) + len(sg["s_ids"]) - 1 for sg in segs),
                 "sample_input_tokens": sum(r.get("sample_input_tokens", sum(len(sg["s_ids"]) for sg in r["segments"])) for r in rolls),
                 "sample_output_tokens": sum(len(sg["tokens"]) for sg in segs),
                 "teacher_tokens": sum(r.get("teacher_tokens", r["t_len"] + len(r["tokens"])) for r in rolls),
                 "privileged_extra_tokens": sum(r.get("privileged_extra_tokens", 0) for r in rolls),
                 "shortened_teacher_calls": sum(r.get("shortened_teacher_calls", 0) for r in rolls),
                 "loss": fb.metrics.get("loss:sum", float("nan")) / max(1, sum(len(r["tokens"]) for r in rolls)),
                 "clipped": mean([abs(k) > cfg.clip for r in rolls for k in r["kl"]]), "seconds": time.time() - ts,
                 "timed_out": (self.timeouts - timeouts_before) / (len(batch) * cfg.group),
                 "elapsed": time.time() - t0, "lr": cfg.lr}
            first = first or m
            self.log("metrics.jsonl", m)
            self.keep_rollouts(step, "train", rolls)
            print(f"[{cfg.codebase}] step {step}: KL {m['kl']:.3f} (think {m['kl_thinking']:.3f}, answer {m['kl_answer']:.3f}), "
                  f"passed {m['passed']:.2f}, {m['tokens']:.0f} tokens, cut {m['truncated']:.0%}, empty {m['empty']:.0%}, "
                  + (f"tools {m['tool_calls']:.1f}, cost {m['cost']:.0f}, evidence seen {m['seen_main']:.0%}, "
                     if cfg.budget >= 0 else f"tool calls as text {m['tool_call']:.0%}, ") + f"gap {gap:.3f}, "
                  f"{m['seconds']:.0f}s", flush=True)
            per_step = (time.time() - t0) / step
            print(f"[{cfg.codebase}] {step}/{cfg.steps} steps ({m['epoch']:.2f} epochs); ~{per_step / 60:.1f} min/step so far; ETA "
                  f"{time.strftime('%H:%M', time.localtime(time.time() + per_step * (cfg.steps - step)))}", flush=True)
            sampler = await trainer.save_weights_and_get_sampling_client(name=f"step-{step}")
            if step % cfg.watch_every == 0 or step == cfg.steps:
                self.phase = f"watch at step {step}"
                w = await self.watch_eval(step, sampler, teacher)
                print(f"[{cfg.codebase}] watch at step {step}: passed {w['passed']:.2f}, KL {w['kl']:.3f}, "
                      f"{w['tokens']:.0f} tokens", flush=True)
            if stop := alarms(step, m, first, w0, w):
                print(f"[{cfg.codebase}] ALARM, stopping: " + "; ".join(stop), flush=True)
                self.log("alarms.jsonl", {"step": step, "reasons": stop})
                break
        self.phase = "saving"
        ck = await trainer.save_weights_for_sampler(name=f"{cfg.run}-{cfg.codebase}-final")
        state = await trainer.save_state(name=f"{cfg.run}-{cfg.codebase}-state")
        self.log("checkpoints.jsonl", {"step": step, "sampler": ck.path, "state": state.path,
                                       "exam_model": f"{cfg.base_model};{ck.path}"})
        self.write_summary(stop, ck.path)
        print(f"[{cfg.codebase}] done in {time.time() - t0:.0f}s; checkpoint {ck.path}", flush=True)
        beat.cancel()
        return 2 if stop else 0

    def write_summary(self, stop: list[str], ckpt: str):
        rows = [json.loads(l) for l in open(self.dir / "metrics.jsonl")]
        watch = [json.loads(l) for l in open(self.dir / "watch.jsonl")]
        cols = ["kl", "kl_thinking", "kl_answer", "passed", "solved", "tokens", "truncated", "empty", "tool_call", "policy_gap",
                "loss", "seconds"]
        out = [f"# OPSD {self.cfg.run} / {self.cfg.codebase}", "", f"Alarms: {'; '.join(stop) or 'none'}", "",
               f"Checkpoint (exam: `--model \"{self.cfg.base_model};{ckpt}\"`): `{ckpt}`", "",
               "| step | " + " | ".join(cols) + " |", "|" + "---|" * (len(cols) + 1)]
        out += ["| " + " | ".join([str(r["step"])] + [f"{r[c]:.3f}" for c in cols]) + " |" for r in rows]
        out += ["", "Watch tasks (never trained on):", "", "| step | who | passed | kl | tokens | truncated | empty |",
                "|---|---|---|---|---|---|---|"]
        out += [f"| {w['step']} | {w['who']} | {w['passed']:.3f} | {w['kl']:.3f} | {w['tokens']:.0f} | {w['truncated']:.2f} | "
                f"{w.get('empty', float('nan')):.2f} |" for w in watch]
        (self.dir / "summary.md").write_text("\n".join(out) + "\n")
