"""Grade a run's trials with a judge: the paper's grader prompt (Appendix A.5), lenient variant.

usage: python -m studybench.grade runs/NAME [--judge codex:gpt-6.1-terra] [--concurrency 64]
           [--limit N]

Lenient = rubric only; there is no compile check that could force an automatic zero. The
judge scores each claim 0 / 0.5 / 1; the question score (0-100) is the weighted sum, computed
here rather than trusted from the judge. Grades are kept apart from the trials, one file per
trial under runs/NAME/grades/<judge>/ (same relative path as the trial), so several judges can
grade the same run. Reruns skip trials that already have a grade from that judge.
"""
import argparse
import asyncio
import json
import time
import traceback
from pathlib import Path

from .config import CODEBASES, EXAMS, JUDGE, Codebase
from .judges import judge_dirname, make_judge

PROMPT = """You are grading one model answer for a private {title} expert QA benchmark.

## Scoring model
- The question gets one final continuous 0-100 score.
- Claims are only the internal rubric used to compute that question's score.
- Score each claim as:
  - `0` = wrong or missing
  - `0.5` = partially correct but incomplete, vague, or only partly grounded
  - `1` = fully correct
- Do not give extra credit for material outside the rubric.
- If an answer is polished but misses essential content, score the missing claims low.
- Use the evidence spans and gold answer to resolve ambiguity.

## Inputs
- Question ID: `{id}`
- Label: `{topic}`
- Question:
{question}

## Model answer
{answer}

## Gold answer
{gold_answer}

## Claim rubric
{rubric}

## Evidence spans
{evidence}

## Output
Everything you need is above; do not run commands or open files. Score every rubric claim
exactly once. Return only this JSON object:
{{"claims": [{{"claim_id": "<id>", "rationale": "<one or two sentences>", "score": <0, 0.5 or 1>}}, ...]}}"""

SCHEMA = {"type": "object", "additionalProperties": False, "required": ["claims"], "properties": {
    "claims": {"type": "array", "items": {
        "type": "object", "additionalProperties": False, "required": ["claim_id", "rationale", "score"],
        "properties": {"claim_id": {"type": "string"}, "rationale": {"type": "string"},
                       "score": {"type": "number", "enum": [0, 0.5, 1]}}}}}}

MAX_ATTEMPTS = 5


def parse(content: str, rubric: list[dict]) -> list[dict] | None:
    """The judge's claim scores, or None unless every rubric claim is scored exactly once."""
    start, end = content.find("{"), content.rfind("}")
    try:
        claims = json.loads(content[start:end + 1])["claims"]
        scores = {c["claim_id"]: float(c["score"]) for c in claims}
    except (ValueError, KeyError, TypeError):
        return None
    if len(claims) != len(rubric) or set(scores) != {c["claim_id"] for c in rubric}:
        return None
    if any(s not in (0.0, 0.5, 1.0) for s in scores.values()):
        return None
    return claims


def prompt_of(cb: Codebase, q: dict, answer: str) -> str:
    """The grader's prompt for one answer to one question (the same for every judge, and for a reward that is to
    judge as the exam does: train/exam_rl.py)."""
    return PROMPT.format(
        title=cb.title, id=q["id"], topic=q["topic"], question=q["question"], answer=answer,
        gold_answer=q["gold_answer"],
        rubric=json.dumps([{k: c[k] for k in ("claim_id", "claim_type", "weight", "statement", "span_ids")}
                           for c in q["rubric"]], indent=1),
        evidence="\n\n".join(f"[{e['span_id']}] {e['path']}:{e['start_line']}-{e['end_line']}\n{e['excerpt']}"
                             for e in q["evidence"]))


def scored(claims: list[dict], rubric: list[dict]) -> float:
    """The question's score from the judge's claim scores: the weighted sum, computed here."""
    weight = {c["claim_id"]: c["weight"] for c in rubric}
    return sum(weight[c["claim_id"]] * float(c["score"]) for c in claims)


async def grade(judge, cb: Codebase, q: dict, answer: str) -> dict:
    if not answer.strip():
        return {"score": 0.0, "claims": [], "note": "empty answer", "calls": []}
    prompt = prompt_of(cb, q, answer)
    calls = []
    for _ in range(MAX_ATTEMPTS):
        content, usage = await judge.ask(prompt, SCHEMA)
        calls.append(usage)
        claims = parse(content, q["rubric"])
        if claims is not None:
            return {"score": scored(claims, q["rubric"]), "claims": claims, "calls": calls}
    raise RuntimeError(f"judge gave no valid rubric scores in {MAX_ATTEMPTS} attempts: {content[-500:]!r}")


async def grade_run(run_dir: Path, spec: str, concurrency: int, limit: int | None, rollouts: set[str] | None = None,
                    only: str = ""):
    out_dir = run_dir / "grades" / judge_dirname(spec)
    questions = {}  # (exam, codebase) -> its questions by id; a trial without "exam" predates the dev sets

    def question(trial: dict) -> dict:
        key = trial.get("exam", "test"), trial["codebase"]
        if key not in questions:
            questions[key] = {(q := json.loads(line))["id"]: q for line in open(EXAMS[key[0]] / f"{key[1]}.jsonl")}
        return questions[key][trial["question_id"]]

    todo = [p for p in sorted((run_dir / "trials").rglob("*.json"),
                              key=lambda p: (p.stem.rsplit("__r", 1)[1], str(p)))  # first rollouts first
            if not (out_dir / p.relative_to(run_dir / "trials")).exists()
            and (rollouts is None or p.stem.rsplit("__r", 1)[1] in rollouts) and only in str(p)][:limit]
    judge = make_judge(spec, concurrency)
    done = failed = 0
    start = time.monotonic()
    print(f"{len(todo)} trials to grade with {spec} -> {out_dir}", flush=True)

    async def one(path: Path):
        nonlocal done, failed
        trial = json.loads(path.read_text())
        target = out_dir / path.relative_to(run_dir / "trials")
        try:
            result = await grade(judge, CODEBASES[trial["codebase"]], question(trial), trial["answer"])
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(json.dumps({"judge": spec, **result}, indent=1, ensure_ascii=False))
            done += 1
        except Exception as e:
            failed += 1
            out_dir.mkdir(parents=True, exist_ok=True)
            with open(out_dir / "errors.log", "a") as f:
                f.write(f"{path.relative_to(run_dir)}: {type(e).__name__}: {e}\n{traceback.format_exc()}\n")
        if (done + failed) % 50 == 0 or done + failed == len(todo):
            print(f"[{time.monotonic() - start:6.0f}s] graded {done}/{len(todo)}, failed {failed}", flush=True)

    await asyncio.gather(*(one(p) for p in todo))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run_dir", type=Path)
    p.add_argument("--judge", default=JUDGE, help='"codex:<model>" or "tinker:<model>"')
    p.add_argument("--concurrency", type=int, default=64)
    p.add_argument("--limit", type=int, default=None, help="grade at most N trials (smoke test)")
    p.add_argument("--rollouts", type=lambda s: set(s.split(",")), default=None,
                   help="grade only these rollouts, e.g. 0 (a sample, as for comparing two judges)")
    p.add_argument("--only", default="", help="grade only trials whose path contains this, e.g. /nostudy/")
    a = p.parse_args()
    asyncio.run(grade_run(a.run_dir, a.judge, a.concurrency, a.limit, a.rollouts, a.only))
