"""Diagnostic: can the base model, at low effort, shown a question's points and evidence code (no gold answer), tell
the better of several answers to the same question? Its scores against Terra's on a development run's k5 answers.
usage: self_judge.py <codebase> <run> <devset a|b> [concurrency]"""
import asyncio, collections, glob, json, random, statistics, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]; sys.path.insert(0, str(ROOT))
import tinker
from dotenv import load_dotenv
from studybench.config import MODEL
from studybench.train import study_exam

ASK = """You are marking an answer to a question about a code repository. The code that decides the question is \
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

async def main(name, run, dev, conc):
    load_dotenv(ROOT / ".env")
    qs = {}
    for l in open(ROOT / "devsets" / dev / f"{name}.jsonl"):
        q = json.loads(l); qs[q["id"]] = q
    out = ROOT / "runs" / "validate" / "probes" / f"selfjudge-{run}-{name}.jsonl"
    done = {json.loads(l)["trial"]: json.loads(l) for l in open(out)} if out.exists() else {}
    sampler = await tinker.ServiceClient().create_sampling_client(base_model=MODEL)
    gate = asyncio.Semaphore(conc)
    async def one(f):
        key = Path(f).name
        g = ROOT / "runs" / run / "grades" / "codex_gpt-6.1-terra" / name / "nostudy" / "k5" / key
        if key in done or not g.exists(): return
        t = json.load(open(f)); q = qs[t["question_id"]]
        rubric = q["rubric"] if isinstance(q["rubric"], list) else eval(q["rubric"])
        ev = q["evidence"] if isinstance(q["evidence"], list) else eval(q["evidence"])
        ask = ASK.format(question=q["question"], answer=t["answer"][:14000],
                         evidence="\n\n".join(f"`{e['path']}` lines {e['start_line']}-{e['end_line']}:\n{e['excerpt']}" for e in ev),
                         points="\n".join(f"{i + 1}. {c['statement']}" for i, c in enumerate(rubric)))
        async with gate:
            reply = await study_exam.say(sampler, [{"role": "user", "content": ask}], 11, 200, 3000)
        text = (reply or {}).get("content") or ""
        try:
            marks = json.loads(text[text.find("["):text.rfind("]") + 1])
            assert len(marks) == len(rubric)
            score = 100 * sum(float(m) * c["weight"] for m, c in zip(marks, rubric)) / sum(c["weight"] for c in rubric)
        except Exception:
            return
        row = {"trial": key, "q": t["question_id"], "self": score, "terra": json.load(open(g))["score"]}
        done[key] = row
        with open(out, "a") as fh: fh.write(json.dumps(row) + "\n")
    await asyncio.gather(*(one(f) for f in sorted(glob.glob(str(ROOT / "runs" / run / "trials" / name / "nostudy" / "k5" / "*.json")))))
    by = collections.defaultdict(list)
    for r in done.values(): by[r["q"]].append((r["self"], r["terra"]))
    by = {q: v for q, v in by.items() if len(v) >= 3}
    rng = random.Random(0); dx, dy = [], []
    for v in by.values():
        a, b = statistics.fmean(x[0] for x in v), statistics.fmean(x[1] for x in v)
        dx += [x[0] - a for x in v]; dy += [x[1] - b for x in v]
    allr = list(done.values())
    print(f"{run} {name}: {len(allr)} answers marked, {len(by)} questions; self mean {statistics.fmean(r['self'] for r in allr):.1f}, Terra mean {statistics.fmean(r['terra'] for r in allr):.1f}; "
          f"r by answer {statistics.correlation([r['self'] for r in allr], [r['terra'] for r in allr]):.2f}, within question {statistics.correlation(dx, dy):.2f}")
    print(f"  Terra score of: a random answer {statistics.fmean(statistics.fmean(x[1] for x in v) for v in by.values()):.1f}; the answer the self-judge marks highest "
          f"{statistics.fmean(max(v, key=lambda x: (x[0], rng.random()))[1] for v in by.values()):.1f}; lowest {statistics.fmean(min(v, key=lambda x: (x[0], rng.random()))[1] for v in by.values()):.1f}; "
          f"Terra's own best {statistics.fmean(max(x[1] for x in v) for v in by.values()):.1f}")
asyncio.run(main(sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]) if len(sys.argv) > 4 else 16))
