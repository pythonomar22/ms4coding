"""Optional local replay of two reviewed Commerce programs. Never invoked at build time.

Uses the existing macOS practice sandbox and a temporary directory. Requires
the pinned local Commerce checkout and its practice environment. Limit inputs
to the two inspected programs and one evidence record by exact digest.
"""

import asyncio
import csv
import hashlib
import json
import random
import subprocess
import sys
import tempfile
from pathlib import Path

PAPER = Path(__file__).resolve().parents[1]
ROOT = PAPER.parent
sys.path.insert(0, str(ROOT))
from studybench.practice import mutation, sandbox

REPO = "commerce"
REVISION = "fd4d59224ab96b43c6dc6888207c67b3bd5a24cf"
PROMPT = "9ea8ddee3f3f13f12d49cf9b776d4fce093ce3b058e1a86a8ee3d99b468379dc"
DIGESTS = (
    "64f10d00c993f93c1bdf1d8b6d2179ef899d07690cca7b9815d71527b08b3bce",
    "ed5daf9c71810b3f7a934420058e51d3742fcea449ca2147f6f2c8626f2633ea",
)


def approved_programs(repo):
    if sys.platform != "darwin" or sys.flags.optimize:
        raise RuntimeError("Run this optional replay on macOS with assertions enabled")
    rev = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
    if rev != REVISION:
        raise ValueError("Wrong Commerce revision")
    subprocess.run(["git", "diff", "--quiet", "HEAD", "--"], cwd=repo, check=True)
    archive = ROOT / "runs/study" / REPO
    with (archive / "questions.jsonl").open("rb") as f:
        (q,) = [json.loads(line) for line in f if hashlib.sha256(line).hexdigest() == PROMPT]
    with (archive / "worked.jsonl").open() as f:
        rows = sorted((r for r in map(json.loads, f) if r["id"] == q["id"]), key=lambda r: r["sample"])
    if tuple(hashlib.sha256(r["program"].encode()).hexdigest() for r in rows) != DIGESTS:
        raise ValueError("Unexpected programs, stopping before execution")
    assert [r["runs"] for r in rows] == [True, False]
    assert [r["mutants"] for r in rows] == ["caught", "unaffected"]
    assert rows[0]["main"] == "unaffected"
    return q, rows


async def compare():
    repo = mutation.CORPORA[REPO].repo
    q, rows = approved_programs(repo)
    programs = [r["program"] for r in rows]
    pools = []
    for t, r in zip(programs, rows):
        run = await sandbox.run(REPO, t)
        assert run.code == 0 and run.out.strip() == r["output"].strip()
        executed = await mutation.executed_lines(REPO, t)
        pool = []
        for e in q["evidence"]:
            name = e["path"]
            src = (repo / name).read_text()
            for line, _, _, text in mutation.mutants(
                name, src, e["start"], e["end"], set(executed.get(name, ()))
            ):
                pool.append((name, line, text))
        pools.append(pool)
    assert pools[0] == pools[1] and len(pools[0]) == 18
    edits = pools[0]
    orders = []
    for digest in DIGESTS:
        indices = list(range(len(edits)))
        random.Random(digest[:12]).shuffle(indices)
        orders.append([indices.index(i) + 1 for i in range(len(indices))])
    name = "examples/telecom/api/agent_config.py"
    assert edits[0][0:2] == (name, 83) and "return None" in edits[0][2]
    # The last three interventions were constructed for this analysis only.
    src = (repo / name).read_text()
    for old, new in (
        ("_MERCHANT_DEFAULTS.protected_fields + _PROTECTED_FIELDS", "_PROTECTED_FIELDS"),
        ('    "activation_fee",\n', ""),
        ('    "activation_fee",\n', '    "activation_fees",\n'),
    ):
        assert src.count(old) == 1
        edits.append((name, src[: src.index(old)].count("\n") + 1, src.replace(old, new)))

    copy = await mutation.Copies.take(REPO)
    try:
        for i, (path, line, text) in enumerate(edits):
            copy.swap(path, text)
            try:
                runs = await asyncio.gather(
                    *(sandbox.run(REPO, t, root=copy.root, timeout=20) for t in programs)
                )
            finally:
                copy.restore(path)
            outcomes = [mutation.classify(t, "py", r.code, r.text) for t, r in zip(programs, runs)]
            if i == 0:
                assert "assert isinstance(cfg, MerchantAgentConfig)" in runs[0].err
                assert "AttributeError" in runs[1].err
            yield {
                "edit": i,
                "line": line,
                "rank_a": orders[0][i] if i < 18 else "",
                "rank_b": orders[1][i] if i < 18 else "",
                "a": outcomes[0],
                "b": outcomes[1],
            }
    finally:
        mutation.Copies.give(REPO, copy)


async def verify():
    actual = [{k: str(v) for k, v in row.items()} async for row in compare()]
    with (PAPER / "analysis/commerce_edits.csv").open() as f:
        recorded = list(csv.DictReader(f))
    if actual != recorded:
        raise ValueError("A replayed outcome differs from commerce_edits.csv")
    print("Both saved outputs and all 21 pairs of edited runs match.")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as work:
        mutation.RUNTIME = Path(work).resolve()
        sandbox.SCRATCH = mutation.RUNTIME / "scratch"
        asyncio.run(verify())
