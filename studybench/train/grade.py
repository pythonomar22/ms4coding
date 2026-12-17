"""How well a sampled answer does on a practice task: its program (the last fenced code block) runs in the practice
sandbox on the task's hidden cases; the score is the share of cases whose output is exactly the reference's (JSON,
key order ignored). A monitor only: training follows the teacher's per-token judgement, not this score."""
import re

from ..practice import contracts

FENCE = re.compile(r"```[\w+-]*\n(.*?)```", re.S)
TIMEOUT = 60


def program(answer: str) -> str | None:
    blocks = FENCE.findall(answer)
    return blocks[-1] if blocks else None


async def score(name: str, answer: str, cases: list, expected: list) -> dict:
    """{has_program, ran, passed: share of hidden cases matched exactly}."""
    prog = program(answer)
    if prog is None:
        return {"has_program": False, "ran": False, "passed": 0.0}
    got, code, _ = await contracts.outputs(name, prog, cases, timeout=TIMEOUT)
    if got is None:
        return {"has_program": True, "ran": False, "passed": 0.0, "exit": code}
    hits = sum(contracts.canon(a) == contracts.canon(b) for a, b in zip(got, expected))
    return {"has_program": True, "ran": True, "passed": hits / len(expected)}
