"""Clone each codebase at its pinned commit and check it against the testset evidence.

usage: python -m studybench.clone [codebase ...]   (default: all)
A snapshot passes only if every line of every evidence excerpt in testsets/<name>.jsonl
matches the checked-out file at the cited line number.
"""
import json
import subprocess
import sys
from functools import cache

from .config import CODEBASE_DIR, CODEBASES, TESTSET_DIR, Codebase


def git(*args: str) -> str:
    return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout.strip()


def checkout(cb: Codebase):
    repo = CODEBASE_DIR / cb.name
    if not repo.exists():
        git("clone", "-q", "--filter=blob:none", cb.url, str(repo))
    if git("-C", str(repo), "rev-parse", "HEAD") != cb.commit:
        git("-C", str(repo), "-c", "advice.detachedHead=false", "checkout", "-q", cb.commit)


def evidence_mismatches(cb: Codebase) -> tuple[int, int]:
    """(mismatched lines, total lines) of the testset's evidence excerpts against the checkout."""
    @cache
    def lines(path: str) -> list[str]:
        p = CODEBASE_DIR / cb.name / path
        return p.read_text(errors="replace").split("\n") if p.exists() else []

    total = bad = 0
    for row in open(TESTSET_DIR / f"{cb.name}.jsonl"):
        for ev in json.loads(row)["evidence"]:
            for line in ev["excerpt"].split("\n"):
                num, _, text = line.partition(": ")
                if num.isdigit():
                    n, file = int(num), lines(ev["path"])
                    total += 1
                    bad += not (n <= len(file) and file[n - 1].rstrip() == text.rstrip())
    return bad, total


def main(names: list[str]):
    ok = True
    for name in names or list(CODEBASES):
        cb = CODEBASES[name]
        checkout(cb)
        bad, total = evidence_mismatches(cb)
        ok &= bad == 0
        print(f"{name:9s} {cb.commit[:10]}  evidence {total - bad}/{total} lines match")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main(sys.argv[1:])
