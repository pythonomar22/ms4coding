"""Build a deterministic, file-balanced inventory of existing practice setups."""
import hashlib
import json
import re
import subprocess
from collections import defaultdict
from functools import cache
from itertools import zip_longest

from ...config import CODEBASES, ROOT, RUNS_DIR
from ...practice.corpus import CORPORA
from ...train.study_work import primary, sound

ADAPTERS = {"commerce": "study-recite2-long", "openbot": "study-recite-ob-long"}
OUT = RUNS_DIR / "train" / "contrast-v1"
DOC = ROOT / "docs/contrast"

# These exercises change conditions in disposable copies. Keep them on ordinary application behavior.
EXCLUDE = re.compile(r"auth|identity|credentials|token|sandbox|host-access|computer/|plugins/access|"
                     r"password|secret|encrypt|permission|signature|security|proxy|keyring", re.I)


def eligible(item):
    return not EXCLUDE.search(item["path"])


def order(key):
    return hashlib.sha256(("contrast-v1:" + key).encode()).hexdigest()


def rows(path):
    if path.is_file():
        with path.open() as f:
            for line in f:
                yield json.loads(line)


def append(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(json.dumps(data, allow_nan=False) + "\n")


def checkout(name):
    if name not in ADAPTERS:
        raise ValueError("Development only")
    root = CORPORA[name].repo

    def git(*args):
        return subprocess.check_output(["git", "-C", str(root), *args], text=True).strip()

    if git("rev-parse", "HEAD") != CODEBASES[name].commit or git("status", "--porcelain", "-uno"):
        raise ValueError(f"Wrong snapshot for {name}")


@cache
def source(name, path):
    corpus = CORPORA[name]
    f = corpus.repo / path
    if (f.resolve() != corpus.repo.resolve() / path or not f.resolve().is_relative_to(corpus.repo.resolve())
            or not any(path.startswith(root + "/") for root in corpus.roots) or ".." in path.split("/")):
        raise ValueError("Invalid study file")
    return f.read_text()


def frame(name):
    checkout(name)
    folder = RUNS_DIR / "study" / name
    questions = {r["id"]: r for r in rows(folder / "questions.jsonl")}
    selected = {}
    for r in rows(folder / "worked.jsonl"):
        q = questions.get(r["id"])
        if (not q or not r.get("runs") or not r.get("program") or r.get("mutants") != "caught"
                or r.get("main") != "caught" or not sound(r)):
            continue
        key = q["id"]
        if key in selected and order(selected[key]["program"]) <= order(r["program"]):
            continue
        evidence = primary(q["evidence"])
        path = evidence[0]["path"]
        selected[key] = dict(id=key, path=path, program=r["program"], spans=evidence)
    by_file = defaultdict(list)
    for key in sorted(selected, key=order):
        by_file[selected[key]["path"]].append(selected[key])
    rounds = zip_longest(*(by_file[p] for p in sorted(by_file, key=order)))
    return [item for group in rounds for item in group if item]


def partition(path):
    """Keep whole decision files together, independent of the size or success of the realized sample."""
    return "diagnostic" if int(order(path)[:8], 16) % 3 == 0 else "study"


def context(name, item):
    lines = source(name, item["path"]).splitlines()
    cited = {i for s in item["spans"] for i in range(s["start"], s["end"] + 1)}
    include = sorted({k for i in cited for k in range(max(1, i - 6), min(len(lines), i + 6) + 1)})
    return "\n".join(f"{'*' if i in cited else ' '} {i:4}  {lines[i-1]}" for i in include)
