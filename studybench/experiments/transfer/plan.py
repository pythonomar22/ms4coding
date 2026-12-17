"""Input provenance and launch guard for the four-suite comparison."""
import argparse
import json

from ...config import CODEBASES, EXAMS, MODEL, PAID_MODEL, ROOT, RUNS_DIR
from ..confirm.freeze import check_checkout, protect, rows, sha
from ..confirm.status import JUDGE, TRAIN, check_service
from ..publication.records import ALL as ALL, EXAM

DOC = ROOT / "docs/transfer"
WORK = RUNS_DIR / "devset/transfer"
CANDIDATES = {**TRAIN, "dspy": "study-transfer", "openclaw": "study-transfer"}
NEW = {"dspy": 341, "openclaw": 500}
LABEL = "transfer"
PARENTS = {n: "study-recite2" if n == "commerce" else "study-recite" for n in EXAM}
CONTROLS = ("base", "sheet", "recipe")
SHORT = ("brief", "cap", "text", "predict")
EXTRA = ("base-code", "code", "base-book", "book")
# Only these new samples. The three old control curves have already been measured.
GRID = {"direct": ("long",), "k5": ("long", *EXTRA), "k20": ("long",),
        **{m: ("base", "sheet", "long") for m in SHORT}}


def selected():
    """Prepare no held-back material until the choice and analysis plan are on disk."""
    choice = DOC / "decision.json"
    record = json.loads(choice.read_text())
    if record["candidates"] != CANDIDATES or record["judge"] != JUDGE or record["look"] != 13:
        raise ValueError("Unexpected selection")
    for source, checksum in record["sha256"].items():
        if sha(ROOT / source) != checksum:
            raise ValueError(f"Changed after decision: {source}")


def checkpoints(name, parent=False):
    label = (PARENTS if parent else CANDIDATES)[name]
    files = list(rows(RUNS_DIR / "train" / label / name / "checkpoints.jsonl"))
    last = files[-1]
    if last["epoch"] != 3 or not last["sampler"].endswith(f"/{label}-{name}"):
        raise ValueError(f"Unexpected checkpoint for {name}")
    return last


def model(name, trained, budget):
    endpoint = PAID_MODEL if budget == "k20" else MODEL
    return endpoint + (";" + checkpoints(name)["sampler"] if trained else "")


def sheet(name):
    return json.loads((RUNS_DIR / "test-base-e90" / "cheatsheets" / f"{name}.json").read_text())["answer"]


def files(name):
    paths = [EXAMS["test"] / (name + ".jsonl"),
             RUNS_DIR / "test-base-e90" / "cheatsheets" / f"{name}.json"]
    for stem in ("notes", "questions", "worked", "taught-base"):
        paths.append(RUNS_DIR / "study" / name / f"{stem}.jsonl")
    for stem in ("config.json", "checkpoints.jsonl"):
        paths.append(RUNS_DIR / "train" / PARENTS[name] / name / stem)
    return paths


def check(name):
    selected()
    check_checkout(name)
    manifest = json.loads((DOC / "inputs.json").read_text())
    if CODEBASES[name].commit != manifest["commits"][name]:
        raise ValueError("Wrong pinned checkout")
    for path in files(name):
        if sha(path) != manifest["sha256"][str(path.relative_to(ROOT))]:
            raise ValueError(f"Input changed: {path}")


def lock():
    selected()
    for name in EXAM:
        check_checkout(name)
    paths = [path for n in EXAM for path in files(n)]
    protect(DOC / "inputs.json", dict(commits={n: CODEBASES[n].commit for n in EXAM},
                                      sha256={str(p.relative_to(ROOT)): sha(p) for p in paths}))
    for name in EXAM:
        check(name)
        checkpoints(name, parent=True)
        print(name, "verified inputs")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--service", choices=("parents", "final"),
                   help="Also check remote storage and expiry without disclosing account details")
    args = p.parse_args()
    lock()
    if args.service:
        check_service({n: checkpoints(n, parent=args.service == "parents" and n in NEW) for n in EXAM})
