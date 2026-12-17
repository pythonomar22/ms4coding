"""Hash inputs tied to the two historical samplers. Refuse to silently revise a freeze."""
import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from ...config import CODEBASE_DIR, CODEBASES, DEVSET_DIR, ROOT, RUNS_DIR
from ...run import write_json
from .status import TRAIN, checkpoints, JUDGE

DOC = ROOT / "docs/confirmation"
WORK = RUNS_DIR / "devset/confirm"
PANEL = DEVSET_DIR / "confirm"
SEED = "confirm-2026-12-11"


def rows(path: Path):
    if path.is_file():
        with path.open() as f:
            for line in f:
                yield json.loads(line)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def protect(path, record):
    if path.exists():
        saved = json.loads(path.read_text())
        saved.pop("created_utc")
        if saved != record:
            raise ValueError(f"Inputs changed since {path.name}. Investigate before proceeding.")
    else:
        write_json(path, {"created_utc": datetime.now(timezone.utc).isoformat(), **record}, exclusive=True)


def check_checkout(name):
    def git(*cmd):
        return subprocess.check_output(["git", "-C", str(CODEBASE_DIR / name), *cmd]).decode().strip()
    if git("rev-parse", "HEAD") != CODEBASES[name].commit or git("status", "--porcelain", "-uno"):
        raise RuntimeError(f"Wrong snapshot or modified tracked files for {name}")


def freeze():
    inputs = [DOC / "protocol.md"]
    inputs += [ROOT / "studybench" / (f + ".py") for f in
               ("run", "agent", "tools", "llm", "grade", "judges", "notebook", "expertise", "devset", "config")]
    for name, run in TRAIN.items():
        check_checkout(name)
        parent = "study-recite2" if name == "commerce" else "study-recite"
        for stage in (parent, run):
            inputs += [RUNS_DIR / "train" / stage / name / f for f in ("config.json", "checkpoints.jsonl")]
        inputs += [RUNS_DIR / "study" / name / f"{stem}.jsonl" for stem in
                   ("notes", "questions", "worked", "taught-base", "taught-long")]
        inputs += [DEVSET_DIR / split / (name + ".jsonl") for split in ("a", "b")]
        inputs += sorted((RUNS_DIR / "devset/c" / name).glob("*.json*"))
        sheet = RUNS_DIR / f"dev-base-e90/cheatsheets/{name}.json"
        info = json.loads(sheet.read_text())
        if info["tool_calls"] != 50 or info["commit"] != CODEBASES[name].commit:
            raise ValueError(name)
        inputs.append(sheet)
        sample = next((RUNS_DIR / "dev-nbf-long-e90/trials" / name / "nostudy/k5").glob("*.json"))
        if json.loads(sample.read_text())["model"].split(";")[-1] != checkpoints(name)["sampler"]:
            raise ValueError(f"Wrong adapter for {name}")
    protect(DOC / "inputs.json", {"judge": JUDGE, "seed": SEED,
            "repos": {n: {"commit": CODEBASES[n].commit, "sampler": checkpoints(n)["sampler"]} for n in TRAIN},
            "sha256": {str(p.relative_to(ROOT)): sha(p) for p in inputs}})
    print(f"Verified {len(inputs)} frozen files, {len(TRAIN)} samplers and tracked checkouts.", flush=True)


if __name__ == "__main__":
    freeze()
