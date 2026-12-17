"""Lock proposal, verification, student, split and decision rules before the main practice experiment."""
from pathlib import Path

from ...config import CODEBASES, MODEL, ROOT, RUNS_DIR
from ..confirm.freeze import protect, sha
from .source import ADAPTERS, DOC, checkout


def freeze():
    here = Path(__file__).parent
    files = [DOC / "protocol.md"]
    files += [here / f"{stem}.py" for stem in ("acquire", "exercise", "source", "verify", "validate",
                                              "predict", "measure", "statistics")]
    files += [ROOT / f"studybench/practice/{stem}.py" for stem in ("rules", "mutation", "contracts", "sandbox")]
    for n, model in ADAPTERS.items():
        checkout(n)
        files.append(RUNS_DIR / "train" / model / n / "checkpoints.jsonl")
        files += [RUNS_DIR / "study" / n / f"{s}.jsonl" for s in ("questions", "worked")]
    protect(DOC / "inputs.json", dict(model=MODEL, tries=3, commits={n: CODEBASES[n].commit for n in ADAPTERS},
                                      sha256={str(p.relative_to(ROOT)): sha(p) for p in files}))
    print("Verified", len(files), "practice inputs", flush=True)


if __name__ == "__main__":
    freeze()
