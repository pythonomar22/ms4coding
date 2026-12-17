"""Deterministically choose fresh, reviewed questions without seeing model performance."""
import argparse
import json
import re
from collections import Counter, defaultdict

from ...config import DEVSET_DIR, RUNS_DIR
from ...devset import OVERLAP
from .candidates import writer
from .freeze import DOC, PANEL, SEED, digest, freeze, protect, rows, sha
from .review import controls, passed, records
from .status import TRAIN


def grams(text):
    words = re.findall(r"\w+", text.casefold())
    return set(zip(words, words[1:], words[2:]))


class Nearest:
    def __init__(self, prior):
        self.index = defaultdict(list)
        self.sizes = []
        for i, q in enumerate(prior):
            g = grams(q["question"])
            self.sizes.append(len(g))
            for term in g:
                self.index[term].append(i)

    def similarity(self, text):
        g = grams(text)
        counts = Counter(i for t in g for i in self.index.get(t, ()))
        return max((n / (len(g) + self.sizes[i] - n) for i, n in counts.items()), default=0.0)


def lines(q):
    return {(s["path"], i) for s in q["evidence"] for i in range(s["start_line"], s["end_line"] + 1)}


def overlap(a, b):
    return len(a & b) / min(len(a), len(b))


def select(name, limit=50):
    w = writer(name)
    old = [q for split in ("a", "b") for q in rows(DEVSET_DIR / split / f"{name}.jsonl")]
    known, studied = Nearest(old), Nearest(rows(RUNS_DIR / "study" / name / "questions.jsonl"))
    citations = [lines(q) for q in old]
    accepted = {(r["id"], r.get("revision", 0)) for r in w.rows("review.jsonl") if r["accept"]}
    checks = {r["id"]: r for r in controls(w) if passed(r)}
    revisions = {r["key"]: r.get("revision", 0) for r in w.rows("rubric.jsonl")}
    eligible, stats = {}, {}
    for q in records(w):
        key = q["id"]
        rev = revisions[key.split("_")[-1]]
        if (key, rev) not in accepted or key not in checks or checks[key].get("revision", 0) != rev:
            continue
        detail = {"prior": known.similarity(q["question"]), "practice": studied.similarity(q["question"]),
                  "prior_lines": max(overlap(lines(q), s) for s in citations)}
        if max(detail["prior"], detail["practice"]) < .50:
            eligible[key], stats[key] = q, detail
    topics, keep, seen = Counter(), [], []
    available = len(eligible)
    while eligible and len(keep) < limit:
        key = min(eligible, key=lambda k: (topics[eligible[k]["topic"]], digest(SEED + k)))
        q = eligible.pop(key)
        span = lines(q)
        if any(overlap(span, s) > OVERLAP for s in seen) or Nearest(keep).similarity(q["question"]) >= .50:
            continue
        seen.append(span)
        topics[q["topic"]] += 1
        keep.append(q)
    print(name, "passed controls", len(checks), "eligible", available, "selected", len(keep),
          "topics", len(topics), flush=True)
    return keep, {"controls": len(checks), "eligible": available, "topics": dict(topics),
                  "selected": {q["id"]: {**stats[q["id"]], **{k: checks[q["id"]][k] for k in
                              ("gold", "other", "blind")}} for q in keep}}


def verify():
    lock = json.loads((DOC / "panel.json").read_text())
    if sha(DOC / "methods.md") != lock["methods_sha256"]:
        raise ValueError("Methods changed since panel lock")
    for name in TRAIN:
        if sha(PANEL / f"{name}.jsonl") != lock[name]["sha256"]:
            raise ValueError("Panel changed")


def ready(name):
    w = writer(name)
    good = {r["key"] for r in w.rows("ran.jsonl") if not r["problems"]}
    if good != {r["key"] for r in w.rows("rubric.jsonl")}:
        raise ValueError(f"Unfinished rubrics for {name}")
    decisions = {r["id"]: r["accept"] for r in w.rows("review.jsonl")}
    checked = {r["id"] for r in controls(w)}
    if any(q["id"] not in decisions or (decisions[q["id"]] and q["id"] not in checked) for q in records(w)):
        raise ValueError(f"Unfinished reviews or controls for {name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock", action="store_true")
    args = parser.parse_args()
    if args.lock:
        freeze()
        for name in TRAIN:
            ready(name)
    sets = {n: select(n) for n in TRAIN}
    if not args.lock:
        return
    if any(len(qs) != 50 for qs, _ in sets.values()):
        raise SystemExit("Incomplete panel. No files written.")
    PANEL.mkdir(exist_ok=True)
    for n, (qs, stats) in sets.items():
        text = "".join(json.dumps(q, ensure_ascii=False) + "\n" for q in qs)
        path = PANEL / f"{n}.jsonl"
        if not path.exists():
            with path.open("x") as f:
                f.write(text)
        if path.read_text() != text:
            raise ValueError("Cannot replace frozen panel")
        stats["sha256"] = sha(path)
    protect(DOC / "panel.json", {"methods_sha256": sha(DOC / "methods.md"), **{n: v[1] for n, v in sets.items()}})
    verify()


if __name__ == "__main__":
    main()
