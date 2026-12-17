"""File units and the practice splits, deterministic functions of the pinned code.

Unit: a code file of the graph (tests included) with at least MIN_LINES lines, cut where a definition starts into
chunks of at most MAX_LINES where possible; id `<path>:<start>-<end>`.
Split, drawn by file so a re-cut never moves a file: the CORE share of non-test files with the most referrers (hubs)
are always `train`; the rest, in sha256(SALT|codebase|path) order, fill the SHARES of held-out splits in turn, and the
rest are `train`. A test file takes the split of the source file it references most. A task takes the strictest split
among its units (dev > probe > rl > train).

All files are eligible for study (SHARES is empty). Questions can refer to any
file in the repository. We reserve exercises separately for later training stages.
"""
import collections
import hashlib
import json
from functools import cache

from . import graph
from .corpus import CORPORA

MIN_LINES, MAX_LINES = 30, 400
SALT = "practice-splits-v1"
SHARES: tuple[tuple[str, float], ...] = ()  # held-out splits by share of non-test units; none (see above)
CORE = 0.10
ORDER = ("dev", "probe", "rl", "train")  # strictest first


def chunks(lines: int, starts: list[int]) -> list[tuple[int, int]]:
    """Line ranges of at most MAX_LINES where possible, cut only where a definition starts (the last such line that
    keeps the chunk within MAX_LINES; past a definition longer than that, at the next definition)."""
    out, start, cuts = [], 1, sorted(set(starts))
    while lines - start + 1 > MAX_LINES:
        fits = [c for c in cuts if start < c <= start + MAX_LINES] or [c for c in cuts if c > start + MAX_LINES][:1]
        if not fits:
            break
        out.append((start, fits[-1] - 1))
        start = fits[-1]
    out.append((start, lines))
    return out


@cache
def lines_of(name: str, path: str) -> list[str]:
    return (CORPORA[name].repo / path).read_text(errors="replace").splitlines()


def cut(name: str) -> list[dict]:
    G = graph.load(name)
    starts = collections.defaultdict(set)
    for n in G["nodes"].values():
        if n["kind"] != "file":
            starts[n["path"]].add(n["start"])
    out = []
    for path, n in sorted(G["nodes"].items()):
        if n["kind"] == "file" and (count := len(lines_of(name, path))) >= MIN_LINES:
            out += [{"id": f"{path}:{a}-{b}", "path": path, "lines": [a, b], "test": n["test"]}
                    for a, b in chunks(count, sorted(starts[path]))]
    return out


def write(name: str) -> list[dict]:
    units = cut(name)
    CORPORA[name].out("units.jsonl").write_text("".join(json.dumps(u) + "\n" for u in units))
    for f in (load, by_path, split_of):
        f.cache_clear()
    return units


@cache
def load(name: str) -> list[dict]:
    return [json.loads(line) for line in CORPORA[name].out("units.jsonl").open()]


@cache
def by_path(name: str) -> dict[str, list[dict]]:
    out = collections.defaultdict(list)
    for u in load(name):
        out[u["path"]].append(u)
    return out


def unit_of(name: str, path: str, line: int) -> str | None:
    return next((u["id"] for u in by_path(name).get(path, ()) if u["lines"][0] <= line <= u["lines"][1]), None)


def file_of(uid: str) -> str:
    return uid.rsplit(":", 1)[0]


def referrers(name: str) -> dict[str, set[str]]:
    """{file: the other files that reference or import it}."""
    G = graph.load(name)
    N = G["nodes"]
    out = collections.defaultdict(set)
    for src, dst, _ in G["edges"].get("refs", []):
        f = src.split("::")[0]
        if dst in N and f in N and N[f]["kind"] == "file" and f != N[dst]["path"]:
            out[N[dst]["path"]].add(f)
    for src, dst, _ in G["edges"].get("imports", []):
        if src != dst:
            out[dst].add(src)
    return out


def hubs(name: str) -> set[str]:
    """The CORE share of non-test files with the most referrers: never held out (a held-out hub would make most
    multi-unit tasks development tasks)."""
    N, refs = graph.load(name)["nodes"], referrers(name)
    src = sorted((p for p, n in N.items() if n["kind"] == "file" and not n["test"]), key=lambda f: (-len(refs[f]), f))
    return set(src[:round(CORE * len(src))])


def test_owner(name: str) -> dict[str, str]:
    """{test file: the non-test file it references most}."""
    G = graph.load(name)
    N = G["nodes"]
    w = collections.defaultdict(collections.Counter)
    for src, dst, x in G["edges"].get("refs", []):
        f = src.split("::")[0]
        g = N[dst]["path"] if dst in N else None
        if g and f in N and N[f]["kind"] == "file" and N[f]["test"] and not N[g]["test"]:
            w[f][g] += x
    return {f: sorted(c.items(), key=lambda kv: (-kv[1], kv[0]))[0][0] for f, c in w.items()}


@cache
def split_of(name: str) -> dict[str, str]:
    """{unit id: split} for every unit."""
    units = load(name)
    per_file = collections.Counter(file_of(u["id"]) for u in units if not u["test"])
    core = hubs(name)
    order = sorted((f for f in per_file if f not in core),
                   key=lambda f: hashlib.sha256(f"{SALT}|{name}|{f}".encode()).hexdigest())
    total, of, i = sum(per_file.values()), {f: "train" for f in core}, 0
    for split, share in SHARES:
        got = 0
        while i < len(order) and got < share * total:
            of[order[i]] = split
            got += per_file[order[i]]
            i += 1
    of |= {f: "train" for f in order[i:]}
    owner = test_owner(name)
    return {u["id"]: of.get(u["path"], "train") if not u["test"] else of.get(owner.get(u["path"]), "train") for u in units}


def strictest(unit_ids, split: dict[str, str]) -> str:
    return min((split.get(u, "train") for u in unit_ids), key=ORDER.index, default="train")
