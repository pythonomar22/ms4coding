"""Candidates: what a contract is written about, built from the verified catalog and the call graph.
  probe     one verified entry: its situation becomes the task, its program the reference's core
  composed  a call path of 2-3 units in distinct files whose definitions hold 2-4 verified entries
  deep      a root definition and >= 4 units it reaches within 3 cross() hops, with >= 3 entries on that tree
A path or tree gives up to PER_SET candidates, each on its own entries. Each candidate takes the strictest split of its
units. -> runs/practice/<codebase>/contracts/candidates.jsonl (development candidates first, then hash order)
"""
import collections
import re
import hashlib

from . import callgraph, checks, records, rules, units
from .catalog import path as catalog_path
from .corpus import CORPORA

MAX_SITES = {"probe": 1, "composed": 4, "deep": 6}
MIN_SITES = {"probe": 1, "composed": 2, "deep": 3}
PER_SET = 3
SITE_KEYS = ("path", "line", "kind", "text", "def", "qual", "start", "end")


def h(s: str) -> str:
    return hashlib.sha256(f"gen|{s}".encode()).hexdigest()


def entries(name: str) -> list[dict]:
    """Verified catalog entries a contract may build on: caught by mutation, and their program uses no private code
    and no rejected stand-in (a probe's reference grows from it)."""
    # an assert of the probe caught a mutant on the decision's own lines (`decisive`); a mutant that only made the
    # code crash further on, or changed a neighbouring line, does not show the probe checks the decision
    # (independent reviews, 2026-11-26)
    rows = [e for e in records.read(catalog_path(name, "verified.jsonl")) if e.get("decisive")]
    rows = [e for e in rows if not checks.private(name, e["program"]) and not checks.fake(name, e["program"], [e["def"]])
            and not rules.problems(name, e["program"])]  # every program rule, as it stands now
    # one entry per behaviour copied across the example applications (commerce's examples/<vertical>/...: the same file
    # name and the same decision text in two to four verticals), the first in hash order
    seen, out = set(), []
    for e in sorted(rows, key=lambda e: h(f"{e['path']}:{e['line']}:{e['kind']}")):
        key = (e["path"].rsplit("/", 1)[-1], re.sub(r"\s+", " ", e["text"]).strip(), e["kind"]) \
            if e["path"].startswith("examples/") else (e["path"], e["line"], e["kind"])
        if key not in seen:
            seen.add(key)
            out.append(e)
    return sorted(out, key=lambda e: (e["path"], e["line"], e["kind"]))


def sites_on(defs: list[dict], by_path: dict) -> list[dict]:
    """The entries inside the given definitions, most-used first, one per decision (an entry within WINDOW lines of
    one already taken in the same file is the same decision)."""
    found = {}
    for d in defs:
        for e in by_path.get(d["path"], ()):
            if d["start"] <= e["line"] <= d["end"]:
                found.setdefault((e["path"], e["line"]), e)
    out = []
    for e in sorted(found.values(), key=lambda e: (-e["use"], e["path"], e["line"])):
        if not any(o["path"] == e["path"] and abs(o["line"] - e["line"]) <= checks.WINDOW for o in out):
            out.append(e)
    return out


def spread(sites: list[dict], defs: list[dict], n: int) -> list[dict]:
    """At most n sites, round-robin over the definitions so every definition with a site gets one first."""
    per = [[s for s in sites if d["path"] == s["path"] and d["start"] <= s["line"] <= d["end"]] for d in defs]
    out, seen = [], set()
    while len(out) < n and any(per):
        for p in per:
            while p and (p[0]["path"], p[0]["line"]) in seen:
                p.pop(0)
            if p and len(out) < n:
                s = p.pop(0)
                seen.add((s["path"], s["line"]))
                out.append(s)
    return out


def subsets(sites: list[dict], defs: list[dict], family: str) -> list[list[dict]]:
    order, n = spread(sites, defs, len(sites)), MAX_SITES[family]
    parts = [order[i:i + n] for i in range(0, len(order), n)][:PER_SET]
    return [p for p in parts if len(p) >= MIN_SITES[family]]


def build(name: str) -> list[dict]:
    defs, edges = callgraph.call_graph(name)
    by_path = collections.defaultdict(list)
    for e in entries(name):
        by_path[e["path"]].append(e)
    rec = lambda k: {x: defs[k][x] for x in ("id", "path", "name", "start", "end", "unit")}
    site = lambda e: {x: e[x] for x in SITE_KEYS}
    out = []
    for e in sorted((e for es in by_path.values() for e in es), key=lambda e: (e["path"], e["line"], e["kind"])):
        if u := units.unit_of(name, e["path"], e["line"]):
            out.append({"family": "probe", "id": f"probe:{e['path']}:{e['line']}:{e['kind']}", "units": [u],
                        "defs": [{"id": e["def"], "path": e["path"], "name": (e["qual"] or "").split(".")[-1],
                                  "start": e["start"], "end": e["end"], "unit": u}], "sites": [site(e)]})
    best = {}  # composed: the strongest 2- and 3-unit chain per unit set holding >= 2 entries
    for d1 in defs:
        for d2 in callgraph.cross(name, d1):
            chains = [(d1, d2)] + [(d1, d2, d3) for d3 in callgraph.cross(name, d2) if defs[d3]["path"] != defs[d1]["path"]]
            for c in chains:
                key = tuple(defs[d]["unit"] for d in c)
                if len(set(key)) < len(key):
                    continue
                found = sites_on([defs[d] for d in c], by_path)
                if len(found) >= MIN_SITES["composed"]:
                    k = tuple(sorted(key))
                    w = sum(edges[a].get(b, 0) for a, b in zip(c, c[1:]))
                    best[k] = max(best.get(k, (0, 0, "", c)), (len({s["def"] for s in found}), w, h("|".join(c)), c))
    for *_, c in best.values():
        ds, key = [rec(d) for d in c], [defs[d]["unit"] for d in c]
        for i, part in enumerate(subsets(sites_on(ds, by_path), ds, "composed")):
            out.append({"family": "composed", "id": f"composed:{'+'.join(key)}#{i}", "units": key, "defs": ds,
                        "sites": [site(e) for e in part]})
    deep = {}  # deep: per root, the definitions it reaches within 3 cross() hops
    for root in defs:
        hop, frontier = {root: 0}, [root]
        for i in (1, 2, 3):
            frontier = [t for f in frontier for t in callgraph.cross(name, f) if t not in hop]
            hop |= {t: i for t in frontier}
        unit_set = {defs[d]["unit"] for d in hop}
        tree = sorted(hop, key=lambda d: (hop[d], -len(sites_on([defs[d]], by_path)), h(d)))
        found = sites_on([defs[d] for d in tree], by_path)
        if len(unit_set) >= 4 and len(found) >= MIN_SITES["deep"]:
            k = frozenset(unit_set)
            deep[k] = max(deep.get(k, (0, "", None)), (len(found), h(root), tree))
    for k, (_, _, tree) in deep.items():
        ds = [rec(d) for d in tree]
        for i, part in enumerate(subsets(sites_on(ds, by_path), ds, "deep")):
            out.append({"family": "deep", "id": f"deep:{tree[0]}#{i}", "units": sorted(k), "defs": ds,
                        "sites": [site(e) for e in part]})
    split = units.split_of(name)
    for c in out:
        c["split"] = units.strictest(c["units"], split)
    return sorted(out, key=lambda c: (c["split"] != "dev", h(c["id"])))


def write(name: str) -> list[dict]:
    cs = build(name)
    records.write(CORPORA[name].out("contracts", "candidates.jsonl"), cs)
    return cs
