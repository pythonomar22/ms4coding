"""Check a low-cost alternative to mixing raw passages into the notebook's first result.

Measure named locations, not visible source or answer quality. Keep the actual first page
of source exactly as it is. Replace the second half of the eight suggested locations with
unseen files from an independent BM25 ranking of production source files. The production
roots are the ones already used by the study code. No evidence enters the ranking.
"""
from collections import defaultdict
import json
from statistics import fmean

from ...notebook import FURTHER, Notebook
from ...practice.graph import code_files, is_test_path
from .records import DEV, require
from .retrieval import fold, hit, material, scored, summarize, without_fold


def render(locations):
    return ", ".join(f"{p} (lines {lo}-{hi})" for p, lo, hi in locations)


def suggest(shown, further, raw, room):
    """Return four ordinary suggestions then four raw ones. Keep the whole footer under 900 chars."""
    saved = further[:FURTHER // 2]
    seen = {p for p, _, _ in shown + saved}
    start = "\n\nNext for this query (page 2): " + render(saved) + "\nOther source files: "
    while saved and len(start) > room:
        saved = saved[:-1]
        start = "\n\nNext for this query (page 2): " + render(saved) + "\nOther source files: "
    extra = []
    for item in raw:
        if item[0] not in seen and len(start + render(extra + [item])) <= room:
            extra.append(item)
            seen.add(item[0])
            if len(extra) == FURTHER // 2:
                break
    return saved + extra


def append_paths(shown, further, ranking, room):
    """Preserve all ordinary suggestions. Add only file names that fit the remaining space."""
    existing = {p for p, _, _ in shown + further}
    prefix = "\n\nNext for this query (page 2): " + render(further) + "\nOther source files: "
    paths = []
    for p in ranking:
        if p not in existing and len(prefix + ", ".join(paths + [p])) <= room:
            paths.append(p)
            existing.add(p)
            if len(paths) == 4:
                break
    # An empty range counts only for file names.
    return further + [(p, 1, 0) for p in paths]


def metric(q, keep, hits):
    seen = defaultdict(set)
    for path, lo, hi in hits:
        seen[path].update(range(lo, hi + 1))
    spans = [e for e in q["evidence"] if keep(e)]
    return [sum(e["path"] in seen for e in spans), sum(hit(e, seen) for e in spans), len(spans)]


def score(panels, qs):
    """Counterfactual pages can differ by file. Score each span once, average within questions first."""
    rows = defaultdict(lambda: defaultdict(lambda: [0, 0, 0]))
    for part, book, extras in panels:
        for q in qs:
            def keep(e):
                return part is None or fold(e["path"]) == part
            if not any(keep(e) for e in q["evidence"]):
                continue
            order = book.rank(q["question"])
            pages = book.pages(order, 1)
            shown = book._merged(pages[0])
            after = book._merged(pages[1][:FURTHER * 2])[:FURTHER] if len(pages) == 2 else []
            require(len("\n\nNext for this query (page 2): " + render(after)) <= 900, "footer overflow")
            require(sum(map(book._cost, pages[0])) <= book.limit - 900, "body overflow")
            proposed = suggest(shown, after, extras[q["id"]], 900)
            more = append_paths(shown, after, (book.chunks[i]["path"] for i in order), 900)
            other = append_paths(shown, after, (p for p, _, _ in extras[q["id"]]), 900)
            for name, tail in (("body_only", []), ("original", after), ("four_raw_files", proposed),
                               ("append_more_notebook_paths", more), ("append_raw_paths", other)):
                total = rows[name][q["id"]]
                result = metric(q, keep, shown + tail)
                for j, v in enumerate(result):
                    total[j] += v
    out = {}
    for name, by_q in rows.items():
        require(all(by_q[q["id"]][2] == len(q["evidence"]) for q in qs), "missing span")
        out[name] = {field: 100 * fmean(row[i] / row[2] for row in by_q.values())
                     for i, field in enumerate(["file_named", "range_named"])}
    return out


def source_indexes(cb, chunks):
    """Production files and their individual windows, without study writing."""
    allowed = {p for p in code_files(cb) if not is_test_path(p)}
    production = [c for c in chunks if c["path"] in allowed]
    text = defaultdict(list)
    for c in production:
        text[c["path"]].extend(c["lines"])
    files = Notebook([{"path": p, "start": 1, "lines": lines} for p, lines in text.items()], [])
    return files, Notebook(production, [])


def run(cb):
    chunks, keys, qs = material(cb)
    files, raw = source_indexes(cb, chunks)
    extras = {}
    for q in qs:
        loc = {}
        for i in raw.rank(q["question"]):
            c = raw.chunks[i]
            loc.setdefault(c["path"], (c["path"], c["start"], c["start"] + len(c["lines"]) - 1))
        ranking = [files.chunks[i]["path"] for i in files.rank(q["question"])]
        extras[q["id"]] = [loc[p] for p in ranking if p in loc]
    return {"production_files": len(files.chunks), "raw_production": summarize(scored(raw, qs)),
            "ordinary": score([(None, Notebook(chunks, keys), extras)], qs),
            "file_masked": score(((f, Notebook(chunks, without_fold(keys, f)), extras) for f in range(4)), qs)}


if __name__ == "__main__":
    print(json.dumps({cb: run(cb) for cb in DEV}, indent=2))
