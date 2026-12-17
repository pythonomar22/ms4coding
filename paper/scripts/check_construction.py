"""Trace the four exams through the original October generation archive.

Run locally with --archive /path/to/generation-checkout. The optional --sessions
takes a read-only SQLite database to check the model and reasoning effort for
the recorded generation threads. Only repository-level counts leave this script.
The selection replay streams prior texts once and compares only aggregate
audit counts to the archived notes. It cannot verify individual audit ratings.
No program from the archive is executed and no model is invoked.
"""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import io
import json
from pathlib import Path
import re
import sqlite3

from tables import EXAMS, PAPER, ROOT

FINAL = {
    "dspy": "44538760367536407fdc9751e942b80933a4634a4780946481422ce357e7840d",
    "openclaw": "89a67f1af166aa83654e39b6b478de7bc32c4962b9daaa950930125963c245b7",
    "commerce": "391a97824328d3fe41ad7406e874114add70f204cfbfefc5044ce1e935e20379",
    "openbot": "31fe900d14a6aa817d478aad563a5d2afabe00bd200adb0885a9cbd94a8c7183",
}
OUTPUT = PAPER / "analysis" / "construction.csv"


def records(path):
    return list(map(json.loads, path.read_bytes().splitlines()))


def unique(rows):
    rows = list(rows)
    by_id = {r["id"]: r for r in rows}
    assert len(by_id) == len(rows)
    return by_id


def checked_sessions(root, database):
    """Look up only the model and effort fields for completed builder calls."""
    with sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True) as db:
        counts = Counter()
        threads = set()
        for repo in FINAL:
            for path in (root / repo).glob("*/*/result.json"):
                step = path.parent.parent.name
                with (path.parent / "events.jsonl").open() as f:
                    event = json.loads(next(f))
                assert event["type"] == "thread.started"
                thread = event["thread_id"]
                assert thread not in threads
                threads.add(thread)
                model, effort = db.execute("SELECT model, reasoning_effort FROM threads WHERE id=?",
                                           (thread,)).fetchone()
                assert model == "gpt-6-astra"
                assert effort == ("high" if step in ("taxonomy", "gen") else "xhigh")
                counts[step] += 1
        print("Matched generator sessions:", dict(sorted(counts.items())))
        assert counts["gen"] == 46 and counts["taxonomy"] == 4 and counts["critic"] == 19


def check_audit_notes(archive):
    """The notes give stage totals only. Check these against the printed table."""
    note = (archive / "experiments/106-heldout-sets.md").read_text()
    recorded = re.findall(r"^\| [123] \| after [^|]+ \| (\d+) \| (\d+) \| (\d+) \|$", note, re.M)
    table = (PAPER / "main.tex").read_text().split(r"\label{tab:audit}", 1)[1].split(r"\end{table}", 1)[0]
    printed = re.findall(r"^After [^&]+ & (\d+) & (\d+) & (\d+) & (\d+)", table, re.M)
    assert len(recorded) == len(printed) == 3
    for row, (n, *cells) in zip(recorded, printed):
        assert tuple(cells) == row and sum(map(int, row)) == int(n)
    print("Audit table agrees with the three aggregate summaries in the project notes.")


def shingles(text):
    text = re.sub(r"\s+", " ", text.lower())
    return {text[i:i+8] for i in range(max(1, len(text)-7))}


def overlap_scores(archive, repo, questions):
    """Recompute Jaccard maxima before rounding for the tie breaker.

    Index the relatively few candidate requests, streaming the much larger
    reference sets to avoid materializing all training text at once.
    """
    maxima = dict.fromkeys(questions, 0.)
    prior = archive / "runs/heldout/decontam" / (repo + ".jsonl")
    if repo in ("commerce", "openbot"):
        assert not prior.exists()
        return maxima
    postings = defaultdict(list)
    for key, grams in questions.items():
        for gram in grams:
            postings[gram].append(key)
    indexed = set(postings)
    with prior.open() as f:
        for line in f:
            other = shingles(json.loads(line)["text"])
            hits = Counter(key for gram in other.intersection(indexed) for key in postings[gram])
            for key, hit in hits.items():
                union = len(questions[key]) + len(other) - hit
                maxima[key] = max(maxima[key], hit / union)
    return maxima


def replay_selection(archive, repo, topics, candidates, reviews, checked, ledger, initial):
    """Reconstruct the first 50 places before the two reviews and substitutions."""
    requests = {key: (review["revised_question"] if review["verdict"] == "revise"
                      else candidates[key]["question"]) for key, review in reviews.items()}
    grams = {key: shingles(text) for key, text in requests.items()}
    maxima = overlap_scores(archive, repo, grams)
    for key, entry in ledger.items():
        assert entry["max_ref_similarity"] == round(maxima[key], 3)
        assert entry["quality"] == reviews[key]["quality"]
        assert entry["label"] == checked[key]["label"]
    files = {key: {s["path"] for s in row["evidence"]} for key, row in checked.items()}
    issues = {key: set(row["seed_issues"]) for key, row in candidates.items()}
    selected = []
    quota, remainder = divmod(50, len(topics))
    for i, topic in enumerate(topics):
        pool = [key for key, entry in ledger.items() if entry["label"] == topic and entry["dropped"] is None]
        pool.sort(key=lambda key: (-reviews[key]["quality"], maxima[key]))
        used_files, used_issues = set(), set()
        for _ in range(quota + (i < remainder)):
            best = max(pool, key=lambda key: (
                reviews[key]["quality"] - 0.5 * len(files[key] & used_files)
                - 0.5 * bool(issues[key] & used_issues)))
            pool.remove(best)
            used_files.update(files[best])
            used_issues.update(issues[best])
            for key in selected:
                assert len(grams[best] & grams[key]) < 0.5 * len(grams[best] | grams[key])
            selected.append(best)
    assert selected == list(initial)
    assert all(initial[key]["question"] == requests[key] for key in selected)
    if repo == "commerce":
        # The two chart requests in Appendix A.3. Only the broader one was selected.
        kept, dropped = "commerce_ho_f7489f670088", "commerce_ho_7f8f752cc6f8"
        assert kept in initial and dropped not in initial
        assert reviews[kept]["verdict"] == "revise" and reviews[dropped]["verdict"] == "reject"
        assert kept in reviews[dropped]["reasons"] and "overlap" in reviews[dropped]["reasons"]
        assert "executor" in candidates[kept]["question"] and "executor" not in requests[kept]
        assert "Messages runtime" in requests[kept] and "Messages runtime" not in candidates[kept]["question"]
        for key in (kept, dropped):
            claims = candidates[key]["rubric"]
            assert reviews[key]["gold_claim_scores"] == [1] * len(claims)
            assert any(all(s in claim["statement"] for s in ("81", "40", "endpoints")) for claim in claims)
        # Check the criterion before and after the critic revised the retained request.
        for s in (shingles(candidates[kept]["question"]), grams[kept]):
            assert len(s & grams[dropped]) < 0.5 * len(s | grams[dropped])
    print(f"Replayed {repo} screening and selection from {len(ledger)} candidates.")


def check_repo(archive, repo):
    folder = archive / "runs" / "heldout" / repo
    frozen = archive / "data" / (repo + "_heldout.jsonl")
    assert hashlib.sha256(frozen.read_bytes()).hexdigest() == FINAL[repo]
    assert records(frozen) == records(ROOT / "testsets" / (repo + ".jsonl"))
    final = unique(records(frozen))
    assert len(final) == 50
    if repo in ("dspy", "openclaw"):
        assert records(archive / "data" / (repo + ".jsonl")) == records(ROOT / "testsets/original" / (repo + ".jsonl"))
    raw = folder.parent / "seeds" / (repo + ".json")
    issue_count = len(json.loads(raw.read_text())) if raw.exists() else 0
    issues = {r["number"] for r in records(folder / "taxonomy/issues.jsonl")}
    taxonomy = json.loads((folder / "taxonomy/codex/result.json").read_text())
    assert {v["number"] for v in taxonomy["assignments"]} == issues
    labels = {r["name"] for r in taxonomy["labels"]}
    topics = {r["topic"] for r in final.values()}
    assert labels - topics == ({"computer_control_and_lifecycle"} if repo == "openbot" else set())

    def collect(step, field):
        return [r for f in sorted((folder / step).glob("*/result.json"))
                for r in json.loads(f.read_text())[field]]

    generated = collect("gen", "candidates")
    candidates = {repo + "_ho_" + hashlib.sha256(c["question"].encode()).hexdigest()[:12]: c
                  for c in generated}
    checked = unique(records(folder / "validated.jsonl"))
    reviews = unique(collect("critic", "reviews"))
    ledger = unique(records(folder / "selection_ledger.jsonl"))
    assert candidates.keys() == checked.keys() == reviews.keys() == ledger.keys()
    assert len(generated) == len(checked)
    assert all(not r["problems"] and r["exit"] == 0 for r in checked.values())
    rejects = Counter()
    for key, row in ledger.items():
        review = reviews[key]
        marks = review["gold_claim_scores"]
        if review["verdict"] == "reject":
            reason = "critic rejected"
        elif len(marks) != len(candidates[key]["rubric"]) or not all(m == 1 for m in marks):
            reason = "gold not full marks under own rubric"
        else:
            assert row["max_ref_similarity"] < .5
            reason = None
        assert row["dropped"] == reason
        rejects[reason] += 1

    initial = unique(records(folder / "selected_v1.jsonl"))
    ordered_topics = [r["name"] for r in taxonomy["labels"] if r["name"] in topics]
    replay_selection(archive, repo, ordered_topics, candidates, reviews, checked, ledger, initial)
    swaps = records(folder / "swaps.jsonl")
    assert initial.keys() - final.keys() == {r["id"] for r in swaps}
    assert final.keys() - initial.keys() == {r["replaced_by"] for r in swaps}
    for r in swaps:
        assert initial[r["id"]]["topic"] == final[r["replaced_by"]]["topic"]
    for key, row in final.items():
        candidate = candidates[key]
        assert not ledger[key]["dropped"] and checked[key]["label"] == row["topic"]
        assert row["evidence"] == checked[key]["evidence"]
        assert set(candidate["seed_issues"]) <= issues
        text = row["gold_answer"].splitlines()
        assert text[0].startswith(text[-1]) and re.fullmatch(r"\x60{3,}", text[-1])
        assert "\n".join(text[1:-1]) == candidate["program"].rstrip()

    if repo == "commerce":
        first = next(iter(final))
        assert "start with an empty cart" not in initial[first]["question"].lower()
        assert "start with an empty cart" in final[first]["question"].lower()
        assert "backend increments=[8, 2], final=10" in checked[first]["stdout_tail"]
        assert [r["weight"] for r in final[first]["rubric"][:3]] == [30, 10, 5]
    stats = dict(repo=repo, raw=issue_count, filtered=len(issues),
                 assigned=sum(v["label"] in labels for v in taxonomy["assignments"]),
                 proposed=len(labels), topics=len(topics), candidates=len(generated),
                 validated=len(checked), rejected=rejects["critic rejected"],
                 below_full=rejects["gold not full marks under own rubric"],
                 eligible=rejects[None], selected=len(final),
                 anchored=sum(bool(candidates[k]["seed_issues"]) for k in final),
                 swaps=len(swaps))
    # The recorded grader, rather than an editor's change flag, determines
    # whether a program was checked again against the proposed rubric.
    for tag in ("r1", "r2", "r2s1"):
        grades = unique(collect("goldcheck_" + tag, "items"))
        stats["checks_" + tag] = len(grades)
        revert = folder / ("goldcheck_reverted_" + tag + ".jsonl")
        failed = set(unique(records(revert))) if revert.exists() else set()
        stats["reverted_" + tag] = len(failed)
        if not grades:
            assert tag == "r2s1" and not swaps
            continue
        before = unique(records(folder / ("input_" + tag + ".jsonl")))
        if tag == "r1":
            after = unique(records(folder / "input_r2.jsonl"))
        elif tag == "r2" and swaps:
            after = unique(records(folder / "input_r2s1.jsonl"))
        else:
            after = final
        for key, check in grades.items():
            if key not in after:
                assert key in initial and key not in final
                continue
            if key in failed:
                assert after[key] == before[key]
            else:
                assert check["claim_scores"] == [1] * len(after[key]["rubric"])
        for key in after.keys() & before.keys() - grades.keys():
            assert after[key] == before[key]
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--sessions", type=Path)
    parser.add_argument("--output", type=Path, help="Write aggregate counts instead of comparing to the saved CSV")
    args = parser.parse_args()
    if args.sessions:
        checked_sessions(args.archive/"runs/heldout", args.sessions)
    check_audit_notes(args.archive)
    data = [check_repo(args.archive, repo) for repo, _ in EXAMS]
    sink = io.StringIO()
    writer = csv.DictWriter(sink, tuple(data[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(data)
    if args.output:
        args.output.write_text(sink.getvalue())
    elif sink.getvalue() != OUTPUT.read_text():
        raise ValueError("Reconstructed counts differ from the archived totals")
    print("Matched all 200 project records and all 50 released records.")


if __name__ == "__main__":
    main()
