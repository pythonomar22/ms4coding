"""Run upstream product tests in isolation, then screen their facts as studying targets."""

import argparse
import ast
import asyncio
import os
import re
import shutil
import subprocess
import tempfile
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

import tinker
import tree_sitter_typescript
from dotenv import load_dotenv
from tree_sitter import Language, Parser

from ..config import CODEBASES, MODEL, ROOT
from ..practice.corpus import CORPORA, RUNTIME
from ..practice.sandbox import BUN, PROFILE, SCRATCH, _profile_params, python_paths
from ..run import write_json
from . import agreement
from ..train import dependence
from . import explanatory_supply as supply
from .explanation_pool import read
from .opening_query import freeze
from .paired_behavior import run_all

OUT = ROOT / "runs/train/upstream-factual-study-v1"
COMMERCE = {
    "retail": "detail_enrichment mock_retail product_options",
    "travel": "itinerary_extension mock_travel showcase_fixtures travel_merchant_occupancy",
    "telecom": "cart_add disclosure plan_matrix_extension telecom_merchant_plan_mix",
    "entertainment": "disclosure entertainment_merchant_pacing scarcity venue_map_extension waitlist",
}
OPENBOT = """channel-order channel-search channel-unread hotkey-layouts sidebar-preference theme-preference
transcript-messages voice-transcript voice-archive chat-messages channel-event-patch channel-history-notice"""
FILES = {
    "commerce": sorted(
        f"examples/{area}/api/tests/test_{x}.py"
        for area, names in COMMERCE.items()
        for x in names.split()
    ),
    "openbot": sorted(f"app/tests/{x}.test.ts" for x in OPENBOT.split()),
}
SKIP = re.compile(
    r"credential|provenance|injection|api.key|authenticat|authoriz|permission|attachment|malformed|only_the_offered_fan|unseen_plan_ids|session_record\(|set_cookie|headers=|bearer|dangerous|deleted channel",
    re.IGNORECASE,
)
AUTHOR = (
    supply.AUTHOR
    + """ The excerpt is an upstream test that passed at the pinned commit. Ask about a realistic product situation, using the assert/expect outcomes as evidence. Quote directly from the test body. A local helper may clarify its inputs. Do not mention the test name, give away the output in either wording, generalize an example to arbitrary inputs, invent fixture defaults, or ask people to memorize arbitrary test data. If the test only shows one meaningful fact, do not invent a second."""
)
REVIEW = (
    supply.REVIEW
    + """ The source is a passing upstream test. Require BOTH requested outcomes to follow from the actual assertions or their immediate expressions. A test title alone, assumptions about hidden helpers, and extrapolations from one value to all possible values are insufficient. Reject facts that are just copies of explicitly stated inputs, implementation-only testing details, or two restatements of one observation."""
)
PARA = (
    supply.PARA
    + """ Avoid the test name, answer hints and literal expected outputs. Keep all fixture conditions necessary to answer uniquely, including specific products when the behavior is product-specific."""
)


def py_cases(src):
    rows, helpers = [], {}
    for node in ast.parse(src).body:
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        if node.name.startswith("test_"):
            if not node.decorator_list and any(
                isinstance(a, ast.Assert) for a in ast.walk(node)
            ):
                rows.append((node.name, node.lineno, node.end_lineno))
        else:
            helpers[node.name] = ast.get_source_segment(src, node)
    return rows, helpers


def ts_cases(src):
    tree = Parser(Language(tree_sitter_typescript.language_typescript())).parse(
        src.encode()
    )
    todo, rows, helpers = [tree.root_node], [], {}
    for c in tree.root_node.named_children:
        if c.type == "function_declaration":
            helpers[c.child_by_field_name("name").text.decode()] = c.text.decode()
    while todo:
        node = todo.pop()
        if node.type == "call_expression":
            callee = node.child_by_field_name("function")
            args = node.child_by_field_name("arguments")
            if (
                callee.text in (b"test", b"it")
                and args
                and len(args.named_children) >= 2
            ):
                title = args.named_children[0]
                if title.type == "string" and b"expect(" in node.text:
                    rows.append(
                        (
                            ast.literal_eval(title.text.decode()),
                            node.start_point.row + 1,
                            node.end_point.row + 1,
                        )
                    )
                    continue
        todo.extend(reversed(node.named_children))
    return rows, helpers


def bun_cwd(repo, path, scratch, wrapper, env):
    cwd = repo
    if Path(path).name in {
        "channel-order.test.ts",
        "channel-search.test.ts",
        "channel-unread.test.ts",
    }:
        cwd = scratch / "repo"
        (cwd / "scripts").mkdir(parents=True)
        for rel in (
            "bunfig.toml",
            "package.json",
            "node_modules",
            "server",
            "shared",
            "examples",
        ):
            (cwd / rel).symlink_to(repo / rel)
        script = "scripts/generate-app-config.ts"
        shutil.copy2(repo / script, cwd / script)
        (cwd / "app").mkdir()
        for rel in ("package.json", "tsconfig.json", "node_modules"):
            (cwd / "app" / rel).symlink_to(repo / "app" / rel)
        for rel in ("src", "tests"):
            shutil.copytree(repo / "app" / rel, cwd / "app" / rel)
        subprocess.run(
            [*wrapper, BUN, "--no-env-file", script],
            cwd=cwd,
            env=env,
            capture_output=True,
            text=True,
            check=True,
            timeout=60,
        )
    return cwd


def checked_file(n, path):
    repo = CORPORA[n].repo
    src = (repo / path).read_text()
    src_lines = src.splitlines()
    SCRATCH.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=SCRATCH) as temp:
        scratch = Path(temp).resolve()
        report = scratch / "report.xml"
        env = {
            "PATH": "/usr/bin:/bin",
            "HOME": str(scratch),
            "TMPDIR": str(scratch),
            "TZ": "UTC",
            "LANG": "C.UTF-8",
        }
        if n == "commerce":
            env.update(
                PYTHONDONTWRITEBYTECODE="1",
                PYTHONPATH=os.pathsep.join(python_paths(n, repo)),
            )
            cmd = [
                str(RUNTIME / "venvs/commerce/bin/python"),
                "-m",
                "pytest",
                "-q",
                "-p",
                "no:cacheprovider",
                "--junitxml",
                str(report),
                path,
            ]
            rows, helpers = py_cases(src)
        else:
            cmd = [
                BUN,
                "test",
                "--reporter=junit",
                f"--reporter-outfile={report}",
                "./" + path,
            ]
            rows, helpers = ts_cases(src)
        wrapper = ["sandbox-exec", "-f", str(PROFILE), *_profile_params(scratch)]
        cwd = bun_cwd(repo, path, scratch, wrapper, env) if n == "openbot" else repo
        proc = subprocess.run(
            [*wrapper, *cmd],
            cwd=cwd,
            env=env,
            capture_output=True,
            text=True,
            timeout=180,
            check=False,
        )
        errors = (
            []
            if proc.returncode == 0
            else (proc.stdout + proc.stderr).splitlines()[-22:]
        )
        outcomes = []
        if report.exists():
            for case in ET.parse(report).iter("testcase"):
                outcomes.append(
                    {
                        "title": case.get("name"),
                        "class": case.get("classname"),
                        "line": case.get("line"),
                        "status": next(
                            (
                                k
                                for k in ("skipped", "failure", "error")
                                if case.find(k) is not None
                            ),
                            "passed",
                        ),
                    }
                )
    by_title = defaultdict(list)
    for case in outcomes:
        by_title[case["title"]].append(case)
    eligible = []
    for title, lo, hi in rows:
        matches = [
            r
            for r in by_title[title]
            if n == "commerce" or r["line"] is None or int(r["line"]) == lo
        ]
        if (
            len(matches) != 1
            or matches[0]["status"] != "passed"
            or not 4 <= hi - lo + 1 <= 100
        ):
            continue
        excerpt = "\n".join(src_lines[lo - 1 : hi])
        if SKIP.search(excerpt) or SKIP.search(matches[0]["class"] or ""):
            continue
        context = "\n\n".join(
            x
            for name, x in helpers.items()
            if len(x.splitlines()) <= 36
            and not SKIP.search(x)
            and re.search(r"\b" + re.escape(name) + r"\b", excerpt)
        )[:6000]
        definition = f"{path}::{title}@{lo}"
        eligible.append(
            {
                "definition": definition,
                "path": path,
                "qual": title,
                "start": lo,
                "line": lo,
                "end": hi,
                "fact": "The pinned upstream test passed with its assertions.",
                "excerpt": excerpt,
                "context": context,
                "sha256": dependence.digest(excerpt),
            }
        )
    return {
        "path": path,
        "sha256": dependence.digest(src),
        "exit": proc.returncode,
        "errors": errors,
        "executed": outcomes,
        "eligible": eligible,
    }


def pinned_commit(n):
    repo = CORPORA[n].repo
    rev = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=repo, text=True
    ).strip()
    if not rev.startswith(CODEBASES[n].commit) and not CODEBASES[n].commit.startswith(
        rev
    ):
        raise ValueError(f"Unpinned {n} checkout {rev}")
    if subprocess.check_output(["git", "diff", "HEAD", "--", *FILES[n]], cwd=repo):
        raise ValueError(f"Local modifications to {n} test pool")
    return rev


async def manifest(n):
    rev = await asyncio.to_thread(pinned_commit, n)
    limit = asyncio.Semaphore(4)

    async def one(path):
        async with limit:
            return await asyncio.to_thread(checked_file, n, path)

    files = await run_all([one(p) for p in FILES[n]])
    for f in files:
        print(n, f["path"], f["exit"], len(f["eligible"]), flush=True)
    freeze(OUT / n / "execution.json", files)
    ranked = [
        sorted(
            f["eligible"],
            key=lambda v: (
                agreement.seed("upstream-fact-v1", n, v["definition"]),
                v["definition"],
            ),
        )
        for f in files
    ]
    selection = [row[i] for i in range(6) for row in ranked if i < len(row)][:48]
    cfg = {
        "model": MODEL,
        "commit": rev,
        "author": AUTHOR,
        "paraphrase": PARA,
        "review": REVIEW,
        "frame": sorted(v["definition"] for f in files for v in f["eligible"]),
        "sites": {dependence.digest(v["definition"])[:20]: v for v in selection},
    }
    freeze(OUT / n / "config.json", cfg)
    return cfg


async def main(only):
    cfgs = {}
    for n in agreement.REPOS:
        p = OUT / n / "config.json"
        cfgs[n] = read(p) if p.exists() else await manifest(n)
        print(n, len(cfgs[n]["sites"]), "selected", flush=True)
    if only:
        return
    load_dotenv(ROOT / ".env")
    s = await tinker.ServiceClient().create_sampling_client(base_model=MODEL)
    gates = await run_all(
        [supply.author(n, s, root=OUT / n, cfg=cfgs[n]) for n in agreement.REPOS]
    )
    if not all(gates):
        write_json(
            OUT / "analysis/decision.json",
            {
                "advance": False,
                "stage": "calibration",
                "gates": dict(zip(agreement.REPOS, gates, strict=True)),
            },
        )
        return
    results = await run_all(
        [
            supply.samples(n, s, root=OUT / n, min_cases=12, min_files=6, min_gain=0.2)
            for n in agreement.REPOS
        ]
    )
    report = {}
    for n, r in zip(agreement.REPOS, results, strict=True):
        report[n] = {
            "confirmed": len(r["confirmed"]),
            "files": sorted({cfgs[n]["sites"][k]["path"] for k in r["confirmed"]}),
            "advance": r["advance"],
        }
    write_json(
        OUT / "analysis/decision.json",
        {
            "advance": all(r["advance"] for r in results),
            "stage": "supply",
            "repositories": report,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest-only", action="store_true")
    asyncio.run(main(parser.parse_args().manifest_only))
