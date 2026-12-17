"""Measure which ordinary production function bodies are exercised by upstream feature-test modules."""

import ast
import asyncio
import json
import os
import re
import subprocess
import tempfile
from collections import defaultdict
from pathlib import Path

from ..config import CODEBASES, MODEL, ROOT
from ..practice import graph, sandbox
from ..practice.corpus import CORPORA, RUNTIME
from . import agreement, upstream_study
from ..train import dependence, render
from .explanation_pool import read
from .opening_query import freeze
from .paired_behavior import run_all

OUT = ROOT / "runs/train/test-coverage-study-v1"
COMMERCE = [
    "commerce-common/commerce_common/presentation.py",
    "examples/demo_common/merchant_fixtures.py",
    "examples/demo_common/storefront_fixtures.py",
]
for area, names in {
    "retail": "mock_retail mock_merchant",
    "travel": "mock_travel mock_merchant itinerary occupancy",
    "telecom": "mock_telecom mock_merchant plan_matrix plan_mix",
    "entertainment": "mock_ticketing mock_merchant ticketing hold_view venue_map event_pacing",
}.items():
    COMMERCE.extend(f"examples/{area}/api/{m}.py" for m in names.split())
OPENBOT = [
    "shared/voice-session.ts",
    "app/src/components/app-sidebar/app-sidebar.tsx",
    "app/src/components/channels/channel-chat.tsx",
    "app/src/components/channels/chat-messages.tsx",
    "app/src/components/channels/transcript-messages.ts",
    "app/src/lib/agents/default-agent.ts",
    "app/src/lib/channels/queries.ts",
    "app/src/lib/channels/use-channel-events.ts",
    "app/src/lib/hotkeys/hotkeys.ts",
    "app/src/lib/relative-time.ts",
    "app/src/lib/sidebar.ts",
    "app/src/lib/theme.ts",
    "app/src/lib/voice/archive.ts",
    "app/src/lib/voice/cut.ts",
    "app/src/lib/voice/agent-bridge.ts",
    "app/src/lib/voice/transcript.ts",
    "app/src/lib/voice/session.ts",
]
SKIP = re.compile(
    r"api[_-]?key|secret|credential|authenticat|authoriz|permission|bearer|password|inject|token.exfil|sql.query|sandbox|attachment|unsafe|websocket|\.delete\(|fetch\(|subprocess|child_process|\bclient\s*\(|sendEvent\(|this\.transport|\.unlink\(|\.remove_tree|X-Session|os\.environ|encrypt|decrypt",
    re.IGNORECASE,
)
DROP_NAME = re.compile(
    r"__|(^|\.)(constructor|delete|remove|reset|authorize|authenticate|close|release|refund|transfer|cancel_order|submit_order|create_order|set_state|checkout|mutate|restore_from)",
    re.IGNORECASE,
)
PROMPT = """Study the pinned production operation below. Write one compact factual note so another version of you can answer a colleague's future questions. State its concrete conditions and outcomes, exact thresholds, and the reasons for unintuitive behavior when supported. Include relevant local context without guessing what delegated code does. Use about 45-75 words. Also write one short natural question a colleague could ask about this exact behavior; omit the answer from the question. Return a JSON object with note, question, and quote. The quote must be one exact, contiguous 5-160 character fragment copied from the main definition."""


def files(n):
    names = COMMERCE if n == "commerce" else OPENBOT
    repo = CORPORA[n].repo
    result = []
    for rel in names:
        p = repo / rel
        if not p.exists() and n == "openbot":
            alt = p.with_suffix(".ts" if p.suffix == ".tsx" else ".tsx")
            if alt.exists():
                p = alt
        if not p.is_file():
            raise ValueError(f"Missing registered source file {rel}")
        result.append(str(p.relative_to(repo)))
    return sorted(result)


TRACE_PLUGIN = """import json, os, sys, pytest
from collections import defaultdict
config=json.load(open(sys.argv[1]))
root=config['repo']
targets={os.path.join(root,p):p for p in config['paths']}
lines=defaultdict(set)
def traceline(frame,event,arg):
    if event=='line':
        lines[targets[frame.f_code.co_filename]].add(frame.f_lineno)
    return traceline
def start(frame,event,arg):
    if event=='call' and frame.f_code.co_filename in targets and frame.f_code.co_name!='<module>':
        return traceline
    return None
class Plugin:
    @pytest.hookimpl(hookwrapper=True)
    def pytest_runtest_call(self,item):
        sys.settrace(start)
        try: yield
        finally: sys.settrace(None)
result=pytest.main(['-q','-p','no:cacheprovider',config['test']],plugins=[Plugin()])
json.dump({p:sorted(v) for p,v in lines.items()},open(config['out'],'w'))
sys.exit(result)
"""


def lcov(path, allowed):
    lines = defaultdict(set)
    active = None
    for s in path.read_text().splitlines():
        if s.startswith("SF:"):
            active = s.removeprefix("SF:").removeprefix("./")
        elif active in allowed and s.startswith("DA:"):
            ln, c, *_ = s.removeprefix("DA:").split(",")
            if int(c) > 0:
                lines[active].add(int(ln))
    return lines


def trace(n, path, paths):
    repo = CORPORA[n].repo
    sandbox.SCRATCH.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=sandbox.SCRATCH) as tmp:
        scratch = Path(tmp).resolve()
        env = {
            "PATH": "/usr/bin:/bin",
            "HOME": tmp,
            "TMPDIR": tmp,
            "TZ": "UTC",
            "LANG": "en_US.UTF-8",
            "PYTHONDONTWRITEBYTECODE": "1",
        }
        wrapper = [
            "sandbox-exec",
            "-f",
            str(sandbox.PROFILE),
            *sandbox._profile_params(scratch),
        ]
        if n == "commerce":
            env["PYTHONPATH"] = os.pathsep.join(sandbox.python_paths(n, repo))
            program = scratch / "trace.py"
            cfg = scratch / "config.json"
            dest = scratch / "trace.json"
            program.write_text(TRACE_PLUGIN)
            cfg.write_text(
                json.dumps(
                    {"repo": str(repo), "paths": paths, "test": path, "out": str(dest)}
                )
            )
            cmd = [str(RUNTIME / "venvs/commerce/bin/python"), str(program), str(cfg)]
            p = subprocess.run(
                [*wrapper, *cmd],
                cwd=repo,
                env=env,
                capture_output=True,
                text=True,
                timeout=180,
                check=False,
            )
            if p.returncode:
                raise ValueError(f"{path}: {p.stdout[-1200:]} {p.stderr[-400:]}")
            return {"test": path, "lines": read(dest)}
        cwd = upstream_study.bun_cwd(repo, path, scratch, wrapper, env)
        measures = []
        for mode in ("imports", "tests"):
            report = scratch / mode
            cmd = [
                sandbox.BUN,
                "test",
                "--coverage",
                "--coverage-reporter=lcov",
                f"--coverage-dir={report}",
            ]
            target = "./" + path
            if mode == "imports":
                marker = scratch / "coverage-imports.test.ts"
                marker.write_text(
                    "import "
                    + json.dumps(str(cwd / path))
                    + ';\nimport {test} from "bun:test";\ntest("__coverage_import_only__",()=>{});\n'
                )
                cmd += ["--test-name-pattern", "__coverage_import_only__"]
                target = str(marker)
            p = subprocess.run(
                [*wrapper, *cmd, target],
                cwd=cwd,
                env=env,
                capture_output=True,
                text=True,
                timeout=180,
                check=False,
            )
            if p.returncode or not (report / "lcov.info").exists():
                raise ValueError(f"{path} {mode}: {p.stderr[-1000:]}")
            measures.append(lcov(report / "lcov.info", paths))
        base, full = measures
        return {
            "test": path,
            "lines": {
                p: sorted(ls - base[p]) for p, ls in full.items() if ls - base[p]
            },
        }


def contexts(n, src, path):
    found = {}
    if n == "commerce":
        for v in ast.parse(src).body:
            if isinstance(v, (ast.Assign, ast.AnnAssign)):
                targets = v.targets if isinstance(v, ast.Assign) else [v.target]
                for t in targets:
                    for name in ast.walk(t):
                        if isinstance(name, ast.Name) and name.id.isupper():
                            found[name.id] = ast.get_source_segment(src, v)
    else:
        for m in re.finditer(
            r"^(?:export )?const ([A-Z][A-Z_0-9]+)\s*=\s*([^\n]{1,120});\s*$",
            src,
            re.MULTILINE,
        ):
            found[m[1]] = m.group(0).strip()
    return {k: v for k, v in found.items() if len(v) <= 3000 and not SKIP.search(v)}


def config(n, paths, profiles):
    repo = CORPORA[n].repo
    g = graph.Graph()
    texts = {}
    constants = {}
    for path in paths:
        src = (repo / path).read_text()
        texts[path] = src.splitlines()
        constants[path] = contexts(n, src, path)
        if n == "commerce":
            g.parse_python(path, src, {})
        else:
            g.parse_ts(path, src.encode(), set(paths), {})
    byfile = defaultdict(list)
    sources = {}
    for k, v in g.nodes.items():
        if v["kind"] not in ("function", "method") or DROP_NAME.search(v["qual"]):
            continue
        path = v["path"]
        lo, hi = v["start"], v["end"]
        src = "\n".join(texts[path][lo - 1 : hi])
        if (
            SKIP.search(src)
            or not 2 <= hi - lo + 1
            or not 12 <= len(render.TOKENIZER.encode_ordinary(src)) <= 2500
        ):
            continue
        sources[k] = {
            "path": path,
            "qual": v["qual"],
            "start": lo,
            "end": hi,
            "excerpt": src,
        }
    named = defaultdict(list)
    for k, v in sources.items():
        named[v["path"], v["qual"].split(".")[-1]].append(k)
    for k, v in sources.items():
        path = v["path"]
        lo, hi = v["start"], v["end"]
        nested = {
            line
            for node in g.nodes.values()
            if node["path"] == path and lo < node["start"] <= node["end"] <= hi
            for line in range(node["start"] + 1, node["end"] + 1)
        }
        coverage = {}
        for f in profiles:
            ls = [
                i for i in f["lines"].get(path, []) if lo < i <= hi and i not in nested
            ]
            if ls:
                coverage[f["test"]] = ls
        if not coverage:
            continue
        body = v["excerpt"]
        words = set(re.findall(r"\b[A-Za-z_][A-Za-z_0-9]*\b", body))
        deps = []
        for key, code in sorted(constants[path].items()):
            if key in words and code not in deps:
                deps.append(code)
        for name in sorted(words):
            ids = named.get((path, name), [])
            if len(ids) == 1 and ids[0] != k and name in g.uses[k]:
                dep = sources[ids[0]]
                if len(dep["excerpt"]) <= 1200 and not (
                    dep["start"] <= lo <= dep["end"] or lo <= dep["start"] <= hi
                ):
                    deps.append(dep["excerpt"])
        kept = []
        for dep in deps:
            if len(render.TOKENIZER.encode_ordinary("\n\n".join([*kept, dep]))) <= 700:
                kept.append(dep)
        context = "\n\n".join(kept)
        item = {
            **v,
            "context": context,
            "coverage": coverage,
            "covered_lines": len({i for ls in coverage.values() for i in ls}),
        }
        byfile[path].append((k, item))
    ranked = sorted(
        byfile,
        key=lambda p: (
            -len({t for _, u in byfile[p] for t in u["coverage"]}),
            agreement.seed("coverage-files", n, p),
            p,
        ),
    )
    lists = [
        sorted(
            byfile[p],
            key=lambda e: (
                -len(e[1]["coverage"]),
                -min(e[1]["covered_lines"], 20),
                agreement.seed("coverage-functions", n, e[0]),
                e[0],
            ),
        )
        for p in ranked
    ]
    chosen = [
        row[i]
        for i in range(max(map(len, lists), default=0))
        for row in lists
        if i < len(row)
    ][:50]
    if not chosen:
        raise ValueError(f"No trace-selected functions in {n}")
    return {
        "model": MODEL,
        "commit": CODEBASES[n].commit,
        "prompt": PROMPT,
        "scope": paths,
        "files_ranked": ranked,
        "eligible_functions": sum(map(len, lists)),
        "selected": {k: v for k, v in chosen},
        "eligible": {
            k: {"modules": len(v["coverage"]), "lines": v["covered_lines"]}
            for lis in lists
            for k, v in lis
        },
    }


async def manifest(n):
    paths = files(n)
    repo = CORPORA[n].repo
    rev = (
        await asyncio.to_thread(
            subprocess.check_output, ["git", "rev-parse", "HEAD"], cwd=repo, text=True
        )
    ).strip()
    if not rev.startswith(CODEBASES[n].commit) or await asyncio.to_thread(
        subprocess.check_output,
        ["git", "diff", "HEAD", "--", *paths, *upstream_study.FILES[n]],
        cwd=repo,
    ):
        raise ValueError("Trace inputs differ from pinned checkout")
    limit = asyncio.Semaphore(4)

    async def one(path):
        dest = OUT / n / "traces" / (dependence.digest(path)[:18] + ".json")
        if dest.exists():
            return read(dest)
        async with limit:
            profile = await asyncio.to_thread(trace, n, path, paths)
            freeze(dest, profile)
            return profile

    profiles = await run_all([one(p) for p in upstream_study.FILES[n]])
    cfg = config(n, paths, profiles)
    freeze(OUT / n / "config.json", cfg)
    print(
        n,
        len(profiles),
        "test modules",
        cfg["eligible_functions"],
        "eligible",
        len(cfg["selected"]),
        "selected",
        flush=True,
    )


async def main():
    await run_all([manifest(n) for n in agreement.REPOS])


if __name__ == "__main__":
    asyncio.run(main())
