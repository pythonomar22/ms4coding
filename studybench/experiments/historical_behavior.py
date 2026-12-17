"""Compile blinded old and new examples from two unmodified historical production packages."""

import asyncio
import io
import subprocess
import tarfile
import tempfile
from pathlib import Path

from ..config import ROOT
from ..practice import contracts
from ..practice.corpus import CORPORA
from ..train import dependence
from .opening_query import freeze
from .paired_behavior import run_all

OUT = ROOT / "runs/train/historical-behavior-study-v1"
PROGRAMS = {
    "roster": 'import { oneLine } from "./server/src/channels/text.ts";\nfunction solve(x:any){return oneLine(x.text, x.limit)}',
    "calendar": 'import { describeCron } from "./server/src/routines/schedule.ts";\nfunction solve(x:any){return describeCron(x.expression)}',
    "header": """import dspy
class Reading(dspy.Signature):
    tag: str = dspy.InputField()
    report: str = dspy.OutputField()
def solve(x):
    return dspy.ChatAdapter().parse(Reading, x["completion"])["report"]
""",
    "optional": """from typing import Optional
from dspy.adapters.utils import parse_value
def solve(x):
    return parse_value(x["text"], Optional[str])
""",
}
SPECS = {
    "roster": (
        "openbot",
        "5eea77ee",
        "server/src/channels/text.ts",
        "A channel roster turns a title into a one-line preview with a display limit. What exact preview string is displayed for each input?",
    ),
    "calendar": (
        "openbot",
        "deb6b57b",
        "server/src/routines/schedule.ts",
        "An owner views the English description of a routine specified by a five-field cron expression. What exact description does the owner see for each expression?",
    ),
    "header": (
        "dspy",
        "43114839",
        "dspy/adapters/chat_adapter.py",
        "A chat response is parsed for a signature with a single string output named report. What exact string does the chat adapter put into that field for each completion?",
    ),
    "optional": (
        "dspy",
        "28a7f786",
        "dspy/adapters/utils.py",
        "A text value goes through the adapter's value parser for a field annotated Optional[str]. What exact string is returned for each value?",
    ),
}
VERSIONS = ("parent", "child")
REPOS = ("openbot", "dspy")


def inputs():
    titles = [
        ("A👍🏾West", 4),
        ("B🇨🇦Desk", 4),
        ("C👨‍👩‍👧Room", 3),
        ("D1️⃣Tag", 4),
        ("E👩‍🚀Home", 3),
        ("F👍🏻Note", 3),
        ("M👩‍🍳Tea", 3),
        ("N🇯🇵Trip", 4),
        ("P👍🏽Cafe", 4),
        ("R2️⃣Hall", 4),
        ("S👨‍🔧Gate", 3),
        ("T👩‍🎨Wall", 4),
        ("V🇫🇮Lake", 3),
        ("W👍🏿Yard", 4),
    ]
    days = [
        "1,1,3",
        "0,0,2",
        "2,4,2",
        "4,4,5",
        "5,5,6",
        "3,0,3",
        "2,2,5",
        "3,1,3",
        "6,6,2",
        "0,3,0",
        "4,2,4",
        "5,1,5",
        "1,1,6",
        "3,3,4",
    ]
    words = [
        "birch",
        "amber",
        "cobalt",
        "dune",
        "elm",
        "flint",
        "garnet",
        "hazel",
        "indigo",
        "jade",
        "kelp",
        "lilac",
        "maple",
        "nutmeg",
    ]
    partners = [
        "fern",
        "pear",
        "coal",
        "oak",
        "opal",
        "pine",
        "mint",
        "reed",
        "rose",
        "sage",
        "silk",
        "teal",
        "vine",
        "wax",
    ]
    return {
        "roster": [{"text": title, "limit": limit} for title, limit in titles],
        "calendar": [
            {"expression": f"{(i * 7 + 3) % 60} {(i * 3 + 5) % 24} * * {d}"}
            for i, d in enumerate(days)
        ],
        "header": [
            {
                "completion": f"[[ ## report ## ]] {w} desk\n{p} notice\n[[ ## completed ## ]]"
            }
            for w, p in zip(words, partners, strict=True)
        ],
        "optional": [
            {"text": f"{w} label [{p}]"} for w, p in zip(words, partners, strict=True)
        ],
    }


def git(repo, *args):
    return subprocess.check_output(["git", "-C", str(repo), *args])


def unpack(n, rev, root, commit):
    repo = CORPORA[n].repo
    paths = (
        ["dspy"]
        if n == "dspy"
        else ["server/src", "server/package.json", "shared", "package.json"]
    )
    data = git(repo, "archive", "--format=tar", rev, "--", *paths)
    with tarfile.open(fileobj=io.BytesIO(data)) as archive:
        archive.extractall(root, filter="data")
    if n == "dspy":
        dependencies = ROOT / ".practice/history-deps" / commit
        if not dependencies.is_dir():
            raise ValueError("Historical DSPy dependencies are missing")
        for entry in dependencies.iterdir():
            if entry.is_dir() and entry.name.endswith(".dist-info"):
                continue
            if (
                entry.name not in ("bin", "__pycache__")
                and not (root / entry.name).exists()
            ):
                (root / entry.name).symlink_to(
                    entry, target_is_directory=entry.is_dir()
                )
    if n == "openbot":
        for path in ("node_modules", "server/node_modules", "shared/node_modules"):
            if (repo / path).exists():
                (root / path).symlink_to(repo / path, target_is_directory=True)


async def observed(k):
    n, commit, path, spec = SPECS[k]
    cases = inputs()[k]
    folder = OUT / n
    freeze(
        folder / (k + "-inputs.json"),
        {
            "workflow": spec,
            "old": cases[:6],
            "fresh": cases[6:],
            "program": PROGRAMS[k],
            "commit": commit,
            "path": path,
        },
    )
    repo = CORPORA[n].repo

    async def version(v):
        rev = (
            git(repo, "rev-parse", commit + ("^" if v == "parent" else ""))
            .decode()
            .strip()
        )
        with tempfile.TemporaryDirectory(prefix="ms-history-") as tmp:
            root = Path(tmp)
            await asyncio.to_thread(unpack, n, rev, root, commit)
            src = (root / path).read_bytes()
            if src != git(repo, "show", rev + ":" + path):
                raise ValueError("Extracted implementation differs")
            a, b = await run_all(
                [
                    contracts.outputs(n, PROGRAMS[k], cs, root=root, timeout=90)
                    for cs in (cases, list(reversed(cases)))
                ]
            )
            ok = a[0] is not None and b[0] is not None and a[0] == b[0][::-1]
            return {
                "revision": rev,
                "module_sha256": dependence.digest(src.decode()),
                "values": a[0] if ok else None,
                "issue": None if ok else (a[2][-1600:], b[2][-1600:]),
            }

    versions = dict(
        zip(VERSIONS, await run_all([version(v) for v in VERSIONS]), strict=True)
    )
    if all(v["values"] is not None for v in versions.values()):
        left, right = [versions[v]["values"] for v in VERSIONS]
        old_values = {x for x in left[:6] + right[:6] if isinstance(x, str)}
        slots = [
            i
            for i in range(6, len(cases))
            if all(
                isinstance(x, str) and x and x not in old_values
                for x in (left[i], right[i])
            )
            and left[i] != right[i]
        ]
        stable = all(isinstance(x, str) and x for x in left[:6] + right[:6]) and any(
            a != b for a, b in zip(left[:6], right[:6], strict=True)
        )
    else:
        slots, stable = [], False
    eligible = bool(stable) and len(slots) >= 6
    result = {"versions": versions, "eligible_indices": slots, "eligible": eligible}
    freeze(folder / (k + "-native.json"), result)
    print(k, len(slots), "eligible", eligible, flush=True)
    return eligible


async def main():
    flags = await run_all([observed(k) for k in SPECS])
    freeze(
        OUT / "analysis/supply.json",
        {"operations": dict(zip(SPECS, flags, strict=True)), "advance": all(flags)},
    )


if __name__ == "__main__":
    asyncio.run(main())
