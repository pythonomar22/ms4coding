"""Acquire a frozen symbol index using only ordinary, clipped study-tool observations."""

import argparse
import asyncio
import hashlib
import json
import re
import string
import subprocess
from dataclasses import asdict, dataclass

from ..config import CODEBASES, ROOT, STUDY_TOOL_CALLS
from ..practice.corpus import CORPORA
from ..train import episode, render
from .opening_query import freeze

OUT = ROOT / "runs/train/budgeted-source-locations-v1"
REPOS = ("commerce", "openbot", "dspy")
LETTERS = string.ascii_lowercase
# The same POSIX-ERE-compatible declaration prefix is used for grep and parsing.
DECL = {
    "python": r"^[ \t]*(async[ \t]+)?(def|class)[ \t]+",
    "ts": r"^([ \t]*(export[ \t]+)?((async|declare|abstract|default)[ \t]+)*(function|class|type|enum|interface)|[ \t]*export[ \t]+(declare[ \t]+)?(const|let))[ \t]+",
}
TRUNCATED = re.compile(r"^\.\.\. \[truncated \d+ characters; narrow the request\]$")


@dataclass(frozen=True, order=True)
class Partition:
    root: str
    prefix: str = ""
    allowed: str = LETTERS

    def children(self):
        if len(self.allowed) == 1:
            return Partition(self.root, self.prefix + self.allowed, LETTERS).children()
        mid = len(self.allowed) // 2
        return [
            Partition(self.root, self.prefix, chars)
            for chars in (self.allowed[:mid], self.allowed[mid:])
        ]

    def arguments(self, lang, ext):
        # POSIX git grep needs a literal tab inside this class.
        prefix = DECL[lang].replace(r"\t", "\t")
        return {
            "pattern": prefix + "_*" + self.prefix + "[" + self.allowed + "]",
            "path": self.root,
            "glob": "*." + ext,
            "ignore_case": True,
        }


def unpack(observation, lang):
    if observation == "No matches.":
        return 0, False, []
    lines = observation.splitlines()
    header = re.fullmatch(r"(\d+) matching lines", lines[0]) if lines else None
    if not header:
        raise ValueError("Study tool returned a non-observation: " + observation[:160])
    clipped = bool(TRUNCATED.fullmatch(lines[-1]))
    # clip() can end anywhere on its final text line. Discard that line on truncation,
    # even in the boundary case where it was just complete.
    rows = lines[1:-2] if clipped else lines[1:]
    result = []
    for row in rows:
        parts = row.split(":", 2)
        if len(parts) != 3 or not parts[1].isdigit():
            raise ValueError("Malformed numbered match")
        match = re.match(DECL[lang] + r"(?P<name>[a-zA-Z_][a-zA-Z0-9_]*)", parts[2])
        if match:
            # Repo.grep also clips individual rows to 300 characters. An identifier
            # reaching that boundary could be a partial name.
            if len(row) == 300 and match.end() == len(parts[2]):
                continue
            result.append((parts[0], int(parts[1]), match["name"]))
    return int(header[1]), clipped, result


def digest(obj):
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()


async def study(name):
    corpus = CORPORA[name]
    tool = episode.repo(name)
    revision = (
        await asyncio.to_thread(
            subprocess.check_output,
            ["git", "-C", tool.root, "rev-parse", "HEAD"],
            text=True,
        )
    ).strip()
    if revision != CODEBASES[name].commit:
        raise ValueError("Source revision differs from registration")
    queue = [Partition(root) for root in corpus.roots]
    unresolved = []
    seen = set()
    trace = []
    while queue:
        args = [p.arguments(corpus.lang, corpus.ext) for p in queue]
        obs = await asyncio.gather(*(tool.call("grep", json.dumps(a)) for a in args))
        for p, a, o in zip(queue, args, obs, strict=True):
            count, clipped, rows = unpack(o, corpus.lang)
            trace.append(
                {
                    "partition": asdict(p),
                    "arguments": a,
                    "observation": o,
                    "matches": count,
                    "complete_addresses": len(rows),
                    "clipped": clipped,
                }
            )
            seen.update(rows)
            if clipped:
                unresolved.append((count - len(rows), p))
        if not unresolved or STUDY_TOOL_CALLS - len(trace) < 2:
            break
        unresolved.sort(key=lambda pair: (-pair[0], pair[1]))
        _, p = unresolved.pop(0)
        queue = p.children()
    addresses = [list(row) for row in sorted(seen)]
    root = OUT / name
    cfg = {
        "revision": revision,
        "declared_roots": list(corpus.roots),
        "calls": len(trace),
        "max_calls": STUDY_TOOL_CALLS,
        "observations_sha256": digest(trace),
        "addresses_sha256": digest(addresses),
        "addresses": len(addresses),
        "files": len({r[0] for r in addresses}),
        "clipped_observations": sum(x["clipped"] for x in trace),
        "total_observation_chars": sum(len(x["observation"]) for x in trace),
        "observation_tokens": sum(
            len(render.TOKENIZER.encode_ordinary(x["observation"])) for x in trace
        ),
        "index_utf8_bytes": len(json.dumps(addresses, ensure_ascii=False).encode()),
        "remaining_clipped_partitions": len(unresolved),
        "addressing": "adaptive declaration prefix, POSIX grep; complete observed names only",
    }
    freeze(root / "trace.json", trace)
    freeze(root / "addresses.json", addresses)
    freeze(root / "config.json", cfg)
    print(name, cfg, flush=True)


async def main():
    await asyncio.gather(*(study(n) for n in REPOS))


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    asyncio.run(main())
