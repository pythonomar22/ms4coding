"""Run one model-written program offline against a codebase, or against a mutant copy of it, in the macOS sandbox.

Python programs run from their own directory with the codebase's venv, importing the code from `root` (the pinned
clone, or a mutant copy) through PYTHONPATH, which precedes the venv's own installs. TypeScript programs are
repository-root scripts (`./src/...`): they run from a scratch mirror of `root`, one symlink per top-level entry, so
relative imports and node_modules resolve while the checkout itself is never written. Every run gets a fresh HOME and
TMPDIR, an allowlisted environment (no API key reaches a program), and the profile in sandbox.sb.
"""
import asyncio
import json
import os
import shutil
import signal
import tempfile
from dataclasses import dataclass
from pathlib import Path

from .corpus import CORPORA, ROOT, RUNTIME

PROFILE = Path(__file__).with_name("sandbox.sb")
TRACER = Path(__file__).with_name("trace_run.py")
SCRATCH = RUNTIME / "tmp"
SLOTS = int(os.environ.get("PRACTICE_SLOTS", max(1, (os.cpu_count() or 4) - 2)))  # programs running at once
NODE = shutil.which("node") or "node"
BUN = str(RUNTIME / "tools/node_modules/.bin/bun")
_slots: dict = {}


@dataclass
class Run:
    code: int     # exit code; -9 when the time limit killed it
    out: str
    err: str
    lines: dict | None = None  # trace=True: {repository path: [executed function-body line, ...]}

    @property
    def text(self) -> str:
        return self.out + self.err


def _semaphore() -> asyncio.Semaphore:
    loop = asyncio.get_running_loop()
    return _slots.setdefault(loop, asyncio.Semaphore(SLOTS))


def python_paths(name: str, root: Path) -> list[str]:
    """The directories a Python program imports the codebase from, re-rooted at `root` (the clone or a mutant copy):
    the corpus's own import directories (dspy: the clone itself; commerce: `examples` and the MCP server directories,
    as its pytest.ini and conftest.py add them), then each package directory the venv's editable installs point at."""
    corpus = CORPORA[name]
    repo, dirs = str(corpus.repo), [str(root / p) for p in corpus.pythonpath]
    site = next((RUNTIME / f"venvs/{name}/lib").glob("python3*/site-packages"))
    editable = [line.strip() for pth in sorted(site.glob("_editable_impl_*.pth")) for line in pth.read_text().splitlines()]
    return [str(Path(d)) for d in dirs] + [d.replace(repo, str(root), 1) for d in editable if d.startswith(repo)]


def _profile_params(scratch: Path) -> list[str]:
    home = Path.home()
    params = {"SCRATCH": scratch, "PROJECT_TESTSETS": ROOT / "testsets", "PROJECT_DEVSETS": ROOT / "devsets",
              "PROJECT_RUNS": ROOT / "runs",
              "PROJECT_DOCS": ROOT / "docs", "PROJECT_GIT": ROOT / ".git", "PROJECT_ENV": ROOT / ".env",
              "HOME_SSH": home / ".ssh", "HOME_CLAUDE": home / ".claude", "HOME_CLAUDE_JSON": home / ".claude.json",
              "HOME_CODEX": home / ".codex", "HOME_AWS": home / ".aws", "HOME_PROJECTS": home / "projects"}
    return [arg for k, v in params.items() for arg in ("-D", f"{k}={os.path.realpath(v)}")]


def _command(name: str, program: Path, root: Path, scratch: Path, trace: bool) -> tuple[list[str], Path, dict]:
    """(argv, working directory, extra environment) for one run."""
    if CORPORA[name].lang == "python":
        python = str(RUNTIME / f"venvs/{name}/bin/python")
        paths = python_paths(name, root)
        argv = [python, str(TRACER), str(scratch / "lines.json"), str(program), str(root)] if trace else [python, str(program)]
        return argv, program.parent, {"PYTHONPATH": os.pathsep.join(paths), "PYTHONDONTWRITEBYTECODE": "1",
                                      "DSPY_CACHEDIR": str(scratch / "dspy_cache")}
    mirror = scratch / "repo"
    mirror.mkdir()
    for entry in root.iterdir():
        (mirror / entry.name).symlink_to(entry)
    copy = mirror / ".ho_program.ts"
    shutil.copy(program, copy)
    argv = [NODE, "--import", "tsx", str(copy)] if name == "openclaw" else [BUN, "run", str(copy)]
    return argv, mirror, {}


async def run(name: str, program: str, root: Path | None = None, env: dict | None = None, timeout: float = 300,
              trace: bool = False) -> Run:
    """Run `program` against `root` (default: the pinned clone). env may set TZ, LANG, LC_ALL and RUN_HASHSEED (the
    environment check's perturbations). trace (Python only): also record which repository lines ran, by path relative
    to `root` (the graph's paths)."""
    corpus = CORPORA[name]
    root = (root or corpus.repo).resolve()
    SCRATCH.mkdir(parents=True, exist_ok=True)
    async with _semaphore():
        scratch = Path(tempfile.mkdtemp(dir=SCRATCH)).resolve()
        try:
            (scratch / "home").mkdir()
            (scratch / "tmp").mkdir()
            path = scratch / f"program.{corpus.ext}"
            path.write_text(program + "\n")
            argv, cwd, extra = _command(name, path, root, scratch, trace)
            env = env or {}
            environ = {"PATH": f"{Path(argv[0]).parent}:{Path(NODE).parent}:/usr/bin:/bin", "HOME": str(scratch / "home"),
                       "TMPDIR": str(scratch / "tmp"), "NO_COLOR": "1", "TZ": env.get("TZ", "UTC"),
                       "LANG": env.get("LANG", "C.UTF-8"), "LC_ALL": env.get("LC_ALL", "C.UTF-8"),
                       "PYTHONHASHSEED": env.get("RUN_HASHSEED", "0"), **extra}
            proc = await asyncio.create_subprocess_exec(
                "sandbox-exec", "-f", str(PROFILE), *_profile_params(scratch), *argv, cwd=cwd, env=environ,
                stdin=asyncio.subprocess.DEVNULL, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
                start_new_session=True)
            try:
                out, err = await asyncio.wait_for(proc.communicate(), timeout)
            except asyncio.TimeoutError:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:  # (it ended between the time limit and the kill: 12-11, a generator died of this)
                    pass
                await proc.wait()
                return Run(-9, "", f"timeout {timeout:.0f} s")
            lines = json.loads((scratch / "lines.json").read_text()) if trace and (scratch / "lines.json").exists() else None
            return Run(proc.returncode, out.decode(errors="replace"), err.decode(errors="replace"), lines)
        finally:
            shutil.rmtree(scratch, ignore_errors=True)
