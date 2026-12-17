"""What the practice pipeline knows about each codebase: its code roots, language, how a program runs, and the
repository-only header every writer prompt opens with (the README's own opening prose; nothing from a testset)."""
import os
import re
from dataclasses import dataclass
from functools import cache
from pathlib import Path

from ..config import CODEBASE_DIR, CODEBASES, ROOT

# per codebase: OUT/<name>/{graph.json, units.jsonl, kit/, catalog/, contracts/}; PRACTICE_OUT redirects (e.g. a smoke)
OUT = Path(os.environ.get("PRACTICE_OUT", ROOT / "runs" / "practice")).resolve()
RUNTIME = ROOT / ".practice"               # venvs and tools the programs run with (practice/setup.sh)


@dataclass(frozen=True)
class Corpus:
    name: str
    roots: tuple[str, ...]  # directories that hold the code; the graph, units and catalog cover only these
    lang: str               # "python" or "ts"
    where: str              # how a program runs, as the writer prompts say it
    import_hint: str        # how a program imports the code (student and writer prompts)
    imports: str            # regex: a program imports the repository's code
    pythonpath: tuple[str, ...] = ()  # Python: directories (repo-relative) on the import path, as the repository's own
                                      # test configuration puts them there; ahead of the venv's editable installs

    @property
    def repo(self) -> Path:
        return CODEBASE_DIR / self.name

    @property
    def title(self) -> str:
        return CODEBASES[self.name].title

    @property
    def language(self) -> str:
        return "Python" if self.lang == "python" else "TypeScript"

    @property
    def ext(self) -> str:
        return "py" if self.lang == "python" else "ts"

    def out(self, *parts: str) -> Path:
        path = OUT.joinpath(self.name, *parts)
        path.parent.mkdir(parents=True, exist_ok=True)
        return path


CORPORA = {c.name: c for c in [
    Corpus("dspy", ("dspy", "tests"), "python",
           "any directory, as a user of the installed library runs a script with `python program.py`",
           "import dspy (and its submodules) as a user of the installed library does",
           r"^\s*(from|import)\s+dspy\b", pythonpath=(".",)),
    Corpus("openclaw", ("src", "extensions"), "ts",
           "the repository root with `node --import tsx program.ts`, importing the code by relative path such as `./src/...`",
           "import the repository's modules by relative path from the repository root, e.g. "
           "`import { x } from \"./src/...\"`, as a script placed at the root does",
           r"(from\s+|import\(\s*)['\"]\./(src|extensions)/"),
    Corpus("commerce", ("commerce-common", "shopping-agent", "merchant-agent", "examples", "tests"), "python",
           "any directory, as a user of the installed packages runs a script with `python program.py`",
           "import the repository's installed packages (commerce_common, shopping_agent, merchant_agent and their "
           "runtime packages), the example applications as top-level packages (retail.api, travel.api, telecom.api, "
           "entertainment.api, demo_common) and the two MCP server modules (storefront_mcp_server, merchant_mcp_server), "
           "all already on the import path as the repository's test configuration puts them",
           r"^\s*(from|import)\s+(commerce_common|shopping_agent|merchant_agent\w*|shopping_agent\w*|demo_common"
           r"|retail|travel|telecom|entertainment|storefront_mcp_server|merchant_mcp_server)\b",
           # pytest.ini: pythonpath = examples; conftest.py: the MCP servers' directories
           pythonpath=("examples", "shopping-agent/managed-agents/storefront-mcp-server",
                       "merchant-agent/managed-agents/merchant-mcp-server")),
    Corpus("openbot", ("server", "shared"), "ts",
           "the repository root with `bun run program.ts`, importing the code by relative path such as `./server/src/...`",
           "import the repository's modules by relative path from the repository root, e.g. "
           "`import { x } from \"./server/src/...\"`, as a script placed at the root does",
           r"(from\s+|import\(\s*)['\"]\./(server|shared)/"),
]}


@cache
def readme_intro(name: str, lo: int = 800, hi: int = 1800) -> str:
    """The README's opening prose: whole paragraphs until at least `lo` characters (at most `hi`), with HTML, images,
    badges, headings and link-only lines dropped."""
    text = re.sub(r"<!--.*?-->", "", (CORPORA[name].repo / "README.md").read_text(errors="replace"), flags=re.S)
    keep: list[str] = []
    for para in re.split(r"\n\s*\n", text):
        para = "\n".join(l for l in para.splitlines() if not re.match(r"\s*(<[^>]+>|!\[|\[!\[)", l)).strip()
        words = len(re.sub(r"\[([^\]]*)\]\([^)]*\)|https?://\S+|[*_#>|·\-]", " ", para).split())
        if words < 12:
            continue
        if keep and sum(map(len, keep)) + len(para) > hi:
            if sum(map(len, keep)) >= lo:
                break
            continue
        keep.append(para)
        if sum(map(len, keep)) >= lo:
            break
    return "\n\n".join(keep)


def header(name: str) -> str:
    """The opening of every writer prompt: which codebase, at which commit, in the README's own words."""
    cb = CODEBASES[name]
    github = cb.url.removeprefix("https://github.com/").removesuffix(".git")
    return (f"This is about the {cb.title} codebase ({github} at commit {cb.commit[:12]}).\n\n"
            f"From the repository's README:\n\n{readme_intro(name)}")
