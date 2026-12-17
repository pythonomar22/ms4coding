"""What the sandbox can say exactly about an answer: the rungs a reward can stand on without any model.

    program   it has a program in a code block that imports the repository's code
    parses    the program is valid syntax (Python; a TypeScript program is taken as parsing)
    imports   its import lines, run alone against the real code, succeed: every name is where it says it is
    runs      it runs clean within the practice rules (study_exam.fault)
    depends   it then stops passing on a mutant of the question's evidence lines: it tests the code asked about
    catches   and fails there at one of its own checks

Each rung needs the one before it. Why these: at the exam an adapter's program runs about one time in seven and the
answer scores 71 where it does and 44 where it does not; 9-17% of the names adapters import are not in the module
named against 2% for the unstudied model (NOTES.md, 2026-11-29 and 12-03). `ladder` is the share of the PAID rungs
reached. `runs` is not one of them: a reward that pays for a program that merely runs is paid by a trivial one
(shaped rewards for tool calls that only execute are gamed: Bespoke Labs 2025, ToolRL 2025), so running counts
only through `depends`, which a program that tests nothing about the question's code does not reach. Where no
mutant can be made of the evidence lines, a program that runs is given both rungs: it could not have shown more.
"""
import ast

from ..practice import contracts
from ..practice.corpus import CORPORA
from . import study_exam, study_work

RUNGS = ("program", "parses", "imports", "runs", "depends", "catches")
PAID = ("program", "parses", "imports", "depends", "catches")


def import_lines(program: str) -> str | None:
    """A Python program's top-level import statements, as a program of their own (None when it does not parse)."""
    try:
        tree = ast.parse(program)
    except SyntaxError:
        return None
    lines = [ast.get_source_segment(program, node) for node in tree.body if isinstance(node, ast.Import | ast.ImportFrom)]
    return "\n".join(filter(None, lines)) + '\nprint("imports ok")\n'


async def checks(name: str, answer: str, evidence: list[dict] | None = None) -> dict[str, bool]:
    """The rungs an answer reaches (all False from the first it misses). `evidence`: the question's deciding line
    ranges ({path, start, end}); without it `depends` and `catches` are not tried."""
    got = dict.fromkeys(RUNGS, False)
    program = study_work.program_of(name, answer) if answer.strip() else None
    if program is None:
        return got
    got["program"] = True
    alone = import_lines(program) if CORPORA[name].lang == "python" else ""
    if alone is None:
        return got
    got["parses"] = True
    got["imports"] = not alone or (await contracts.run(name, alone, timeout=60)).code == 0
    if not got["imports"] or await study_exam.fault(name, answer):
        return got
    got["runs"] = True
    if evidence:
        mutants = await study_work.kills(name, program, evidence)
        got["depends"], got["catches"] = mutants in ("caught", "changed", "none"), mutants in ("caught", "none")
    return got


def ladder(got: dict[str, bool]) -> float:
    """The paid rungs reached, as a share of them."""
    return sum(got[r] for r in PAID) / len(PAID)
