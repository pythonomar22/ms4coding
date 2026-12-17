"""Practice tasks as training examples for on-policy self-distillation.

Student and teacher are the same model (Inkling 2 Mini; valid machine studying: the studied model is its own
teacher). They differ only in what they see:
  student  the practice prompt alone, as at exam time;
  teacher  the codebase's kit note and the source code of the definitions validation showed the task's outputs
           depend on (`source_defs`), then the same practice prompt.
A random WATCH share of the tasks (by hash of id, not by file) is never trained on: it tracks memorisation.
"""
import hashlib
import json
from dataclasses import dataclass, field

from ..practice import kit, units
from ..practice.corpus import CORPORA

WATCH = 0.10               # share of tasks held out to watch for memorisation
# Without it, the student (the model's agent habit) tries to explore with a tool ("Let me explore the repository
# first." then a bash call) and its answer ends there; training made that grow (opsd-1: 9 of 20 held-out answers).
NO_TOOLS = ("\n\nNo tools are available here: you cannot run code, read files or search the repository. Answer from "
            "what you know, with the program in one fenced code block.")
TEACHER_SOURCE_CHARS = 60_000  # about 18K tokens of privileged source per teacher prompt
TEACHER = ("You are studying the {title} codebase. The source code below is what this exercise depends on; use it to "
           "answer exactly as the code behaves.\n\n{kit}{source}\n\n---\n\n{prompt}")


@dataclass
class Task:
    id: str
    codebase: str
    prompt: str            # what the student sees
    teacher: str           # the same prompt behind privileged context
    question: str = ""     # the practice prompt as written (an exam-style question; with tools, no NO_TOOLS)
    context: str = ""      # the teacher's privileged context: kit note and source
    defs: list = field(default_factory=list)      # the source definitions the outputs depend on (nearest first)
    hidden: list = field(default_factory=list)    # cases the student's solve is graded on
    expected: list = field(default_factory=list)  # their outputs
    watch: bool = False


def source_block(name: str, defs: list[dict]) -> str:
    """The code of each definition, with its path and line span, nearest first, within TEACHER_SOURCE_CHARS."""
    parts, size, seen = [], 0, set()
    for d in defs:
        key = (d["path"], d["start"], d["end"])
        if key in seen:
            continue
        seen.add(key)
        lines = units.lines_of(name, d["path"])
        code = "\n".join(lines[d["start"] - 1:d["end"]])
        room = TEACHER_SOURCE_CHARS - size
        if room < 2_000:
            break
        if len(code) > room:  # an oversized definition: its beginning, marked as cut
            code = code[:room].rsplit("\n", 1)[0] + "\n... (cut)"
        part = f"### {d['path']}, `{d['qual']}`, lines {d['start']}-{d['end']}\n```\n{code}\n```"
        parts.append(part)
        size += len(part)
    return "\n\n".join(parts)


def tasks(name: str) -> list[Task]:
    """The codebase's practice tasks, each marked watch or not (deterministic)."""
    note = kit.note(name)
    out = []
    for line in CORPORA[name].out("contracts", "prompts.jsonl").read_text().splitlines():
        r = json.loads(line)
        hidden = [i for i in range(len(r["cases"])) if i not in r["shown"]]
        h = int(hashlib.sha256(f"watch|{r['id']}".encode()).hexdigest(), 16) / 16 ** 64
        source = source_block(name, r["source_defs"])
        out.append(Task(
            id=r["id"], codebase=name, prompt=r["prompt"] + NO_TOOLS,
            teacher=TEACHER.format(title=CORPORA[name].title, kit=note + "\n\n" if note else "", source=source,
                                   prompt=r["prompt"] + NO_TOOLS),
            question=r["prompt"], context=(note + "\n\n" if note else "") + source, defs=r["source_defs"],
            hidden=[r["cases"][i] for i in hidden], expected=[r["outputs"][i] for i in hidden], watch=h < WATCH))
    return out


def grouped_split(pool: list[Task]) -> tuple[list[Task], list[Task]]:
    """Reserve groups of exercises sharing a primary definition. Exclude every annotated
    definition of these exercises from training, in addition to the historical watch tasks."""
    def selected(task):
        key = task.defs[0]["id"]
        return int.from_bytes(hashlib.sha256(("challenge-v1|" + key).encode()).digest()[:2], "big") < 6554

    challenge = [t for t in pool if selected(t) and not t.watch]
    reserved = {}
    for t in challenge:
        for d in t.defs:
            reserved.setdefault(d["path"], set()).add((d["start"], d["end"]))
    train = [t for t in pool if not t.watch and not any(
        d["start"] <= end and start <= d["end"] for d in t.defs for start, end in reserved.get(d["path"], ())
    )]
    return train, challenge
