"""Contracts: the practice environment's form. A contract is {task, reference, cases}: the reference defines `solve`,
and running it on the cases fixes the outputs, so the answer key is what the code does, even where the writer guessed
wrong. A student later writes `solve` from the task and two shown examples and is checked by running it on the other
cases. This module holds the harness that runs a program on the cases, the recording run (twice: deterministic), and the
wording shared by the writer and student prompts.
"""
import ast
import hashlib
import json
import re
import secrets
from pathlib import Path

from . import rules
from .corpus import CORPORA
from .sandbox import run

N_CASES, N_SHOWN, MIN_DISTINCT, MIN_MADE = 10, 2, 4, 3  # MIN_MADE: distinct once input echoes are masked
PARSED = {"python": "a dict, list, str, int, float, bool or None", "ts": "an object, array, string, number, boolean or null"}
SIG = {"python": "def solve(case)", "ts": "function solve(input: any): any  (it may be async)"}
IN_MEMORY = ("No network, no real model or external service, no database or files outside the program's own directory: "
             "construct what the path needs in memory, as the repository's own tests do.")
OFFLINE = {"dspy": "No network and no real language model: if the path needs an LM, configure `dspy.utils.DummyLM` (or "
                   "another offline stand-in the library provides) inside solve.",
           "openclaw": IN_MEMORY, "commerce": IN_MEMORY, "openbot": IN_MEMORY}
OFFLINE_KIT = "No network, no real language model or external service: construct what the path needs offline, as shown above."
DISTINCTIONS = ("omitted versus explicit settings, empty versus missing values, precedence between settings, the order "
                "things happen in, state carried across calls, inputs the code treats specially (edge cases, "
                "validation, fallbacks)")
ASSERTS = {"python": r"^\s*assert\b|\braise AssertionError\b", "ts": r"(?<![\w.])assert(\.\w+)?\s*\("}
FAILED = re.compile(r"AssertionError|Assertion failed|Traceback \(most recent call last\)")
SCHEMA = {"type": "object", "additionalProperties": False, "required": ["task", "reference", "cases"],
          "properties": {"task": {"type": "string"}, "reference": {"type": "string"},
                         "cases": {"type": "array", "items": {"type": "string"}}}}
STUDENT = ("{task}\n\nWrite this as one complete, runnable {language} program that defines `{sig}` and uses {lib}: "
           "{imports}. Examples of what solve must return:\n\n{examples}\n\nThe program will be run offline on other "
           "inputs of the same form, and each result compared with what solve must return exactly, as JSON (the order of "
           "an object's keys does not matter). Define "
           "solve and what it needs, but do not call or test it yourself: the grader supplies the inputs. Answer with "
           "the program in one fenced code block.")

PY_FRAMES = """
import sys as _bc_sys
def _bc_caught(code, offset, exc):
    if code.co_filename != __file__:
        return
    files, tb = [], exc.__traceback__
    while tb is not None:
        if not files or files[-1] != tb.tb_frame.f_code.co_filename:
            files.append(tb.tb_frame.f_code.co_filename)
        tb = tb.tb_next
    print("BC_FRAME {tag}" + _bc_json.dumps([globals().get("_bc_i", -1), type(exc).__name__, str(exc)[:300], files]), flush=True)
_bc_sys.monitoring.use_tool_id(4, "bc_frames")
_bc_sys.monitoring.register_callback(4, _bc_sys.monitoring.events.EXCEPTION_HANDLED, _bc_caught)
_bc_sys.monitoring.set_events(4, _bc_sys.monitoring.events.EXCEPTION_HANDLED)"""
TS_FRAMES = """var __bcCase: number = -1;
function __bcCaught(e: any) {
  const frames = String(e?.stack ?? "").split("\\n").filter((l) => /^\\s+at /.test(l)).map((l) => l.trim()).slice(0, 40);
  console.log("BC_FRAME {tag}" + JSON.stringify([__bcCase, e?.constructor?.name ?? typeof e, String(e?.message ?? e).slice(0, 300), frames]));
}
"""


def harness(name: str, cases: list, expect: list | None = None, nonce: str = "", frames: bool = False) -> str:
    """Code appended to a program that defines solve: run every case and print `BC_OUT <nonce> <json>` (expect=None:
    a recording run), or compare each result with `expect` and exit 1 unless every case matches. Results are canonical
    JSON; a raised exception is the result {"__raised__": name}. frames: also print `BC_FRAME <nonce> [case, name,
    message, frames]` for every exception a handler of the program catches (where a reported error was raised)."""
    tag = f"{nonce} " if nonce else ""
    if CORPORA[name].lang == "python":
        return f"""

import json as _bc_json{PY_FRAMES.replace('{tag}', tag) if frames else ''}
_BC_CASES = _bc_json.loads({json.dumps(cases)!r})
_BC_EXPECT = {('_bc_json.loads(' + repr(json.dumps(expect)) + ')') if expect is not None else 'None'}
_bc_bad = []
for _bc_i, _bc_c in enumerate(_BC_CASES):
    try:
        _bc_o = _bc_json.loads(_bc_json.dumps(solve(_bc_c), sort_keys=True))
    except Exception as _bc_e:  # noqa: BLE001
        _bc_o = {{"__raised__": type(_bc_e).__name__}}
        if _BC_EXPECT is None:
            print(f"BC_ERR {{_bc_i}} {{type(_bc_e).__name__}}: {{str(_bc_e)[:300]!r}}", flush=True)
    if _BC_EXPECT is None:
        print("BC_OUT {tag}" + _bc_json.dumps(_bc_o, sort_keys=True), flush=True)
    elif _bc_o != _BC_EXPECT[_bc_i]:
        _bc_bad.append(_bc_i)
if _BC_EXPECT is not None:
    print("BC_DIFFERS " + _bc_json.dumps(_bc_bad), flush=True)
    if _bc_bad:
        raise SystemExit(1){chr(10) + '_bc_sys.monitoring.set_events(4, 0)' if frames else ''}
print("BC_COMPLETE {tag}".strip(), flush=True)
"""
    return f"""

{TS_FRAMES.replace('{tag}', tag) if frames else ''}const __bcCases: any[] = JSON.parse({json.dumps(json.dumps(cases))});
const __bcExpect: any[] | null = {('JSON.parse(' + json.dumps(json.dumps(expect)) + ')') if expect is not None else 'null'};
const __bcCanon = (v: any): any => Array.isArray(v) ? v.map(__bcCanon)
  : (v !== null && typeof v === "object") ? Object.fromEntries(Object.keys(v).sort().map((k) => [k, __bcCanon(v[k])])) : v;
(async () => {{
  const bad: number[] = [];
  for (let i = 0; i < __bcCases.length; i++) {{
    let out: any;{' __bcCase = i;' if frames else ''}
    try {{ out = __bcCanon(JSON.parse(JSON.stringify(await (solve as any)(__bcCases[i])) ?? "null")); }}
    catch (e: any) {{
      out = {{ __raised__: e?.constructor?.name ?? "Error" }};{' __bcCaught(e);' if frames else ''}
      if (__bcExpect === null) console.log(`BC_ERR ${{i}} ${{out.__raised__}}: ${{JSON.stringify(String(e?.message ?? e).slice(0, 300))}}`);
    }}
    if (__bcExpect === null) console.log("BC_OUT {tag}" + JSON.stringify(out));
    else if (JSON.stringify(out) !== JSON.stringify(__bcCanon(__bcExpect[i]))) bad.push(i);
  }}
  if (__bcExpect !== null) {{ console.log("BC_DIFFERS " + JSON.stringify(bad)); if (bad.length) process.exit(1); }}
  console.log("BC_COMPLETE {tag}".trim());
  process.exit(0);
}})().catch((e) => {{ console.log("BC_HARNESS_ERROR " + String(e)); process.exit(1); }});
"""


def canon(value) -> str:
    """Exact JSON form: `true` is not `1`, a key order is not a difference."""
    return json.dumps(value, sort_keys=True)


async def outputs(name: str, program: str, cases: list, timeout: float = 300, *,
                  root: Path | None = None) -> tuple[list | None, int, str]:
    """One recording run -> (results, or None if it did not complete; exit code; output)."""
    nonce = secrets.token_hex(8)
    r = await run(name, program + harness(name, cases, nonce=nonce), root=root, timeout=timeout)
    got = [json.loads(l.split(" ", 2)[2]) for l in r.out.splitlines() if l.startswith(f"BC_OUT {nonce} ")]
    done = r.code == 0 and f"BC_COMPLETE {nonce}" in r.out and len(got) == len(cases)
    return (got if done else None), r.code, r.text


async def record(name: str, reference: str, cases: list) -> tuple[list | None, list[str]]:
    """Run the reference on every case twice -> (outputs, problems for the writer)."""
    outs, errs = [], {}
    for _ in range(2):
        got, code, text = await outputs(name, reference, cases)
        if got is None:
            return None, [f"the reference did not run to completion on the cases (exit {code}); the end of its "
                          f"output:\n{text[-1800:]}"]
        outs.append(got)
        for l in text.splitlines():
            if l.startswith("BC_ERR "):
                i, msg = l[len("BC_ERR "):].split(" ", 1)
                errs.setdefault(int(i), msg)
    problems = []
    if list(map(canon, outs[0])) != list(map(canon, outs[1])):
        diff = [i for i, (a, b) in enumerate(zip(*outs)) if canon(a) != canon(b)]
        problems.append(f"the reference is not deterministic: cases {diff} gave different results on two runs")
    raised = [i for i, o in enumerate(outs[0]) if isinstance(o, dict) and set(o) == {"__raised__"}]
    if raised:
        shown = "; ".join(f"case {i}: {errs.get(i, outs[0][i]['__raised__'])}" for i in raised[:3])
        problems.append(f"solve raised on cases {raised} ({shown}): catch an exception the library raises on purpose "
                        "and return it as data; fix any other")
    if (n := len({canon(o) for o in outs[0]})) < MIN_DISTINCT:
        problems.append(f"only {n} different outputs over the {len(cases)} cases: choose cases whose outputs differ "
                        f"(at least {MIN_DISTINCT})")
    elif (n := distinct(cases, outs[0])) < MIN_MADE:
        problems.append(f"only {n} different outputs over the {len(cases)} cases once values copied from the input are "
                        f"left aside: choose cases for which the library itself returns different results (at least "
                        f"{MIN_MADE})")
    return outs[0], problems


# ---- assert coverage: every assert of a recipe or probe program must run ---------------------------------------
# A program that tries guessed inputs and checks the claimed behaviour only inside a branch that may not run passes
# exit 0 and even mutation (the other branch's checks catch the mutant). So the clean run is repeated on a copy whose
# every assert statement first records that it ran; an assert that never ran is a problem.
TS_ASSERT = re.compile(r"^\s*(await\s+)?(assert(\.\w+)*|expect)\s*\(")
PY_ASSERT_CALL = re.compile(r"^(assert\w*|self\.assert\w+|pytest\.fail)$")
HITS = "__bc_hits "
TS_HITS = ("const __bcHits = new Set<number>();\nfunction __bcHit(i: number) { __bcHits.add(i); }\n"
           "process.on(\"exit\", () => { console.log(\"\\n" + HITS + "\" + JSON.stringify([...__bcHits])); });\n")
PY_HITS = ("import atexit as _bc_atexit\n_bc_hits = set()\ndef _bc_hit(i):\n    _bc_hits.add(i)\n"
           "_bc_atexit.register(lambda: print('\\n" + HITS + "' + str(sorted(_bc_hits)), flush=True))\n")


def counted(lang: str, program: str) -> tuple[str, dict[int, int]] | None:
    """(the program with every assert statement recording that it ran, {assert number: its line in `program`}), or
    None when it cannot be parsed."""
    if lang == "ts":
        from .graph import descendants, ts_parser
        src = program.encode()
        tree = ts_parser(".ts").parse(src)
        edits, lines = [], {}
        for n in descendants(tree.root_node):
            if n.type == "expression_statement" and TS_ASSERT.match(src[n.start_byte:n.end_byte].decode(errors="replace")):
                i = len(lines)
                lines[i] = n.start_point[0] + 1
                edits += [(n.start_byte, f"{{ __bcHit({i}); ".encode()), (n.end_byte, b" }")]
        for at, text in sorted(edits, key=lambda e: e[0], reverse=True):  # from the end: earlier offsets stay valid
            src = src[:at] + text + src[at:]
        text = src.decode(errors="replace")
        shebang, _, body = text.partition("\n") if text.startswith("#!") else ("", "", text)
        return (shebang + "\n" if shebang else "") + TS_HITS + body, lines  # a shebang must stay the first line
    try:
        tree = ast.parse(program)
    except SyntaxError:
        return None
    lines = {}

    def is_assert(st):
        return isinstance(st, ast.Assert) or (isinstance(st, ast.Expr) and isinstance(st.value, ast.Call)
                                               and PY_ASSERT_CALL.match(ast.unparse(st.value.func)))

    class Count(ast.NodeTransformer):
        def generic_visit(self, node):
            super().generic_visit(node)
            for field in ("body", "orelse", "finalbody", "handlers"):
                body = getattr(node, field, None)
                if isinstance(body, list) and body and isinstance(body[0], ast.stmt):
                    out = []
                    for st in body:
                        if is_assert(st):
                            lines[len(lines)] = st.lineno
                            out.append(ast.Expr(ast.Call(ast.Name("_bc_hit", ast.Load()), [ast.Constant(len(lines) - 1)], [])))
                        out.append(st)
                    setattr(node, field, out)
            return node
    tree = ast.fix_missing_locations(Count().visit(tree))
    future = [st for st in tree.body if isinstance(st, ast.ImportFrom) and st.module == "__future__"]
    rest = [st for st in tree.body if st not in future]
    return "\n".join([ast.unparse(ast.Module(future, [])), PY_HITS, ast.unparse(ast.Module(rest, []))]), lines


def unrun(lang: str, program: str, output: str, lines: dict[int, int]) -> list[int]:
    """Lines of `program` whose assert never ran, from the instrumented run's output."""
    m = [ln for ln in output.splitlines() if ln.startswith(HITS)]
    if not m:
        return []
    ran = set(json.loads(m[-1][len(HITS):]))
    return sorted({line for i, line in lines.items() if i not in ran})


UNRUN = ("the asserts on lines {} never ran: every assert must run on every run of the program. Choose the inputs from "
         "the code; never try guessed names, argument shapes, headers or option keys, and never put the checks in a "
         "branch that may not run (when the marked line cannot be reached, the program must fail)")


async def run_checked(name: str, program: str, coverage: bool = False, stdout_only: bool = False) -> tuple[int, str]:
    """Run a recipe or probe program: exit 0 must print something and not swallow a failed assertion; with coverage,
    every assert must have run (-3 otherwise). `stdout_only`: a traceback counts as swallowed only when the program
    printed it itself (the repository's own logging of a handled error goes to stderr), and the text returned is
    what the program printed, whole."""
    inst = counted(CORPORA[name].lang, program) if coverage else None
    r = await run(name, inst[0] if inst else program)
    text = "\n".join(ln for ln in r.text.splitlines() if not ln.startswith(HITS))
    if r.code == 0 and not "\n".join(ln for ln in r.out.splitlines() if not ln.startswith(HITS)).strip():
        return -1, "exit 0 with no output"
    printed = "\n".join(ln for ln in r.out.splitlines() if not ln.startswith(HITS))
    if r.code == 0 and FAILED.search(printed if stdout_only else text):
        return -2, "exit 0 but a failed assertion or traceback was printed: " + text[-1400:]
    if r.code == 0 and inst and (missed := unrun(CORPORA[name].lang, program, r.out, inst[1])):
        return -3, UNRUN.format(", ".join(map(str, missed)))
    return (r.code, printed) if stdout_only and r.code == 0 else (r.code, text[-1500:])


def program_problems(name: str, program: str) -> list[str]:
    """A recipe or probe program imports the repository's real code, runs it as a user does (rules.py: never reading
    or evaluating its source, never replacing its code), and checks at least two things."""
    corpus, found = CORPORA[name], []
    if not re.search(corpus.imports, program, re.M):
        found.append(f"the program must import the repository's real code: {corpus.import_hint}")
    found += rules.problems(name, program)
    from .checks import private  # (checks imports this module)
    if used := private(name, program):
        found.append(f"the program uses {', '.join(f'`{x}`' for x in used)}, private to the repository: use what a "
                     "user of the library uses")
    if len(re.findall(ASSERTS[corpus.lang], program, re.M)) < 2:
        found.append("the program needs at least two assert statements")
    return found


WRAP_TS = re.compile(r"^\s*((export\s+)?(async\s+)?function\s+solve\b.*|[{}()\[\];,\s]*|try\s*\{|\}?\s*catch\b.*|"
                     r"(throw|if\s*\(\s*e\s+instanceof)\b.*|return\s*\{\s*error\b.*|(import|//).*)$")


def thin_reference(name: str, ref: str) -> bool:
    """The reference is one library call returned as is (perhaps in a try returning the error): the contract would
    only ask which function to call."""
    if CORPORA[name].lang == "python":
        try:
            fn = next(n for n in ast.parse(ref).body if isinstance(n, ast.FunctionDef) and n.name == "solve")
        except (SyntaxError, StopIteration):
            return False
        body = [b for b in fn.body if not (isinstance(b, ast.Expr) and isinstance(b.value, ast.Constant))]
        if len(body) == 1 and isinstance(body[0], ast.Try):
            body = body[0].body
        return len(body) == 1 and isinstance(body[0], (ast.Return, ast.Expr)) and isinstance(body[0].value, ast.Call)
    m = re.search(r"function\s+solve\b[\s\S]*", ref)
    return bool(m) and len([l for l in m.group(0).splitlines() if not WRAP_TS.match(l)]) <= 1


def leaves(v):
    if isinstance(v, dict):
        for x in v.values():
            yield from leaves(x)
    elif isinstance(v, list):
        for x in v:
            yield from leaves(x)
    else:
        yield v


TYPE_NAMES = {"string", "number", "object", "boolean", "undefined", "null", "array", "function", "bigint", "symbol",
              "str", "int", "float", "dict", "list", "tuple", "NoneType", "bool", "bytes"}


def masked(out, case):
    """The output with every value it merely echoes from the case input replaced (a string of 2+ characters, a number
    other than 0 and 1, or a whole sub-object of the input): what is left is what the library made."""
    echo = {canon(x) for x in leaves(case) if (isinstance(x, str) and len(x) >= 2)
            or (isinstance(x, (int, float)) and not isinstance(x, bool) and x not in (0, 1))}
    subs = {canon(x) for x in _subtrees(case)}
    # words and numbers of the input that an output string embeds ("The vendor answered 500.", an app name in a message)
    tokens = {t for x in leaves(case) for t in (re.findall(r"[A-Za-z0-9_][A-Za-z0-9_.-]{2,}", x) if isinstance(x, str) else
                                                [str(x)] if isinstance(x, (int, float)) and not isinstance(x, bool) and x not in (0, 1) else [])}
    inner = re.compile("|".join(rf"(?<![A-Za-z0-9_]){re.escape(t)}(?![A-Za-z0-9_])" for t in sorted(tokens, key=len, reverse=True))) if tokens else None

    same = case if isinstance(case, dict) else {}

    whole = canon(case)

    def m(v, key=None):
        if (isinstance(v, (dict, list)) and v and canon(v) in subs) or (not isinstance(v, (dict, list, bool)) and canon(v) in echo) \
                or (key is not None and canon(v) == whole):  # the whole input, at any size, under some key
            return "<input>"
        if key is not None and (key in same and canon(v) == canon(same[key]) or v is None and key not in same):
            return "<input>"  # the input's own value under the same key (any size), or null for a key the input lacks
        if isinstance(v, str) and v in TYPE_NAMES:
            return "<type>"  # a type label the solve computed, not a value the library made
        if isinstance(v, dict):
            return {k: m(x, k) for k, x in v.items()}
        if isinstance(v, list):
            return [m(x) for x in v]
        return inner.sub("<input>", v) if inner is not None and isinstance(v, str) else v
    return m(out)


def _subtrees(v):
    if isinstance(v, dict):
        yield v
        for x in v.values():
            yield from _subtrees(x)
    elif isinstance(v, list):
        yield v
        for x in v:
            yield from _subtrees(x)


def distinct(cases: list, outs: list) -> int:
    """Different outputs once echoed input values are masked."""
    return len({canon(masked(o, c)) for c, o in zip(cases, outs)})


def form(v) -> str:
    """The shape of an output: its keys, nesting, and which values are null, lists, objects or of which type."""
    if isinstance(v, dict):
        return "{" + ",".join(f"{k}:{form(x)}" for k, x in sorted(v.items())) + "}"
    if isinstance(v, list):
        return "[" + (form(v[0]) if v else "") + "]"
    return "null" if v is None else type(v).__name__


def shown(cid: str, cases: list, outs: list) -> list[int]:
    """N_SHOWN case indices a student sees: in hash order, preferring outputs of different shapes (so that both an
    error and a success, a value and a null, are shown when the cases have them), else different outputs."""
    order = sorted(range(len(cases)), key=lambda i: hashlib.sha256(f"shown|{cid}|{i}".encode()).hexdigest())
    pick, made = [order[0]], [canon(masked(o, c)) for c, o in zip(cases, outs)]
    for prefer in (lambda i: form(outs[i]) not in {form(outs[j]) for j in pick},
                   lambda i: made[i] not in {made[j] for j in pick},
                   lambda i: canon(outs[i]) not in {canon(outs[j]) for j in pick}):
        for i in order:
            if len(pick) < N_SHOWN and i not in pick and prefer(i):
                pick.append(i)
    return sorted(pick)


def student_prompt(name: str, task: str, cases: list, outs: list, cid: str) -> tuple[str, list[int]]:
    corpus = CORPORA[name]
    fmt = json.dumps if corpus.lang == "ts" else repr
    idx = shown(cid, cases, outs)
    examples = "\n".join(f"solve({fmt(cases[i])}) == {fmt(outs[i])}" for i in idx)
    return STUDENT.format(task=task.strip(), language=corpus.language, sig=SIG[corpus.lang], lib=corpus.title,
                          imports=corpus.import_hint, examples=examples), idx
