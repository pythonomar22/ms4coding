"""Diagnostic: if every import of a known name were right, how many development answers' programs would run?
Each failing import (ImportError / ModuleNotFoundError) is rewritten from the symbol index and the program run again,
up to six times. usage: import_repair.py <codebase> <run>"""
import ast, asyncio, collections, glob, json, re, statistics, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]; sys.path.insert(0, str(ROOT))
from studybench.train import study_exam, study_work, study_index

def table(name):
    out = collections.defaultdict(list)
    for l in open(ROOT / "runs/study" / name / "index.jsonl"):
        r = json.loads(l)
        if r["import"]: out[r["name"]].append(study_index.module(name, r["path"]))
    return out

def rewrite(program, mod, names, where):
    """Move `names` out of the `from mod import ...` statements into imports from where the index has them."""
    tree = ast.parse(program); lines = program.splitlines(); added = []
    for node in sorted([n for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module == mod], key=lambda n: -n.lineno):
        keep = [a for a in node.names if a.name not in names or a.name not in where]
        move = [a for a in node.names if a.name in names and a.name in where]
        if not move: continue
        indent = re.match(r"\s*", lines[node.lineno - 1]).group(0)
        fmt = lambda a: a.name + (f" as {a.asname}" if a.asname else "")
        new = ([f"{indent}from {mod} import {', '.join(map(fmt, keep))}"] if keep else []) + \
              [f"{indent}from {where[a.name][0]} import {fmt(a)}" for a in move]
        lines[node.lineno - 1:node.end_lineno] = new; added += move
    return "\n".join(lines), len(added)

async def main(name, run):
    where = table(name); gate = asyncio.Semaphore(10); rows = []
    async def one(f):
        t = json.load(open(f))
        g = ROOT / "runs" / run / "grades" / "codex_gpt-6.1-terra" / name / "nostudy" / "k5" / Path(f).name
        score = json.load(open(g))["score"] if g.exists() else None
        answer = t["answer"]; program = study_work.program_of(name, answer) if answer.strip() else None
        async with gate:
            problem = await study_exam.fault(name, answer) if program else "no program"
            first, fixes = problem, 0
            for _ in range(6):
                last = [l for l in problem.splitlines() if l.strip()][-1] if problem.startswith("exit") else ""
                if m := re.search(r"cannot import name '(\w+)' from '([\w.]+)'", last): mod, names = m.group(2), {m.group(1)}
                elif m := re.search(r"No module named '([\w.]+)'", last):
                    mod = m.group(1)
                    try: names = {a.name for n in ast.walk(ast.parse(program)) if isinstance(n, ast.ImportFrom) and n.module == mod for a in n.names}
                    except SyntaxError: break
                else: break
                try: new, n = rewrite(program, mod, names, where)
                except SyntaxError: break
                if not n: break
                answer = answer.replace(program, new); program = new; fixes += n
                problem = await study_exam.fault(name, answer)
        rows.append({"score": score, "before": first, "after": problem, "fixes": fixes})
    await asyncio.gather(*(one(f) for f in sorted(glob.glob(str(ROOT / "runs" / run / "trials" / name / "nostudy" / "k5" / "*.json")))))
    kind = lambda p: "RUNS" if not p else (re.findall(r"(\w+(?:Error|Exception|Violation))", p.splitlines()[-1])[:1] or ["other"])[0] if p.startswith("exit") else "rule/none"
    n = len(rows)
    print(f"{run} {name}: {n} answers; program runs {sum(not r['before'] for r in rows)/n:.0%} -> {sum(not r['after'] for r in rows)/n:.0%} with imports repaired from the index "
          f"({sum(r['fixes'] > 0 for r in rows)} programs had a name moved, {sum(r['fixes'] for r in rows)} names)")
    print("  before:", collections.Counter(kind(r["before"]) for r in rows).most_common(8))
    print("  after: ", collections.Counter(kind(r["after"]) for r in rows).most_common(8))
    fixed = [r for r in rows if r["before"] and not r["after"]]
    if fixed and fixed[0]["score"] is not None: print(f"  the {len(fixed)} that run only after repair scored {statistics.fmean(r['score'] for r in fixed):.1f} as written")
asyncio.run(main(sys.argv[1], sys.argv[2]))
