"""Diagnostic: asked closed book where a top-level name of the repository is defined, does the adapter name the file?
usage: symbol_recall.py <codebase> <tinker://adapter | base> [n]"""
import ast, asyncio, json, random, re, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]; sys.path.insert(0, str(ROOT))
import tinker
from dotenv import load_dotenv
from studybench.config import MODEL
from studybench.train import episode

def symbols(name):
    repo = ROOT / "codebases" / name; out = {}
    for f in repo.rglob("*.py"):
        rel = str(f.relative_to(repo))
        if "/tests/" in "/" + rel or rel.startswith("tests/") or "test_" in f.name or f.name == "conftest.py": continue
        try: tree = ast.parse(f.read_text())
        except Exception: continue
        for node in tree.body:
            names = [node.name] if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) else \
                    [t.id for t in node.targets if isinstance(t, ast.Name)] if isinstance(node, ast.Assign) else \
                    [node.target.id] if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) else []
            for n in names:
                if not n.startswith("_") and len(n) > 4: out.setdefault(n, []).append((rel, node.lineno))
    return out

async def main(name, adapter, n):
    load_dotenv(ROOT / ".env")
    syms = symbols(name)
    studied = set()
    for l in open(ROOT / "runs/study" / name / "notes.jsonl"):
        for f in json.loads(l)["facts"]: studied.add(str(f.get("symbol", "")).split(".")[0].split("(")[0])
    unique = sorted(s for s, w in syms.items() if len({p for p, _ in w}) == 1)
    pick = random.Random(0).sample(unique, min(n, len(unique)))
    service = tinker.ServiceClient()
    sampler = await (service.create_sampling_client(base_model=MODEL) if adapter == "base" else service.create_sampling_client(model_path=adapter))
    gate = asyncio.Semaphore(16)
    async def one(sym):
        q = f"Where is `{sym}` defined in this repository? Give the file path."
        async with gate:
            ep = await episode.play(sampler, name, q, 0, 2500, 65_536, seed=7, record_api_errors=True)
        text = (ep.messages[-1].get("reasoning_content") or "") + "\n" + ep.answer
        said = re.findall(r"[\w./-]+\.py", text)
        right = syms[sym][0][0]
        return sym, right, said[:1], bool(said) and (said[0] == right or right.endswith(said[0])), any(s == right or right.endswith(s) for s in said)
    rows = await asyncio.gather(*(one(s) for s in pick))
    for label, rs in (("all", rows), ("subject of a studied note fact", [r for r in rows if r[0] in studied]), ("not a fact's subject", [r for r in rows if r[0] not in studied])):
        if rs: print(f"{name} {adapter[-28:]:28s} {label:32s} n={len(rs):3d}  first path right {sum(r[3] for r in rs)/len(rs):.0%}  any path right {sum(r[4] for r in rs)/len(rs):.0%}  names no path {sum(not r[2] for r in rs)/len(rs):.0%}")
    print(f"  ({len(syms)} top-level names, {len(unique)} defined in one file; {len(studied)} fact subjects)")
    for r in rows[:6]: print("   ", r[0], "|", r[1], "| said", r[2], "|", r[3])
asyncio.run(main(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 200))
