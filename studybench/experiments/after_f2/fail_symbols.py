"""Diagnostic: for dev programs that fail on a name (import, signature, attribute), was the name studied in a program?"""
import json, re, sys, subprocess, collections
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]; sys.path.insert(0, str(ROOT))
run, with_worked = sys.argv[1], len(sys.argv) > 2
why = json.load(open(ROOT / "runs" / "validate" / "probes" / f"why-{run}-commerce.json"))
progs = []
for l in open(ROOT / "runs/study/commerce/answers.jsonl"):
    r = json.loads(l)
    if r["runs"]: progs.append(r["messages"][-1].get("content") or "")
if with_worked:
    for l in open(ROOT / "runs/study/commerce/worked.jsonl"):
        r = json.loads(l)
        if r["runs"]: progs.append(r["program"])
studied = "\n".join(progs)
repo = ROOT / "codebases/commerce"
def in_repo(sym):
    out = subprocess.run(["grep", "-rlE", rf"^\s*(class|def|async def) {re.escape(sym)}\b|^{re.escape(sym)}\s*[:=]", str(repo), "--include=*.py"], capture_output=True, text=True).stdout.split()
    return [o.replace(str(repo) + "/", "") for o in out if "/tests/" not in o][:3]
tab = collections.Counter(); ex = collections.defaultdict(list)
for kind in ("ImportError", "ModuleNotFoundError", "TypeError", "AttributeError"):
    for score, f, p in why.get(kind, []):
        last = [l for l in p.splitlines() if l.strip()][-1]
        sym = mod = None
        if m := re.search(r"cannot import name '(\w+)' from '([\w.]+)'", last): sym, mod = m.group(1), m.group(2)
        elif m := re.search(r"No module named '([\w.]+)'", last): mod = m.group(1); sym = mod.split(".")[-1]
        elif m := re.search(r"(\w+)\.__init__\(\)|(\w+)\(\) (got|missing|takes)", last): sym = m.group(1) or m.group(2)
        elif m := re.search(r"'(\w+)' object has no attribute '(\w+)'", last): sym, mod = m.group(1), m.group(2)
        elif m := re.search(r"module '([\w.]+)' has no attribute '(\w+)'", last): mod, sym = m.group(1), m.group(2)
        elif m := re.search(r"type object '(\w+)' has no attribute '(\w+)'", last): sym, mod = m.group(1), m.group(2)
        if not sym: tab[(kind, "unparsed")] += 1; ex[(kind, "unparsed")].append(last[:150]); continue
        exists = in_repo(sym); seen = len(re.findall(rf"\b{re.escape(sym)}\b", studied))
        key = (kind, "name exists in repo" if exists else "no such name in repo", "in studied programs" if seen else "never in a studied program")
        tab[key] += 1; ex[key].append(f"{last[:140]}  [defined: {exists[:1]}; studied uses: {seen}]")
for k, v in sorted(tab.items()):
    print(v, k)
    for e in ex[k][:4]: print("     ", e)
