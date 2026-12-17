"""Digest of the study examples a codebase's recipe builds (to check a code change leaves the frozen recipe as it was)."""
import asyncio, collections, hashlib, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]; sys.path.insert(0, str(ROOT))
from studybench.train import study_set
async def main(name, **kw):
    ex = await study_set.examples(name, ("notes", "exam"), **kw)
    h = hashlib.sha256()
    for e in ex:
        h.update(json.dumps([e.id, e.kind, e.messages, e.held_out], sort_keys=True).encode())
    print(name, kw, len(ex), h.hexdigest()[:16], dict(collections.Counter(e.kind for e in ex)))
kw = dict(item.split("=") for item in sys.argv[2:])
asyncio.run(main(sys.argv[1], **{k: (v == "True" if v in ("True", "False") else int(v)) for k, v in kw.items()}))
