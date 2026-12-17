"""Print the aggregate research review as JSON. Reads the local run archive, never starts a trial."""
import hashlib
import json

from . import allocation, claims, fallback, identifiers, quotation, retrieval, tables
from .records import CODEBASES, DEV, EXAM, JUDGE, ROOT, require


def inputs():
    paths = [ROOT / "devsets" / split / f"{cb}.jsonl" for cb in DEV for split in "ab"]
    paths += [ROOT / "runs" / "study" / cb / f"{key}.jsonl" for cb in DEV for key in ("questions", "notes")]
    return {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def cleaned(a):
    if isinstance(a, dict):
        return {k: cleaned(v) for k, v in a.items()}
    if isinstance(a, list):
        return list(map(cleaned, a))
    if isinstance(a, float):
        return round(a, 6)
    return a


def main():
    manifest = {"repositories": {cb: CODEBASES[cb].commit for cb in EXAM}, "judge": JUDGE,
                "dev_files_sha256": inputs(), "resamples": tables.N, "bootstrap_seed": 20261211}
    out = {"manifest": manifest, "exam": tables.review(True), "development": tables.review(False),
           "credit": claims.review(), "identifiers": identifiers.review(), "quotation": quotation.review(),
           "retrieval": {cb: retrieval.run(cb) for cb in DEV}, "allocation": {cb: allocation.run(cb) for cb in DEV},
           "fallback": {cb: fallback.run(cb) for cb in DEV}}
    for arm, kind in (("long_book", "full"), ("long_code", "raw")):
        # The replayed first page and the actual first result measured from saved line numbers must agree.
        replayed = sum(s[kind]["1"] * s["n"] for s in out["retrieval"].values()) / 162
        require(abs(replayed - out["credit"][arm]["k5"]["start"]) < 1e-9, "initial page replay failed")
    require(inputs() == manifest["dev_files_sha256"], "development inputs changed")
    print(json.dumps(cleaned(out), indent=1, allow_nan=False))


if __name__ == "__main__":
    main()
