"""Check plot inputs and archived PDFs on hosts without a PGF-compatible TeX engine."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "figures" / "manifest.json"
INPUTS = ("figures.py", "results.json", "lengths.csv.gz", "loss.csv.gz", "masks.json", "commerce_edits.csv")


def digest(path):
    data = path.read_bytes()
    if path.suffix == ".gz":
        data = gzip.decompress(data)
    return hashlib.sha256(data).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true", help="Record checksums after a complete redraw.")
    args = parser.parse_args()
    inputs = [ROOT / "analysis" / name for name in INPUTS]
    figures = sorted((ROOT / "figures").glob("fig_*.pdf"))
    snapshot = {p.relative_to(ROOT).as_posix(): digest(p) for p in inputs + figures}
    if args.record:
        MANIFEST.write_text(json.dumps(snapshot, indent=2) + "\n")
        print(f"Recorded the inputs and {len(figures)} vector PDFs.")
        return
    expected = json.loads(MANIFEST.read_text())
    changed = [k for k in expected.keys() | snapshot.keys() if expected.get(k) != snapshot.get(k)]
    if changed:
        raise SystemExit(
            "Plot files changed. Rebuild with pdfLaTeX on PATH to redraw every figure.\n"
            + "\n".join(sorted(changed))
        )
    print(f"All {len(figures)} archived figures and their input data match the last redraw.")


if __name__ == "__main__":
    main()
