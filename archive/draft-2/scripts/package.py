"""Package only the portable manuscript sources and anonymous numerical files."""
from pathlib import Path
import re
import zipfile

ROOT = Path(__file__).resolve().parents[1]
SOURCE = (
    "main.tex", "appendix.tex", "refs.bib", "icml2027.sty",
    "icml2027.bst", "algorithm.sty", "algorithmic.sty", "fancyhdr.sty",
)
ANALYSIS = (
    "README.md", "analyze.py", "check.py", "measurements.csv.gz",
    "ceilings.csv.gz", "claims.csv.gz", "development.csv.gz", "retrieval.csv.gz",
    "self_assessment.csv.gz", "diagnostics.csv.gz", "stages.csv.gz", "continuations.csv.gz", "practice.csv.gz",
    "preparation.json", "results.json",
)
INSTRUCTIONS = """Machine Studying for Coding Agents

This archive contains the anonymous ICML 2027 review manuscript. Set main.tex
as the root file. All tables and diagrams are included as TeX fragments.
Compilation requires no model access, data, plotting software or shell escape.
Use an up-to-date TeX installation with TikZ/PGF, microtype, natbib, forloop,
eso-pic, the standard Times/Helvetica/Courier fonts and the usual math packages.

Build with Tectonic using

    tectonic main.tex

With a conventional TeX installation, run

    pdflatex main.tex
    bibtex main
    pdflatex main.tex
    pdflatex main.tex
    pdflatex main.tex

The accompanying numerical supplement is a separate archive.
"""


def archive(name, entries):
    target = ROOT / name
    with zipfile.ZipFile(target, "w") as z:
        for filename, content in sorted(entries.items()):
            # Stable ordering, timestamps and file modes. No host paths or OS metadata.
            info = zipfile.ZipInfo(filename, date_time=(1980, 1, 1, 0, 0, 0))
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            z.writestr(info, content, compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
    with zipfile.ZipFile(target) as z:
        if z.testzip() or z.namelist() != sorted(entries):
            raise RuntimeError(f"Bad archive {name}")
    print(f"{name} contains {len(entries)} files ({target.stat().st_size:,} bytes).")


def manuscript():
    files = {p: (ROOT / p).read_bytes() for p in SOURCE}
    tex = "\n".join(files[p].decode() for p in SOURCE if p.endswith(".tex"))
    tables = re.findall(r"\\rows\{([a-z0-9_]+)\}", tex)
    figures = re.findall(r"\\input\{(figures/fig_[a-z0-9_]+\.tex)\}", tex)
    if len(tables) != tex.count(r"\rows{") or len(figures)+1 != tex.count(r"\input{"):
        raise ValueError("Unrecognized figure or table reference")
    if set(figures) != {str(p.relative_to(ROOT)) for p in (ROOT/"figures").glob("fig_*.tex")}:
        raise ValueError("Generated figures do not match manuscript references")
    if set(tables) != {p.stem[4:] for p in (ROOT/"generated").glob("tab_*.tex")}:
        raise ValueError("Generated tables do not match manuscript references")
    for filename in [*(f"generated/tab_{t}.tex" for t in tables), *figures]:
        files[filename] = (ROOT / filename).read_bytes()
    files["README.txt"] = INSTRUCTIONS.encode()
    return files


if __name__ == "__main__":
    archive("paper-source.zip", manuscript())
    archive("numerical-supplement.zip", {p: (ROOT / "analysis" / p).read_bytes() for p in ANALYSIS})
