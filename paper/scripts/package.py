"""Package only the portable manuscript sources and anonymous numerical files."""
from pathlib import Path
import re
import zipfile

ROOT = Path(__file__).resolve().parents[1]
SOURCE = (
    "main.tex", "refs.bib", "icml2027.sty",
    "icml2027.bst", "algorithm.sty", "algorithmic.sty", "fancyhdr.sty",
)
ANALYSIS = (
    "README.md", "headline.py", "analyze.py", "check.py", "figures.py", "loss.csv.gz", "masks.json", "measurements.csv.gz", "lengths.csv.gz",
    "ceilings.csv.gz", "claims.csv.gz", "development.csv.gz", "retrieval.csv.gz",
    "self_assessment.csv.gz", "diagnostics.csv.gz", "stages.csv.gz", "continuations.csv.gz", "practice.csv.gz",
    "preparation.json", "training.csv", "quotations.csv.gz", "questions.csv.gz", "construction.csv", "results.json",
    "source_groups.csv.gz", "practice_overlap.csv.gz", "trained_overlap.csv.gz", "commerce_edits.csv",
)
INSTRUCTIONS = """Machine Studying for Coding Agents

This archive contains the anonymous ICML 2027 review manuscript. Set main.tex
as the root file. This one file includes the appendix and every table.
The figures directory contains the cropped vector PDFs used in the paper.
Compilation requires no model access, data, plotting software or shell escape.
Use an up-to-date TeX installation with microtype, natbib, forloop,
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
    """Expand generated numeric rows, leaving one searchable, editable TeX source."""
    files = {p: (ROOT / p).read_bytes() for p in SOURCE}
    tex = files["main.tex"].decode()
    tables = re.findall(r"\\rows\{([a-z0-9_]+)\}", tex)
    figures = re.findall(r"\\plotfile\{([a-z0-9_]+)\}", tex)
    if len(tables) != tex.count(r"\rows{") or len(figures) != tex.count(r"\plotfile{"):
        raise ValueError("Unrecognized figure or table reference")
    if set(figures) != {p.stem[4:] for p in (ROOT / "figures").glob("fig_*.pdf")}:
        raise ValueError("Generated figures do not match manuscript references")
    if set(tables) != {p.stem[4:] for p in (ROOT / "generated").glob("tab_*.tex")}:
        raise ValueError("Generated tables do not match manuscript references")
    for fig in figures:
        path = f"figures/fig_{fig}.pdf"
        files[path] = (ROOT / path).read_bytes()
    tex = re.sub(r"\\makeatletter\n\\newcommand\{\\rows\}.*?\n\\makeatother\n", "", tex)
    for key in tables:
        rows = (ROOT / f"generated/tab_{key}.tex").read_text().rstrip()
        tex = tex.replace(r"\rows{" + key + "}", rows)
    if r"\rows" in tex or "generated/tab_" in tex:
        raise ValueError("The portable source still needs a local table generator")
    labels = re.findall(r"\\label\{([^}]+)\}", tex)
    if len(labels) != len(set(labels)):
        raise ValueError("Duplicate LaTeX label")
    refs = set(re.findall(r"\\(?:ref|eqref|pageref)\{([^}]+)\}", tex))
    refs.update(re.findall(r"\\hyperref\[([^]]+)\]", tex))
    missing = {key for key in labels if key.startswith(("fig:", "tab:"))} - refs
    if missing or refs - set(labels):
        raise ValueError(f"Missing or unused cross-references: {missing | (refs - set(labels))}")
    cited = {k for g in re.findall(r"\\cite[pt](?:\[[^]]*\])*\{([^}]+)\}", tex)
             for k in g.split(",")}
    bibliography = re.findall(rb"(?m)^@\w+\{([^,]+),", files["refs.bib"])
    keys = {key.decode() for key in bibliography}
    if keys != cited or len(keys) != len(bibliography):
        raise ValueError(f"Check missing, unused or repeated references: {keys ^ cited}")
    files["main.tex"] = tex.encode()
    files["README.txt"] = INSTRUCTIONS.encode()
    return files


if __name__ == "__main__":
    archive("paper-source.zip", manuscript())
    archive("numerical-supplement.zip", {p: (ROOT / "analysis" / p).read_bytes() for p in ANALYSIS})
