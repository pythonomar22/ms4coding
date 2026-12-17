"""Verify the anonymous PDF and the two review archives. Run locally with PyMuPDF."""

import argparse
import gzip
import re
import zipfile
from collections import Counter
from pathlib import Path
from urllib.parse import urlsplit

import pymupdf
from package import ANALYSIS, ROOT, manuscript


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def check_zip(name, expected):
    with zipfile.ZipFile(ROOT / name) as archive:
        require(archive.namelist() == sorted(expected), f"Unexpected file list in {name}")
        for file, data in expected.items():
            require(archive.read(file) == data, f"Stale file in {name}: {file}")
            if file.endswith(".gz"):
                data = gzip.decompress(data)
            if not file.endswith(".pdf"):
                for marker in (b"/Users/", b"/home/", b"tinker://", b"file://"):
                    require(marker not in data, f"Local path or service handle in {name}: {file}")
    print(f"{name} matches the working files ({len(expected)} entries).")


def check_pdf(path, source):
    with pymupdf.open(path) as doc:
        require(doc.metadata["author"] == "Anonymous Authors", "Check review metadata")
        require(doc.metadata["title"] == "Machine Studying for Coding Agents", "Wrong PDF title")
        outline = doc.get_toc()
        headings = re.findall(r"^\\(?:(?:sub)?section\{|pdfbookmark\[1\])", source, re.MULTILINE)
        require(len(outline) == len(headings), "Incomplete document outline")
        first = {label: page for depth, label, page in outline if depth == 1}
        require(first["Impact Statement"] <= 9, "Main text exceeds eight pages")
        require(first["AI Disclosure Statement"] >= first["Impact Statement"], "Missing disclosure")
        require(first["Appendix contents"] > first["References"], "Missing appendix contents")
        names = doc.resolve_names()
        counts = Counter(k.split(".")[0] for k in names)
        for label, token in (("figure", "fig:"), ("table", "tab:")):
            require(counts[label] == source.count(r"\label{" + token), f"Missing {label} destinations")
        citations = set(re.findall(rb"(?m)^@\w+\{([^,]+),", (ROOT / "refs.bib").read_bytes()))
        require({f"cite.{k.decode()}" for k in citations} == {k for k in names if k.startswith("cite.")},
                "Bibliography and PDF destinations differ")
        internal, urls = 0, set()
        for page in doc:
            num = page.number + 1
            require(not page.get_images(), f"Raster image on page {num}")
            require("??" not in page.get_text(), f"Unresolved reference on page {num}")
            for _, ext, font_type, *_ in page.get_fonts():
                require(ext not in ("", "n/a") and font_type != "Type3", f"Check fonts on page {num}")
            for link in page.get_links():
                if "uri" in link:
                    url = urlsplit(link["uri"])
                    require(url.scheme == "https" and url.hostname, f"Check external link on page {num}")
                    urls.add(link["uri"])
                else:
                    target = link.get("nameddest")
                    require(0 <= link.get("page", -1) < len(doc), f"Broken link on page {num}")
                    if target is not None:
                        require(target in names and names[target]["page"] == link["page"],
                                f"Unresolved destination on page {num}")
                    internal += 1
        print(f"{len(doc)} pages, {len(outline)} bookmarks, {counts['figure']} vector figures, "
              f"{counts['table']} tables, {len(citations)} citations.")
        print(f"Resolved {internal} internal links. {len(urls)} distinct HTTPS links checked for syntax only.")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("pdf", nargs="?", type=Path, default=ROOT / "main.pdf")
    args = cli.parse_args()
    files = manuscript()
    check_zip("paper-source.zip", files)
    check_zip("numerical-supplement.zip", {p: (ROOT / "analysis" / p).read_bytes() for p in ANALYSIS})
    check_pdf(args.pdf, files["main.tex"].decode())


if __name__ == "__main__":
    main()
