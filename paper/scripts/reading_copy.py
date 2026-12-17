"""Make a continuous reading copy of the main paper using the compiled cross-references.

Run after a full pdfLaTeX/BibTeX build. Tables and plots stay in the PDF.
Captions follow the text so that the argument reads in paragraph order.
"""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Plain-text equivalents for the displayed equations, keyed by normalized TeX.
# Any change to a display requires a matching change to its transcription.
EQUATIONS = {
    r"\mathcal L(\phi)=-\sum_{x\in\mathcal D}\sum_{t\in M(x)} \log \pi_{\theta,\phi}(x_t\mid x_{<t}).": "L(ϕ) = −Σ_{x ∈ D} Σ_{t ∈ M(x)} log π_{θ,ϕ}(x_t | x_{<t}).",
    r"c=\sum_t (o_t+i_t/6).": "c = Σ_t (o_t + i_t/6).",
    r"E=\sum_{j=1}^{m} (b_j-b_{j-1})\,w(c_j).": "E = Σ_{j=1}^m (b_j − b_{j−1}) w(c_j).",
}


def inline(match):
    value = match[1]
    for token, text in (
        (r"\E{2}", "E₂"),
        (r"\E{3}", "E₃"),
        (r"\mathcal D", "D"),
        (r"\theta", "θ"),
        (r"\phi", "ϕ"),
        (r"\Pr", "Pr"),
        (r"\geq", " ≥ "),
        (r"\leq", " ≤ "),
        (r"\in", " ∈ "),
        (r"\times10^{-4}", " × 10⁻⁴"),
        (r"\min", "min"),
        (r"\max", "max"),
        (r"\{", "{"),
        (r"\}", "}"),
        ("{,}", ","),
        ("=", " = "),
        ("<", " < "),
        ("-", " − "),
    ):
        value = value.replace(token, text)
    return value


def read_copy(source, aux):
    refs = dict(re.findall(r"\\newlabel\{([^}]+)\}\{\{([^}]*)\}", aux))
    cites = {
        key: (
            name.replace(r"\&", "&").replace("~", " "),
            year.replace("{", "").replace("}", ""),
        )
        for key, year, name in re.findall(
            r"\\bibcite\{([^}]+)\}\{\{\d+\}\{(\d{4}(?:\{[a-z]\})?)\}\{\{([^{}]+)\}\}",
            aux,
        )
    }
    title = re.search(r"\\icmltitle\{([^}]+)\}", source)[1]
    model = re.search(r"\\newcommand\{\\model\}\{([^}]+)\}", source)[1]
    body = source.split(r"\begin{abstract}", 1)[1].split(r"\bibliographystyle", 1)[0]
    captions = []

    def capture(match):
        raw, key = re.search(
            r"\\caption\{(.*?)\}\s*\\label\{(.*?)\}", match[2], re.DOTALL
        ).groups()
        captions.append(f"{match[1].title()} {refs[key]}. {raw}")
        return "\n\n"

    def equation(match):
        formula, key = match[1].split(r"\label{")
        return f"\n\n({refs[key.strip()[:-1]]})  {EQUATIONS[' '.join(formula.split())]}\n\n"

    def citation(match):
        names = [cites[key.strip()] for key in match[3].split(",")]
        if match[1] == "t":
            return ", ".join(f"{name} ({year})" for name, year in names)
        prefix = match[2] + " " if match[2] else ""
        return "(" + prefix + "; ".join(f"{name}, {year}" for name, year in names) + ")"

    section, sub = 0, 0

    def heading(match):
        nonlocal section, sub
        if match[1] == "subsection":
            sub += 1
            prefix = f"{section}.{sub}. "
        elif match[1] == "section":
            section, sub = section + 1, 0
            prefix = f"{section}. "
        else:
            prefix = ""
        return f"\n\n{prefix}{match[2]}\n\n"

    body = re.sub(
        r"\\begin\{(figure|table)\*?\}(.+?)\\end\{\1\*?\}", capture, body, flags=re.DOTALL
    )
    body = re.sub(
        r"\\begin\{equation\}(.+?)\\end\{equation\}", equation, body, flags=re.DOTALL
    )
    body = re.sub(r"\\(subsection|section\*?)\{([^}]+)\}", heading, body)
    body = re.sub(
        r"\\pdfbookmark\[1\]\{.*?\}\{.*?\}|\\label\{.*?\}|\\end\{abstract\}|\\clearpage",
        "",
        body,
    )
    body = (
        f"{title}\n\nAbstract\n\n{body}\n\nFigure and table captions\n\n"
        + "\n\n".join(captions)
    )
    body = re.sub(r"\\cite([pt])(?:\[([^]]*)\]\[\])?\{([^}]+)\}", citation, body)
    body = re.sub(r"\\ref\{([^}]+)\}", lambda m: refs[m[1]], body)
    body = re.sub(r"\$([^$]+)\$", inline, body)
    body = body.replace(r"\model{}", model).replace("~", " ").replace(r"\%", "%")
    for _ in range(2):
        body = re.sub(r"\\(?:emph|texttt|mbox|paragraph)\{([^{}]+)\}", r"\1", body)
    if "\\" in body or "??" in body or "$" in body:
        raise ValueError("Unconverted TeX in reading copy")
    paragraphs = [" ".join(p.split()) for p in re.split(r"\n\s*\n", body)]
    return "\n\n".join(p for p in paragraphs if p) + "\n"


if __name__ == "__main__":
    source, aux = ROOT / "main.tex", ROOT / "main.aux"
    if not aux.exists() or aux.stat().st_mtime < source.stat().st_mtime:
        raise SystemExit("Rebuild main.tex with pdfLaTeX and BibTeX first.")
    print(read_copy(source.read_text(), aux.read_text()), end="")
