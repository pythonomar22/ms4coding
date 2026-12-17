#!/usr/bin/env bash
# Build inside this directory. --fast uses the checked-in tables and vector figures.
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1
case "$#" in
  0)
    uv run --no-project --with numpy python scripts/export.py
    uv run --no-project --with numpy python scripts/corrections.py
    uv run --no-project --with numpy python scripts/replay.py
    uv run --no-project --with numpy python analysis/analyze.py
    uv run --no-project --with numpy python analysis/check.py
    python3 scripts/tables.py
    python3 scripts/sensitivity.py
    python3 scripts/figures.py
    ;;
  1) if [[ "$1" != --fast ]]; then echo "Usage: $0 [--fast]" >&2; exit 2; fi ;;
  *) echo "Usage: $0 [--fast]" >&2; exit 2 ;;
esac
if command -v pdflatex >/dev/null && command -v bibtex >/dev/null; then
  compile_manuscript_pass() {
    pdflatex -no-shell-escape -interaction=nonstopmode -halt-on-error main.tex
  }
  compile_manuscript_pass
  bibtex main
  compile_manuscript_pass
  compile_manuscript_pass
  if grep -q "Label(s) may have changed" main.log; then compile_manuscript_pass; fi
else
  tectonic --keep-logs main.tex
fi
python3 scripts/package.py
