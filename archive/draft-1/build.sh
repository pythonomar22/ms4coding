#!/usr/bin/env bash
# Build the paper: tables and figures from the saved results, then the PDF (archive/draft-1/main.pdf).
# usage: archive/draft-1/build.sh [--fast]     (--fast skips the bootstrap of scripts/sensitivity.py and reuses its tables)
set -euo pipefail
cd "$(dirname "$0")/../.."
python3 archive/draft-1/scripts/tables.py
if [[ "${1:-}" != "--fast" || ! -f archive/draft-1/generated/tab_weights.tex ]]; then
  PYTHONPATH=. uv run python archive/draft-1/scripts/sensitivity.py > /dev/null
fi
uv run --no-project --with matplotlib python archive/draft-1/scripts/figures.py
cd archive/draft-1 && tectonic --keep-logs main.tex
