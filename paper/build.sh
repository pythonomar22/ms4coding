#!/usr/bin/env bash
# Build inside this directory. --fast uses the checked-in tables and vector figures.
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 PYTHON_DOTENV_DISABLED=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export UV_NO_ENV_FILE=1
run_numerical_step() {
  uv run --no-project --python 3.12 --with numpy==2.5.5 python "$@"
}
# The local replays import the study runner and its training modules.
# Use the lockfile in a temporary environment without syncing the research checkout.
run_record_step() {
  uv run --project .. --frozen --isolated --python 3.13 --group train --with numpy==2.5.5 python "$@"
}
case "$#" in
  0)
    run_record_step scripts/export.py
    run_record_step scripts/exams.py
    run_record_step scripts/practice_records.py
    run_record_step scripts/corrections.py
    run_record_step scripts/replay.py
    run_numerical_step analysis/analyze.py
    run_numerical_step analysis/headline.py
    run_numerical_step analysis/check.py
    python3 scripts/tables.py
    python3 scripts/sensitivity.py
    if command -v pdflatex >/dev/null; then
      uv run --no-project --python 3.12 --with numpy==2.5.5 --with matplotlib==3.11.2 python analysis/figures.py
      python3 scripts/plot_inputs.py --record
    else
      # Tectonic can include the archived PDFs but cannot drive Matplotlib's PGF backend.
      python3 scripts/plot_inputs.py
    fi
    ;;
  1)
    if [[ "$1" != --fast ]]; then echo "Usage: $0 [--fast]" >&2; exit 2; fi
    python3 scripts/plot_inputs.py
    ;;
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
if grep -Eq 'Overfull|undefined (references|citations)|multiply defined|Missing character:' main.log; then
  echo "Check the LaTeX warnings before packaging." >&2
  exit 1
fi
python3 scripts/package.py
