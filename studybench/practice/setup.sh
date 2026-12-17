#!/usr/bin/env bash
# Runtimes that model-written practice programs run in (one per codebase), all under .practice/ or the clones'
# own untracked dependency folders. Idempotent: rerun to repair.
#   dspy      .practice/venvs/dspy      DSPy's dependencies (the code itself is imported from the pinned clone)
#   commerce  .practice/venvs/commerce  the repository's requirements-dev.txt: its seven packages (editable) and pins,
#                                         + pytest (its shared test fixtures import it)
#   openbot   bun at the repository's pinned version, `bun install --frozen-lockfile` in the clone
#   openclaw  pnpm at the repository's pinned version (via npx), `pnpm install --frozen-lockfile` in the clone
set -euo pipefail
cd "$(dirname "$0")/../.."
P=.practice
mkdir -p "$P/venvs" "$P/tools"
PY=3.12

echo "== dspy"
[ -x "$P/venvs/dspy/bin/python" ] || uv venv -q --python "$PY" "$P/venvs/dspy"
uv pip install -q --python "$P/venvs/dspy/bin/python" ./codebases/dspy freezegun==1.5.1
"$P/venvs/dspy/bin/python" -c "import dspy, sys; print('dspy importable from site-packages', dspy.__version__, sys.version.split()[0])"

echo "== commerce"
[ -x "$P/venvs/commerce/bin/python" ] || uv venv -q --python "$PY" "$P/venvs/commerce"
(cd codebases/commerce && uv pip install -q --python "../../$P/venvs/commerce/bin/python" -r requirements-dev.txt)
uv pip install -q --python "$P/venvs/commerce/bin/python" freezegun==1.5.1  # the screen stage's frozen-clock rerun only
"$P/venvs/commerce/bin/python" -c "import commerce_common, shopping_agent, merchant_agent, pytest; print('commerce packages importable')"

echo "== openbot (bun $(node -p "require('./codebases/openbot/package.json').packageManager.split('@')[1]"))"
BUN_VERSION=$(node -p "require('./codebases/openbot/package.json').packageManager.split('@')[1]")
[ -x "$P/tools/node_modules/.bin/bun" ] || npm install -s --prefix "$P/tools" "bun@$BUN_VERSION"
BUN=$(cd "$P/tools/node_modules/.bin" && pwd)/bun
"$BUN" --version
(cd codebases/openbot && "$BUN" install --frozen-lockfile --ignore-scripts)

echo "== openclaw (pnpm $(node -p "require('./codebases/openclaw/package.json').packageManager.split('@')[1]"))"
PNPM_VERSION=$(node -p "require('./codebases/openclaw/package.json').packageManager.split('@')[1]")
(cd codebases/openclaw && npx -y "pnpm@$PNPM_VERSION" install --frozen-lockfile --ignore-scripts)
(cd codebases/openclaw && node --import tsx -e "console.log('tsx ok')")
echo "== done"
