#!/bin/sh
# A supervised stage from a saved state, then light evaluation (symbol recall, search probe, both development sets,
# why programs fail). usage: stage_eval.sh <codebase> <state run> <new run> <rollouts> <sft flags...>
cd "$(git rev-parse --show-toplevel)"
S=studybench/experiments/after_f2
cb=$1; from=$2; name=$3; rollouts=$4; shift 4
STATE=$(python3 -c "import json; print([json.loads(l) for l in open('runs/train/$from/$cb/checkpoints.jsonl') if 'state' in json.loads(l)][-1]['state'])")
mkdir -p runs/train/$name runs/validate/logs
.venv/bin/python -m studybench.train.sft $cb --run $name --from-state $STATE "$@" > runs/train/$name/$cb.log 2>&1 || exit 1
CK=$(python3 -c "import json; print([json.loads(l) for l in open('runs/train/$name/$cb/checkpoints.jsonl') if 'sampler' in json.loads(l)][-1]['sampler'])")
short=${name#study-}
.venv/bin/python $S/symbol_recall.py $cb $CK 200 > runs/validate/logs/symbols-$short-$cb.log 2>&1
.venv/bin/python -m studybench.train.search_probe $cb --model $CK --label $short --concurrency 24 > runs/validate/logs/probe-$short-$cb.log 2>&1
.venv/bin/python -m studybench.train.examine $short --exam dev --rollouts $rollouts --concurrency 40 $cb=$CK > runs/validate/logs/examine-dev-$short-$cb.log 2>&1
.venv/bin/python -m studybench.train.examine $short --exam dev-b --rollouts $rollouts --concurrency 40 $cb=$CK > runs/validate/logs/examine-devb-$short-$cb.log 2>&1
.venv/bin/python $S/why_fail.py $cb dev-$short-e90 > runs/validate/logs/why-$short-$cb.log 2>&1
