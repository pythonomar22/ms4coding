#!/bin/sh
# A policy-gradient stage on the opening move from a saved state, then the probes and both development sets.
# usage: pg_eval.sh <codebase> <state run> <new run name> <unseen round for testing> <search_rl flags...>
cd "$(git rev-parse --show-toplevel)"
cb=$1; from=$2; name=$3; round=$4; shift 4
until grep -q '"state"' runs/train/$from/$cb/checkpoints.jsonl 2>/dev/null; do sleep 20; done
STATE=$(python3 -c "import json; print([json.loads(l) for l in open('runs/train/$from/$cb/checkpoints.jsonl') if 'state' in json.loads(l)][-1]['state'])")
mkdir -p runs/train/$name runs/validate/logs
.venv/bin/python -m studybench.train.search_rl $cb --run $name --from-state $STATE "$@" > runs/train/$name/$cb.log 2>&1 || exit 1
CK=$(python3 -c "import json; print(json.loads(open('runs/train/$name/$cb/checkpoints.jsonl').read().splitlines()[-1])['sampler'])")
short=${name#study-}
.venv/bin/python -m studybench.train.search_probe $cb --model $CK --label $short --concurrency 24 > runs/validate/logs/probe-$short-$cb.log 2>&1
.venv/bin/python -m studybench.train.search_probe $cb --model $CK --label $short --exam "" --round $round --concurrency 24 >> runs/validate/logs/probe-$short-$cb.log 2>&1
.venv/bin/python -m studybench.train.examine $short --exam dev --rollouts 5 --concurrency 40 $cb=$CK > runs/validate/logs/examine-dev-$short-$cb.log 2>&1
.venv/bin/python -m studybench.train.examine $short --exam dev-b --rollouts 5 --concurrency 40 $cb=$CK > runs/validate/logs/examine-devb-$short-$cb.log 2>&1
.venv/bin/python -m studybench.train.self_test $cb --round $round --model $CK --label $short --limit 150 --concurrency 20 > runs/validate/logs/selftest-$short-$cb.log 2>&1
