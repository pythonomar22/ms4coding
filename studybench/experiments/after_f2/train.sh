#!/bin/sh
# Train one adapter with sft, then evaluate it (evaluate.sh). usage: train.sh <codebase> <run name> <unseen round> <sft flags...>
cd "$(git rev-parse --show-toplevel)"
S=studybench/experiments/after_f2
cb=$1; name=$2; round=$3; shift 3
mkdir -p runs/train/$name
.venv/bin/python -m studybench.train.sft $cb --run $name "$@" > runs/train/$name/$cb.log 2>&1 || exit 1
CK=$(python3 -c "import json; print([json.loads(l) for l in open('runs/train/$name/$cb/checkpoints.jsonl') if 'state' not in json.loads(l)][-1]['sampler'])")
$S/evaluate.sh $cb ${name#study-} $CK $round
