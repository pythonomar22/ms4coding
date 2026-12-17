#!/bin/sh
# One adapter of the staged plan, measured: the judge-free probes and both development sets (after_f2/evaluate.sh),
# the fixed-reads probe of the answer turn, and, only when asked for with a fifth argument `k20`, the development sets
# under 20 calls (the adapter alone, on the free tier: whether what a stage taught uses a larger budget; left out by
# default since 2026-12-04: direct and k5 only for now). Everything graded by the judge of record. One job at a time.
# usage: evaluate.sh <codebase> <short name> <tinker://sampler checkpoint> [<unseen practice round>=4] [k20]
cd "$(git rev-parse --show-toplevel)"
cb=$1; short=$2; CK=$3; round=${4:-4}
sh studybench/experiments/after_f2/evaluate.sh $cb $short $CK $round
.venv/bin/python -m studybench.experiments.fixed_reads $cb --model $CK --run fixed-reads-$short > runs/validate/logs/fixed-reads-$short.log 2>&1
.venv/bin/python -m studybench.grade runs/fixed-reads-$short --concurrency 48 >> runs/validate/logs/fixed-reads-$short.log 2>&1
if [ "$5" = k20 ]; then
  for set in dev dev-b; do
    .venv/bin/python -m studybench.train.examine $short-k20 --exam $set --budgets k20 --rollouts 3 --concurrency 36 $cb=$CK > runs/validate/logs/examine-$set-$short-k20-$cb.log 2>&1
  done
fi
echo "STAGED-EVALUATE-DONE $short"
