#!/bin/sh
# The judge-free probes and both development sets for one adapter (five rollouts a question).
# usage: evaluate.sh <codebase> <name> <tinker://checkpoint> <unseen round>
cd "$(git rev-parse --show-toplevel)"
cb=$1; short=$2; CK=$3; round=$4
mkdir -p runs/validate/logs
.venv/bin/python -m studybench.train.search_probe $cb --model $CK --label $short --concurrency 24 > runs/validate/logs/probe-$short-$cb.log 2>&1
.venv/bin/python -m studybench.train.search_probe $cb --model $CK --label $short --exam "" --round $round --concurrency 24 >> runs/validate/logs/probe-$short-$cb.log 2>&1
.venv/bin/python -m studybench.train.examine $short --exam dev --rollouts 5 --concurrency 36 $cb=$CK > runs/validate/logs/examine-dev-$short-$cb.log 2>&1
.venv/bin/python -m studybench.train.examine $short --exam dev-b --rollouts 5 --concurrency 36 $cb=$CK > runs/validate/logs/examine-devb-$short-$cb.log 2>&1
.venv/bin/python -m studybench.train.self_test $cb --round $round --model $CK --label $short --limit 150 --concurrency 20 > runs/validate/logs/selftest-$short-$cb.log 2>&1
