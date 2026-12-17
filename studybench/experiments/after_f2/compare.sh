#!/bin/sh
# Development-set comparison of studied adapters with study-f2 and the baselines (paired on the same questions).
# usage: compare.sh <codebase> <name> [<name> ...]     (names as given to examine: runs/dev-<name>-e90, runs/dev-b-<name>-e90)
cd "$(git rev-parse --show-toplevel)"
cb=$1; shift
for set in dev dev-b; do
  base=$([ $set = dev ] && echo dev-base-e90 || echo devb-base-e90)
  arms="--arm no-study=runs/$base:nostudy --arm cheatsheet=runs/$base:cheatsheet --arm f2=runs/$set-f2-e90:nostudy"
  versus=""
  for n in "$@"; do [ -d runs/$set-$n-e90/grades ] && arms="$arms --arm $n=runs/$set-$n-e90:nostudy" && versus="$versus --versus $n"; done
  echo "=== $cb, $set"
  .venv/bin/python -m studybench.frontier $arms $versus --codebases $cb 2>&1 | grep -v Warning | sed -n '/^| arm | point/,$p' | grep -v "^$"
done
for n in "$@"; do for f in runs/validate/logs/probe-$n-$cb.log runs/validate/logs/selftest-$n-$cb.log; do [ -f $f ] && grep "^\[" $f; done; done
