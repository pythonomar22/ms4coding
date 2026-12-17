#!/bin/sh
# Step 2's run (2026-12-04): the recitation recipe with forward final turns (study_forward's reviewed commerce set),
# one seed; then its evaluation (evaluate.sh: search probes, both development sets, self-test) and the fixed-reads
# probe of the answer turn, graded by the judge of record. One job at a time on the account.
# usage: forward_run.sh <label of the forward file under runs/study/commerce: forward-fit>
cd "$(git rev-parse --show-toplevel)"
S=studybench/experiments/after_f2
name=study-recite-fwd
sh $S/train.sh commerce $name 4 --wide-answers --recite 6 --rounds 2 --worked --tidy --ttl-days 30 \
  --derived "$1" --moves --settled --seed 0 --save-every 1 || { echo "FORWARD-RUN-FAILED (training)"; exit 1; }
CK=$(python3 -c "import json; print([json.loads(l) for l in open('runs/train/$name/commerce/checkpoints.jsonl') if 'state' not in json.loads(l)][-1]['sampler'])")
.venv/bin/python -m studybench.experiments.fixed_reads commerce --model $CK --run fixed-reads-fwd > runs/validate/logs/fixed-reads-fwd.log 2>&1
.venv/bin/python -m studybench.grade runs/fixed-reads-fwd --concurrency 48 >> runs/validate/logs/fixed-reads-fwd.log 2>&1
echo FORWARD-RUN-DONE
