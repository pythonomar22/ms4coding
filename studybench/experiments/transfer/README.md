# Four-repository evaluation

[Protocol](../../../docs/transfer/protocol.md)

This directory preserves the experimental protocol and code. The transfer measurements and reports stay in the original workspace. For the paper’s results, see the [offline analysis](../../../paper/analysis/README.md).

## Analysis without model calls

From the project root, run `python -m studybench.experiments.transfer.statistics` if `docs/transfer/measurements.csv` is available locally. The code checks pairings, counts and score ranges, then recomputes the point estimates and paired intervals, including nonlinear expertise. Each question contributes its mean over three rollouts. The output is `docs/transfer/results.json`. The question and topic identifiers in this CSV are hashes.

`measure` checks local transcripts, grades, input text, model metadata, costs and first retrieval results before making the CSV. It requires the existing private exam archive and model logs. It records file digests so a changed input triggers an error. The public analysis does not require access to the raw questions or paid services.

## Reproducing the experiment with local artifacts

Use `python -m studybench.experiments.transfer.` followed by one of the modules below. These instructions describe the historical run. New sampling is stochastic and requires authenticated services. Do not overwrite a prior run to reproduce a table.

1. After final selection, `plan` checks the decision, pinned checkouts, parent checkpoints and file manifest. `--service parents` or `--service final` also checks remote checkpoint availability. Do not include abandoned look-12 material.
2. For each of `dspy` and `openclaw` as `NAME`, use `teach NAME smoke`, `teach NAME pilot` then `teach NAME main`. All three use paid inference. Only a calibration sample that matches the exact start of the main draw is reused. The code preserves the existing student, teacher, prompt, scoring and filtering logic.
3. `train NAME` checks examples, rebuilds the training mix, hashes tokens and loss masks, and prices training and probes offline. After both material files have been verified, `train NAME --launch` runs the paid continuation. Commerce and OpenBot use the selected saved checkpoints.
4. `evaluate sample --names commerce openbot dspy openclaw --budgets direct k5 --arms long` covers the ordinary two-stage agent. Use `--budgets k20 --arms long` for paid inference. Small checks with `--take 1` and `--take 4` are retained in the eventual full run. Omit `--take` for all 150 trials per cell. The old baseline curves are reused from their original reports.
5. For secondary controls use `--budgets k5 --arms base-code code` and `--budgets k5 --arms base-book book`. For direct sensitivities use `--budgets brief text predict --arms base sheet long`. Check brief first, then run `--budgets cap --arms base sheet long`. Use smaller groups of repositories when memory is limited.
6. For each set of cells, substitute `audit`, `grade` and `verify` for `sample` to check metadata, grade answers and reconcile completed grades. `--available` permits work on completed files while the remaining trials run. Require complete cells before analysis. `evaluate spend` counts the paid receipts, matched cache discounts and reserves for unconfirmed requests.

New evaluation data and request ledgers stay under `runs/devset/transfer/`. The online modules use an isolated teaching label and training run. The shared exam harness is unchanged.
