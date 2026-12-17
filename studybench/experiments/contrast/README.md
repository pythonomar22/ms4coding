# Practice on contrasting executions

[Decision rules](../../../docs/contrast/protocol.md) · [Results](../../../docs/contrast/report.md)

## Reproduce the reported numbers offline

Run `python -m studybench.experiments.contrast.statistics` from the project root. It reads only the exported pretest and transfer CSVs. It checks for missing or repeated decisions and predictions, then writes `docs/contrast/results.json`. Each decision contributes three samples on a changed pair and three on an unchanged pair in every condition. Resampling draws complete primary files within each repository. The two repositories receive equal weight.

## Reconstruct the experiment locally

The remaining steps require the pinned Commerce and OpenBot checkouts, project runtimes, study logs and adapters. Use the prefix `python -m studybench.experiments.contrast.` with these modules. In steps 2 to 5 use `commerce` and `openbot` separately for `NAME`.

1. `freeze` checks the study files, settings and code against the saved manifest.
2. `acquire NAME main --tries 3` asks the base model to propose programs and verifies each against the checkout and an isolated intervention. On an interrupted acquisition use `resume NAME` to preserve rejected attempts and their feedback.
3. `validate NAME main` checks the proposed values and program against the model output and repeats each execution check. Deduplication by location precedes any student predictions.
4. `predict NAME main pretest` asks the frozen adapter to predict on practice inputs. This determines eligibility and the choice of pair. Complete the entire pretest before the next step.
5. `predict NAME main transfer` runs the five conditions on reserved inputs from eligible decisions in the diagnostic files.
6. `measure main` verifies prompts, adapter identity, decision hashes and trial counts against the local logs. It exports indicators and token counts for `statistics`. Neither the developer questions nor the exam grader participates in this experiment.

Acquisition and prediction use the free sampling endpoint. Generation is stochastic. Local records in `runs/train/contrast-v1/` retain the prompts' ingredients, proposals, failures and model responses. Smoke and pilot runs are separate from the main run. Their scores never enter its decision rule.

## Conditional continuations

Read the [continuation plan](../../../docs/contrast/continuation.md) first. The statistics on the original prompt intervention must qualify. None of these commands modifies the shared training runner. Raw logs and checkpoints are required to regenerate the models.

- `lessons NAME --take 1` and `--take 6` check the writing and review procedure. Omit `--take` to complete it. Coincident pairs have one shared exercise. Only the matched subset enters training.
- `adapt NAME ARM` is the offline dry run. Use `selected` and `ordinary` on both repositories. The four plan files contain costs, token digests, target counts and checks on the identical replay material. The `--launch` flag starts a paid continuation after verifying these plans. The final sampler goes to `runs/train/study-contrast-ARM/NAME/`. The material builder supplies the full verified data to the original trainer, so use this entry point to reproduce the fit.
- `retention sample --name NAME` evaluates all three checkpoints on the new inputs without demonstrations. It reuses the original no-example trials on diagnostic files for the parent. `retention measure` reconciles the logs and exports the numeric records. `retention report` reads only the CSV.
- `development sample --panel new --budgets direct k5` and `--panel old` cover the short budgets. `--panel new --budgets k20` is paid. For each group, check `--take 1`, then `--take 4` before a full run. All sampled IDs count. Substitute `audit` for `sample` to verify sampler and transcript, `grade` for blinded evaluation and `verify` to check the completed grades. `development spend` reconciles the local ledger. Use `--panel old --budgets k20 --arms selected` only if the first analysis qualifies.
- `selection --measure` checks the parent and both continuations. Add `--extra` when the conditional older comparisons exist. `selection` alone recomputes the table and decision from the development CSV. The parent and ordinary arm are controls. Only the prespecified correction method can replace the parent.

The first three stages of practice, repeated training inputs and numerical reports are distinct. The large local logs stay under `runs/`. Running `statistics`, `retention report` and `selection` on the numerical releases involves no model calls.


Two supplementary diagnostics were added after observing long responses in the continuation pilots. `development.csv` flags a response with `repetitive=1` if the visible answer has at least 4,000 characters and at least 75% of its contiguous 80-character windows duplicate earlier windows. Add `--visible` to each of the three `retention` commands for the exploratory answer-channel control. This uses the same practice prompts and the original parser, starts in the answer channel, charges the two format tokens and limits total cost to 3,000. The parent answers the reserved diagnostic pairs again in this condition. Neither diagnostic changes the decision rule.


For the supplementary likelihood comparison, `assignment score --name NAME` scores the two assignments of distinct return values to each changed pair, in both orders, under all three sets of weights. Use `--take 12` and then `--take 48` for the two calibration batches before finishing the job. `assignment measure` verifies the native token digests and exports the log probabilities. `assignment report` works offline from that CSV. A positive mean of correct minus exchanged log probabilities across input orders earns one win. Equal likelihoods earn half. A fixed preference for one of the two answer strings cancels. The score measures ability to assign the offered values, which is easier than generating both unprompted.

To split sampling around a long pilot, `development sample --skip 4` reserves four trials per cell and `retention sample --skip 30` reserves thirty per repository in deterministic order. The complete audits and analyses always include these trials.
