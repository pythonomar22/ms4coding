# Frozen development comparison

[Protocol](../../../docs/confirmation/protocol.md) · [Construction](../../../docs/confirmation/methods.md)

This directory contains the comparison, including the one-off checks. The standard agent, trainer, prompts and grader are unchanged. Only the process running this comparison registers the new split. No command in this directory takes a test-set argument.

## Read results offline

The 100 reviewed records are in `devsets/confirm/`. The per-trial measurements contain credit, usage, execution status and evidence coverage, with no answer text. The historical comparison uses `historical.csv`, exported from the private A/B trials by `measure --historical`. Run from the repository root with the project's Python environment including NumPy.

```sh
python -m studybench.experiments.confirm.statistics
python -m unittest studybench.experiments.confirm.test_offline
```

## Audit or recover a run

The private files under `runs/devset/confirm/` include the draft processing log for each repository, `evaluation/pilot/` for old-set pilots, `evaluation/confirm/` for actual trials and grades, and `inference.sqlite3` for paid requests. Keep this directory across restarts. Each request reserves a full-window upper bound until the server reports usage. Unresolved calls keep their reservation. The paid cap covers only the replication.

- `freeze` checks the original training and evaluation inputs. `status` can check the serving and grading services.
- `billing --study` summarizes logged historical study components at list prices. Plain `billing` reads the separate paid evaluation ledger. After paid sampling has ended, `billing --reconcile` applies the published cache discount to completed arms with matching request counts and token receipts. Unresolved attempts keep their full reservation.
- `candidates` runs the archived gold programs in the project's isolated runtime. `review` handles rubric drafting, independent screening and control grades. `panel` checks for duplicates and selects by topic. `panel --lock` refuses to replace existing data. Preserve the archived rubrics, reviewer decisions and blind answers. Generating them again is stochastic.
- `evaluate --budgets k5` runs the seven five-call arms. The other budgets are `direct`, `brief`, `cap`, `text` and `k20`. Complete `brief` before `cap`. The last budget uses paid inference. Run `--arms base sheet code book` first and then `--arms long base-code base-book`. Check the budget after each group. `--pilot --limit 1 --rollouts 1` selects the two old calibration questions.
- `audit --budgets k5` checks sampler, question, exact prompt and opening, budget, and call accounting. Adding `--grade` uses Terra and verifies the claim grades. `audit --repeat` separately regrades two prespecified cells on rollout zero. `review --stage forecast` measures repository-blind guessing after locking the panel.
- `candidates --answers k5` checks the returned programs. Repeat at `direct` and `k20`. `measure --retrieval` replays the first query with alternative indexes. `measure` reconciles the grades, program digests and first observations and exports the measurements. The local source of truth is the raw logs.

The added `predict` point uses the same visible-answer start as `text` with an explicit request for labeled predictions. This diagnostic was proposed after evaluating repository-blind predictions by a different model. The original curves exclude it. `audit --available` allows checks on incomplete batches. Only complete paired data enter the final analysis.

## Additional cost comparison

After the five-call comparison, we kept all 1,800 histories from the six matched combinations of weights and tools. `allowance sample` charges all prior turns, computes the remaining allowance using the native renderer and resamples the final turn with a 20,000 weighted-token limit. Use `--pilot` on old questions first. Then `allowance grade` and `allowance report` check the new answers separately. The 12 pilot and 1,800 diagnostic answers remain outside the original curves and the selection rule. The zero-credit deadline sensitivity in `statistics` only needs the original measurements.

The online commands consume model resources. Some require access to the native macOS sandbox, the existing authenticated services and private local study artifacts. The raw study files and original checkpoints are not packaged with this code.

Use `--visible` on each `allowance` command for the follow-up with an immediate answer start. Charge both additional prompt tokens and recompute the cap. All 1,800 response histories are reused. Each variant has a separate log, CSV and summary. Both leave the original curves and selection unchanged.

## Fixed search histories

[Design](../../../docs/confirmation/reading-plan.md). `reading lock` verifies both readers' inputs for all 600 existing ordinary five-call histories. `reading sample` regenerates the final response alone after stripping earlier assistant prose. Both readers see identical tool actions and observations. Use `--limit 1` and `--limit 4` to check the first histories. The full run includes these answers. Use `reading audit` to verify identities and rendering, `reading grade` to grade, `reading measure` to export, and `reading report` to recompute the figures from numeric data. This diagnostic stays outside all selection and expertise calculations.

The supplementary `decomposition` module is entirely offline. It uses the same paired draws and compares aligned cost and score vectors in both orders. It also compares random mixtures of policies under the same average cost limits. Run it with no flag for the new panel or `--four` for the final four-suite numerical release.
