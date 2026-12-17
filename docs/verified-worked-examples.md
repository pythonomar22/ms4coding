# Verified worked examples

## Protocol frozen before collecting the additional candidates

Use each development repository’s grouped training split. Reuse the first four ordinary k5 base draws from the prior agreement study for its twelve questions. Add 28 questions from the same application-feature population by a seeded hash, with distinct additional primary definitions. Take up to fourteen additional multi-file questions and fill with single-file questions. Collect four ordinary k5 base answers per new question at the same 40K generation ceiling. Both training arms share the complete candidate pool and search cost. Never select from the watch, grouped challenge, or private exam.

A question enters both arms if at least one complete, nonempty written answer passes every hidden case, tracks a calibrated reference behavior change, and passes the existing rule checks. The verified arm takes the shortest such written answer by model tokens. The control takes one complete, nonempty written answer by a frozen hash without consulting its score or length. Keep coincidences. Conditioning both arms on the same eligible questions controls task difficulty. This comparison measures the package of verification and concision.

Use supervised cross entropy only on the visible answer and its termination tokens. Train each question in two shared contexts, one with the ordinary direct prompt and one with the ordinary student-visible final k5 prompt from draw zero. Omit the final private deliberation. Condition on the start of written text, leaving the decision to think, search or answer unsupervised. For each question, retain the smaller of the two target lengths as the number of active positions on each side, using evenly spread content positions plus both termination tokens. Keep the complete text as context. Mask trailing padding for equal submitted forward lengths. One shuffled epoch, four questions per update (both views), rank 32, Adam learning rate 0.00005, initialization and order seed 0. Save the endpoint.

Evaluate both arms on the complete historical server-rendered grouped challenge. Use direct and k5, two samples per task and budget, common inference seed 2791 and the free 65,536-token window. Compare raw E2 against no study, the original cheatsheet, and the paired arm. Report accuracy, weighted cost, verified unflagged scores, and task- and primary-definition-clustered intervals. Compare within each repository. If an arm clears both baselines by point estimate in both repositories, repeat its training with seed 1 and the same datasets. Attribution to verification additionally requires an advantage over the unfiltered control. Reserve paid k20 and the private exam for a subsequent frozen-recipe decision.

## Training data and source exposure

The 320 candidates yielded a fully verified, nonempty answer on 21/40 commerce and 31/40 OpenBot questions. The unfiltered control independently selected a fully verified answer on 10/21 and 21/31 respectively. The two arms had identical answer text on six commerce and nine OpenBot questions. We retain these coincidences in the comparison. The training bundles archive the two shared rendered contexts and exact answer token IDs for every retained question.

All 80 candidate questions have annotated definitions disjoint from those of the grouped challenge. An ordinary study-time search can still show a nearby definition that another question exercises. Before inspecting any checkpoint's development scores, we reproduced each selected draw-zero k5 prompt byte-for-byte and compared its visible, numbered source lines with the challenge annotations. Six commerce and sixteen OpenBot questions had at least one such line visible. In addition to the primary full challenge, report the remaining 22 commerce and 39 OpenBot questions as a sensitivity check. This measures incidental source display in the training contexts. It does not account for prior model pretraining or other routes to knowing the implementation.

## Reproduction

Run the following from the repository root. Both arms read the same archived candidate ledger and compressed token bundle. The collection entry point is `.venv/bin/python -m studybench.experiments.worked_pool` for a local workspace with the original agreement traces.

```sh
.venv/bin/python -m studybench.experiments.worked commerce verified --seed 0
.venv/bin/python -m studybench.experiments.worked commerce unfiltered --seed 0
```

Repeat for OpenBot. For a new endpoint, pass its saved sampler path to `studybench.train.validate` with `--split challenge --budgets 0,5 --samples 2 --seed 2791 --render-order server`. Use the training run name as the evaluation label. Run `studybench.train.dependence CODEBASE score --split challenge --label LABEL` on each complete grid, then `.venv/bin/python -m studybench.experiments.worked_report --seed 0` to reproduce the comparisons. Training and evaluation use separate seeds.

## Completed training

| Repository | Questions per arm | Updates | Supervised tokens per arm | Submitted forward/backward tokens per arm | Mean verified / control target lengths |
|---|---:|---:|---:|---:|---:|
| Commerce | 21 | 6 | 21,896 | 277,603 | 530 / 958 |
| OpenBot | 31 | 8 | 24,964 | 392,656 | 408 / 817 |

Each question supplied two contexts. We checked matching active and submitted token counts at every update. All four adapters changed the measured loss on the fixed training probe. For commerce, mean negative log likelihood per supervised token went from 0.458 to 0.413 for verified and from 0.444 to 0.402 for unfiltered. OpenBot went from 0.355 to 0.308 and from 0.400 to 0.349. This is an implementation and fitting check on training data.

A runtime change increased parallelism while preserving the evaluation manifest. The OpenBot control evaluator restarted once after saving four completed rows. Outstanding work at restart could be repeated. It resumed all 216 remaining rows with their original seeds. The commerce control submitted its full 112-row grid at once. The previously launched verified evaluators finished in place. The completed grids are checked for duplicate or missing task/budget/sample keys.

During generation, an optional `--available` pass of the mutation scorer starts verification of complete, newline-terminated evaluation rows. It leaves the live input file untouched. The final pass checks every key and answer hash against the complete evaluation grid. The OpenBot control used this path for 211 answers while longer generations were still running.

## Held-out results and decision

All four seed-zero checkpoints completed the common grid. We graded and mutation-audited 664 new episodes with unique task, budget and draw keys, with zero episode service failures. Each checkpoint used two direct and two k5 draws per held-out question. E2 is expertise over these two budgets, the cost-weighted area under the accuracy curve. Cost is generated tokens plus one sixth of input tokens. The same frozen no-study and original cheatsheet evaluations supply both comparisons.

| Repository | Questions | No-study E2 | Cheatsheet E2 | Verified E2 | Unfiltered E2 | Verified minus no study, task-paired 95% interval | Verified minus unfiltered, task-paired 95% interval |
|---|---:|---:|---:|---:|---:|---:|---:|
| Commerce | 28 | 17.76 | 12.50 | 14.88 | 15.02 | −2.88 [−5.84, +0.45] | −0.14 [−3.06, +2.88] |
| OpenBot | 55 | 12.00 | 10.97 | 12.36 | 11.84 | +0.36 [−1.63, +2.38] | +0.53 [−1.29, +2.40] |

The paired intervals resample questions with all budgets and draws kept together. Resampling primary source definitions gave intervals of [−6.56, +0.75] and [−1.41, +2.23] for verified minus no study on commerce and OpenBot. These intervals quantify uncertainty across development questions for the trained checkpoints. The pilot used one training seed.

| Repository and budget | No study, pass / mean cost | Verified, pass / mean cost | Unfiltered, pass / mean cost |
|---|---:|---:|---:|
| Commerce direct | 35.7% / 29.2K | 35.5% / 29.5K | 42.2% / 30.1K |
| Commerce k5 | 83.7% / 14.1K | 71.4% / 14.4K | 77.2% / 15.4K |
| OpenBot direct | 34.2% / 29.2K | 36.8% / 27.8K | 38.5% / 31.2K |
| OpenBot k5 | 69.0% / 17.2K | 71.5% / 17.3K | 66.7% / 16.9K |

On commerce the largest drop was on the nine multi-file questions, from 19.02 to 10.37 E2. Strict E2, which requires source-tracking credit and excludes flagged programs, moved from 7.48 to 9.02 on commerce and 5.95 to 5.98 on OpenBot. Both paired intervals include zero. Removing questions whose annotated source lines appeared incidentally in the training contexts gave no-study / verified E2 of 17.51 / 16.17 on commerce and 13.51 / 13.40 on OpenBot. The small full-grid OpenBot advantage disappeared on this subset.

Selecting substantially shorter worked answers also failed to shorten the mean final written response at k5. The no-study and verified means were 809 and 814 tokens on commerce, and 875 and 910 on OpenBot. Most generated tokens were outside the final written response. Mean cost includes those tokens and all tool-turn inputs.

Neither candidate qualified for a second training seed. Both fell below no study on commerce, and the verified-versus-unfiltered intervals include zero on both repositories. We ended this pilot before paid k20 or private-exam evaluation. These data cover one small answer-only update on 21 and 31 eligible questions per repository. Per-task grids, definition-clustered intervals and sensitivity results are archived. Commerce results (`runs/validate/comparisons/commerce/worked-s0-result.json`) · OpenBot results (`runs/validate/comparisons/openbot/worked-s0-result.json`)

## Exploratory analysis of the next search decision

We examined all four ordinary k5 practice attempts on every candidate question, including questions ineligible for training. An early hit means that one of the first two executed tool outputs displayed at least one numbered line of an annotated source definition. Strict credit requires tracking a changed reference behavior and passing the existing rule checks.

| Repository | Early hits | Hits by the end | Questions with both an early hit and a miss | Mean within-question strict credit difference, hit minus miss |
|---|---:|---:|---:|---:|
| Commerce | 47/160 | 114/160 | 20/40 | +21.5 percentage points |
| OpenBot | 40/160 | 106/160 | 19/40 | +33.8 percentage points |

The comparison holds question identity fixed. An attempt that chooses a better initial search may also be better at interpreting what it finds. To test whether the choice of query itself changes the outcome, compare two ordinary model-proposed initial searches for the same question, allow equal remaining tool budgets, and check whether the query favored on one continuation seed wins on independent continuations. Charge all proposal and search tokens. A useful training signal would improve verified answers at comparable cost across repositories and would be available at multiple search budgets. Per-attempt indicators and scores accompany the training ledgers. Commerce (`runs/train/worked-pool-v1/commerce/search-timing.json`) · OpenBot (`runs/train/worked-pool-v1/openbot/search-timing.json`)
