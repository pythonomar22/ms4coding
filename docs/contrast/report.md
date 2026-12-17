# Does studying an error help on the next input?

[Plan](protocol.md) · [Frozen inputs](inputs.json) · [Acquisition](acquisition.json) · [Pretest](pretest.csv) · [Predictions](transfer.csv) · [Estimates](results.json) · [Reproduce](../../studybench/experiments/contrast/)

## What the model had to learn

The [new development questions](../confirmation/report.md) suggested that study helps find relevant code quickly. We wanted a separate test of what happens after the relevant function is already known. We asked the studied agent to predict a program's output. On an error, would showing **two calls that include its mistake** teach it more about other inputs than showing one of those calls or two calls chosen in advance?

The exercise uses only the practice environment. The agent sees a short calling program. It sees neither the implementation nor the answers in the pretest. Inkling 2 Mini wrote the programs using existing working setups. The interpreter supplied the labels. Changing a specific source condition had to change an observed output. This shows that the code matters to the exercise. Other code can matter too.

## How much material survived?

| Stage | Commerce | OpenBot |
|---|---:|---:|
| Worked setups passing the initial checks | 334 | 625 |
| Eligible application setups with a candidate condition | 308 | 412 |
| Model proposals including revisions | 448 | 516 |
| Setups yielding a valid intervention | 275 | 392 |
| Unique source locations verified again | 181 | 263 |
| Primary files represented | 57 | 84 |
| Pretests with no readable answer | 35 | 72 |
| Pretests correct on all four inputs | 72 | 93 |
| Valid predictions with at least one mistake | 74 | 98 |
| Mistakes in the study split | 39 | 71 |
| Mistakes on the diagnostic split | 35 | 27 |
| Diagnostic files with a mistake | 16 | 17 |

Of 959 setups, 200 fell outside the application scope and 39 had no suitable condition on the cited lines. Removing duplicate locations reduced 667 successful setups to 444 decisions. All 444 survived a fresh replay. Pretests contained 113 errors about whether an output would change. We set aside all 107 format failures when choosing errors. Their frequency limits how much we know about the rest of the practice distribution.

The split was fixed by primary file before prediction. The two-stage adapter had already studied the repositories and some of the setups. The split isolates files from a possible **additional** training stage. The reserved inputs are new within each exercise. They need not require learning a new output value. The task measures short-range transfer when the program is given.

## What would justify another training stage?

The 62 diagnostic decisions pass the sample requirements in both repositories. Each contributes one changed pair and one unchanged pair of reserved inputs. For each pair we collected three independent requests per condition. The intervention showed the observed results of two practice inputs on which the student had made at least one error. The single example was one randomly selected member of that pair. The two ordinary examples came from a pair selected before observing the student. The ordinary and selected pair coincided on 32 of 62 decisions, leaving 30 where they differ.

The primary score requires **both** predictions to be exactly right, including types. A format error earns zero. We average trials within decisions, average decisions within each repository and give Commerce and OpenBot equal weight. Paired 95% intervals use 10,000 resamples of complete primary files within each repository. The 1,860 predictions represent 33 file clusters.

## Results on new inputs

| Material in the prompt | Both outputs correct | Changed | Unchanged | Same or different | Format failures | Input tokens | Weighted cost |
|---|---:|---:|---:|---:|---:|---:|---:|
| None | 31.67 | 25.15 | 38.18 | 59.80 | 14.41 | 403 | 1,015 |
| One example | 34.45 | 28.34 | 40.56 | 59.97 | 17.37 | 434 | 909 |
| Two ordinary examples | 39.75 | 35.52 | 43.99 | 61.27 | 17.33 | 454 | 886 |
| Two examples selected by error | **44.69** | 43.07 | 46.31 | 62.56 | 12.57 | 455 | 996 |
| Relevant source | 74.53 | 75.22 | 73.84 | 84.69 | 7.20 | 2,324 | 1,522 |

All scores and failure rates are percentages. These are exact predictions of program behavior. The developer answers in the paper use a different unit, mean rubric points.

**The intervention passes the decision rule.** Relative to one example the gain is 10.24 percentage points [4.47, 14.79]. The estimates are +3.81 on Commerce [−5.36, 10.00] and +16.67 on OpenBot [9.62, 23.61]. On changed pairs the aggregate gain is 14.73 [5.56, 22.62] and on unchanged pairs 5.75 [−4.62, 15.07]. The two-example prompt adds 21 input tokens over the single example, but mean total cost also rises by 87 weighted tokens.

**Mistake selection remains uncertain.** At nearly identical input size the advantage over two ordinary examples is +4.94 [−0.76, 10.04]. The design required a positive point estimate on this secondary comparison. The result is zero on Commerce and +9.88 on OpenBot. Among the 30 decisions where the ordinary example differs the gain is 9.13 [0.18, 18.30]. This subset is descriptive. We cannot establish that targeting mistakes reliably outperforms ordinary pairs.

A further caution is that identifying whether outcomes changed only improves by 2.58 points [−3.99, 7.99] relative to one example. The corresponding reduction in format failures is 4.80 points [−1.27, 10.63]. Some of the exact-match advantage could reflect easier formatting or learning possible return values. Access to relevant code is considerably more informative and more expensive. The positive decision licenses a small test of whether the effect survives in the weights. It gives no evidence by itself of improved developer answers.


## Transferring the lesson into weights

The [continuation plan](continuation.md) used two continuations on each of **two** development repositories. We held the 62 diagnostic decisions apart. Of the 110 study decisions, 46 had the same ordinary and error-selected example. Inkling wrote the 174 distinct lessons and checked each against the code and execution results. A shared OpenBot lesson failed review even after revision. Dropping that decision from both arms left 109, including 45 with the same lesson and 64 with different lessons. The continuations share all replay items. They differ in which pair is explained at those 64 sites and in the text produced to explain it.

| Repository | Pair choice | Decisions | Examples per epoch | New target tokens | Replay target tokens | Training sequence tokens, 3 epochs |
|---|---|---:|---:|---:|---:|---:|
| Commerce | By mistake | 39 | 507 | 66,174 | 159,448 | 4,605,516 |
| Commerce | In advance | 39 | 507 | 67,282 | 159,448 | 4,608,858 |
| OpenBot | By mistake | 70 | 910 | 120,636 | 279,319 | 8,771,184 |
| OpenBot | In advance | 70 | 910 | 119,052 | 279,319 | 8,769,186 |

Each decision contributes four views repeated twice plus five examples from the existing training mix. The target counts describe one epoch. The sequence counts include masked input. Across the two repositories the new lessons account for about 30% of supervised tokens in each continuation. This controls the amount of training closely while preserving each lesson's natural wording. Both arms receive additional training on decisions the student found difficult. Their difference tests which *pair* to study at these sites. It does not test whether hard sites are more useful than random ones.


### What a pair teaches

One Commerce lesson uses the period field of a merchant report (`merchant_agent/analysis.py`, lines 325–328). The revenue series covers week 23. When the orders series also covers week 23, the payload carries that week. When orders cover week 31, the payload omits the field. The student predicted week 23 in both cases. The mistake-based lesson shows these two results side by side. The lesson chosen in advance compares weeks 27 and 28. Both omit the field. Both lessons quote the same rule, which counts distinct nonempty periods. Reserved inputs include a blank period.

Across the 109 lessons, the selected pairs show two different outputs at 26/39 Commerce and 38/70 OpenBot decisions, compared with 17/39 and 31/70 for ordinary pairs. On the 62 diagnostic decisions the corresponding counts are 26/35 and 18/27 against 19/35 and 15/27. The choice of a mistaken pair can change how often the lesson shows a change of outcome. This experiment alone cannot separate choosing an error from showing a wider range of outputs.

## Results of the third stage

We kept the two-stage adapter. Showing two correct outputs in the prompt helped the model predict new ones. Adding a training stage on the corrections lowered its scores, even on new inputs to the functions it studied.

The [selection rule](continuation.md) required at least three more closed-book points on the 100 Commerce and OpenBot controls. We reused these questions after the index experiment. Each cell averages three responses per question. Cost is the mean number of weighted tokens per closed-book answer.

| Training | Closed book | Five calls | Twenty calls | Closed-book cost |
| --- | ---: | ---: | ---: | ---: |
| Two stages | 25.10 | 51.50 | 71.43 | 3,291 |
| Additional pairs chosen in advance | 19.74 | 47.53 | 68.02 | 13,490 |
| Additional pairs targeting mistakes | 19.80 | 48.35 | 68.35 | 14,461 |

On the controls, the closed-book change from training on mistakes was −5.3 points (paired 95% interval −7.3 to −3.2). The two ways of choosing pairs differed by just 0.05 points (−1.84 to 2.03). On the 162 earlier development questions, training on mistakes lowered the closed-book score by 4.4 points (2.5 to 6.3). We skipped the conditional twenty-call evaluation on that earlier set.

[Appendix H](../../archive/draft-2/main.pdf#page=32) reports the input-pair diagnostics. The [numerical results](../../archive/draft-2/analysis/results.json) give the paired estimates under `controls.continuations`. The [supplement](../../archive/draft-2/analysis/README.md#learning-from-mistakes) documents how to reproduce them.
