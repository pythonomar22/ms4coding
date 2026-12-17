# Evidence behind the review

[Main review](../research-review.md) · [Proposed protocol](protocol.md) · [Aggregate data](results.json) · [Analysis code](../../studybench/experiments/publication/)

## What was checked

I reanalyzed **7,800 previously graded exam trials** and **19,875 development trials** across the named systems in [records.py](../../studybench/experiments/publication/records.py). The two panels answer different questions. Exam analysis uses the archived scores, run settings, token accounting, termination status and an empty-answer indicator. The transcript, claim, identifier, quotation and new retrieval diagnostics use development sets A and B only. No new answers, grades or training. The analysis did not open `testsets/` or use trials from the stopped attempt. The development sets have 83 Commerce and 79 OpenBot questions. The exams have 50 each on Commerce, OpenBot, DSPy and OpenClaw.

I checked the commit, actual sampler and endpoint, default settings, scripted search, tool limits, costs, question IDs, rollout counts and judge recorded in the archive. I required the same question set in each cell and kept zeroes. I matched the published-in-repo [exam means](../pooled/2026-12-09-exam11-k20.json) and [corrected three-budget development means](../pooled/2026-12-11-dev-notebook-three-budgets-corrected.json) to within 10⁻⁸. There is no transcript hash in an old grade proving that its paired trial was unchanged. Future grades should bind to a content hash of the inputs and the exact rubric version.

**Scoring.** [The grader](../../studybench/grade.py) provides GPT-6.1 Terra with the answer, reference, cited excerpts and weighted claims. A claim earns 0, ½ or 1. The software calculates the total out of 100. This is lenient rubric credit. A program can receive substantial credit and fail at runtime. In the older program check, versions of the five-call recipe's answers ran against actual repository code on about 35% of Commerce and 57% of OpenBot development trials, versus 0% and 5% closed book. That heuristic extracts a fenced program and checks execution. It cannot certify correctness. It does not describe the later long adapter with the notebook.

**Uncertainty.** [tables.py](../../studybench/experiments/publication/tables.py) averages rollouts by question, pairs systems, then resamples questions within each repository 10,000 times. Quoted intervals are percentile 95% intervals. Cost and score enter the same resample. A sensitivity check resamples exact topic labels within each repository, keeping all questions with a label together. Development score averages weight each question equally. Expertise weights each repository equally after computing its curve. The early development recitation arm has five rollouts per cell. The principal comparisons have three. Results condition on the repositories, study material, chosen adapters, single training seeds, sheets and judge. Intervals do not cover the adaptive choice of systems, earlier looks, alternate graders or a population of unseen repositories.

## Reconstructing the systems

- The [practice pipeline](../../studybench/practice/corpus.py) supplies code roots, language and instructions. [Notes](../../studybench/train/study_notes.py) and [questions](../../studybench/train/study_exam.py) describe connected code and cite spans. [Worked programs](../../studybench/train/study_work.py) receive execution and mutation checks. This uses knowledge of the task genre. It warrants disclosure even when no evaluation labels enter training.
- [Recitation](../../studybench/train/study_set.py) mixes source location, fact recall, closed and tool-based examples. The examined two-stage **recipe** adds [same-model teaching](../../studybench/train/study_teach.py) after the adapter's own opening. The base teacher supplies filtered actions and reasoning prefixes. The long version also includes twenty-call trajectories, starting again from recitation. It is a sibling of the recipe. In both cases the studied adapter answers independently. Neither the teacher nor a handoff is used to produce its exam answers.
- Long versus recipe is a comparison of training packages. The maximum sequence length and number of training steps also change. Summing `tokens` in Commerce recitation (`runs/train/study-recite2/commerce/metrics.jsonl`) and long (`runs/train/study-recite2-long/commerce/metrics.jsonl`) gives 58.52M + 60.90M training tokens. OpenBot recitation (`runs/train/study-recite/openbot/metrics.jsonl`) and long (`runs/train/study-recite-ob-long/openbot/metrics.jsonl`) give 118.83M + 86.82M. The five-call teaching stages used 31.65M and 51.66M. These totals exclude writing practice material, sampling, repair, verification and indexing. Converting this workload to prices would require comparable accounting for each phase.
- The [notebook](../../studybench/notebook.py) attaches writing to overlapping 15-line windows and runs BM25 over code, paths and those additional words. The model sees the retrieved source plus location suggestions. The [agent](../../studybench/agent.py) inserts an opening search on the full question. It consumes a call without a model-generated opening. Code-only uses the same interface and opening. The notebook is absent closed book. The development indexes include 5,324 Commerce and 6,804 OpenBot practice questions from all available rounds, including writing beyond the training subset. They reuse existing material locally. A new repository still has to produce it.
- In the four-exam study, Commerce reused a different seed from the other repositories. The OpenBot recitation material used an extra filter. OpenClaw was capped at 400 practice groups and 1,500 fact units with three facts per unit. The freeze record documents these details. Lower coverage is a plausible concern on large repositories. The OpenClaw accuracy gap alone cannot identify its cause.

### What counts as cost

The local [expertise implementation](../../studybench/expertise.py) uses the best measured score reached at or below a cost. For each repository, sort points by mean cost, replace scores by their running maximum, and weight each by the fall in `min(1, anchor / cost)` to the next point. The tail after the last point goes to zero. The region below the cheapest measured point earns zero. E2 uses direct and five calls. E3 adds twenty calls. Adding a point can never lower the same system's expertise.

The [original work](https://openreview.net/pdf?id=e7duOnFgL7) uses generated tokens and also reports a forced twenty-iteration point. Here inference cost sums output including reasoning plus one sixth of all input tokens, including cached prompts. The [harness](../../studybench/config.py) counts individual tool calls, including simultaneous calls. Direct and five-call exam trials used the free endpoint. Twenty-call trials used the paid endpoint with 1M context and 65,536 output cap. In development the early five-call teaching adapter used the paid ID even at smaller budgets. Flags absent from older records cannot be independently reconstructed. The budget contrast therefore also changes the serving environment. Absolute expertise is not directly comparable to the original table.

| Four-exam sensitivity | No study | Sheet | Recipe | Recipe minus no study |
|---|---:|---:|---:|---:|
| E3, local 3,000 anchor | 7.30 | 5.16 | 30.19 | +22.89 [20.53, 25.31] |
| Open points only, same anchor | 7.30 | 5.16 | 5.95 | −1.35 [−1.79, −0.89] |
| Output only, same three points | 11.17 | 8.10 | 31.81 | +20.64 [18.18, 23.01] |
| E3, anchor 10,000 | 24.34 | 17.21 | 39.08 | +14.74 [12.91, 16.54] |
| E3, anchor 20,000 | 46.85 | 34.41 | 47.73 | +0.87 [−1.55, 3.59] |
| E3, anchor 30,000 | 58.85 | 51.41 | 54.15 | −4.70 [−7.02, −2.09] |

The open-only difference survives topic resampling [−1.67, −1.01]. Changing the anchor changes the importance assigned to cheap performance. It does not simulate a real token cap. Likewise the recipe's direct point alone is worth 27.56. Its **increment** over the two open points is 24.24 because direct displaces some credit. The 26.40 no-study break-even score uses the observed open-only 7.30 plus 0.86717 times the hypothetical 3,000-cost score, held the same across repositories. The corresponding sheet threshold is 27.30.

Report study compute separately. For a specific deployment, convert everything to comparable units and calculate `study cost / number of future answers + mean inference cost`. Include the sheet's own preparation and index build. A finite break-even volume from inference savings exists only when there are savings at the required quality. Against no study on development at five calls, long plus notebook spends more at inference already.

## Accuracy and failures on the four exams

| Recipe minus no study | Closed | 5 calls | 20 calls |
|---|---:|---:|---:|
| Commerce | −6.58 | +5.78 | −8.10 |
| OpenBot | +3.65 | +16.13 | −8.33 |
| DSPy | −1.93 | +0.02 | −17.07 |
| OpenClaw | −9.06 | −11.93 | −18.59 |
| Pooled | −3.48 [−5.55, −1.44] | +2.50 [−0.51, 5.43] | −13.02 [−15.57, −10.52] |
| Pooled against sheet | +2.59 [0.20, 4.96] | −4.51 [−7.07, −1.99] | −12.47 [−15.09, −9.87] |

The mean change from five to twenty calls is 15.52 points smaller for the recipe than for no study [−19.19, −11.77]. At five calls the recipe's mean advantage over no study is +10.96 on the two development repositories' exam questions and −5.96 on the other two. That comparison is descriptive. Four repositories do not identify a generalization law.

Teaching improves recitation by +11.74 [9.57, 13.93] at five calls but raises cost from 4,276 to 29,076. E2 declines 2.21 [−4.20, −0.35]. Against f2, teaching plus recitation gains 8.01 closed and 8.69 at five but loses 1.97 E2. Each later checkpoint trades something for accuracy.

| System | Empty direct / 600 | Empty at 5 / 600 | Empty at 20 / 600 | Direct credit among nonempty | 20-call credit among nonempty |
|---|---:|---:|---:|---:|---:|
| No study | 9 | 1 | 1 | 34.30 | 80.17 |
| Cheatsheet | 118 | 21 | 4 | 34.50 | 80.02 |
| Recipe | 3 | 31 | 25 | 30.46 | 69.93 |

All empty answers remain zeroes. Conditioning on nonempty selects different questions and answers. It shows why the sheet comparison is fragile, especially with 52/150 empty direct DSPy responses. Its direct score difference against the recipe crosses zero under topic resampling. There were 216 direct sheet responses whose last call ended for length. Some still contained answers. Even giving every empty twenty-call recipe answer 100 adds only 4.17 points to its mean. The high-budget gap is larger.

## What the development controls isolate

The [source for both development sets](../../studybench/devset.py) uses Terra to write questions and check rubrics. B rejects questions whose answers are too easy to infer from the prompt. Terra also grades. The long-minus-base direct gain is −2.60 on A and +10.89 on B. The five-call difference from adding the writing is positive in every reported margin.

| Five-call contrast | Commerce | OpenBot | A | B | Pooled with topic interval |
|---|---:|---:|---:|---:|---:|
| Long minus base, original tools | +10.74 | +21.02 | +15.51 | +16.02 | +15.75 [12.58, 18.89] |
| Long minus base, raw index | +0.10 | −0.06 | −0.28 | +0.35 | +0.02 [−2.85, 2.98] |
| Long minus base, notebook | +1.67 | −2.40 | +0.07 | −0.74 | −0.31 [−2.43, 1.86] |
| Writing added to raw index, base | +7.77 | +7.51 | +5.20 | +10.34 | +7.64 [5.70, 9.80] |
| Writing added to raw index, long | +9.34 | +5.18 | +5.54 | +9.26 | +7.31 [4.60, 10.22] |

The interaction between adding the studied keys and having the adapter is −0.33 [−3.25, +2.64] under question resampling. There is no evidence of a large extra gain from combining them. Equivalence requires a margin. Adding the raw index changes the adapter advantage by −15.73 [−19.74, −11.69] under topic resampling. The two comparisons answer different questions.

On base weights, notes alone earn 74.14, questions alone 76.68 and both 78.13. Notes on top of questions add +1.45 [−0.09, +2.97]. Relative to one page, two and three scripted pages add +0.96 [−0.58, +2.49] and +0.72 [−1.09, +2.62]. Three separately written development sheets score 65.58, 61.07 and 61.04. The original sheet is the strongest of these three. The comparable four-exam condition has only one sheet per repository.

Long plus notebook versus the original recipe plus notebook gains +2.22 [0.28, 4.25] at five and +2.74 [1.27, 4.25] at twenty. The E3 difference is +0.21 [−1.32, +1.79]. Adding the notebook to long alone gains +10.46 [8.07, 12.88] at five for only +0.67 [0.22, 1.15] E3. The quoting adapter plus notebook is another point on the tradeoff, with 56.88 at cost 3,603 at five calls and E2 52.07. It lacks a twenty-call comparison and falls well below the best five-call accuracy.

## What the adapter remembers

[identifiers.py](../../studybench/experiments/publication/identifiers.py) looks only at final answers. A target must occur in both the development reference and cited excerpts, contain at least five characters and an underscore or lower-to-upper case transition, and be absent as a token from the question after folding case and dropping underscores. Count distinct names per question, average their recall over answers, then average questions. There are 1,199 question-name pairs on 162 questions. For a negative control calculate recall of each question's targets in **other answers by that system on the same topic and repository**.

| Closed book | Target recall | Same-topic control | Difference | Rubric credit |
|---|---:|---:|---:|---:|
| Base | 9.4 | 3.1 | 6.3 | 33.03 |
| Sheet | 33.2 | 13.8 | 19.4 | 36.05 |
| f2 | 47.1 | 19.8 | 27.3 | 25.02 |
| Recitation | 58.0 | 25.3 | 32.8 | 33.13 |
| Recipe | 63.3 | 26.1 | 37.2 | 37.52 |
| Long | 64.6 | 27.1 | 37.5 | 36.84 |
| Quoting after recitation | 68.6 | 28.1 | 40.5 | 36.83 |

After subtracting the same-topic control, long exceeds base by 31.18 [26.82, 35.41] points under topic resampling. Restrict to 279 names appearing in the target set of just one question across 100 eligible questions and the adjusted gap is 38.94 [33.61, 44.57]. With the plain index at five calls, target recall is 78.1 for long versus 77.8 for base. With the notebook it is 85.0 versus 85.7. The effect of training on this lexical diagnostic also shrinks once there is search.

The metric misses many kinds of names. It cannot tell whether an API was called correctly, includes some generic strings, and can reward prolific guessing. A correct answer can use different names from the reference. The [Commerce source](https://github.com/anthropics/commerce-agents/blob/fd4d59224ab96b43c6dc6888207c67b3bd5a24cf/commerce-common/commerce_common/grounding.py#L49) illustrates the gap. In development item `commerce_dev_288ffc3dc525`, long direct rollout 1 names all seven targets and claims the first product wins. The function compares the first match of each configured pattern and retains the longest. The [OpenBot selector](https://github.com/CopilotKit/OpenBot/blob/1a15d8fec70fdb57298922d101b5ae54726fdf63/server/src/plugins/selection.ts#L302) returns immediately at the latest user message even for empty text. An answer can name it correctly and predict a fallback.

**Hold one repetition out.** For questions with at least three target names, classify each long direct answer by mean recall in the other two repetitions. The ≥80% band includes 116 scored answers from 56 questions. On those held-aside answers mean credit is 44.19 versus 31.04 for base direct and 83.97 for long with the notebook at five calls on the same question mix. The <50% band scores 31.75, 34.77 and 73.26. This reduces selection on the scored answer. It does not equalize question difficulty across bands.

### Are the code quotations informative?

[The older check](../../studybench/experiments/staged/quote_fidelity.py) accepts a quoted line anywhere in a named file and includes common punctuation. [The stricter analysis](../../studybench/experiments/publication/quotation.py) requires a line of at least eight stripped characters containing a letter and occurring only once in the named file. The cited line number must fall in the block's declared range. Count a span if at least half its qualifying lines match. All 1,682 development spans have at least one qualifying line.

Relative to recitation, the two-stage quotation adapter gains +3.69 [1.76, 5.69] closed book, with +6.07 on Commerce but only +1.20 on OpenBot. It uses 3,350 weighted tokens versus 2,475. Under this adapter, 25.7% of spans pass the older test and 19.1% pass the stricter one. Among repeated attempts on **the same question**, a 25-percentage-point rise in stricter coverage is associated with +7.62 rubric points [4.60, 10.69]. A second calculation asks whether it is specifically the claim whose lines were quoted that improves. Remove each claim's average across attempts and each answer's weighted average across claims from both coverage and credit. The association per 25 points is +6.35 [4.30, 8.47] on a 0–100 claim scale. It is positive in both repositories. Better recall and better reasoning may share a cause. Neither slope predicts what more training will buy.

On Commerce, long then quoting gains +4.37 [1.54, 7.11] direct but costs 3,508 versus 2,442. Five calls move −1.39 [−4.01, +1.33]. E2 moves from 39.82 to 38.01, a difference of −1.81 [−7.04, +2.65]. Given the observed scores and five-call cost, its direct cost must fall below about 3,325 to exceed long's E2. At 3,000 it would reach 43.56 **if scores held**. This version also omitted opening-move rows in its last stage. Comparing the reverse order cannot isolate ordering from dose or replay differences. It has no OpenBot or twenty-call confirmation.

## What the search tool finds

[retrieval.py](../../studybench/experiments/publication/retrieval.py) replays the original BM25 index and page packing. Count an evidence span if at least half its line numbers are present in the body. Average over spans within a question, then questions. The first-page result agrees with actual tool output measured separately in saved trials. Later pages here use the same unchanged query. The model normally chooses its own follow-up queries and reads.

| First-page span coverage, % | Commerce | OpenBot |
|---|---:|---:|
| All raw windows | 10.1 | 10.4 |
| Raw non-test production code in existing study roots | 14.2 | 16.8 |
| Raw code in files with notes | 14.2 | 16.8 |
| Code plus notes | 28.1 | 36.8 |
| Code plus practice questions | 53.3 | 54.4 |
| Code plus notes and first round of questions | 52.7 | 50.5 |
| Code plus all notes and questions | 52.9 | 55.4 |
| Rotate bundles among keyed windows of each file, three draws | 15.4–24.1 | 28.2–31.0 |
| Shuffle texts separately within each type, three draws | 1.4–1.8 | 0.5–0.7 |

The raw-in-noted-files comparison requires study to pick the files, so use it as a control for selection. Rotating bundles preserves the file and the set of expanded windows. Single-window files cannot change. Shuffling can be destructive. Neither control is a predicted answer score. The results show that the alignment between words and passages matters. The evidence for a gain from later practice rounds specifically is weaker.

**Allocation.** In [allocation.py](../../studybench/experiments/publication/allocation.py), keep all notes. Spend equal quotas of the notebook tokenizer's practice terms before copying them onto windows. Average three shuffled orderings. At a 30% quota, taking whole study groups until full gives 40.2 / 42.3 coverage, random selection gives 45.3 / 49.2 and cycling through groups gives 48.6 / 49.0. At 10%, those are 32.3 / 31.5, 38.3 / 40.5 and 37.1 / 40.2. Breadth helps relative to heavy concentration. An elaborate scheduler has little support. This reuses already-generated text and cannot establish equivalent generation savings.

**Coverage stress test.** A question-averaged 96.4% / 100% of cited spans fall in files with notes. That masks a serious possible failure mode. Split file paths by a fixed SHA-256 hash into four parts. Rebuild the notebook four times, each time removing writing from one part while leaving the source searchable. For each span, score only the run in which its file lost all expansions. Each of the 849 / 833 spans thus contributes once. Different spans of a question may use different counterfactual indexes.

- Zero masked spans met the visibility threshold on the first page or within five static pages in either repository. Even their file paths were absent from the initial body and suggestions. This tests competition against the remaining expanded code. It does not predict performance on wholly unseen tasks, prohibit later grep, or establish why any particular exam failed.
- Inserting one raw window after three expanded windows recovers 6.6 / 4.8 first-page points in the stress test but reduces ordinary coverage to 46.6 / 48.8. It consumes valuable space.
- [A separate file ranking](../../studybench/experiments/publication/fallback.py) leaves the body and original suggestions unchanged, adding up to four additional paths in remaining footer space. The masked **file-name** hit rate rises from 0 to 52.85 / 53.64. More suggestions from the same expanded ranking recover 0. For ordinary queries, original → added raw paths → more expanded paths gives 86.58 → 88.83 → 90.93 on Commerce and 92.68 → 95.02 → 96.35 on OpenBot. The independent ranking looks useful specifically where study coverage fails. The full text budget and tokenizer cost still need measurement in a real agent.
- In actual long-plus-notebook five-call trials, 143 of 186 cited file instances absent from the first body but suggested in the footer appeared later, compared with 119 of 312 other missing instances. The files are not interchangeable. This makes following suggestions plausible without attributing a causal effect to them.

## Where the remaining credit goes

[claims.py](../../studybench/experiments/publication/claims.py) reconstructs numbered lines printed in grep, read and notebook results. A range in a request or footer does not count. Repeated lines count once. A line can be truncated, and appearing in the transcript need not mean the model understood it. The designated evidence can contain irrelevant lines or miss necessary context. The script checks that the final call did not elide tool output and recomputes credit from every development claim in this analysis.

With identical initial notebook pages across weights, 75.4% of claim weight has more cited spans visible in the notebook opening than the raw-code opening. Those claims account for 7.40 of the 7.64 added points for base and 6.64 of the 7.31 for long. This grouping uses the change in first-page visibility and later credit. It cannot establish causal mediation.

**Using identical initial evidence.** Section 8 of the [blog](https://jacobxli.com/blog/2026/machine-studying/) separates what an agent encounters from what it uses. Here the scripted notebook page is byte-identical across base and long, at both budgets, before the agents choose their own actions. Divide each question's claims according to whether every cited line number appeared on that first page. The following scores are percentages of the available rubric weight within each group.

| Opening result | Weight | Base at 5 | Long at 5 | Long minus base at 5 | Base at 20 | Long at 20 |
|---|---:|---:|---:|---:|---:|---:|
| Every cited line | 26.80% | 85.89 | 88.56 | +2.66 [0.31, 5.14] | 91.60 | 91.28 |
| Incomplete | 73.20% | 75.29 | 73.88 | −1.41 [−3.49, 0.67] | 87.50 | 86.24 |

The five-call difference between these two adapter effects is +4.07 [1.44, 6.77], or [1.40, 6.36] grouping by topic. It is +1.89 on Commerce and +6.54 on OpenBot. The outright +2.66 has a topic interval of [−0.03, 5.20]. The incomplete group is +1.19 on Commerce and −4.26 on OpenBot. At twenty the pooled interaction is +0.93 [−1.29, 3.11]. This exploratory pattern complicates the near-zero average adapter effect. It suggests testing the same reader on fixed evidence. Claim difficulty and the subsequent actions still vary.

| Long plus notebook | 5 calls | 20 calls |
|---|---:|---:|
| Mean span coverage, at least half of each span | 79.11% | 97.10% |
| Claim weight with every cited span ≥ half shown | 63.94% | 94.91% |
| Claim weight with every cited line number shown | 61.82% | 94.18% |
| Points lost in total | 22.19 | 12.41 |
| Points lost when every cited line number was shown | 8.99 | 10.84 |
| Of these, points lost on claims receiving half credit | 8.61 | 9.86 |
| Best whole answer selected with the judge's grades, out of three | 85.94 | 93.73 |
| Best credit independently selected per claim, out of three | 87.75 | 94.60 |

Neither oracle is deployable. At twenty calls, 6.69 of the 12.41 lost points come from claims that received full credit in at least one other draw. Another 4.46 are on claims always awarded half credit. Only 1.97 points were lost on claims never fully credited across all fifteen same-budget answers from long with or without the notebook, base with or without it, and the sheet. Extra samples and a perfect selector would cost more. The practical motivation is to learn from disagreements during study.

To limit selection on a particular five-call answer, group each claim using the **other two** five-call repetitions. Of the +9.78 points from increasing the budget, +6.72 arise on claims whose citations were incompletely shown in at least one of those two repetitions. The other +3.06 come from claims whose citations were consistently shown. At five calls both finding and using evidence remain plausible targets.

**Grading sensitivity.** Two development examples encountered while reading lost-credit explanations deserve review.

- Commerce `commerce_dev_69916ffc5a44`, claim c1, long plus notebook at twenty, rollout 1. The prompt asks to verify the previous budget. The answer checks the ordered items and the transition from its chosen 100 to 0. The judge withholds half credit because the rubric used an initial 40, which the prompt never specified.
- OpenBot `openbot_dev_811dd79a3b0d`, c5, same condition. The prompt asks whether response metadata is preserved. All three demonstrations used status 200. The judge gave ½, 1 and ½. A nondefault status like the reference's 201 is a stronger test. The requirement and its scoring deserve clarification.

Even giving both claims full credit on **all** their repetitions adds at most 0.108 to the pooled twenty-call mean. This bound applies to two examples and says little about prevalence. Keep all original grades. Audit a blind, stratified sample before publication, particularly surprising partial marks. If only fully correct claims earn points, the five-call gain from the writing is +10.49 [6.75, 14.41] for long and +11.66 [7.45, 15.84] for base. That sensitivity still does not check program execution.

## Which previous experiments should change the plan?

The [experiment archive](../../studybench/experiments/README.md), [inventory](../studying-inventory.md), [development ledger](../tried.md) and lab notebook are the sources for this historical synthesis. Pilot results below were not all recomputed. The 142 archived modules include helpers, diagnostics, very small or easy tasks, settings with different effort, and earlier harnesses. Counting them as 142 independent failed hypotheses would be misleading.

| Direction | Evidence and interpretation |
|---|---|
| More facts, repeated practice, symbolic drills | Dense notes depressed closed-book credit by 4.1 in a Commerce pilot. Reciting answer points and isolated names failed to give a clear gain. More of the same practice or epochs produced a plateau. Improving import recall alone left multiple causes of program failure. |
| Long teaching with the original model | Adding twenty-call teaching improved development accuracy at twenty by about 3 points over the recipe. The stage also used more training. The diagnostic handoff to an unstudied answerer indicated room for better reasoning but violates the system constraint. |
| Full verified answers or forward derivations | Forward derivations cost about 6.6 five-call points on Commerce. The verified-answer stage lost 9.8 at twenty. It joined partial reasoning to a completed answer, and final thinking became much shorter. Protect the unfinished portion of reasoning from that loss. The data cannot isolate every cause. |
| More aggressive navigation | Scripted second and third pages were inconclusive. Teaching a second move from a practice question's unseen evidence lost 3.9 on Commerce. A large prompt map displaced useful context. These results favor one inexpensive first result and independent follow-up reads. |
| Reinforcement learning | The short opening and whole-answer pilots and own-best selection did not establish accuracy gains. Some reduced cost 6–10%. Rewards confounded variation in search, answer quality and judge noise. This leaves the general RL question open. Test the model's ranking of grounded completions under the same evidence before another policy run. |
| Quote order | Quoting before long teaching raised direct credit on Commerce but lost 4.9 at five and 3.7 at twenty versus long. Reversing the order while changing replay restored much of five-call accuracy. Opening drills, data mix and order all vary. Avoid declaring one of them the cause. |

## What would be new?

The targeted literature check is current to 11 December 2026. It cannot establish absence of prior work.

- [Machine Studying](https://openreview.net/pdf?id=e7duOnFgL7) and the [authors' essay](https://jacobxli.com/blog/2026/machine-studying/) define the system-level objective. Their coding study used Qwen3.5-9B, 30 DSPy and 20 OpenClaw questions. Their weights-only attempts struggled and the cheatsheet improved expertise. The local project extends the coding setting and does not cover their literature task.
- [StudyLoop](https://samadsyed.com/blog/2026/studyloop/) already uses self-questioning and critique for a guide on DSPy, with uncertain aggregate gains. [Scaling Proactive Compute](https://arxiv.org/html/2612.00191v1) measures reusable study traces on StudyBench. Its Appendix F, Table 12 reports that dense retrieval beats the 16k study under its matched-context comparison. This strengthens the case for a serious retrieval baseline.
- [Document Expansion by Query Prediction](https://arxiv.org/abs/1904.08375) and [ExCS](https://pubmed.ncbi.nlm.nih.gov/39587104/) predate self-written retrieval terms for text and code. [Libra](https://arxiv.org/abs/2607.00016) improves repository catalogs with synthetic queries and navigation failures. [Retrieval-Oriented Code Representations](https://arxiv.org/abs/2607.11046) compares raw code and generated representations in localization. The notebook mechanism alone is a weak novelty claim.
- [RECITE](https://arxiv.org/abs/2210.01296) uses intermediate recitation for closed-book questions. [Cartridges](https://arxiv.org/abs/2506.06266) studies synthetic conversations for compact contextual representations. [SEAL](https://arxiv.org/abs/2506.10943) generates its own adaptation data. [Fine-Tuning or Retrieval?](https://arxiv.org/abs/2312.05934) and [RAFT](https://arxiv.org/abs/2403.10131) cover the interaction of parameter adaptation and access to evidence.
- [SWE-Spot](https://arxiv.org/abs/2601.21649) studies repository-specific experts. [SWE-QA-Pro](https://arxiv.org/abs/2603.16124) supplies a long-tail repository benchmark and synthetic training procedure. Include the distinctions in teacher privileges, task knowledge and cost in the paper.

The strongest next claim to test is that **a common first search removes most of a trained agent's apparent navigation advantage while well-aligned study writing adds accuracy even after that control**. The divergence between closed-book lexical recall and behavioral credit provides a second, testable mechanism.

## Publication hygiene and reproduction

1. **Account for prior access.** The early access log records baseline trials, source-path checks, routing and oracle analyses, evidence-overlap probes and subsets. Later entries cover updated controls, f2, recitation and the recipe, twenty calls, and the stopped attempt before grading. Include this retrospective access as well. Reconcile the history of root selection and document exam authorship, overlap with public StudyBench, pinned revisions, and possible pretraining familiarity. Avoid a pristine one-look or guaranteed unseen-repository claim.
2. **Use actual sampler identities.** Some earlier OpenBot wrapper runs silently used base weights. The correction and the corrected tables supersede them. The initial [exam summarizer](../../studybench/experiments/staged/exam_table.py) takes an intersection of available IDs, so a missing trial can silently shrink the grid. The review requires complete paired cells. Report failures explicitly. Keep immutable generation, grade and index manifests for a new run.
3. **Reproduce locally.** Analysis source is in [this folder](../../studybench/experiments/publication/). The checked-out code was at `c116b96` before this review. Python 3.13, NumPy 2.5.5 and the repository's existing environment were used. The offline tests use synthetic examples. The complete reconstruction also needs the ignored local trial and grade archive, the two clean pinned development checkouts, development JSONL and study writing. It prints aggregates only. The individual analysis modules also run separately. To reproduce the computation in this workspace, run the following commands from the root.

```sh
.venv/bin/python -m unittest studybench.experiments.publication.test_offline
.venv/bin/python -m studybench.experiments.publication > /tmp/study-review-recomputed.json
```

The [results file](results.json) contains aggregate data rounded to six decimals, input hashes, the full grid of sensitivity values used in the comparison, the bootstrap seed, and diagnostic details. For intervals the order is estimate, low, high. In `expertise`, `open` uses the available open points, so on two-budget arms it includes five calls only. A notebook arm's direct entry is the same checkpoint without tools. In `observed` that carried point is intentionally absent. Development labels `base_code` and `long_code` denote plain search. `quote` denotes a trained quoting adapter. Distinguish the two uses of “code” in the run names. Transcript-based findings need an anonymized release or independent verification before outsiders can reproduce them. No raw answers or reasoning are in this package.
