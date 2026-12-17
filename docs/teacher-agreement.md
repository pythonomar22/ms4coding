# Teacher agreement and value of a read

## Decision recorded before sampling

Use the unchanged Inkling 2 Mini free base sampler at temperature 1, k5, the server render order, a 40,000-token per-call ceiling and 65,536-token window. Select 6 single-file and 6 multi-file tasks per repository by hash from the grouped training split, excluding the previous matched pilots' training questions. Sample from ordinary application features, and select at most one question per primary definition within each stratum. Four draws per question form the primary sample. The first two tasks per stratum receive another four draws for replication. Freeze IDs, sample indices and seeds. Keep watch, grouped challenge and exam questions outside the experiment.

For each trajectory compute the privileged teacher minus frozen base log likelihood on the student's actual sampled tokens. The sampling policy is the reference. Replay one prespecified trajectory per repository to measure scorer–sampler agreement. Measure the sum and the per-token mean separately for tool-search turns, final reasoning and the written answer (including its delimiters). Missing segments have no per-token score. Keep empty and capped trajectories in the primary results. Report sensitivity for completed nonempty trajectories. Report original hidden-case success and strict credit on calibrated tasks (original credit for unflagged mutation-tracking answers, zero for other answers). This strict lower bound does not resolve inconclusive implementations.

Primary rank statistic is within-task concordance among pairs with unequal outcomes, averaged equally across informative tasks. Use a task bootstrap stratified by repository and file stratum, retaining complete groups. Compare length-only in both directions and restrict to pairs within a 1.25 length ratio in a segment as a check against length confounding. Report informative denominators. This diagnostic evaluates sampled tokens. The paper trains against the top 16 student tokens and uses an RL-trained teacher. [Verifiable On-Policy Distillation, §5.1](https://arxiv.org/html/2611.30325v1#S5.SS1)

Proceed to a matched pilot of verifier-conditioned versus ordinary and fixed extrapolation only if a segment’s cumulative score clears three requirements. For either search or the written answer, primary raw and strict concordance must exceed 0.5 on each repository, the pooled raw paired advantage over the better length-only direction has a 95% lower bound above zero, and the independent four-draw replication also favors the teacher on both repositories. Per-token improvements alone motivate a separate hypothesis. Sparse or inconsistent measurements take the search branch.

For the search branch, reuse the recorded student search, before examining outcomes, to compare two plausible next reads from the same prefix. Use up to six eligible tasks per repository, alternating file strata by manifest order. Use the earliest single grep/glob with two visible source locations, within the first three tool calls, searching the frozen draw indices in order if needed. Select two distinct visible locations in result order without task annotations or verifier information. Both reads show up to 40 lines, consume one call and leave identical remaining budgets. Use paired continuation seeds independent of the original draws. Choose the read with greater strict credit on the first seed, then evaluate chosen minus alternative on a second independent seed. On first-seed ties, assign zero selection advantage. Also report raw selection analog, cost of the selected continuation, coverage and ties. This tests whether action preferences reproduce across continuations. It cannot itself supply a deployable action selector. No k20 run or paid inference in this pilot.

## Search-protocol amendment before branch outcomes

A blind inspection of lookup strings and paths during agreement sampling showed that broad extension globs repeatedly offered the first two files alphabetically regardless of the question. Before running any fork or inspecting aggregate agreement, replace the first-two rule with a student nomination. Skip searches with only generic path or extension words. Present up to 48 distinct visible nonoverlapping windows from the first qualifying lookup to the same unprivileged Inkling model. Ask it to rank two useful reads or decline. Use one proposal per eligible question, effort 0.2 and a 2,048-token ceiling, with a frozen seed. Skip declines and invalid responses and report coverage. Choose the first six valid pairs per repository in the original interleaved order. Run the same paired continuations as planned, with ordinary effort 0.9 and the proposal outside their transcript. Record proposal cost separately, common to both arms. After the choices are frozen, check whether the actual read shows any additional annotated definition. The agreement rule and fork outcomes retain their original definitions.

## Agreement results

All 128 k5 episodes finished. Each of the 24 questions had a reproducible mutation witness. There were eight empty answers, zero generation cutoffs and zero teacher prompts that needed shortening. Replaying the two prespecified base trajectories reproduced all 8,357 sampled log probabilities exactly. Student generation totaled 1,486,242 tokens.

The primary four draws supplied 77 raw-score-discordant pairs across 20 questions and 48 strict-score-discordant pairs across 14. The percentages below are within-question rankings averaged across informative questions. The length baseline uses the better of always favoring longer and always favoring shorter for that segment and outcome. Intervals are clustered by question, conditional on informative questions in the sampled feature strata.

| Segment | Outcome | Teacher | Length alone | Teacher advantage, percentage points (95% interval) |
|---|---|---:|---:|---:|
| Search turns | Hidden cases | 56.5% | 57.8% | −1.3 [−19.2, +15.2] |
| Written answer | Hidden cases | 51.3% | 60.6% | −9.3 [−22.9, +1.4] |
| Search turns | Strict | 63.7% | 59.3% | +4.4 [−19.6, +21.5] |
| Written answer | Strict | 70.6% | 81.1% | −10.5 [−19.6, −1.3] |
| Full trajectory | Strict | 80.1% | 71.0% | +9.2 [−0.4, +20.2] |

The strict full-trajectory result warrants preserving as an exploratory signal. On the independent repeat, all four OpenBot questions had constant raw scores within question. On the three informative commerce questions, cumulative search and written-answer agreement were 36.7% and 35.6%. The training gate failed on both segments. These data measure the behavior of a source-conditioned copy of the base model on repository tasks. The published VOPD experiments used a trained teacher on mathematics.

The sampled pool also measures the supply of verified examples at study time. Using the first four draws only, average strict credit on commerce was 26.3% and the retrospective best available averaged 55.2%. On OpenBot these were 43.2% and 66.7%. Six of twelve commerce and eight of twelve OpenBot questions had a fully correct, unflagged answer that tracked the changed reference. This is availability for building training examples. It gives no held-out estimate of what learning from those examples would achieve.

Reproduce the agreement analysis from the two committed score files with `.venv/bin/python -m studybench.experiments.agreement_stats`. The sampler entry point is `.venv/bin/python -m studybench.experiments.agreement`. The conditional search experiment uses `.venv/bin/python -m studybench.experiments.read_fork` and reads the local token traces.

## Paired-read results

Inkling returned two usable reads on seven of twelve questions in each repository. Six questions per repository entered the comparison, with two reads and two independent continuation seeds per question. All 48 continuations finished with nonempty answers and no cutoffs. A first-seed tie receives zero selection advantage. The following differences compare the first-seed winner against its alternative on the second seed.

| Repository | First-seed strict ties | Strict winners that won again | Mean strict difference | Mean raw difference, separately selected |
|---|---:|---:|---:|---:|
| Commerce | 3/6 | 0/3 | 0 points | +6.3 points |
| OpenBot | 6/6 | No first-seed winners | 0 points | +10.4 points |

All three commerce strict winners tied their alternative on the second seed. The positive raw differences came from one question per repository. The strict resampling interval degenerates to zero because every observed cross-seed difference under the selection rule was zero. This design with six questions per repository and one continuation per read per seed leaves considerable uncertainty about the true effects of individual reads. The mean cost difference of the strictly selected versus alternative continuation was +819 weighted tokens on commerce. All six OpenBot selection ties give zero difference by construction. Nominating reads cost 102,516 input and 3,554 output tokens across both repositories, charged separately as a study diagnostic.

After freezing both reads, we inspected the entire candidate menu of each selected question. On six of twelve questions even the full menu contained zero previously unseen lines from the annotated definitions. On five of the remaining six, the student's two nominations included a window that exposed fresh annotated lines. Other lines can also be useful. This describes one early lookup on each of twelve eligible questions. The individual windows, outcomes, costs, and coverage counts are archived for both repositories.

## Research decision

Prioritize a small study of verified worked examples. On training questions, collect Inkling's own attempts, retain solutions that pass the hidden cases and follow the independently mutated behavior, and choose a concise example among passing solutions. Compare learning from those answers against learning from unfiltered answers on the same training questions with matched example counts, update tokens and sampling spend. Keep the search policy ordinary at inference. Evaluate against no study and the original cheatsheet on the grouped direct/k5 challenge in both repositories. Require higher direct/k5 expertise than both baselines on each development repository and replicate the result with another training seed before paying for k20. Freeze the recipe before the transfer evaluation. Evaluate query generation separately if search remains the bottleneck.
