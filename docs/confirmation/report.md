# Training helps most when search is limited

[Plan](protocol.md) · [Construction](methods.md) · [Manuscript](manuscript.md) · [Measurements](measurements.csv) · [Bootstrap results](results.json) · [Code](../../studybench/experiments/confirm/)

## What carried over

**The old 77.81 did not replicate.** The same adapter with the same studied notebook averaged **60.27** on 100 new questions. That score is below the prespecified retention threshold of 72.81. The new panel has longer references, more evidence spans and more graded claims. We cannot attribute the full decline to selection on the old panel.

**Training alone has a clear five-call gain over no study.** With ordinary repository tools, the two-stage adapter gained 13.56 points (paired 95% interval 10.05 to 16.95). The gain over the cheatsheet was 2.71 (−0.86 to 6.31). It lost to the cheatsheet on Commerce and won on OpenBot. Direct answers were substantially cheaper with study. At twenty calls, the adapter scored lower than both baselines. The study method does not establish an accuracy win at every budget.

Each cell gives mean weighted rubric points out of 100 and mean weighted tokens per answer. Direct means no tool calls. Each question has three trials in each cell. The same adapter answers at all budgets.

| System with ordinary tools | Direct | Five calls | Twenty calls | E2 | E3 |
|---|---:|---:|---:|---:|---:|
| No study | 27.44 @ 27,485 | 37.94 @ 19,676 | 74.92 @ 81,151 | 5.79 | 7.16 |
| 50-call cheatsheet | 30.28 @ 43,590 | 48.79 @ 32,835 | 77.04 @ 99,987 | 4.46 | 5.31 |
| Recitation and distillation | 25.10 @ 3,291 | 51.50 @ 21,957 | 71.43 @ 73,043 | 26.81 | 27.62 |

At direct the adapter trailed no study by 2.33 (−4.60 to −0.09) and the cheatsheet by 5.18 (−7.67 to −2.65). At twenty calls the corresponding differences were −3.48 (−6.03 to −0.91) and −5.61 (−8.07 to −3.14). Neither lower endpoint clears the three-point noninferiority margin. At five calls, the trained model used about 12% more weighted tokens than no study, and about a third fewer than the cheatsheet.

## How much of the expertise gain survives cheap answers?

Apply the same extra direct choices to each system. Each point is a complete operating policy with its own mean cost and credit. The score integrates the best available mean credit across budgets. No individual answers are selected by grade. The 3,000 anchor heavily rewards an inexpensive point.

| Direct choices, with the same two tool points | Base | Cheatsheet | Trained | Trained minus base, paired 95% |
|---|---:|---:|---:|---:|
| Original direct only, E3 | 7.16 | 5.31 | 27.62 | +20.46 [17.99, 22.85] |
| Also brief, hard cap and visible start | 22.77 | 18.48 | 29.65 | +6.88 [5.49, 8.83] |
| Also labeled guesses | 25.85 | 22.24 | 29.65 | +3.80 [2.44, 5.80] |
| No direct points | 7.16 | 5.31 | 8.29 | +1.14 [0.57, 1.71] |

The base model already has a cheaper, better five-call point than its usual direct answer. Charging a hard cap to hidden reasoning can yield no visible answer. Starting directly in the answer channel and explicitly allowing labeled predictions gives the base model another way to spend less. These changes close about 81% of the original E3 gap. A residual advantage remains on this panel. The last two rows are sensitivities. The expanded choices do not redefine the original E3 metric.

### How much of E3 comes from cost?

In a supplementary [calculation](decomposition.json), replace each base policy's mean cost by the trained policy's mean cost at the same budget, then replace scores. Repeat the calculation changing scores first. Average the two cost increments and the two score increments to split the expertise difference exactly before rounding. Rebuild the frontier after each change, within each repository and bootstrap sample.

| Comparison with no study | Expertise gain | Cost component | Score component |
|---|---:|---:|---:|
| Default E3 | 20.46 | 19.94 [17.35, 22.39] | 0.53 [−0.56, 1.55] |
| Expanded, including guesses | 3.80 | 2.41 [1.77, 3.32] | 1.39 [−0.08, 3.29] |
| Tool budgets alone | 1.14 | −0.29 [−0.85, 0.28] | 1.42 [1.01, 1.84] |

For the first row the four expertise values are 7.16 for base, 28.04 with only costs changed, 8.63 with only scores changed and 27.62 for the trained agent. The allocation against the cheatsheet gives 24.18 to cost and −1.86 to scores. The mixed combinations exist only in the calculation. They do not imply the feasibility of changing an agent's cost while holding its score fixed.

## What changes when the tools match?

We crossed model weights with three search conditions. The first line above uses ordinary grep, glob and file reading. Both indexes supply an automatic first search charged as one tool call. The model sees the same first result as its counterpart with the same index. Subsequent calls can differ. The notebook adds words from self-written notes and practice questions to the source index. **The base model using those words has benefited from study.** It is a control for the contribution of training given the same external asset.

| Search access at five calls | Base | Trained | Training effect, paired 95% |
|---|---:|---:|---:|
| Ordinary tools | 37.94 | 51.50 | +13.56 [10.05, 16.95] |
| Same automatic raw index | 50.07 | 50.13 | +0.06 [−2.65, 2.75] |
| Same automatic studied index | 63.48 | 60.27 | −3.21 [−5.87, −0.75] |

The prespecified primary comparison kept the trained model fixed and changed the index. It gained **10.14** points (6.85 to 13.50) with the studied index, with gains in both repositories. That exceeds the three-point decision threshold. The base model gained **13.41** points with the same change. Reporting just the trained notebook system against unaided base would combine two interventions and hide the stronger result with base weights. The paper's emphasis on matched training comparisons follows seeing these development results.

This pattern is consistent with overlap between what the model learns and what search assistance supplies. It does not prove that the model only learned to search. The index changes the first action, the observation and the subsequent policy, and training was conducted with ordinary tools. There was no notebook training.

The change in the training effect when we provide raw search is −13.50 points (−17.58 to −9.33). With the studied index it is −16.77 (−21.29 to −12.23). For the trained model, replacing ordinary tools with studied indexing adds only 0.11 to E3 (−0.25 to 0.49). The notebook requires extra study material for a benefit that the base weights can use directly.

At twenty calls, base and trained score 77.92 and 73.35 with raw indexing, then 79.17 and 74.71 with studied indexing. The training effects are −4.57 (−6.43 to −2.65) and −4.46 (−6.72 to −2.27). The trained notebook system is 0.20 below no study (−2.62 to 2.32) and 2.33 below the sheet (−4.96 to 0.43). Only the first clears the planned three-point margin. Changing the index with trained weights adds 1.36 (−0.96 to 3.64) at this budget.

## Can we tell what the model learned?

With ordinary tools, the base and trained models put 15.6% and 45.7% of the cited spans on screen by five calls. We count a span if the output shows at least half its line numbers. The gain of 30.07 percentage points (25.23 to 35.06) shrinks to 0.95 at twenty (−2.38 to 4.41). At five calls it is 2.20 (−1.36 to 5.80) with the shared raw index. We measure displayed evidence, which the reader may not understand or even use. The training gain in answer credit declines as the gain in evidence coverage declines.

Direct answers reproduce 45.7% of the distinctive reference identifiers with trained weights, 8.1% with base weights and 24.4% with the sheet. Each target also appears in the cited code and is absent from the question. Direct credit goes in the opposite direction. Names alone are a weak test of knowing what the code does.

### Execution is a separate outcome

Every row has 300 answers. The grader uses the rubric even if the program fails. We separately select the last marked code block, or the last fenced block if none is marked. A program needs a recognized repository import and must pass the study environment's static rules to reach the runtime. Success requires termination with output and no reported assertion failure. Eligible answers differ across systems.

| Ordinary tools | 100 rubric points | Eligible to execute | Passed checks | Mean credit with zero for every failure |
|---|---:|---:|---:|---:|
| Base direct | 0 | 0 | 0 | 0.00 |
| Trained direct | 0 | 247 | 8 | 0.84 |
| Base five | 1 | 30 | 11 | 1.75 |
| Sheet five | 1 | 41 | 22 | 4.86 |
| Trained five | 0 | 144 | 59 | 11.37 |
| Base twenty | 22 | 44 | 20 | 5.47 |
| Sheet twenty | 32 | 45 | 22 | 6.02 |
| Trained twenty | 15 | 141 | 57 | 14.46 |

At five calls the trained model passed 16.00 percentage points more often than base (11.00 to 21.33). At twenty calls the difference was 12.33 (7.00 to 18.00). But among answers reaching the runtime, 57/141 (40.4%) trained programs passed at twenty compared with 20/44 (45.5%) base programs. At five calls the corresponding shares were 59/144 (41.0%) and 11/30 (36.7%). This is consistent with training helping the model follow local packaging and API conventions. The subsets are selected by the model's outputs and these conditional rates have no causal interpretation.

Across 5,100 checks, 975 Commerce answers were initially rejected for editing an import path, a convention the study environment forbids. OpenBot requires imports from the repository root. The import check could reject valid alternative layouts, and a program could run without proving the requested behavior. This diagnostic cannot estimate the fraction of generally correct programs. Neither it nor full credit should be inferred from the rubric mean.

## How robust is the five-call result?

- The paired training gain with ordinary tools is +9.53 on Commerce and +17.59 on OpenBot. The whole-topic interval for the mean is 9.71 to 17.35.
- On 64 questions with at most 60% evidence overlap the same gain is +12.76 (8.70 to 16.84). On the 46 where a stronger repository-blind forecast scored at most 40 it is +15.79 (10.56 to 21.04).
- For the registered comparison of indexes those two subset gains are +10.25 (6.46 to 14.22) and +11.65 (6.57 to 17.17). The overall topic interval is 6.63 to 13.59. Regrading rollout zero on both indexes moved the difference from +12.38 to +12.74, with a mean absolute grade change of 3.24.
- Independently resampling 162 old and 100 fresh questions gives a score change of −17.55 (−21.84 to −13.37) for the original candidate. All confidence intervals condition on these repositories, training runs and judge. The panel was written by Astra and independently reviewed by Terra. There has been no human review.

The replication used 8,700 answers and 200 repeated grades. The lab record includes the Tinker ledger. The separate final-turn diagnostic is exploratory and has no role in selecting the method.

## What if every five-call answer has the same ceiling?

This extra check follows inspection of the main results. We kept every model's five-call trajectory and changed only the final generation. We charged all prior turns plus the new final prompt, told the agent how many completion tokens remained and enforced the same ceiling of 20,000 weighted tokens per trial. The six arms have complete histories that fit the ceiling. We omitted the cheatsheet, which has no corresponding trained arm and has a history already over the limit. Both variants retain truncated answers. Neither changes E3 or selection.

| Search | Base, standard start | Trained, standard start | Base, visible start | Trained, visible start |
|---|---:|---:|---:|---:|
| Ordinary | 25.96 @ 16,459 | 30.84 @ 16,622 | 32.87 @ 10,005 | 49.37 @ 13,217 |
| Raw index | 26.34 @ 17,117 | 31.55 @ 15,930 | 43.92 @ 10,301 | 47.07 @ 13,592 |
| Studied index | 28.84 @ 18,499 | 31.29 @ 17,520 | 54.98 @ 11,929 | 60.20 @ 15,482 |

With the usual reasoning channel, 927 of 1,800 generations reached the completion cap and 709 returned no visible text. The ordinary training effect was +4.89 [0.53, 9.18], comprising −6.55 on Commerce and +16.32 on OpenBot. The trained model's gain from studied versus raw indexing was −0.26 [−4.42, 3.83]. This failure mode motivated a second comparison using the same two visible-answer format tokens as in the short-answer diagnostic.

Starting immediately in the answer channel yielded zero empty responses, although 443 of 1,800 responses reached the cap. The training effects were +16.51 [12.86, 20.17] with ordinary tools, +3.15 [0.11, 6.17] with raw search and +5.21 [2.51, 7.85] with studied indexing. Changing the index gained 13.12 [9.75, 16.52] on trained weights. At a shared ceiling the trained model can still spend more. Different final-answer policies can even reverse the sign of the training comparison with a studied index. The most durable observation is that automatic search substantially narrows the training gain when answers are delivered reliably.

[Standard start, measurements](allowance.csv) · [Results](allowance.json) · [Visible start, measurements](allowance-visible.csv) · [Results](allowance-visible.json)

## Study cost sensitivity

For the [resource comparison](manuscript.md#the-cost-of-preparing-a-repository), the paid list-price sensitivity charges $0.15 per million prompt tokens, $0.50 for generation and $0.75 for training. For repository `n` take `logged_list_usd` from [study usage](study-usage.json) and divide by the base model's mean inference dollars less the adapter's, using `prompt` and `output` from the [per-repository results](results.json). Show no savings when the denominator is nonpositive. Round only the final quotient. This is an illustrative counterfactual under [published rates](https://tinker-docs.thinkingmachines.ai/tinker/models/models_and_pricing/). The logged study components do not include all study activity. The actual replication used free direct and five-call endpoints.


## Accuracy with the same average inference budget

The [estimated mixtures](manuscript.md#accuracy-at-a-shared-average-budget) give each method the same four extra direct policies and the three original budgets. At an average allowance of 20,000 weighted tokens the trained model reaches 48.11 points, compared with 37.98 for no study and 35.87 for the sheet. The gain over base is 10.13 [7.14, 13.18] with questions resampled and [6.90, 13.29] with whole topics. OpenBot accounts for most of the difference. The gain at 80,000 is −2.34 [−4.86, 0.18]. These are retrospective interpolations at a shared *mean* cost. The [calculation](decomposition.json) fits mixtures to measured points separately for each repository without conditioning on individual questions. It allows some requests to cost more and others less. The per-answer ceiling experiment above limits every request separately.
