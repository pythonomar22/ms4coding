# Independent replication of the first-search experiment

## Protocol and decision frozen before sampling

Repeat the batch-query intervention from the opening-search pilot on a distinct grouped-training cohort. Run one confirmatory analysis on these new questions alone. Each repository receives equal weight. The pilot estimate is historical context. The experiment measures the reproducibility of a study-time preference for one opening search over another. Checkpoint expertise against no study and the original cheatsheet remains a separate endpoint.

Select questions before sampling from the pinned practice contracts. Exclude all 40 questions per repository from the worked-example pool and all 20 from the opening pilot. Reject any question whose normalized prompt matches a prior or selected question, or for which any annotated definition shares an ID or intersects an annotated line interval in the same file with either prior cohort or an already selected question. The ordinary grouped split also reserves the challenge source spans and historical watch tasks. All disjointness claims refer to annotated source. Model pretraining and incidental lines that appear during tool use are outside that check.

Sample ordinary product features. Prefer the pilot feature list. Extend to commerce streaming, turn handling and common data types, and OpenBot channel events, planning, coworker profiles, scheduling, telemetry and configuration. The module and function rules are in the committed selector. Within each file-count stratum, prefer the original feature list, then order by the preregistered task hash. Take up to 12 multi-file questions, then single-file questions up to a total of 40 per repository, then fill remaining places with any eligible multi-file questions. Keep the resulting population when these constraints yield fewer than 40. No replacements after proposals or calibration. There are 40 commerce questions (2 multi-file, 28 in the original feature list) and 29 OpenBot questions (4 multi-file, all in adjacent feature families). This tests generalization to new implementations and, particularly on OpenBot, different product features.

Use the unchanged base Inkling 2 Mini free endpoint, ordinary k5 prompt, server renderer, temperature 1, 65,536-token window and four independently seeded proposal calls per question (4,096-token maximum each). Use the pilot's exact batch-query selector, keeping one distinct normalized grep or glob from each of two different proposals and selecting the unordered pair by the same task-specific hash. Spend one call on the assigned search, omit proposal reasoning, and give both arms the ordinary remaining four tool calls. Keep errors, empty observations, empty answers and cutoffs. Use four new task-specific continuation seeds paired across actions, 40,000 tokens per call. Charge every proposal and all continuation tokens at input/6 plus output. The free runs submit all ready API calls concurrently. Local mutation grading is bounded.

Average strict credit on continuation draws zero and one to choose an action per question, then compare with its alternative on fresh draws two and three. Discovery ties receive zero advantage and equal expected costs. Strict credit requires hidden-case credit, a calibrated changed behavior tracked by the program, and a clean rule check. Keep every calibrated pair in the primary average. Report raw credit and the secondary source-reach measures separately. Bootstrap whole questions within repository and file-count stratum using the pilot's fixed analysis. Advance to a **training design** only if each repository has at least 12 calibrated pairs, at least 6 discovery differences, positive confirmed strict advantage and mean selected cost at most 110% of the alternative, and the equal-repository pooled 95% lower bound exceeds zero. A failed gate ends this replication. A successful gate motivates a training pilot with a held-out direct/k5 test against both baselines. Paid k20 and the private exam remain reserved.

## Reproduction

```sh
.venv/bin/python -m studybench.experiments.opening_query --replication
.venv/bin/python -m studybench.experiments.opening_stats --replication
```

## Completed replication

All 276 proposals returned. Forty commerce and 28 OpenBot questions supplied distinct queries. All 68 had calibrated mutation witnesses. The resulting 544 continuations finished with 30 empty answers and nine cutoffs, all retained. Neither local grading nor mutation replay reported a timeout or replay discrepancy. The saved transcripts reproduced the assigned query, answer digest, consumed tool calls, source-visibility indicators and token costs for every row. An independent calculation using integer hidden-case counts and token totals reproduced the decision statistics.

| Repository | Discovery differences | Repeat / tie / reverse | Confirmed strict credit, selected / alternative | Verified advantage in points (95% interval) | Mean continuation cost, selected / alternative |
|---|---:|---:|---:|---:|---:|
| Commerce | 18/40 | 7 / 6 / 5 | 45.9% / 40.9% | +5.0 [−6.3, +16.3] | 14,005 / 14,106 |
| OpenBot | 11/28 | 4 / 2 / 5 | 56.3% / 56.5% | −0.2 [−13.8, +13.8] | 15,257 / 15,721 |

The equally weighted verified advantage was **+2.4 points** (95% interval −6.4 to +11.3). Raw hidden-case advantage under strict selection was +5.0 points (−0.8 to +11.5). Mean cost changed by −283 weighted tokens (−1,290 to +683). The study consumed 7,864,351 weighted tokens, including proposal calls. The pilot estimate was +9.4 points. Commerce repeated its +5.0 point estimate, while the OpenBot gain fell from +13.8 points to approximately zero in different feature families. Only six paired questions were multi-file.

**Decision.** Close this query-preference recipe. OpenBot missed the direction criterion, and the lower bound of the pooled interval was below zero. Eleven of 29 discovery preferences repeated, eight tied and ten reversed. The experiment supplies insufficient evidence for training a query policy. No new checkpoint or paid evaluation arose from this intervention. Replication decision (`runs/train/opening-query-replication-v1/analysis/summary.json`)
