# Does the first search query change the outcome?

## Protocol frozen before sampling

Use the unchanged free Inkling 2 Mini on 20 grouped-training questions per repository. Exclude the 40 questions per repository in the earlier worked-example study. Sample routine application features using the same feature paths, omitting the plugin catalogue and computer-target definitions. Take up to six multi-file questions, then fill with single-file questions. Within each stratum prefer primary definitions absent from the earlier pool, break ties by a seeded hash, and use each primary definition once per repository. The unit of replication is a question. The population is these two repositories' practice questions with two distinct proposed searches. Report coverage against all 40 questions.

For each question, draw four independent first turns under the ordinary k5 prompt and tools, temperature 1, ordinary effort, 4,096-token per-proposal ceiling. Freeze the first two distinct single, schema-valid grep or glob calls in draw-index order, without reading search results or grades. Normalize argument ordering and omitted defaults when checking duplicates. Keep zero-result searches, error outputs and different queries with identical observations. Skip questions with fewer than two usable actions. No replacements. The proposal and every continuation use task-specific, independently derived seeds. Both arms receive the same ordinary opening and a single tool invocation and clipped observation, with the proposer's private reasoning omitted. The supplied query spends one call, leaving four. Continue with the ordinary server renderer, 65,536-token window and 40,000-token ceiling per call. The same four continuation seeds are paired across actions. All choices are made by Inkling. Only the outcome audit can use annotated source or mutation information.

Use seeds 0 and 1 to select the action with higher mean strict credit, then estimate its advantage over the other action using the average of seeds 2 and 3. Ties in discovery receive zero selection advantage and equal expected costs on confirmation. Strict credit is the fraction of hidden cases passed when the solution tracks calibrated changed behavior and clears the rule checks, otherwise zero. Questions without a calibrated witness contribute to raw results and coverage only. Report raw credit under strict selection and under its own discovery selection, evidence reached, empty and truncated rates, weighted cost, and per-question scores. Count all four proposal calls per question, including unused and ineligible proposals, in study spend. Report the shared proposal overhead separately from continuation cost. The continuation budget charges the supplied observation every time it is passed back into the model. Cost is input tokens divided by six plus output tokens.

Estimate uncertainty by bootstrapping questions within each repository and file-count stratum, preserving all actions and seeds within a question. The primary pooled estimate gives the two repositories equal weight. Advance the signal to a training design only if each repository has at least 12 calibrated pairs, at least six discovery differences, positive confirmed strict advantage, and mean selected continuation cost within 10% above the alternative. Also require the lower bound of the pooled 95% interval on strict advantage to exceed zero. Report discoveries that repeat, tie or reverse. These decisions use training data. Study cost, direct/k5 checkpoint expertise, and paid k20 transfer remain separate measurements.

## Separate test using searches from multi-call proposals

The original proposal stage supplied two eligible standalone searches on 1/20 commerce and 8/20 OpenBot questions. The comparison could no longer meet its 12-question coverage criterion. Its complete outcome grid will still be reported. Before inspecting any continuation grades, we registered a second intervention on the same 40 questions. Earlier archived first turns show that the model often emits a glob and a grep together before it sees either result.

Use four new proposal seeds with exactly the same ordinary prompt. Keep every schema-valid grep and glob inside each model turn, including batches. Form distinct action pairs across two different proposal draws. Deduplicate unordered pairs by normalized query and choose the pair with the smallest frozen task-specific hash, preserving both source draw indices and their positions. Keep empty/error observations and coincident results. Execute only the assigned search in each branch. This asks what happens when an individual search from the proposed batch is used on its own. Use four fresh continuation seeds, and apply the same frozen decision criteria separately. Report overlap in questions between experiments. The follow-up uses the same questions and is a response to low coverage. It supplies no independent replication across question populations.

## Reproduction

From the repository root, use the following commands with the pinned practice checkouts and free Tinker account. The two sampling commands may run concurrently. Each resumes from its own proposal, pair, trace and score files. The analysis commands use the archived ledgers and require no inference calls.

```sh
.venv/bin/python -m studybench.experiments.opening_query
.venv/bin/python -m studybench.experiments.opening_query --batch
.venv/bin/python -m studybench.experiments.opening_stats
.venv/bin/python -m studybench.experiments.opening_stats --batch
```

As an exploratory check on what the intervention changed, count pairs for which exactly one opening observation displayed any annotated source line. Within those questions compare that arm with the other across all four continuations, using eventual source visibility, raw and strict credit, and cost. Group membership uses the fixed first observation. This is a conditional comparison, and source annotations would be unavailable to an ordinary agent at deployment. It has no role in the primary decision.

## Standalone-search result

The original design obtained one eligible commerce question and eight OpenBot questions. All 72 continuations finished. The two commerce queries tied on discovery. Of the five OpenBot discovery preferences, one repeated, three tied, and one reversed on confirmation. Across all eight OpenBot questions, the selected action's confirmed strict advantage was −3.1 percentage points (question-bootstrap 95% interval −15.6 to +6.3). The commerce tie contributes zero by design. With a single commerce question, its observed zero provides little information about the population. Both repositories missed the frozen coverage criterion.

## Queries drawn from batches

All 40 questions supplied a valid pair, including the nine questions that had qualified for the standalone design. In 93 of the 160 new proposals, the model requested two tools in its opening turn. All 40 questions had a calibrated mutation witness. Distinct queries produced different first observations on every pair. The 320 continuations yielded 20 empty answers and three generation cutoffs, all retained. Across the two experiments, all 392 assigned continuations completed. We checked every saved trace against its assigned query, opening history, tool budget, answer digest and token cost.

The table compares the discovery-selected query against the other candidate on two fresh confirmation draws. Discovery ties contribute zero advantage.

| Repository | Questions | Discovery preferences | Repeat / tie / reverse on confirmation | Verified advantage, percentage points (95% interval) | Mean selected / alternative cost | Cost change |
|---|---:|---:|---:|---:|---:|---:|
| Commerce | 20 | 11 | 4 / 3 / 4 | +5.0 [−12.5, +22.5] | 15,292 / 17,508 | −12.7% |
| OpenBot | 20 | 12 | 5 / 5 / 2 | +13.8 [−1.3, +30.0] | 12,405 / 11,682 | +6.2% |

With equal repository weights, the verified advantage was **+9.4 points** (95% interval −1.9 to +21.9). Under the same selection rule the raw hidden-case advantage was +7.5 points (−1.7 to +17.2) and the mean continuation cost difference was −747 weighted tokens (−2,704 to +1,169). Both repositories passed the local coverage, direction and cost criteria. The pooled lower bound missed the preregistered threshold. Relative to picking one of the two proposals uniformly at random, the verified advantage is half the selected-versus-alternative contrast, or +4.7 points. An ordinary agent may also choose a different search or emit multiple tools. Its deployment performance remains unmeasured by this comparison.

Across the 11 questions where only one opening observation hit an annotated source line, that arm averaged +20.6 points of strict credit on commerce (five questions) and +17.7 on OpenBot (six). These are small exploratory subsets. Using a privileged annotation to identify the better arm would change the deployment setting.

The batch test used 47,359 weighted tokens to generate its proposals and 4,617,858 weighted tokens for the whole study including continuations. The standalone study used 47,010 proposal tokens on the same weighted scale and 1,284,327 in total. All inference used the free base model. The discovery procedure samples outcomes from both actions on study questions. At deployment a trained policy would have to pick from the ordinary prompt without those outcomes.

**Decision.** Retain the batch-query signal as a candidate for independent replication on fresh training questions with disjoint primary definitions. Freeze the sampling rule, cost test and one confirmatory analysis in advance. Keep the present pilot separate from that replication. The current evidence does not justify training a checkpoint or spending on k20. Standalone decision (`runs/train/opening-query-v1/analysis/summary.json`) · Batch-query decision (`runs/train/opening-query-batch-v1/analysis/summary.json`)
