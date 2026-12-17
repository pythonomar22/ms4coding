# Studying with verified, shorter final reasoning traces

## Inventory and hypothesis

The answer-only pilot chose much shorter written programs, but the resulting checkpoints did not shorten ordinary k5 responses. In that study, most generation was outside the written program. The independent opening-query experiment also missed its transfer gate. This experiment targets a different decision shared by direct, k5 and k20: how much reasoning to do while preparing the final answer after a particular set of observations. The deployed student will keep the normal effort, ordinary prompts and ordinary tools.

## Candidate collection and decision frozen before sampling

Use the original grouped-training worked-example pool on each repository. Select up to 32 routine application questions, first up to 16 multi-file questions then single-file questions then remaining multi-file questions, in seeded hash order. Exclude the catalogue, endpoint, host configuration, provider-key settings, component routes and selected query-execution/attachment-route functions in the selector. These are training examples only. Commerce contributes 32 questions, including 16 multi-file, and OpenBot contributes 32, including nine multi-file. For each question freeze two ordinary prompt states: direct, and the exact final k5 state of the first previously collected base rollout. Re-render at standard effort 0.9 and verify that every k5 prompt reproduces the archived token sequence. Preserve any original history elisions. Give the base model the same state at study-time effort 0.5 or 0.9. Neither sees a reference answer, hidden cases, mutation or privileged source. Collect three fresh draws per setting and view, using the same seeds across efforts. Use temperature 1, a 40,000-token cap and the free 65,536-token window. Record output, full original prefix cost for each view, and all study sampling separately.

Grade all draws. For each task/view/effort, select the shortest full completion that finishes with the normal termination tokens, contains a nonempty written program without a new tool request, passes every hidden case, tracks the calibrated change and clears rule checks. Resolve length ties by draw index. A matched view has at least one eligible draw at both efforts. Keep only such views for a matched training pilot. All arms share the cost of both candidate pools. Report the *unfiltered* mean credit and cost by effort, including empty answers and cutoffs. Direct and k5 comparisons use the same question distribution. A common prefix charge belongs in the k5 episode cost but is incurred only once when accounting for archived study search.

Advance to seed-zero checkpoint training only if each repository supplies at least 12 distinct eligible questions, at least four shared views in each budget, and the sum of selected moderate-effort completion lengths is at most 80% of that for selected standard-effort completions across matching views. This gate tests availability of economical, correct target traces. It does not claim that simply deploying a lower effort raises expertise.

On a pass, train two separate LoRA adapters per repository on the matched examples at the **ordinary effort 0.9**. Use the entire selected final completion as the target, including its reasoning, program and termination. The two arms differ only in which effort produced their targets. Match active and submitted token counts per example and update, retaining both termination tokens and evenly spread supervised positions in the longer sample. Train one shuffled epoch with rank 32, learning rate 0.00005, four task/view examples per update and seed zero. Save the endpoint. Evaluate ordinary direct and k5 against the base and original cheatsheet under the frozen, same-seed grouped development protocol. Inspect incidental visibility of challenge definitions in selected k5 training contexts. Repeat a winning candidate with a new training seed before spending on k20. If both arms win, use the higher mean within-repository expertise gain to select a candidate for replication, and compare against its matched control before attributing any gain to effort.

### Held-out application population frozen before training

Use all 28 grouped commerce challenge questions (nine multi-file). On OpenBot, use the 29 grouped application questions (11 multi-file) whose primary definitions cover user messages, scheduling, voice routes, coworker model and roster selection, human escalation, channels, attachment cleanup, or audit-list formatting. The exact frozen lists are `evaluation-tasks.json` in each candidate directory. This restricts the OpenBot claim to these application surfaces. Comparisons select the identical question IDs from the archived full no-study and cheatsheet grids, preserving both historical draws and ordinary server-rendered prompts. Full-grid historical OpenBot scores use a different population.

## Completed target-supply test

All 768 exact sampled token streams were saved and checked against their grade, seed, cost and prompt manifest. For 22 inherited questions, local grading initially looked in the wrong calibration directory. Those missing grades were completed from the saved answers and original calibration records. All 64 questions had calibrated mutations. Four OpenBot direct programs reached the local execution timeout and scored zero.

| Repository | View | Final effort | Hidden-case credit | Strict credit | Mean cost | Empty / capped | Questions with an eligible answer out of 32 |
|---|---|---:|---:|---:|---:|---:|---:|
| Commerce | Direct | 0.5 | 30.1% | 0.0% | 12,539 | 0 / 0 | 0 |
| Commerce | Direct | 0.9 | 34.2% | 0.0% | 29,335 | 17 / 24 | 0 |
| Commerce | k5 final | 0.5 | 70.2% | 35.8% | 10,293 | 2 / 0 | 17 |
| Commerce | k5 final | 0.9 | 69.1% | 20.8% | 18,383 | 3 / 2 | 10 |
| OpenBot | Direct | 0.5 | 44.1% | 0.0% | 10,166 | 0 / 0 | 0 |
| OpenBot | Direct | 0.9 | 41.5% | 1.0% | 26,295 | 13 / 20 | 1 |
| OpenBot | k5 final | 0.5 | 68.0% | 52.0% | 10,002 | 5 / 0 | 19 |
| OpenBot | k5 final | 0.9 | 69.0% | 57.0% | 15,820 | 11 / 5 | 20 |

Each row contains 96 draws. Empty and capped counts may overlap. Strict credit requires the candidate to track the calibrated behavior change and clear the rule checks. Some genuine implementations can fail these checks. Across both efforts, 21 direct commerce programs and 43 direct OpenBot programs earned full raw credit. Only one direct OpenBot program also qualified as a training target.

Commerce supplied 10 shared k5 views, with moderate targets 38.8% as long as standard targets. OpenBot supplied 18, at 50.9% of standard length. Neither repository supplied a shared direct view. The required four direct views per repository were missing. The experiment ended without a weight update. Study sampling consumed 4,282,176 fresh input tokens and 10,611,251 fresh output tokens, in addition to the previously archived search histories.

The training pool leaves two distinct questions. A comparison on ordinary held-out episodes measures the value of a generic change to final-answer effort. A separate study method could give the student access to verified API usage at answer time. [Held-out inference control](final-effort-control.md)
