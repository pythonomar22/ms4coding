# Replicating machine studying on new developer questions

Recorded on 11 December 2026 before scoring or reading the candidate questions. This is a local analysis plan. The older [research review](../research-review.md) motivated it.

## What counts as replication

The target is **77.81 points of weighted rubric credit at five tool calls** on the 162 questions used for method development. This is a selected estimate. A score of 78 means 78 of 100 available rubric points on average. It need not mean 78 fully correct answers.

The main contrast holds the adapter, repository, question, tool description, scripted first call, observation limit and call budget fixed. It changes which words lead to each source passage. The point estimate must favor adding the study writing by at least three points and the lower bound of the two-sided paired 95% question interval must exceed zero. Report both repository effects and a topic-cluster interval. Flag any reversal. Separately, compare the new mean to the fixed historical reference. A lower 95% bound above 72.81 would support retention within five points on the new question distribution. Also resample the old questions separately to show uncertainty in this descriptive comparison. This dataset cannot support tight equivalence claims or estimate variation across training seeds.

## Fixed systems

Use the existing Commerce `study-recite2-long` and OpenBot `study-recite-ob-long` samplers. Training used recitation for three epochs, then three epochs of the recitation material mixed with distillation trajectories at five and twenty calls. The same adapter searches and answers. Use the pinned checkouts, harness 2, default sampling, and three trials per question per condition. Index raw code in 15-line windows and add all available Inkling notes and practice questions in the notebook arm. The first page is a charged tool call. No practice answers, prompt changes, temperature changes or switches between models. No index is available at direct.

| Condition | Direct | Five calls | Twenty calls |
|---|---|---|---|
| Base, original tools | yes | yes | yes |
| Base with its original 50-call cheatsheet | yes | yes | yes |
| Studied adapter with original tools | yes | yes | optional |
| Studied adapter with plain code index | same direct | primary control | yes |
| Studied adapter with studied notebook | same direct | candidate | yes |
| Base with plain index or with studied notebook | same base direct | mechanism controls | optional |

Use free 65,536-token contexts at direct and five, and the paid million-token context with 65,536 completion cap per call at twenty. A paid fallback at the smaller budgets must match the shorter window and cap. Use a pilot at each new operating point. The original sheet is fixed before seeing questions. Score all final answers with the original lenient Terra grading prompt. An empty completion earns zero. Retry infrastructure failures only. No cherry-picking rollouts or filtering answers by length.

## Short-answer comparison

Additionally ask the base, sheet and adapter for a concise direct answer with the same instruction and a hard 3,000 weighted-token allowance, counting hidden output. Beforehand, measure the prompt sizes on the same inputs using the provider's token counts. Where the sheet alone would use the allowance, report infeasibility. Record every empty, truncated and completed answer. Calibrate on old development questions only. Use a separate, soft brevity instruction without truncation if hard caps cause frequent empty answers. Show standard, short and best-achieved expertise separately, with each point's cost visible.

## Question construction

Use 50 questions each on Commerce and OpenBot. The reserve comes from the unfinished Astra max-effort set C of November 30, written in isolated checkout copies. It contains 96 drafts per repository and has no scored evaluations. Preserve those drafts untouched. Revalidate source coordinates and rerun the programs in the project sandbox. Permit repairs to gold programs with the original request fixed. If needed, ask Astra to write additional questions using only the same pinned code. A separate Terra pass reviews the question, gold, runtime output and grounded rubric for each eligible item, blind to the study writing, performance and answer conditions. Describe this as independent model review. No claim of human authorship or review.

Use the set B rubric checks, with gold at least 85, unrelated gold at most 25 and a repository-blind answer at most 40. Require two source files, positive integer weights totaling 100 and a maximum of 95 points assigned to one file. Reject unsupported claims and duplicates. Compare lowercased word trigrams with old development and practice questions. Exclude exact or near-duplicate requests with Jaccard similarity at least 0.50. Report overlap of cited source lines with old questions separately. Within each repository, cycle over the least represented eligible topics, breaking ties deterministically by SHA-256 with seed `confirm-2026-12-11`. Keep at most 60% overlap of the smaller evidence set between selected questions. Lock the complete panel before the first evaluated answer. Never select items by study performance. This stricter population can differ in difficulty from the old mixture of sets A and B.

## Reporting and decisions

Average rollouts within question, and weight the two repositories equally. Use 10,000 paired bootstrap draws within repositories and resample whole topic groups for sensitivity. Report weighted tokens as all output plus all input divided by six, including cached input. Compute E2 and E3 from the direct, five and optionally twenty-call mean points with the original 3,000 anchor. Report repository-specific scores. The twenty-call noninferiority margin is three points against each named baseline. Treat secondary contrasts as descriptive. A high E3 can reflect low cost despite an accuracy loss. Record average credit and full-credit rates separately.

The Tinker ceiling for the entire project is $700. Check usage and reserve for the final evaluation before expanding the paid grid. Run the two-repository replication first. Then test an execution-grounded contrastive study idea on practice material. Keep the existing method unless the [decision criteria](../review/protocol.md) are met. Use no material from the four exams for development. Freeze the selection and disclose the prior exam looks before the final evaluation. Record deviations, failed experiments and spending.
