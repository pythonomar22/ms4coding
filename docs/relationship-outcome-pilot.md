# Source relationship study followed by outcome training

We tested whether a small repository-specific LoRA update gives Inkling 2 Mini a useful memory of how two product features behave together. The enrolled features were telecom plan comparison and checkout bill projection in commerce, and schedule display and last-run status in OpenBot. Both learned systems received the repository’s original 50-call cheatsheet during outcome training and their main evaluations. The no-study baseline had the ordinary exam harness without the sheet.

## Study and assessment

Per repository, the relationship arm had two supervised updates on 12 source-executed input/output probes and four short questions about how the code works, followed by two on-policy updates. The probes used procedural templates and the four relationships were written by the investigator from the source. This pilot tests the training objective on known facts. Automated discovery and coverage of unfamiliar repositories require separate evidence.

The outcome-only arm spent all four updates on policy training. Each outcome update sampled four attempts on each of four question-and-budget pairs, with direct and k5 represented. Relative rewards within each group depended on the exact answer and discounted successful attempts' rewards by up to 12% for compute. Empty and incorrect answers earned zero. Both arms used rank 16 and learning rate 0.0001. They had the same number of optimizer opportunities. The outcome-only arm used twice as many sampled training attempts.

Each repository supplied eight previously untrained scenarios. Each scenario asked for two results, one from each of two files. We obtained expected answers by executing the pinned source functions. Numeric outputs and literal interface strings made scoring deterministic. Each correct field earned half credit. Each system answered every question twice at direct and twice at k5, sharing the question-and-draw seeds across systems. All systems used terminal effort 0.5, tool-turn effort 0.9, a 6,144-output-token limit per call, and the benchmark's two-budget expertise calculation. These are development measurements on two workflows per repository.

We also ran four previously authored open-ended development questions per repository, with one draw per budget, using their existing claim rubrics and a blinded base-model grader. They concern other operations. One OpenBot question shares the scheduler file. Two controls help interpret the result. The swapped adapter used the other repository's studied weights with the correct sheet. After seeing the studied system lose to no study, we also evaluated the same weights with the sheet removed on the eight paired-output scenarios.

## Decision

Stop this recipe at the pilot. On the paired-output questions the relationship-trained system scored 30.12 two-budget expertise on commerce and 24.26 on OpenBot. No study scored 54.89 and 31.42. The paired question-bootstrap intervals for the respective differences were [−31.75, −16.53] and [−19.93, +2.46]. These intervals condition on the eight scenarios, the recorded draws and one trained checkpoint. They give little information about other source families or variation across training seeds.

The candidate's direct and k5 credits on commerce were 21.9% and 68.8%, versus 34.4% and 84.4% without study. On OpenBot, both systems earned 6.25% direct and 59.4% k5, but the candidate spent more effective tokens at both budgets. Removing the cheatsheet recovered some expertise on both repositories, yielding 49.37 and 26.94. Both remained below no study. The swapped adapter scored 31.65 and 22.99 with the correct sheet.

Only three of the 16 four-attempt groups in the relationship-trained arms contained both a correct and an incorrect answer. A larger run of the same design has little empirical support. The paper’s four final exams and k20 were reserved.

## Completed comparisons

| System | Commerce paired scenarios | OpenBot paired scenarios | Commerce explanations | OpenBot explanations |
|---|---:|---:|---:|---:|
| No study | 54.89 | 31.42 | 81.36 | 94.88 |
| Original cheatsheet | 30.76 | 29.96 | 56.49 | 58.11 |
| Outcome updates with sheet | 36.50 | 23.52 | 61.28 | 58.49 |
| Relationship study and outcome updates with sheet | 30.12 | 24.26 | 57.27 | 78.60 |

Each cell is two-budget expertise. The independent explanation check had four questions per repository and one sample per budget. Every system reached full credit at k5 on these questions. No study reached it at the lowest mean cost on both repositories. Across the two evaluations all 448 requested responses were recorded.

Scores, inference costs, checkpoints and paired question intervals (`runs/train/relationship-outcome-pilot/analysis/decision.json`)
