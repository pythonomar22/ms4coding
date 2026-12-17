# Did the existing weights learn the behavior of the operations they practiced?

The file-balanced curriculum enrolled 17 concrete product workflows in 13 files. Each has a newly executed question with two different output values on fresh inputs, and a verified source change affects the outcome. The notebooks study examples directly. The archived OPSD models practiced writing programs and received token-level source-aware feedback. A useful way to distinguish knowledge from a general answer-style change is to give those existing weights the identical new questions without giving them any notes.

Before scoring checkpoints, match the exact original practice identifiers against completed training rollouts. OPSD-2 trained on all eight commerce and all nine OpenBot identifiers. The all-turn agentic run trained on two commerce and one OpenBot identifier. Record counts of actual draws, completed steps, runnable answers, truncation and case credit for each practice task. These historical measures identify exposure to a workflow and cannot establish exposure to the particular scalar property tested. Exclude watch evaluations when counting training examples.

Use all 17 independently enrolled questions, their frozen wording and source-confirmed expected outputs, without changing the curriculum or selecting tasks on current accuracy. Compare home OPSD-2 and the other repository's OPSD-2, with parallel home and swapped all-turn checkpoints as an exploratory comparison. Report the three actually practiced agentic operations individually. Use all archived native two-draw direct and k5 controls at identical question/budget seeds from the independent notebook experiment, including ordinary no study, original sheet and assigned passive page. Generate fresh answers for all checkpoint cells. Checkpoints run without notes and use the benchmark's original terminal effort. Score the two scalar outputs exactly, charge all model calls, and retain capped, unparsed and failed answers. Report equal-operation, equal-repository scores and source-file paired intervals. Report individual-task scores and the corresponding training exposure.

Evidence of accessible repository-specific behavior requires the closed-book home model to improve direct credit by at least five points over base, a positive lower file bound against both base and swapped closed-book weights on direct credit, a nonnegative direct margin over base in each repository and k5 credit within five points of base in each. Report the E2 differences against both study baselines separately. This is a retention and format-transfer study on practiced topics. Broad explanatory expertise and generalization to another training seed require separate experiments.

## Retention on fresh inputs

The four saved-checkpoint conditions produced 272 new direct and k5 answers. All 17 underlying workflows appeared in completed OPSD-2 updates. The all-turn checkpoints trained on three of the workflows, two on commerce and one on OpenBot. Two native answer draws per budget support each operation's comparison.

| Method | Direct outcome credit | K5 outcome credit | E2 |
| --- | ---: | ---: | ---: |
| No study | 46.0% | 66.0% | 23.84 |
| Original sheet | 47.6% | 70.3% | 17.79 |
| Home closed-book weights | 47.2% | 58.9% | 17.99 |
| Other repository's closed-book weights | 43.1% | 66.0% | 20.49 |
| Home agentic weights | 44.4% | 66.0% | 20.97 |
| Other repository's agentic weights | 45.7% | 72.0% | 22.30 |
| Base with the correct external page assigned | 89.2% | 94.1% | 92.55 |

Home closed-book direct credit moved +1.22 points [−5.36, 9.72] against base and +4.17 [0.00, 8.75] against the swapped checkpoint. Home k5 credit fell 7.12 points against base, and E2 fell 5.85 [−14.14, 0.45]. The registered retention test failed. On the three directly exposed agentic operations, direct credit moved from 100% to 100%, 25% to 0%, and 50% to 50%. Each of these small percentages describes two answers with two scored output slots. The model originally trained to write programs for these workflows. These data evaluate transfer to exact fresh-input predictions in another format. They do not establish that the old snapshots learned nothing about their practice problems. Pooled comparison (`runs/train/checkpoint-operation-retention-v1/analysis/decision.json`) · Commerce task-level training exposure (`runs/train/checkpoint-operation-retention-v1/commerce/result.json`) · OpenBot task-level training exposure (`runs/train/checkpoint-operation-retention-v1/openbot/result.json`)
