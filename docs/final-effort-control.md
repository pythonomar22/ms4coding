# How much expertise comes from changing inference effort alone?

The matched final-reasoning study on commerce produced zero fully verified direct targets at either effort. On the same archived k5 search states, final effort 0.5 gave 70.2% raw credit at a mean total cost of 10.3K, and 0.9 gave 69.1% at 18.4K. This was a training-question diagnostic with a 40K generation cap. It motivates a control for any future claim that study taught the model to use fewer tokens.

## Frozen development comparison

Run the unmodified base weights twice on the previously frozen application population, once without study and once with its original self-written cheatsheet. Each uses effort 0.5 on tool-free model calls and the ordinary 0.9 on every tool-enabled call, including any voluntary early answer. This rule applies at every search budget. Compare each arm with its archived ordinary-effort counterpart using the same tasks, sampling seeds, two draws and full available window. Search is freshly sampled. Count the entire episode, including every search turn and the sheet on every call. Record API errors and retain empty or capped answers. All four arms use the same pinned code, hidden cases and calibrated mutation checks.

Use the application lists frozen for the final-reasoning study, 28 commerce questions and 29 OpenBot questions. Report task-paired and primary-definition-clustered 95% intervals for E2, strict E2, budget-specific accuracy and cost. The sheet versus no-study contrast at equal moderate effort measures the contribution of study under that policy. The two within-condition contrasts measure the effect of a generic inference change. A generic gain raises the comparison standard for subsequent recipes. It cannot establish that Inkling learned the repository. This comparison launches no training, examines no private exam questions and uses the free sampler only.

## Completed control

All 456 new episodes finished, with zero service failures and zero capped episodes. Five ended with an empty answer, included in the scores. All new and archived episode costs and the eight pairs of raw and strict expertise scores were independently recomputed from the saved grids. E2 uses direct and k5 only. Strict E2 credits an unflagged answer when it tracks the calibrated repository change.

| Repository | Condition | Direct credit / cost | k5 credit / cost | E2 | Strict E2 |
|---|---|---:|---:|---:|---:|
| Commerce | No study, 0.9 | 35.7% / 29.2K | 83.7% / 14.1K | 17.76 | 7.48 |
| Commerce | No study, 0.5 | 30.4% / 12.0K | 72.3% / 9.5K | 22.75 | 11.73 |
| Commerce | Original sheet, 0.9 | 51.6% / 39.2K | 81.0% / 19.4K | 12.50 | 7.34 |
| Commerce | Original sheet, 0.5 | 56.2% / 11.3K | 81.7% / 14.9K | 20.11 | 10.22 |
| OpenBot | No study, 0.9 | 30.8% / 29.3K | 68.5% / 17.2K | 11.96 | 6.50 |
| OpenBot | No study, 0.5 | 29.5% / 9.9K | 65.1% / 10.2K | 19.38 | 11.59 |
| OpenBot | Original sheet, 0.9 | 31.2% / 40.8K | 78.2% / 19.4K | 12.11 | 8.14 |
| OpenBot | Original sheet, 0.5 | 32.8% / 12.8K | 81.7% / 12.4K | 19.83 | 14.65 |

For no study, the E2 gain from lowering final effort was +5.00 on commerce (95% task interval +0.54 to +9.81, definition interval −0.08 to +9.56) and +7.42 on OpenBot (+4.65 to +11.29, +4.00 to +15.41). Commerce k5 accuracy fell by 11.4 points. Shorter completions account for an important part of the E2 improvement. With the original sheet, the corresponding E2 gains were +7.60 and +7.73, with positive lower bounds under both clusterings. The full sheet's advantage over no study at equal moderate effort was −2.65 on commerce (task interval −6.57 to +1.04) and +0.46 on OpenBot (−5.18 to +5.24). These intervals reflect the chosen development questions and two draws per budget.

A studying procedure can beat both historical baselines with a change to the inference policy alone. The appropriate comparison for a new study method includes no study and the original sheet at the same inference settings. Report accuracy at each budget alongside E2 so that a loss in accuracy remains visible. Commerce comparisons (`runs/validate/comparisons/commerce/terminal-effort-control-result.json`) · OpenBot comparisons (`runs/validate/comparisons/openbot/terminal-effort-control-result.json`)
