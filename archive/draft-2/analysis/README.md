# Numerical supplement

**Machine Studying for Coding Agents**

The files in this directory reproduce the empirical comparisons in the main paper using recorded grades and token counts. The programs run locally. No model access, repository checkout, grading service, or network connection is required once Python and NumPy are installed.

## Run

Use Python 3.11 or newer and NumPy 2. The reported run used Python 3.13.16 and NumPy 2.5.5. In this directory, run

```sh
python check.py
python analyze.py
```

`check.py` recomputes the results in memory and compares them with the supplied `results.json`, allowing for floating-point roundoff. It also checks the estimators on small examples and computes the main point estimates independently from the CSVs. Run it first to preserve the reference output for comparison. `analyze.py` prints a summary and writes a fresh `results.json`. An alternative with uv is `uv run --no-project --with numpy python check.py`.

## Observations

The main experiments use three trials per question and agent condition. The earlier reinforcement learning experiments use five. Identifiers are anonymous integers and are local to their evaluation set. The repository labels follow the paper. Empty CSV fields indicate a measurement outside the scope of that trial.

| File | Rows | Unit |
| --- | ---: | --- |
| `measurements.csv.gz` | 19,650 | One response to one question under one policy |
| `ceilings.csv.gz` | 3,600 | A regenerated final turn given an existing five-call history |
| `claims.csv.gz` | 28,440 | One rubric claim within an existing control response |
| `retrieval.csv.gz` | 1,300 | One question scored against an index variant and, where applicable, a seed |
| `development.csv.gz` | 162 | Three-trial means for seven five-call configurations on one development question |
| `stages.csv.gz` | 7,290 | One development response in the five-system, three-budget comparison in Appendix G.1 |
| `diagnostics.csv.gz` | 5,607 | A development trial varying the guide, search index, or model writing the final turn |
| `self_assessment.csv.gz` | 3,486 | One graded answer in an earlier training experiment on the 83 Commerce development questions |
| `continuations.csv.gz` | 6,102 | One graded answer in the comparison of two and three stages of training |
| `practice.csv.gz` | 1,780 | One pretest or six paired predictions for a source location, phase and condition |
| `preparation.json` | 4 | Recorded study, training and guide preparation tokens for one repository |

The ceiling trials reuse earlier searches. The claim rows break down scores of responses already counted in `measurements.csv.gz`. The retrieval rows describe the initial query without any model actions. All three analyses use the same 100 control questions.

| Set | Questions | Conditions per question | Responses |
| --- | ---: | ---: | ---: |
| `four` | 200 | 9 final comparisons and 7 earlier-stage comparisons | 9,600 |
| `released` | 50 | 9 | 1,350 |
| `controls` | 100 | 9 standard, 12 closed-book variants and 8 shared-search comparisons | 8,700 |

The four-repository results are exploratory. The released questions cover two of the same repositories with independent task construction. The controls cover the two repositories used for development. The planned primary contrast on the controls compares the expanded and source indexes with the adapter fixed at five calls. The comparison of weights under common search, the decomposition, and the joint evidence analysis should be interpreted as exploratory.

## Variables

- `set`, `repo`, `item`, `topic` and `trial` identify the set, repository, question, topic and sample. Trial numbers start at 0. The ceiling, retrieval and claim files use the controls' question IDs. The lamp example in the paper is Commerce item 26.
- In `measurements`, `model` is `base`, `sheet` (base with cheatsheet), `adapter`, `early`, `recitation` or `distill5`. The final three appear only in `four`. `distill5` uses teacher trajectories at five calls only.
- `search` is `ordinary`, `source` or `expanded`. Only the last two provide a common scripted initial search, charged as one call.
- `policy` is `direct` for the default closed-book answer, `k5` or `k20` for tool access, or one of the alternative closed-book policies `brief`, `cap`, `text` and `predict`. In that order these correspond to the brevity instruction, hard limit, visible start and explicit predictions.
- `score` is graded credit out of 100. `input` includes repeated prompts and `cached` tokens. `output` includes reasoning. `calls` counts tool requests. `empty` marks no visible answer and `capped` records a final generation stopped at its length limit. The default cost is `output + input / 6`.
- `shown` and `initial` give the percentages of evidence spans displayed by the end of search and after the first result. A span requires at least half its numbered lines. `names` counts target identifiers and `recalled` counts those reproduced. `eligible` indicates that a program reached execution. `ran` indicates that it passed the offline check. These two fields are present for 5,100 control responses. In `cells`, `passed_credit` averages rubric credit after setting failed responses to zero. `passed_perfect` is the fraction of responses both passing execution and earning 100 points. `name_recall` averages recall within each of the `questions_with_names` eligible questions and then across questions.
- `repeat` is a second grade for the first sample of the two five-call index conditions with the adapter. It never replaces the original. `prior_overlap` is the largest fraction of the smaller set of cited lines shared with a prior development item. `blind` is a separate post-selection grade for a prediction without repository access. These last two variables repeat within a question.
- In the ceiling file, `start` specifies standard generation or a visible start. `cost` includes the retained history and final turn, in weighted tokens.
- In the claim file, `claim` identifies a claim within an item. `weight` gives its maximum points and `grade` is 0, 0.5 or 1. `complete` requires every line in every cited span to appear. `covered` requires at least half the lines of each span. The analysis intersects each criterion over all six trials of the two agents under the same search condition and budget.

The development file uses its own `item` numbers. Split A contains 42 Commerce and 43 OpenBot questions. Split B contains 41 and 36, respectively. The `base`, `sheet` and `adapter` columns give mean rubric credit with the standard tools. The suffixes `_source` and `_expanded` denote the two shared indexes. The pooled development score weights the repositories in proportion to their question counts (83 to 79).

## Development stages and answer lengths

The `stages` file uses the item numbers of `development`. The five systems are the base agent (`base`), the agent with the original guide (`sheet`), distillation with five-call demonstrations (`distill5`), distillation at both budgets (`adapter`), and the variant trained on 134 checked final answers (`full`). Each answers the same 162 questions three times at each call limit. The `position` column records the resampling order within repositories. We use the same 4,000 paired draws and question and repository weights as in the main four-repository analysis, with 83 and 79 questions here.

`reasoning_chars` and `answer_chars` count characters of reasoning and visible text in the final turn. We take each median over 486 trials, including empty responses. `max_turn` is the largest sum of input and generated tokens in a single model call. During development `distill5` used the long-context endpoint with the shorter client window at zero and five calls. One five-call turn reached 74,780 tokens. We kept its score of 36.5. Even changing this grade to 100 would move the mean by only (100 − 36.5) / 486 points.

Some responses appear in separate analyses. The tests match 972 guide responses to `diagnostics`, 498 Commerce responses to `self_assessment`, and 1,458 parent responses to `continuations` by item, policy and trial. The five-call means of `base`, `sheet` and `adapter` also appear in `development`.

## Search and final answers on the development questions

The `diagnostics` file links to `development` by `item`. The `position` column preserves the resampling order within repositories. These experiments are exploratory.

- In `guide_direct` and `guide_k5`, the base agent receives one of three 50-call guides per repository. Each guide is fixed over both development splits. Each comparison uses three trials per question on 162 questions. `first` is the guide used for the primary comparison. Its 486 five-call trials underlie the `sheet` column of `development`. The other guides are `second` and `third` in generation order.
- In `search`, the base agent receives a scripted search as the first of five calls. Each of the 162 questions has three trials per index. The four indexes use source alone (`code`), add either `notes` or practice `questions`, or add both (`notes+questions`). The 972 trials for source and both annotations are the original observations behind two columns of `development`. On the 100 later controls only the source and combined indexes have answer scores.
- In `reader`, three openings for each of 83 Commerce questions are reused across three conditions. The first-stage adapter produces its own final turn (`own`), the base agent writes the visible answer given the same reasoning (`content`), or the base agent produces the entire turn (`base`). For this diagnostic `calls` counts earlier tool calls and `input` and `output` refer to the final turn. For the visible rewrite, the recorded output includes the supplied reasoning. These counts are descriptive. We exclude this diagnostic from the deployment cost comparisons.

For each experiment we average three trials, then weight questions equally. We resample questions with replacement within repositories, pairing all conditions. Each experiment uses 4,000 draws with `random.Random(0).choice` and order statistics 101 and 3,900.

## Learning from self-assessment

The `self_assessment` file covers three comparisons in Appendix G. The `item` and `split` fields match `development`. Within each split, `position` preserves the question order used in the original bootstrap. We report both closed-book (`direct`) and five-call (`k5`) results.

- Two policy-gradient runs started from the same `recitation` checkpoint. The first combined the agent’s grade with execution checks (`checks`). The second weighted the grade by the expertise function of cost (`weighted`). Each of these three checkpoints has five trials per question and budget.
- The supervised comparison has three trials per question and budget. It compares training with and without 299 answers selected by the practice grader (`ranked` and `distilled`). These are earlier checkpoints than the final two-stage adapter.

For each budget we average scores and costs within each question. We then give each of the 83 questions equal weight. Each of 2,000 paired draws resamples 42 questions from A and 41 from B with replacement, using Python's `random.Random(0).choices`. We take the 51st and 1,950th sorted differences as the interval endpoints. A positive effect favors the additional training.

## Learning from mistakes

Appendix H covers a separate experiment on Commerce and OpenBot. The `continuations` file uses the `item` numbering of `measurements` for the 100 controls and `development` for the 162 earlier questions. `parent` denotes the two-stage adapter. The two continuations study the same sites with pairs chosen in advance (`ordinary`) or selected to include a pretest error (`selected`). `cost` is measured in weighted tokens. The 2,358 parent responses include the same 900 control responses used in `measurements` and the 486 trials behind the development adapter's five-call means. The two continuations add 3,744 distinct graded responses. They were evaluated at all three call limits on the controls and at zero and five calls on the earlier questions. The selection criterion for additional evaluation failed.

The `practice` file has a separate set of `site` and `file` identifiers. `split` distinguishes files used in this training stage (`study`) from reserved files (`diagnostic`). Each `pretest` row records whether the answer was malformed, whether the agent made an identifiable mistake and whether the two choices of pair coincide. The remaining phases use disjoint inputs at sites where the parent made an identifiable mistake.

- `transfer` compares five prompts to the parent at 62 reserved sites. It sees no example (`none`), one member of the pair containing a mistake (`single`), both members (`selected`), the pair fixed in advance (`ordinary`) or the relevant code (`source`). All examples give correct outputs.
- `retention` uses no examples and compares all three models at those 62 sites and 109 training sites. The parent's results on reserved sites are the `none` results above. `visible` repeats the comparison starting with visible text and limiting each response to 3,000 weighted tokens.
- Each row after the pretest summarizes three trials on each of two input pairs. `both` counts exact pairs out of six. `different` is the number of these successes on the three trials with distinct outputs. `relation` counts correct same-or-different predictions. `malformed` counts invalid responses. For the retention and visible-start runs, `empty` counts blank responses and `capped` counts generations stopped at the length limit. These flags can overlap. `prompt` and `output` sum the six token counts. For the pair with distinct outputs, `margin` gives the difference in log probability between the correct assignment and the swapped assignment, averaged over both orders of the inputs. `accuracy` scores positive margins as correct and ties as half credit.

We average trials at each site, then sites within each repository, and give the two repositories equal weight. We use the question resampling scheme of the controls for `continuations`. We resample primary files for `practice`, retaining all sites in each sampled file. Each analysis uses 10,000 paired draws with seed 20261211. The comparisons on the two developer panels informed the decision to retain the two-stage adapter. No additional training used reserved exercise files as primary sources, although the earlier stages could have seen them.

## Search and preparation

The retrieval file gives the number of reference `spans` for each question and the number seen on the first page (`page1`) and across the first five pages (`page5`) of the same query. We divide within each question before pooling. The file contains no answer scores. The two indices used in the agent trials are `raw` (source) and `full` (expanded). The checks compare their first pages with all 2,400 recorded indexed responses, allowing for rounding.

The remaining variants use non-test Python or TypeScript code in the study directories (`production`), expand with notes or practice questions separately (`notes`, `questions`), or use notes and the first two rounds of questions (`through_round_2`). The `rotated` and `shuffled` conditions move annotations within files or across locations, respectively. Each has three seeds, averaged within a question. In `file_masked` we remove descriptions for one of four groups of files at a time. Each span is counted only in the run that hides the descriptions for its file. The different spans of one question can therefore come from different runs.

The `input` and `output` fields in `preparation.json` cover recorded notes, question generation and the student and teacher episodes. The `training` field counts processed tokens in both stages. The `guide_input` and `guide_output` fields describe separate 50-call guides. The four-repository totals in `resources` omit unrecorded costs, including work on practice solutions, grading and retries. The two control repositories also have a break-even analysis. Both calculations use uncached rates of $0.15 per million input tokens, $0.50 per million output tokens and $0.75 per million training tokens. `recorded_usd` covers only recorded preparation costs. Each comparison gives the base and adapter charges per 1,000 requests and their paired difference in `usd_saved_per_1000`. `requests` divides recorded preparation cost by estimated per-request savings. It is absent for nonpositive estimates. The table in the paper also suppresses this count when the interval for savings includes zero.

The first four comparisons fix the call limit and instruction, so scores can differ. `target50_ordinary` and `target50_source` instead fit a separate mix of policies for each agent to reach 50 points on each repository. We refit in each draw using the uncached input-to-output price ratio of 0.30. Both search options are available to the base agent without study. This illustration treats free endpoints as paid, excludes unrecorded work, and assumes a stable repository and distribution of questions.

## Reading the output

The top-level keys of `results.json` are the three set names. Numeric triples give the estimate and endpoints of a paired 95% percentile interval. The two-element arrays under each retrieval variant are repository means for pages 1 and 1–5. Table values in the PDF may be rounded. Costs in the JSON are individual weighted tokens.

| Manuscript comparison | JSON path within the relevant set |
| --- | --- |
| Answer scores, costs, calls and execution | `cells`, indexed by model/search/policy |
| Score and evidence differences | `effects` |
| Expertise, excluding closed book, and cost decomposition | `menus.default`, `menus.tools` |
| Initial policies without twenty calls | `menus.two` |
| Earlier training stages and individual repositories | `stages`, `repositories` and `effects` including `adapter/distill5/E3` |
| Input charges and minimum budget | `weights`, `cache` and `anchors` |
| Equal weight per doubling from 3,000 tokens | `log_budgets`, keyed by upper budget |
| Inexpensive closed-book options | `menus.brief` through `menus.expanded` and `reduction` |
| Initial search intervention | `effects`, including `interaction/source/k5` and `adapter/expansion/k5` |
| Five-call comparison with development | `development` under `controls`, by model, index and contrast |
| Control subsets, example and joint evidence | `robustness`, `lamp` and `claims` |
| Index variants, annotation tests and costs of study | `retrieval` and `preparation` |
| Common mean budgets with standard and indexed search | `mixtures` and `indexed_mixtures`, keyed by allowance |
| Per-repository estimates and mixing probabilities | `mixtures_by_repo`, including `allocations` |
| Policy selection on other topics | `heldout_topics`, including realized mean costs |
| Costs for targets of 30, 40, 50 and 60 points | `cost_at_score`, including `by_repo`, `allocations` and `heldout` |
| Policy choice under each search condition | `additional_policies` under `controls`, by index, then `expertise`, `budgets` or `targets` |
| Development stages and answer lengths | `development_stages` under `controls`, then `means` for scores, expertise and usage or `effects` for paired changes |
| Development guides, search and final-turn comparisons | `diagnostics` under `controls`, then `guide_direct`, `guide_k5`, `search` or `reader` |
| Recorded preparation and guide costs for all four repositories | `resources` under `four` |
| Hard ceiling of 20,000 per answer | `ceilings` |
| Earlier policy-gradient and supervised comparisons | `self_assessment` under `controls`, by budget. `means` gives scores and costs and `effects` gives paired score differences. |
| Examples in the prompt and after training | `practice` under `controls`, by phase and split |
| Third training stage on developer questions | `continuations` under `controls`, by question set |

In `menus`, `expanded` adds four inexpensive policies to the default menu under ordinary tools. In a search field, `expanded` instead refers to the index augmented with study material.

The log-budget calculation changes only the weights given to budgets. The mean-budget analysis fits a mixture of up to two policies per agent, repository and search condition. Each may choose from the same five closed-book policies and the two tool budgets. We repeat the optimization in each bootstrap draw. The held-out analysis estimates probabilities on 11 of 12 topics and computes expected cost and score on the remaining topic, rotating through all topics. The allowance applies at fitting time. The held-out means can differ from it.

The exploratory `additional_policies` analysis uses the same draws for the two tool budgets alone (`tools`), the original three policies (`original`), the seven policies above (`seven`) and the same seven plus both capped five-call variants (`nine`). The two indexed settings replace the tool policies while retaining the original closed-book trials. Each capped variant reuses its own agent's five-call histories. We keep all outcomes for a question together when resampling. The `budgets` and `targets` entries repeat the mixture and topic analyses with nine policies. All observed prefixes fit under the ceiling. These estimates make no allowance for a future prefix that exceeds it.

To estimate cost at a common score, we minimize mean cost subject to the target mean rubric credit in each repository. We divide the difference in average cost (base minus adapter) by the average cost of the base agent to report the percentage saved. Each target is feasible on each repository in every bootstrap draw. `by_repo` reports costs and savings separately within each repository. `allocations` gives the probabilities of the selected policies in the original sample. `heldout` reports costs and scores when the target is imposed on the other topics.

For the three main sets we first average three trials per question. Mean scores and costs weight questions equally. Expertise uses the best affordable **mean** policy within each repository, then weights repositories equally. The latter distinction matters for the 30 and 20 released questions. Within each bootstrap draw, all conditions use identical question counts. The first two sets use 4,000 resamples with seed 0 and order statistics 101 and 3,900 (one-based). The controls use 10,000 multinomial draws with seed 20261211 and interpolated quantiles. For the seven-way comparison we resample the development questions separately by repository with the same number of draws and seed as the controls. We permute the development draws with seed 6112026 before pairing them with the control draws. The topic analysis resamples topics within repositories. Intervals condition on the repositories, trained checkpoints and grader.

This supplement permits reanalysis of the saved measurements. It excludes prompt and answer text, source code from the study repositories, training logs, model weights and credentials. For the 162 earlier questions, the seven-way comparison uses five-call means. The training stages, guide, retrieval, reader, self-assessment and third-stage comparisons have separate trial records. Some files describe overlapping responses. Their row counts should not be added to estimate a total number of independent observations. Rebuilding the indexes, sampling or grading new responses and reproducing the remaining historical training experiments in Appendices B and G require additional materials.
