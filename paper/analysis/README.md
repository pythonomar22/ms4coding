# Numerical supplement

**Machine Studying for Coding Agents**

The files in this directory reproduce the empirical comparisons in the main paper using recorded grades and token counts. The analysis runs offline on the supplied files. It needs no model access or repository checkout.

## Main results

With Python 3.11 or newer, run the following in this directory. The calculation uses only the standard library.

```sh
python headline.py
```

The script reads `measurements.csv.gz`, checks that the agents answered the same questions and reproduces the scores, costs and expertise in Figure 1 and Table 2. It partitions the budget distribution at each policy’s mean cost and integrates the score difference over each interval (Figure 5). The calculation uses exact fractions until display and checks the estimates against `results.json`.

On each released exam, the cheapest base policy costs `h` weighted tokens on average. From 3,000 tokens up to `h`, only the adapter’s closed-book policy qualifies. As a second check, the script multiplies its mean score by the probability of that interval, `1 − 3000/h`, and verifies that this equals the integral over those budgets (Section 6.1). The output reports the contributions below and above the threshold for each exam. For intervals and the remaining comparisons, run the full analysis below.

## Full analysis

Use Python 3.11 or newer and NumPy 2. We checked these results on Python 3.12.11 and NumPy 2.5.5. In this directory, run

```sh
python check.py
python analyze.py
```

`check.py` recomputes the results in memory and compares them with the supplied `results.json`, allowing for floating-point roundoff. It also checks the estimators on small examples and computes the main point estimates independently from the CSVs. Run it first to preserve the reference output for comparison. `analyze.py` prints a summary and writes a fresh `results.json`. An alternative with uv is `uv run --no-project --with numpy python check.py`.

## Vector figures

To regenerate all figures, install NumPy and Matplotlib (tested with 2.5.5 and 3.11.2) in a Python environment. The PGF backend needs `pdflatex`, the PGF and `underscore` packages, and the standard TeX Helvetica fonts. Run the following from this directory.

```sh
python figures.py
```

For selected plots, run `python figures.py opening overview lengths --out plots`. The plotter reads the saved results, token counts, training losses, masks and paired program checks from this directory. The diagrams include descriptions of the Commerce examples. No checkout of Commerce or model calls are needed.

## Observations

The main experiments use three trials per question and agent condition. The earlier reinforcement learning experiments use five. Identifiers are anonymous integers and are local to their evaluation set. The repository labels follow the paper. Empty CSV fields indicate a measurement outside the scope of that trial.

| File | Rows | Unit |
| --- | ---: | --- |
| `construction.csv` | 4 | Candidate selection and revision counts, one row per project repository |
| `questions.csv.gz` | 250 | One question from the four project exams or the two released exams |
| `source_groups.csv.gz` | 4 | Graph, question and solution counts for each repository |
| `trained_overlap.csv.gz` | 250 | One exam question compared with the practice exercises used in training |
| `practice_overlap.csv.gz` | 250 | The same comparison using all archived exercises |
| `commerce_edits.csv` | 21 | One change to the Commerce code and outcomes for the two programs in Appendix B.5 |
| `measurements.csv.gz` | 19,650 | One response to one question under one policy |
| `lengths.csv.gz` | 3,150 | A second measurement of one of the default closed-book responses |
| `ceilings.csv.gz` | 3,600 | A regenerated final turn given an existing five-call history |
| `claims.csv.gz` | 28,440 | One rubric claim within an existing control response |
| `retrieval.csv.gz` | 1,600 | One question scored against an index variant and, where applicable, a seed |
| `development.csv.gz` | 162 | Three-trial means for seven five-call configurations on one development question |
| `stages.csv.gz` | 7,290 | One development response in the five-system, three-budget comparison in Appendix G.1 |
| `quotations.csv.gz` | 1,992 | One Commerce development answer in the comparison of recitation and code quotation |
| `diagnostics.csv.gz` | 5,607 | A development trial varying the guide, search index, or model writing the final turn |
| `self_assessment.csv.gz` | 3,486 | One graded answer in an earlier training experiment on the 83 Commerce development questions |
| `continuations.csv.gz` | 6,102 | One graded answer in the comparison of two and three stages of training |
| `practice.csv.gz` | 1,780 | One pretest or six paired predictions for a source location, phase and condition |
| `loss.csv.gz` | 6,695 | One optimizer step of the selected two-stage run, with processed tokens and per-target loss |
| `masks.json` | 2 | Runs of token counts in the Commerce example as [loss mask, length] after shifting labels |
| `training.csv` | 120 | One type of training example, repository and run, counted over one epoch |
| `preparation.json` | 4 | Recorded study, training and guide preparation tokens for one repository |

The ceiling trials reuse earlier searches. The claim rows break down scores of responses already counted in `measurements.csv.gz`. The retrieval rows describe the initial query without any model actions. All three analyses use the same 100 control questions.

| Set | Questions | Conditions per question | Responses |
| --- | ---: | ---: | ---: |
| `four` | 200 | 9 final comparisons and 7 earlier-stage comparisons | 9,600 |
| `released` | 50 | 9 | 1,350 |
| `controls` | 100 | 9 standard, 12 closed-book variants and 8 shared-search comparisons | 8,700 |

The project exams informed development. StudyBench's authors wrote the released questions independently. Our earlier work had used the released questions. The Inkling procedure was fixed before its evaluation on StudyBench. The controls cover the two repositories used for development. The planned primary contrast on the controls compares the expanded and source indexes with the adapter fixed at five calls. The comparison of weights under common search, the decomposition, and the joint evidence analysis should be interpreted as exploratory.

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

## Choosing the checkpoint

For the released and project exams, `assignments` compares four ways to use the two available checkpoints. The key before the slash selects the checkpoint without tools. The key after the slash selects it for both search limits. We keep the observed score and cost of each policy together. We then recompute expertise for each repository and take the mean over repositories. The assignment stays fixed across questions, and the best affordable policy is selected at each budget using repository means.

The three contrasts compare using the adapter only without tools against always using it (`memory_vs_all`), using it only for search against never using it (`search_vs_none`), and using it only without tools against never using it (`memory_vs_none`). Each paired draw resamples the same questions for every model, policy and assignment. This retrospective comparison uses the default prompts. It makes no prediction about the cost of switching checkpoints or the quality of a policy chosen separately for each question.

## Closed-book token counts

The lengths file joins to measurements on set, item, model and trial for the default direct policy. It covers the base model, the cheatsheet and the adapter, with three trials on each of 350 questions. It contains counts only. We used the Inkling 2 Mini tokenizer at revision [fcd43a4](https://huggingface.co/thinkingmachines/Inkling-2-Mini/tree/fcd43a4241eb71e9f56f5f4d4bb125438cc613d9) to encode the reasoning and visible text fields separately, without special tokens. The original generation counts determine all costs. Retokenizing the text omits delimiters and may join tokens the model emitted separately.

Within each set we divide the drop in mean reasoning length by the drop in mean logged output length from base to adapter. We recompute the ratio for each paired resample of questions. A separate sensitivity check keeps a question only if all three trials for both agents returned nonempty answers without hitting the length limit.

The interaction between model and index is the adapter's score change from source to expanded search minus the base model's change on the same questions. We estimate the contrast within each paired resample. The two token-count checks and this interaction are exploratory.

The `lengths.by_question` results compare the two agents on each question separately. For each field we average the three trials of each agent, then subtract the adapter's mean from the base agent's. The count is the number of strictly positive differences. The median is over these paired differences, including all signs. The two panels of the question-level figure use the same ordering by the mean length of the base model's reasoning on the released questions.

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

## Individual response costs

For the two main exam sets, `finished` compares the recorded closed-book responses at the StudyBench minimum of 3,000 weighted tokens and its first doubling. We apply the threshold to each trial, before forming a question mean. A reply counts as finished if it is nonempty, has no truncation flag and costs no more than the threshold. The score under `finished_score` gives every other trial zero and averages over all trials. We give questions equal weight, resample them within each repository as for the primary scores, and compute adapter minus base in each draw. These are retrospective counts from the original trajectories. The models did not see a new stopping rule.

## Code quotation

Appendix G.1 compares adding a stage of verbatim code quotation before or after distillation to the two-stage Commerce adapter. The three models are `before`, `after` and `two`. All three use the expanded index on tool-enabled questions. The last-stage quotation run also omits the opening examples and was evaluated only without tools and with five calls. These are separate training runs on one familiar repository.

The file contains 83 development questions, three trials per question, and eight combinations of model and call limit. The 249 baseline trials without tools also appear in `stages`. The corresponding five-call trials underlie one column of `development`. We pair scores by `item`, sort by `position` and take 4,000 question resamples with seed 0, as in the other stage comparisons. We use the same weights for every model and call limit.

## Learning from self-assessment

The `self_assessment` file covers three comparisons in Appendix G. The `item` and `split` fields match `development`. Within each split, `position` preserves the question order used in the original bootstrap. We report both closed-book (`direct`) and five-call (`k5`) results.

- Two policy-gradient runs started from the same `recitation` checkpoint. The first combined the agent’s grade with execution checks (`checks`). The second weighted the grade by the expertise function of cost (`weighted`). Each of these three checkpoints has five trials per question and budget.
- The supervised comparison has three trials per question and budget. It compares training with and without 299 answers selected by the practice grader (`ranked` and `distilled`). These are earlier checkpoints than the final two-stage adapter.

The policy gradient table in Appendix G.3 distinguishes the last saved checkpoint from the number of updates logged by a job. The two runs evaluated here use step 40. The run with checks recorded one more update after that save. Its reward includes a term for program checks and a cost penalty. The weighted run applies the budget probability to each response separately. These training rewards differ from evaluation expertise, which depends on the mean cost of each policy. The anonymous file contains evaluation grades and costs. Rechecking the reward calculations requires the original training samples.

For each budget we average scores and costs within each question. We then give each of the 83 questions equal weight. Each of 2,000 paired draws resamples 42 questions from A and 41 from B with replacement, using Python's `random.Random(0).choices`. We take the 51st and 1,950th sorted differences as the interval endpoints. A positive effect favors the additional training.

## Learning from mistakes

Appendix H covers a separate experiment on Commerce and OpenBot. The `continuations` file uses the `item` numbering of `measurements` for the 100 controls and `development` for the 162 earlier questions. `parent` denotes the two-stage adapter. The two continuations study the same sites with pairs chosen in advance (`ordinary`) or selected to include a pretest error (`selected`). `cost` is measured in weighted tokens. The 2,358 parent responses include the same 900 control responses used in `measurements` and the 486 trials behind the development adapter's five-call means. The two continuations add 3,744 distinct graded responses. They were evaluated at all three call limits on the controls and at zero and five calls on the earlier questions. The selection criterion for additional evaluation failed.

The `practice` file has a separate set of `site` and `file` identifiers. `split` distinguishes files used in this training stage (`study`) from reserved files (`diagnostic`). Each `pretest` row records whether the answer was malformed, whether the agent made an identifiable mistake and whether the two choices of pair coincide. The remaining phases use disjoint inputs at sites where the parent made an identifiable mistake.

- `transfer` compares five prompts to the parent at 62 reserved sites. It sees no example (`none`), one member of the pair containing a mistake (`single`), both members (`selected`), the pair fixed in advance (`ordinary`) or the relevant code (`source`). All examples give correct outputs.
- `retention` uses no examples and compares all three models at those 62 sites and 109 training sites. The parent's results on reserved sites are the `none` results above. `visible` repeats the comparison starting with visible text and limiting each response to 3,000 weighted tokens.
- Each row after the pretest summarizes three trials on each of two input pairs. `both` counts exact pairs out of six. `different` is the number of these successes on the three trials with distinct outputs. `relation` counts correct same-or-different predictions. `malformed` counts invalid responses. For the retention and visible-start runs, `empty` counts blank responses and `capped` counts generations stopped at the length limit. These flags can overlap. `prompt` and `output` sum the six token counts. For the pair with distinct outputs, `margin` gives the difference in log probability between the correct assignment and the swapped assignment, averaged over both orders of the inputs. `accuracy` scores positive margins as correct and ties as half credit.

We average trials at each site, then sites within each repository, and give the two repositories equal weight. We use the question resampling scheme of the controls for `continuations`. We resample primary files for `practice`, retaining all sites in each sampled file. Each analysis uses 10,000 paired draws with seed 20261211. The comparisons on the two developer panels informed the decision to retain the two-stage adapter. No additional training used reserved exercise files as primary sources, although the earlier stages could have seen them.

## Question structure and topic weights

The construction table reports counts from the archived generator, validation, critic, and revision records. Issue counts are raw, retained after filtering, and assigned to any proposed topic, including the later exclusion on OpenBot. The selected rows count the final set. An issue anchor is a recorded reference to a retained issue, not necessarily a unique report. Rejections and failures to obtain full reference credit are disjoint. No further candidate was excluded by the lexical check. The checks and reversions are counts of grading events in each review pass. A single item can appear in both passes. The final tag `r2s1` covers replacement items. The analysis checks that all the counts reconcile with the exams. The original source, reference programs and generation logs are needed to repeat the checks of individual candidates.

The question counts use the same anonymous `set`, `repo`, `item` and `topic` keys as the main responses. Topic identifiers are local to a set. For each question, `claims` counts rubric claims, `core` counts core claims, and `core_points` is their total weight out of 100. The `spans` field counts evidence excerpts. The `files` field counts distinct paths. The `lines` field counts all cited lines, including repetitions. The `distinct` field counts unique file and line pairs within the question.

For DSPy and OpenClaw, `overlap` is the largest number of these distinct lines shared with any one question on the other exam for that repository. Its denominator is `distinct` on the current row. Commerce and OpenBot have no released questions, so that field is blank. The export checks the original release hashes, matching topic labels in each shared repository, the line numbers and contents of every excerpt, the links between claims and spans, and the total rubric weights. Repeating those checks requires the questions and repository snapshots.

The `exam.same_topics` analysis averages the adapter minus base score within each topic, then equally over topics within each shared repository and equally over DSPy and OpenClaw. We resample questions separately within each repository and topic, with 4,000 draws and seed 0. This is a sensitivity analysis on the original two exams. We do not pair questions between exams.

The `repository_groups` check under `four` holds the weight per question fixed and splits the project exams into DSPy with OpenClaw (`shared`) and Commerce with OpenBot (`additional`). Each pair contributes 100 questions. Averaging the two point estimates recovers the project result in the main text. Intervals use the same question draws as the pooled comparison.

## Selecting a call limit on another exam

For DSPy and OpenClaw, we can use the project exam to choose a call limit and the released exam to evaluate it. We also reverse these roles. The key `selection_from_other_exam` sits under the evaluation set. Within `four` this calculation includes only the two repositories that have released questions.

At each budget, choose the policy with the best mean score among those whose mean cost fits on the first exam. Ties favor lower cost, then fewer calls. On the other exam we use that policy's mean score if its mean cost still fits. We assign zero credit if no policy fit the first exam or if the choice exceeds the budget on the second. We integrate over the same budgets as expertise. Each of 4,000 draws resamples questions separately within each exam and repository, refits the rule and evaluates it on the other sample. Agents and call limits share the draws for a given exam. The pooled result gives each repository equal weight.

- `base`, `sheet` and `adapter` use the same checkpoint with and without tools. `recall_only` uses the adapter without tools and the base for search. `search_only` reverses the assignment.
- `score` gives the value of the transferred choice. `target_expertise` optimizes on the evaluation exam itself. `loss` is the difference between those two estimates, measured as expertise minus the transferred value. `vs_base` and `vs_adapter` compare the transferred values of the policies in each draw.
- `unused`, `overrun` and `affordable` give the fractions of the budget distribution where the first exam admits no choice, the selected policy costs too much on the second exam, or it still fits. These three fractions sum to one. They describe mean costs across questions, not the frequency of individual answers that overrun a budget.

## Sources and exercises

The first table in Appendix B counts archived records across the four repositories. `source_groups.csv.gz` gives details by stage.

| Columns | Meaning |
| --- | --- |
| `files`, `definitions` | File nodes, including tests and short files, and all other nodes in the source graph |
| `units`, `seeds` | Eligible non-test units and the number considered as starting units |
| `narrow`, `wide` | Groups of up to three or five units that yielded at least one exercise |
| `questions`, `one`, `two`, `three_plus` | All practice records and the partition by number of files cited |
| `first`, `added` | Distinct (path, line) pairs cited in round one and additional pairs first cited in any later round |
| `eligible`, `attempts` | First-round exercises chosen for solving and attempts that produced an answer |
| `caught`, `changed`, `none` | Passing solutions by outcome on pooled edits. The first two indicate a failure at a detected program check or another informative failure. The last counts earlier cases with no testable edit. Their sum gives passing solutions. |
| `repaired`, `main_unaffected` | Passing solutions that needed repair and those that still passed all edits to the file with the most cited lines. These counts can overlap. |
| `tools`, `closed` | Full solutions selected in stage 1 with and without tools. These agree with `exam-tools` and `exam-closed` in `training.csv`. |

### Exam overlap

Both overlap files use the `set`, `repo` and `item` identifiers in `questions.csv.gz`. Within each repository, `practice` counts the comparison exercises. `trained_overlap` uses the union of exercise IDs in the reconstructed examples from stages 1 and 2. We match the original user turn as well as the ID after filtering and length limits. Two Commerce exercises with identical wording cite different lines. We count them separately. We count an exercise once even if it supplied several targets or was presented in several epochs. The reconstruction includes exercises used only for a search or recall target. It excludes the alternative short-search training run. `practice_overlap` uses the full exercise archive, including unused questions.

For each exam question we lowercase the request, collapse runs of whitespace to one space and take the set of overlapping character eight-grams. `text` is the largest Jaccard similarity with a practice request. `distinct` counts distinct (path, line) pairs in the exam evidence. `single` is the largest intersection with the cited lines from any one exercise. `pooled` counts lines cited by any exercise. The two maxima can come from different exercises.

Within each exam, report the maximum `text` and the medians of `single / distinct` and `pooled / distinct`. The last column counts rows with `2 * single >= distinct`. These are retrospective comparisons of requests and citations. They omit notes, answers, reasoning and code shown by tools. A cited line need not have been displayed to the student. Recomputing the intersections requires the private records. The supplied counts suffice to recompute the table and check that limiting the bank to training exercises never increases overlap.

The following code prints the rows of the exam overlap table in the paper. Substitute `practice_overlap.csv.gz` to include unused exercises. The three rates are maximum text similarity, median single-exercise coverage and median coverage by the union.

```python
import csv, gzip
from collections import defaultdict
from statistics import median

exams = defaultdict(list)
with gzip.open("trained_overlap.csv.gz", "rt") as f:
    for r in csv.DictReader(f):
        exams[r["set"], r["repo"]].append(r)

for name in ("released", "four"):
    for repo in ("commerce", "openbot", "dspy", "openclaw"):
        if (name, repo) not in exams:
            continue
        rows = exams[name, repo]
        text = max(float(r["text"]) for r in rows)
        single = [int(r["single"]) / int(r["distinct"]) for r in rows]
        union = [int(r["pooled"]) / int(r["distinct"]) for r in rows]
        print(name, repo, len(rows), rows[0]["practice"], f"{text:.3f}",
              f"{median(single):.1%}", f"{median(union):.1%}", sum(x >= 0.5 for x in single))
```

### Commerce replay

Both saved programs ran successfully and reproduced their recorded output on the unchanged repository. In `commerce_edits.csv`, rows with `edit` 0–17 are the complete pool of automatically generated single changes for those two programs. Edit 0 replaces the builder's return value with `None`. The remaining generated edits affect the merchant configuration. `line` is the one-based source line in the corresponding file. `rank_a` and `rank_b` give the positions after separate deterministic shuffles. At collection time the procedure stopped at the first detected assertion failure or six trials. The replay applies the whole pool to both programs. A result of `caught` indicates a failing check, `crash` an exception, and `exit 0` success.

Edits 18–20 are retrospective interventions in the telecom configuration. They drop the defaults, remove `activation_fee` and change that spelling to `activation_fees`. The spelling change gives the same outcomes as deletion. Neither the replay nor these interventions determined which examples were used for training.

## Training examples and masks

The training file has one row per repository, run and type of example. We replayed all four runs at each stage. Both distillation variants start from the same first-stage checkpoint.

| `stage` | Data for a single epoch | Counted in the study cost |
| --- | --- | --- |
| `1` | Recitation, search and solutions | Yes |
| `2-short` | Distillation with five-call demonstrations | No |
| `2` | Distillation with five- and twenty-call demonstrations | Yes |

The archived OpenBot question file contains groups added after the first training run. We reconstructed the file as of the start of training from the order of groups and the timestamps of successful generation calls. Only one contiguous alignment matched. This gave 5,871 questions, including 4,937 from the first two rounds. The cutoff was determined independently of the batch counts.

For each run we applied the stored configuration and chat template, shifted the labels by one token, excluded overlength sequences and replayed the original shuffles. The example and token counts matched all 8,308 optimizer steps across the 12 runs. The logs omit the token sequences. Agreement in batch totals cannot establish token-for-token identity.

- `constructed` precedes the length filter and repetitions. `overlength` counts examples removed by that filter. `presentations` counts examples used per epoch, including repetitions.
- `tokens` counts positions processed in one epoch, including masked positions. `targets` counts positions with unit loss weight. Both columns count repetitions. Each run spans three epochs.
- `note-what` and `note-where` map a code location to its summary and vice versa. `note-situation` and `note-question` ask for a fact. `note-search` and `exam-search` teach the first reads only. These six tasks appear three times per epoch in the first stage and once in the second.
- `note-tools` and `exam-tools` include the answer after tool use. `exam-closed` includes a solution without tools and `exam-recall` ends after reciting evidence. Only the latter two carry over to stage two.
- `teacher-search` and `teacher-prefix` are new examples in the second stage. The former teach further searches. The latter teach the beginning of the final reasoning turn. Under `four.training_mix.teacher_share` the three denominators are all example presentations, all processed positions and all supervised positions in the second stage.

## Search and preparation

For `controls.expansion_by_repo` we resample questions separately for each repository, starting each with seed 20261211. The pooled estimate draws both strata from one random stream. Use the pooled bootstrap for the combined interval.

The retrieval file gives the number of reference `spans` for each question and the number seen on the first page (`page1`) and across the first five pages (`page5`) of the same query. We divide within each question before pooling. The file contains no answer scores. The two indices used in the agent trials are `raw` (source) and `full` (expanded). The checks compare their first pages with all 2,400 recorded indexed responses, allowing for rounding.

The remaining variants use non-test Python or TypeScript code in the study directories (`production`), expand with notes or practice questions separately (`notes`, `questions`), or use notes and the first two rounds of questions (`through_round_2`). The `rotated` and `shuffled` conditions move annotations within files or across locations, respectively. Each has three seeds, averaged within a question. In `file_masked` we remove descriptions for one of four groups of files at a time. Each span is counted only in the run that hides the descriptions for its file. The different spans of one question can therefore come from different runs.

The `raw_in_noted_files` control searches only the source files for which the agent wrote notes. It uses no note text. In the two `_blend` variants, the ranking alternates three expanded windows with one source-only window, skipping repeats. The original study implements this interleaving for the first 500 distinct windows or until a ranking runs out, then appends the unused expanded results. The masked version scores each span under its own file's holdout. All three additional comparisons reproduce archived rankings. Only `raw` and `full` were evaluated with an agent on these 100 questions.

The `input` and `output` fields in `preparation.json` cover recorded notes, question generation and the student and teacher episodes. The `training` field counts processed tokens in both stages. The `guide_input` and `guide_output` fields describe separate 50-call guides. The four-repository totals in `resources` omit unrecorded costs, including work on practice solutions, grading and retries. The two control repositories also have a break-even analysis. Both calculations use uncached rates of $0.15 per million input tokens, $0.50 per million output tokens and $0.75 per million training tokens. `recorded_usd` covers only recorded preparation costs. Each comparison gives the base and adapter charges per 1,000 requests and their paired difference in `usd_saved_per_1000`. `requests` divides recorded preparation cost by estimated per-request savings. It is absent for nonpositive estimates. When the paired interval for savings lies above zero, `requests_interval` divides the same cost by the upper and lower savings limits in turn. The table reports requests in thousands. A dash covers all other cases, including an interval that crosses zero despite a positive estimate.

The first four comparisons fix the call limit and instruction, so scores can differ. `target50_ordinary` and `target50_source` instead fit a separate mix of policies for each agent to reach 50 points on each repository. We refit in each draw using the uncached input-to-output price ratio of 0.30. Both search options are available to the base agent without study. This illustration treats free endpoints as paid, excludes unrecorded work, and assumes a stable repository and distribution of questions.

## Reading the output

The top-level keys of `results.json` are the three set names. Numeric triples give the estimate and endpoints of a paired 95% percentile interval. The two-element arrays under each retrieval variant are repository means for pages 1 and 1–5. Table values in the PDF may be rounded. Costs in the JSON are individual weighted tokens.

| Manuscript comparison | JSON path within the relevant set |
| --- | --- |
| Answer scores, costs, calls and execution | `cells`, indexed by model/search/policy |
| Score and evidence differences | `effects` |
| Expertise, excluding closed book, and cost decomposition | `menus.default`, `menus.tools` |
| Budget probabilities and contributions to the expertise gap | `budget_partition`, indexed by repository or `pooled` |
| Checkpoint for recall and search | `assignments`, indexed by repository or `pooled` |
| Choosing a call limit on another exam | `selection_from_other_exam` under the evaluation set, indexed by repository or `pooled` |
| Project exams by pairs of repositories | `four.repository_groups`, indexed by `shared` or `additional` |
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
| Code quotation | `controls.quotations` by call limit and training order |
| Exam structure and score contrasts at fixed topic weights | `exam.repositories` and `exam.same_topics` under `released` and `four` |
| Training targets | `four.training_mix` with totals per epoch and fractions due to teacher examples |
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

For each repository we partition the budget distribution at the two agents’ least mean costs. The keys `neither`, `adapter_only`, `base_only` and `both` hold probabilities on the unit interval. The contributions `exclusive_gap` and `shared_gap` integrate the adapter score minus the base score over budgets where one agent or both agents have an affordable policy. These quantities retain the probability of their respective ranges. Their sum `total_gap` is the default expertise difference. Each paired draw recomputes all policy means, the boundaries and the integrals. The `pooled` row uses equal repository weights. The independent check integrates the two curves across the sorted union of their breakpoints.

To estimate cost at a common score, we minimize mean cost subject to the target mean rubric credit in each repository. We divide the difference in average cost (base minus adapter) by the average cost of the base agent to report the percentage saved. Each target is feasible on each repository in every bootstrap draw. `by_repo` reports costs and savings separately within each repository. `allocations` gives the probabilities of the selected policies in the original sample. `heldout` reports costs and scores when the target is imposed on the other topics.

In each set we first average three trials per question. Mean scores and costs weight questions equally. Expertise uses the best affordable **mean** policy within each repository, then weights repositories equally. The latter distinction matters for the 30 and 20 released questions. Within each bootstrap draw, all conditions use identical question counts. The first two sets use 4,000 resamples with seed 0 and order statistics 101 and 3,900 (one-based). The controls use 10,000 multinomial draws with seed 20261211 and interpolated quantiles. For the seven-way comparison we resample the development questions separately by repository with the same number of draws and seed as the controls. We permute the development draws with seed 6112026 before pairing them with the control draws. The topic analysis resamples topics within repositories. Intervals condition on the repositories, trained checkpoints and grader.

This supplement permits reanalysis of the saved measurements. It excludes prompt and answer text, source code from the study repositories, training logs, model weights and credentials. For the 162 earlier questions, the seven-way comparison uses five-call means. The training stages, guide, retrieval, reader, self-assessment and third-stage comparisons have separate trial records. Some files describe overlapping responses. Their row counts should not be added to estimate a total number of independent observations. Rebuilding the indexes, sampling or grading new responses and reproducing the remaining historical training experiments in Appendices B and G require additional materials.
