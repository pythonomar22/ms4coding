# What does a code agent gain by studying a repository?

## Research question

A developer asks whether a shopping assistant can use a receipt it just fetched to decide which product to look up next. Suppose the receipt lists a lamp. Asking about that lamp triggers only the order lookup. Asking about a different lamp triggers a second read from the catalog. The order lookup has already updated the session by the time the assistant decides. A good answer needs to connect two pieces of code and show that timing in a working example.

Can an agent learn a repository well enough to answer this kind of question more accurately with the same tools? We train one adapter per repository through recitation and self-distillation, using a single small model for all study. At inference this same adapter chooses what to read and writes the answer. Our comparison with the untrained model keeps the question, tools, instructions, sampling defaults and call limit fixed. We also compare with the original 50-call cheatsheet baseline.

We then vary the help both models get in finding the code. Both can start with a search of the source, or both can start with a search of the same code indexed using notes and practice questions from study. These interventions help distinguish two plausible explanations for a training gain. The agent might locate evidence more efficiently, or it might make better use of evidence once found. The first search result is identical across models within each index. Later searches can differ, so the experiment measures how training interacts with search assistance. It cannot assign the entire training effect to one internal skill.

The [initial plan](protocol.md) specified the comparison between the two indexes on the trained model at five calls as primary. We report its decision rule and outcome. The emphasis here on training under equal access follows inspection of development results. We keep the original comparison separate from the subsequent interpretation.

## Relation to earlier work

[Li, Battle and Khattab](https://openreview.net/pdf?id=e7duOnFgL7) frame machine studying as changes made to an entire system before the downstream questions arrive. Their expertise metric gives more weight to accuracy achieved cheaply. [Samuel et al.](https://arxiv.org/abs/2609.10824) study preparation when even the task distribution is unknown. [Talaei et al.](https://arxiv.org/abs/2612.00191) measure how much inference work reusable preparation can replace. In our setting, study knows the task genre. The agent expects developers to ask for executable demonstrations of repository behavior. Individual evaluation questions and rubrics are withheld.

Generating likely queries to make documents retrievable has a long history, including [document expansion by query prediction](https://arxiv.org/abs/1904.08375). [ExCS](https://www.nature.com/articles/s41598-024-73907-6) applies this idea to code search. Work on [retrieval-oriented code representations](https://arxiv.org/abs/2607.11046) compares generated descriptions with raw code for bug localization. On the training side, [SWE-Spot](https://arxiv.org/abs/2601.21649) specializes models to individual repositories, and [SWE-QA-Pro](https://arxiv.org/abs/2603.16124) trains agents on synthetic repository questions. We measure how training and a query-expanded source index interact across inference budgets when the same small model writes its own study material.

## Studying procedure

**Source and practice.** Inkling 2 Mini studies the pinned repository. It writes source-linked facts, situations and questions. It also creates practice questions that connect code across locations and writes worked answers. The study pipeline includes execution checks and tests of whether a worked program distinguishes changes to the underlying code. These checks apply to study examples. Separate models construct and score the evaluation. Their text and grades are excluded from the study material.

**Recitation.** We train one rank-32 LoRA adapter per repository. Training mixes recall of source locations and facts, closed-book practice and examples that use repository tools. We retain the repository's own identifiers and examples. We train the recitation stage for three epochs.

**Distillation.** The recitation adapter makes an opening move on a practice question. The student and a teacher, the base Inkling model at maximum effort, continue separately from that state. The opening counts toward a budget of five or twenty calls. The two budgets use disjoint practice questions. We retain complete teacher responses that receive at least half credit from an Inkling practice grader and match or exceed the student's grade when available. We train on follow-up actions and on prefixes of the teacher's reasoning before it starts drafting a solution. We mask the student's opening and exclude the teacher's final program. We mix these examples with recitation material and continue from the recitation state for three epochs. The same final adapter handles every model-generated action and the answer at all three budgets.

**Retrieval controls.** In a separate experiment we give both models an additional search tool. An identifier-aware BM25 index ranks 15-line windows from tracked text using code and paths. In the studied variant, the notebook, a window also receives words from notes and practice questions whose evidence overlaps it. A search returns source passages and location suggestions. It exposes neither worked solutions nor practice grading criteria. The first search uses the entire question and consumes one tool call. It requires no model call. The indexes use the same description and observation limit. The answering model chooses the remaining calls. During training and in the ordinary tool comparison, the agent has no index.

The index uses all available practice questions, including rounds beyond the subset used for training. Commerce has 5,324 such questions and OpenBot has 6,804. The adapter and index therefore have different exposure. The comparison estimates the value of giving this adapter access to the complete external asset. A comparison under identical study volume would require a different control.

**Cost of study.** The two training stages consumed 58.52 and 60.90 million sequence tokens for Commerce and 118.83 and 86.82 million for OpenBot. These counts include context tokens masked out of the loss. Together with the recorded calls for notes, question writing, student attempts and teacher responses, the [logged components](study-usage.json) would cost about $148 and $217 respectively at [uncached list prices](https://tinker-docs.thinkingmachines.ai/tinker/models/models_and_pricing/). These figures are partial. Historical logs do not assign every worked answer, practice grading call or retry to the final method. Some logged attempts were discarded. Discounts, free service, caching and exploratory experiments can all change the actual bill. A deployment that already has this material can construct either lexical index locally.

## Evaluation design

**Development and selection.** We selected the two-stage system after many experiments on 162 questions across Commerce and OpenBot. We froze the existing samplers, notebook material, code snapshots and inference settings before selecting a separate 100-question panel. The unit of evaluation is a question. Three responses to the same question measure sampling variation and are averaged together.

**Replication panel.** The reserve contained 192 unused drafts by GPT-6.2 Astra, written before selection of the final system in separate copies of the pinned code. Of the reference programs, 96 from Commerce and 76 from OpenBot passed the offline checks. GPT-6.1 Terra independently reviewed each usable question and rubric against source and execution evidence. A separate grading pass scored the reference answer, an unrelated reference and a response written without repository access. We required scores of at least 85, at most 25 and at most 40, respectively. After review and controls, 68 Commerce and 65 OpenBot questions remained. We sampled 50 from each, balancing 12 topics per repository with deterministic tie-breaking and excluding pairs with excessive evidence overlap. The writers and reviewers are models. The experiment has no human adjudication.

No full question was found in the frozen study files. No selected question exceeded 0.043 word-trigram Jaccard similarity with a prior development or practice question. Many questions still concern familiar code. For 36 of the 100, more than 60% of the smaller set of cited source lines also occurs in a prior development question. We repeat the main comparison on the remaining 64. These are fresh questions on two familiar repositories. The panel cannot establish generalization across repositories.

The original and fresh requests are similar in length at 936 and 962 characters on average. The references differ more. The mean number of cited spans rose from 10.38 to 16.19, the number of files from 2.80 to 3.59 and the number of graded claims from 5.81 to 7.90. Mean reference length rose from 1,775 to 3,603 characters. These differences matter for comparisons across panels. Different authors or citation conventions could produce some of them.

**Controls.** At five and twenty calls, we cross the base and adapted models with original tools, raw indexing and studied indexing. Supplying the base model with the studied notebook isolates the value of the external asset. It still requires study. A seventh system uses the base model and a fixed cheatsheet it produced after 50 study calls. Sampling stays at the default settings. The first two budgets use a 65,536-token context, and twenty calls use a one-million-token context with at most 65,536 generated tokens per turn.

**Scoring.** Terra receives the developer question, the final answer, the gold program, the weighted claims and the cited code. It receives no system labels, search traces or costs. For each claim it awards zero, half or full credit. We sum the awarded weights on a 100-point scale. Empty responses earn zero. A mean of 78 represents 78 rubric points per answer. We separately report the fraction of responses receiving 100 points. We repeat grading on the first rollout for both arms of the main comparison. This measures repeatability within one judge.

A rubric can reward an explanation even when its example program fails. We therefore extract the last marked code block, falling back to the last fenced block. We require a repository import, adherence to the project's static rules and a successful offline execution with output. The denominator includes extraction failures. This heuristic can reject a valid program with a different layout or accept an irrelevant program. We report execution separately and show a sensitivity analysis assigning zero to answers that fail this check.

**Compute and expertise.** Each response costs its output tokens, including reasoning, plus one sixth of every input token across all turns, including cached tokens. We compute a cost and a score per repository and budget, averaging across all questions and rollouts. Let \(c_j\) and \(s_j\) be these points sorted by increasing cost, \(b_j=\max_{i\le j}s_i\), and \(w(c)=\min(1,3000/c)\). We use

\[
E=\sum_{j=1}^{m} b_j \left[w(c_j)-w(c_{j+1})\right], \qquad w(c_{m+1})=0 .
\]

E2 uses direct and five calls. E3 includes twenty calls as well. We average repository-level expertise equally. This inference measure excludes writing practice material, training and constructing the index. We repeat the calculation charging only for generated tokens as in the original paper. The different questions and tool accounting still preclude a direct leaderboard comparison.

**Short answers.** A system can gain expertise by supplying a cheap, moderately accurate direct answer. We test how much of that gain survives a stronger cheap baseline. All three direct systems receive the same brevity instruction. We compare unrestricted generation with a hard 3,000-token weighted limit. A third variant starts the model directly in the visible answer channel under the same limit, charging the two format tokens as input. An additional exploratory variant asks for explicit, labeled predictions of each outcome. Standard curves keep the original direct point. Sensitivity curves include the alternate direct points with their observed costs. We never pick responses by their grades.

**Uncertainty.** We draw 10,000 bootstrap replicates of questions within each repository, retaining all responses and system pairings for each question. We recompute both cost and credit inside each draw. We also resample whole topics within repositories. Intervals are percentile intervals conditional on these repositories, study corpora, single training runs and judge. Our main decision rule requires an estimated gain of at least three points over the matched plain index at five calls and a two-sided 95% question interval whose lower endpoint exceeds zero. We also check whether the new mean retains the historical 77.81 within five points. We treat additional contrasts as descriptive.

## What a repository-blind model can infer

The original blind screen often produced abstentions. For the selected questions its mean was 1.76 points. We asked independent Terra sessions to make concrete predictions, explicitly labeled as guesses, without access to code. The mean rose to **40.66** (95% interval 38.49 to 42.90), with 38.48 on Commerce and 42.83 on OpenBot. The original screen selected questions for a low score on its own prompt. The generation instructions and effort also differed. This comparison describes two procedures and cannot isolate a prompt effect. Terra is a different model from the answering agent.

On 46 questions this stronger blind response received at most 40. We report a separate analysis on those questions. This distinction matters for interpreting closed-book credit. A model can earn points by applying general programming knowledge or inferring likely behavior from the scenario. The paired comparisons between studied and unstudied Inkling under the same inference procedure are the evidence for the benefit of study.

## What the first search retrieves

We replayed the question as a search query without generating an answer. Each entry is the percentage of reference spans with at least half their lines on screen, averaged first over spans within a question. The last column gives the cumulative value after requesting five pages for the unchanged query. An actual agent can change its query or read files. These are retrieval results, independent of the answer grades.

| Text used to rank source windows | Commerce, page 1 | OpenBot, page 1 | Mean, page 1 | Mean, pages 1–5 |
|---|---:|---:|---:|---:|
| Source and paths | 0.97 | 5.31 | 3.14 | 8.71 |
| Production code only | 4.96 | 11.71 | 8.34 | 22.86 |
| Production code with file and window rankings | 5.38 | 10.15 | 7.77 | 25.49 |
| Source plus notes | 9.72 | 18.15 | 13.93 | 29.47 |
| Source plus practice questions | 28.99 | 41.93 | 35.46 | 65.10 |
| Notes and practice questions through round two | 29.28 | 40.79 | 35.03 | 64.29 |
| All notes and practice questions | 29.27 | 42.88 | 36.07 | 64.77 |
| Same writing rotated within each file | 11.38 | 15.60 | 13.49 | 34.44 |
| Same writing shuffled across locations | 0.96 | 1.28 | 1.12 | 5.53 |

Practice questions supplied most of the retrieval improvement. The precise association between words and source lines mattered. Moving bundles of writing to other indexed windows in the same file removed most of the advantage. Permuting the text separately within the two types of writing removed the rest. We averaged three deterministic permutations of each kind. In a supplementary source-only comparison we restricted search to production code, then combined file and passage ranks by summing reciprocal ranks with offset 60. The same passages and display limits apply. These controls cover lexical search only.

The panel cites files for which the model has notes in 97.9% of spans on average. We tested a simulated gap by removing the writing from a quarter of files at a time, retaining all source. We counted each cited span only in the run where its file had lost the writing. No such span appeared in the first five pages. This is a stress test of competition between expanded and unexpanded files. It combines different rankings across spans and gives no estimate of answer quality on naturally uncovered files. [Complete retrieval results](retrieval.json)

[Construction and supplementary checks](methods.md) · [Analysis plan](protocol.md) · [Reproduction](../../studybench/experiments/confirm/README.md)

## What training changes on fresh questions

The adapter answers with the same ordinary tools and call limits as the base model. The table reports points per answer, mean cost in weighted tokens and E3. The questions, visible repository and graded claims are held fixed across systems. The cheatsheet is the sole extra input in its row.

| System | Direct | Five calls | Twenty calls | E3 |
|---|---:|---:|---:|---:|
| No study | 27.44 @ 27,485 | 37.94 @ 19,676 | 74.92 @ 81,151 | 7.16 |
| Cheatsheet | 30.28 @ 43,590 | 48.79 @ 32,835 | 77.04 @ 99,987 | 5.31 |
| Trained | 25.10 @ 3,291 | 51.50 @ 21,957 | 71.43 @ 73,043 | 27.62 |

**With five calls, training gained 13.56 points over the base model** (95% paired interval 10.05 to 16.95). The gains were 9.53 and 17.59 on Commerce and OpenBot respectively. The aggregate gain over the cheatsheet was 2.71 (−0.86 to 6.31), with opposite signs across repositories. Training used 12% more weighted tokens than base here. Equal tool budgets still allow different amounts of reasoning and different numbers of tokens per read.

Training lost 2.33 points (−4.60 to −0.09) to the base model on direct answers and 3.48 (−6.03 to −0.91) at twenty calls. The gap to the sheet was 5.18 direct and 5.61 at twenty. At twenty calls neither comparison clears a three-point noninferiority margin. The results support a budget-specific accuracy gain.

The five-call gain over base persisted after resampling whole topics (9.71 to 17.35). It was 12.76 on the 64 questions with lower evidence overlap (8.70 to 16.84) and 15.79 on the 46 hardest for the stronger blind forecast (10.56 to 21.04). These checks reduce two concerns about the measured effect. They leave open whether it generalizes beyond these codebases.

## Why expertise can rise as accuracy falls

The usual direct answer of the base model costs more than its five-call answer and earns less. In contrast, the trained model produces a reasonably useful answer very close to the 3,000-token anchor. It can therefore gain more expertise by answering quickly than by improving a twenty-call answer. Charging only generated tokens gives E3 of 11.95 for base, 8.66 for the cheatsheet and 30.11 for the adapter.

| Direct policies available | Base | Sheet | Trained | Difference to base |
|---|---:|---:|---:|---:|
| Original, E3 | 7.16 | 5.31 | 27.62 | +20.46 [17.99, 22.85] |
| Add brief, cap and visible start | 22.77 | 18.48 | 29.65 | +6.88 [5.49, 8.83] |
| Also add labeled predictions | 25.85 | 22.24 | 29.65 | +3.80 [2.44, 5.80] |
| Remove all direct policies | 7.16 | 5.31 | 8.29 | +1.14 [0.57, 1.71] |

A hard cap alone leaves 56% of base answers and 92% of sheet answers empty while hidden reasoning consumes the budget. Starting directly in the visible answer channel and requesting explicit predictions gives base 20.44 points at 2,111 tokens. That cheap point helps even though it is below base accuracy on the usual direct policy. With all short policies available to both systems, about 81% of the original expertise advantage disappears. The original E3 measures a real advantage at the default settings. Its magnitude depends strongly on which cheap inference policies are offered to each model.

We also [decomposed the change](decomposition.json) by replacing the base costs with the trained costs at each budget, then replacing scores. We repeated the calculation in reverse order. Averaging both orders allocates 19.94 points (17.35 to 22.39) to cost and 0.53 (−0.56 to 1.55) to scores. The components sum to the E3 difference before rounding. The mixed points are hypothetical. This is a description of the metric, with no guarantee of attaining a system's scores at another's costs.

## Accuracy at a shared average budget

Imagine a service that can spend an average of 20,000 weighted tokens per request. It can answer some requests cheaply and spend more on others. How much accuracy could each system deliver? We use the same seven policies for each system, including the four short answers. Within each repository we find the highest mean credit at or below the limit by mixing any two policies. The assignment is random and independent of the question. For example, on Commerce the trained model can use five calls 70.7% of the time and ordinary direct answers otherwise. On OpenBot it can use twenty calls 5.6% of the time and five calls otherwise.

| Mean budget | No study | Cheatsheet | Trained | Trained minus no study | Trained minus sheet |
|---|---:|---:|---:|---:|---:|
| 10,000 | 28.54 | 25.52 | 35.34 | +6.80 [5.03, 8.94] | +9.82 [7.93, 12.33] |
| 20,000 | 37.98 | 35.87 | 48.11 | +10.13 [7.14, 13.18] | +12.24 [9.47, 15.15] |
| 40,000 | 50.24 | 51.93 | 58.31 | +8.07 [5.56, 10.41] | +6.38 [3.35, 9.51] |
| 80,000 | 73.77 | 68.86 | 71.43 | −2.34 [−4.86, 0.18] | +2.57 [−0.01, 5.11] |

The gain over no study at 20,000 is much larger on OpenBot (17.67) than Commerce (2.59). At 80,000 the base model can nearly always use twenty calls, and the advantage disappears. These are interpolations of observed means, chosen and evaluated on the same questions. They can be optimistic. Each paired resample refits the mixtures. Individual responses can exceed the limit. The analysis is exploratory and leaves the original expertise metric unchanged.

## Does training still help under the same search assistance?

At five calls, base weights with a raw index score 50.07. The trained agent with ordinary tools scores 51.50, a difference of 1.43 (−2.27 to 4.97). Giving both agents the raw index reduces the training effect by 13.50 points (9.33 to 17.58). Giving both the studied index reduces it by 16.77 (12.23 to 21.29). The base weights now have access to a product of study. This is a comparison of how each model uses the same help.

**The original index comparison passed, but its absolute score fell.** With trained weights, adding study terms to the index raised credit from 50.13 to 60.27, a gain of 10.14 (6.85 to 13.50). Both repositories improved. Regrading 200 first responses changed that subset's gain from 12.38 to 12.74. With base weights the same intervention gained 13.41 points, reaching 63.48. The trained system's 60.27 (56.62 to 63.80) missed its 72.81 retention threshold. The change from the original 77.81 was −17.55 (−21.84 to −13.37). The panels differ in composition as well as prior exposure.

**Displayed evidence helps interpret the interaction.** Under ordinary tools, the trained model sees 45.7% of reference spans by five calls. The base model sees 15.6%. Their difference falls to 2.20 points (−1.36 to 5.80) with the shared raw index and to 0.95 (−2.38 to 4.41) at twenty ordinary calls. At twenty calls, switching from raw to studied indexing adds 1.36 points (−0.96 to 3.64) for the trained model. Giving it the studied index at both tool budgets changes E3 by 0.11 (−0.25 to 0.49).

These results fit an account in which training helps the agent reach useful code sooner. The shared automatic search also changes the first action and subsequent histories. The adapter practiced with ordinary tools, so a changed interface could disadvantage it. Equivalent coverage does not imply equivalent understanding. We cannot attribute a causal share of the training effect to a specific skill.

## Do the programs run?

In direct answers, the trained model reproduced 45.7% of distinctive reference identifiers compared with 8.1% for base and 24.4% for the sheet. We count identifiers present in both the reference and cited source but absent from the question. This gain coexists with lower direct credit. Remembering local names may help a program import the right objects without ensuring that it demonstrates the requested behavior.

| System | Full credit | Eligible | Runs | Credit if failures earn zero |
|---|---:|---:|---:|---:|
| Base, five | 1 | 30 | 11 | 1.75 |
| Trained, five | 0 | 144 | 59 | 11.37 |
| Base, twenty | 22 | 44 | 20 | 5.47 |
| Trained, twenty | 15 | 141 | 57 | 14.46 |

Each row contains 300 answers. The fraction passing the entire screen rose by 16.00 percentage points (11.00 to 21.33) at five and 12.33 (7.00 to 18.00) at twenty. Among programs that reached the runtime, 57/141 trained and 20/44 base programs passed at twenty. Eligibility itself depends on the answer. A repository import in an unexpected format, or a change to the import path, can fail the static rules. Across all 5,100 checks the latter rule initially rejected 975 Commerce answers. These results show greater compliance with this environment. They give limited evidence about functional correctness in general.

## An example of what the score measures

On the receipt question in the introduction, the order lookup records the identifiers found on the receipt even when the customer asks about another product. The next rule checks the product in the customer's question against the updated session. A separate control asks about the difference between a general policy request and the terms actually sent to the storefront. The rubric distributes credit across these behaviors. It can reward the correct order of operations even if an answer misses the arguments of the second call.

With five ordinary calls, the base model displayed 5.9% of the cited spans and earned 17.3 points on average. The trained model displayed 37.3% and earned 45.5 points. With twenty calls, both covered more than 90% of the cited spans and scored above 80. With five calls and the same studied index, the two models saw similar fractions of the evidence (41.2% and 39.2%) and earned very different scores (61.8 and 31.8). This illustration is from the fresh development panel. Each number averages only three responses. It illustrates why displayed evidence alone is an incomplete measure of answer quality.

## A common ceiling on five-call answers

After seeing the five-call results, we tested a 20,000 weighted-token ceiling. We charged the original search trajectories and the new prompt. We told the agent its remaining allowance and regenerated only the final response. The first variant left reasoning enabled. The second started in the visible answer channel. The original expertise calculation uses neither variant.

| Search | Base | Trained | Base, visible | Trained, visible |
|---|---:|---:|---:|---:|
| Ordinary | 25.96 | 30.84 | 32.87 | 49.37 |
| Raw index | 26.34 | 31.55 | 43.92 | 47.07 |
| Studied index | 28.84 | 31.29 | 54.98 | 60.20 |

With the usual start, 709 of 1,800 responses had no answer. Training with ordinary tools gained 4.89 points (0.53 to 9.18), with opposite signs across repositories. Starting visibly eliminated empty answers, although 443 responses reached the cap. Training then gained 16.51 points with ordinary tools (12.86 to 20.17), 3.15 with raw indexing (0.11 to 6.17) and 5.21 with studied indexing (2.51 to 7.85). Automatic search still narrowed the advantage. The shared studied index now favored the trained model. The sign of this comparison depends on how answers are generated.

A common ceiling leaves room for differences in actual cost. With a visible start, ordinary tools cost 10,005 tokens on base weights and 13,217 on trained weights. The ceiling was imposed after the searches, so the agent could not adapt its earlier actions to this allowance. We treat this comparison as exploratory.

## The cost of preparing a repository

The expertise metric begins when a question arrives. A team deciding whether to train also pays to prepare the repository. To illustrate the scale, price every prompt token at $0.15 per million, every generated token at $0.50 per million and every training token at $0.75 per million, with no caching. Divide the logged study cost by the difference in per-answer inference costs. The table shows how many similar requests would be needed to recover that logged amount at the measured token rates. Each comparison holds the type of request and answering instructions fixed. It leaves answer quality unconstrained.

| Policy | Commerce | OpenBot |
|---|---:|---:|
| Original direct | 12,676 | 17,312 |
| Direct with a brevity instruction | 76,210 | 119,410 |
| Five calls | No savings | 167,536 |
| Twenty calls | 16,605 | 30,653 |

With five calls on Commerce, the trained model gained 9.53 points while costing about $2.54 more per thousand answers. With twenty calls in both repositories, the model saved tokens while losing credit. At the default direct setting, the trained model answered more cheaply on both repositories. A simple brevity request made the cost difference far smaller. These figures describe a hypothetical paid deployment. Actual rates can differ, the smaller endpoints were free for our evaluation, and the study logs are incomplete. A code change could require more study before a team reaches any of these volumes. The table does not establish a financial return at equal quality.

## Testing a targeted correction

If training mostly helps an agent find code, an alternative is to train specifically on what a piece of code does. We built controlled exercises from Inkling's own working programs. Each varied one input, imported the real repository and returned a scalar. We required reproducible outputs in both input orders and an observable change after editing one condition in a disposable copy. This screens for dependence on the implementation. It cannot prove that a single line explains the whole behavior.

Of 959 setups, 720 were in scope and had a candidate condition. Inkling produced 667 successful interventions, which reduced to 444 distinct source locations after deduplication. We reserved primary files by hash and split the inputs at each decision into nonoverlapping practice and transfer pairs before asking the two-stage student to predict. Each side contained a changed and an unchanged pair. The pretest returned 107 unreadable predictions, 165 correct predictions and 172 readable errors. We could use 110 errors for training. The other 62 were on 33 reserved files.

On each of those 62 decisions we asked about two fresh inputs at a time. We repeated this three times for the changed and unchanged pairs under five conditions. Every call saw the program. The model had no tools. We required exact agreement with both interpreter results, including type. Unreadable responses earned zero. Estimates average within decisions and equally across the two repositories. The 95% intervals resample primary files within repositories.

| Prompt addition | Exact pair | Changed | Unchanged | Mean input |
|---|---:|---:|---:|---:|
| None | 31.67 | 25.15 | 38.18 | 403 |
| One example from the selected pair | 34.45 | 28.34 | 40.56 | 434 |
| Pair designated before prediction | 39.75 | 35.52 | 43.99 | 454 |
| Pair on which the student erred | 44.69 | 43.07 | 46.31 | 455 |
| Cited implementation | 74.53 | 75.22 | 73.84 | 2,324 |

The selected pair gained 10.24 percentage points over one example (4.47 to 14.79). Against a pair chosen before observing the student's mistake the difference was 4.94 (−0.76 to 10.04), zero on Commerce and 9.88 on OpenBot. The two pair choices coincided on 32 decisions. On the remaining 30 the gain was 9.13 (0.18 to 18.30). Even in this favorable setting we have limited evidence that selecting mistakes improves on two ordinary examples.

The difference in recognizing whether the two outcomes changed was only 2.58 points over one example (−3.99 to 7.99). Exact predictions can improve through familiarity with output values or formats. Access to the actual source provided a much larger gain. The [predefined rule](../contrast/protocol.md) qualified the selected pair for a training experiment.

## Teaching the correction

For each study location we asked the base model to describe the scenario, choose up to four consecutive lines including the condition and explain each measured output. A separate Inkling call reviewed the explanation against the implementation and the executions. We copied the quoted lines directly from the repository. One OpenBot lesson failed after two revisions. We removed the affected decision from both conditions.

From the same two-stage parent we made two separate continuations per repository. One used the pair containing a prediction error. The control used the pair designated before observing the prediction. Both covered the same 39 Commerce and 70 OpenBot decisions, with identical lessons on 45 of the 109. The rest differed in actual examples and associated prose. Each decision supplied a joint question, two single questions and a question with the order reversed. Each included the real calling program. The target was a short recall of the relevant lines, the rule and its consequences. We applied loss only to that prefix.

We mixed two copies of each view with five original training examples per decision. The replay covered closed-book answers, search actions, note recall and teacher actions and reasoning at both budgets. It was identical across both arms. We excluded pretested setup identifiers and reserved primary files from replay. Shared dependencies and earlier exposure to the underlying repository remain possible. We continued for three epochs at an initial learning rate of 0.0001 with batches up to 60,000 tokens. Commerce took 91 and 90 updates in the selected and ordinary conditions. OpenBot took 173 in each.

The selection rule required a direct gain of at least three points on the new panel, no decrease in E3, losses of at most three points at each tool budget and corroboration on the original development questions. The ordinary condition served as an active control. It was ineligible for selection. A separate diagnostic asked about reserved inputs without any examples. That diagnostic had no role in selecting a system.

**Example.** A merchant report combines a revenue series and an order series. Revenue covers week 23. The student predicted that the report would carry week 23 whether orders covered week 23 or week 31. Running the code showed a difference. The report omits its period when the two series disagree. The correction teaches this comparison. The ordinary lesson uses weeks 27 and 28, which both lead to an omitted period. Both quote the same condition. Across 109 lessons, selected pairs have two different returns in 64 cases and ordinary pairs in 48. Choosing mistakes can also expose more possible outputs.

## What this adds to earlier studies

Several lines of work already target repository preparation. [Libra](https://arxiv.org/abs/2607.00016) improves catalogs using synthetic queries and failed navigation attempts. [JET](https://arxiv.org/abs/2611.22539) shortens training trajectories when the evidence suffices. [Code-QA-Bench](https://arxiv.org/abs/2605.29277) separates questions answerable from code from questions requiring documentation. [SemCoder](https://arxiv.org/abs/2406.01006) uses training on program semantics, and [Hasanov et al.](https://arxiv.org/abs/2604.20917) study execution prediction and changes to inputs. These precedents make the individual components a weak basis for a novelty claim.

[Oskooei et al.](https://arxiv.org/abs/2608.01507) compare two ways of finding evidence in a repository and trace failures to the transfer of information between agents. [FINDER](https://arxiv.org/abs/2611.35455) diagnoses where a web research agent goes wrong and stores corrective lessons for use in context. We ask a related question about what persists in model weights. We hold external tools fixed, give each reader the same recorded evidence and offer both systems the same cheap ways to answer. The prediction exercises further distinguish seeing an example while answering from training on the lesson in advance.

## References

Li, J. X., Battle, R. and Khattab, O. [Machine Studying: A System-Level Reframing of Continual Adaptation from Declarative Corpora](https://openreview.net/pdf?id=e7duOnFgL7). See also the [authors’ discussion](https://jacobxli.com/blog/2026/machine-studying/).

Samuel, V. et al. (2026). [Studying Without a Syllabus: Task-Agnostic Environment Preprocessing](https://arxiv.org/abs/2609.10824). arXiv 2609.10824.

Talaei, S. et al. (2026). [Scaling Proactive Compute: When Agents Anticipate the Task](https://arxiv.org/abs/2612.00191). arXiv 2612.00191.

Nogueira, R. et al. (2019). [Document Expansion by Query Prediction](https://arxiv.org/abs/1904.08375). arXiv 1904.08375.

Huang, S. et al. (2024). [ExCS: Accelerating Code Search with Code Expansion](https://www.nature.com/articles/s41598-024-73907-6). Scientific Reports 14, 29166.

Caumartin, G., Chen, T.-H. and Costa, D. E. (2026). [Retrieval-Oriented Code Representations in Agentic Bug Localization](https://arxiv.org/abs/2607.11046). arXiv 2607.11046.

Peng, J. et al. (2026). [SWE-Spot: Building Small Repo-Experts with Repository-Centric Learning](https://arxiv.org/abs/2601.21649). arXiv 2601.21649.

Cai, S. et al. (2026). [SWE-QA-Pro: A Representative Benchmark and Scalable Training Recipe for Repository-Level Code Understanding](https://aclanthology.org/2026.findings-acl.837/). Findings of ACL.

Zhao, X., Chiu, A. and Wang, G. (2026). [Libra: Training the Environment for Agentic Information Retrieval](https://arxiv.org/abs/2607.00016). arXiv 2607.00016.

Choi, Y., Han, T. and Lee, S. (2026). [JET: Just-Enough Exploration Tuning for Efficient Tool-Calling Agents in Repository-Level Question Answering](https://arxiv.org/abs/2611.22539). arXiv 2611.22539.

Zhang, J. et al. (2026). [Code-QA-Bench: Separating Code Reasoning from Documentation Memorization in Repository-Level QA](https://arxiv.org/abs/2605.29277). arXiv 2605.29277.

Ding, Y. et al. (2024). [SemCoder: Training Code Language Models with Comprehensive Semantics Reasoning](https://arxiv.org/abs/2406.01006). arXiv 2406.01006.

Hasanov, E. et al. (2026). [The Path Not Taken: Duality in Reasoning about Program Execution](https://arxiv.org/abs/2604.20917). arXiv 2604.20917.


Rafiei Oskooei, A. et al. (2026). [Deep Agentic Search for Repository-Level Code Question Answering: An Empirical Study](https://arxiv.org/abs/2608.01507). arXiv 2608.01507.

Li, Y. et al. (2026). [FINDER: Studying and Repairing What Test-Time Learning Changes in Deep-Research Agents](https://arxiv.org/abs/2611.35455). arXiv 2611.35455.
