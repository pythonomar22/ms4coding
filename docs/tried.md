# Development experiments

Each entry records the motivation, intervention and outcome of an experiment. Unless stated otherwise, scores are from the Commerce and OpenBot development sets, with three trials per question and GPT-6.1 Terra grading the responses. Brackets give paired 95% intervals over questions. For the final evaluation, see the [paper](../paper/main.pdf).

Reference points (closed-book / 5 calls / 20 calls): no study 33.0 / 51.6 / 88.4; cheatsheet 36.0 / 65.6 / 87.9;
the recipe (recitation, then distillation with the teacher's rows at five calls) 37.5 / 68.6 / 83.2; the same
with rows at twenty calls too ("long") 36.8 / 67.4 / 86.2.

## Tool budgets

### What worked: the notebook (12-10)

The codebase cut into 15-line windows; a window is found by its own text and by the notes and practice questions
the model wrote about its lines (BM25, no model at search time, nothing new generated or trained). It is a
fourth tool, `search_notebook`; every tool-budget trial opens with one scripted search on the question itself,
which counts as a call. Nothing is offered closed-book.

| 5 calls | no index | an index no study wrote | the notebook |
|---|--:|--:|--:|
| the unstudied model | 51.6 | 70.5 | 78.1 |
| the adapter ("long") | 67.4 | 70.5 | 77.8 |

- The long adapter with the notebook: 36.8 / 77.8 / 87.6. At 5 calls +10.5 [+8.1, +13.0] over itself and +12.2
  [+9.5, +15.2] over the cheatsheet; at 20 calls level with both baselines (-0.8 [-2.3, +0.6], -0.3).
- The keys taken apart (unstudied model, 5 calls): code text alone 70.5; plus the notes 74.1; plus the practice
  questions 76.7; both 78.1. The studied keys are worth 7.6 [+5.1, +10.3] over a plain index; a plain index is
  worth 18.9 over the paper's no-study baseline. **The plain-index row has to be shown with any notebook result.**
- Why it works: the gain is aim. Share of a question's deciding lines on screen after 5 calls: no study 28%,
  cheatsheet 52%, the adapter 66%, with the notebook 77-79%. One search result alone shows 53-55% (10% with code
  text as the only key).
- Dose: with a random 30% / 10% / 5% of the practice questions as keys, one result shows 48% / 41% / 34% of the
  deciding lines (all of them: 54%; none: 28-37%).
- Wording: with each development question rewritten by the unstudied model (shorter, or in another voice), one
  result shows 50-53% against 53-55%.
- With an index searched first, the adapter and the unstudied model score the same at 5 and 20 calls. The
  weights' part of the system is the closed-book answer and its cost (2,500 tokens against 20,000).
- Not known: how much carries to exam questions written by a person, and to code the study did not cover (the
  notes and practice questions cover 34% of commerce's lines of code and 19% of OpenBot's).

### Tried around the notebook, and closed

| Idea | Why it was reasonable | Result | Why it failed |
|---|---|---|---|
| A map of the codebase in the prompt (one line a studied unit, from the notes' summaries) | A longer version of the cheatsheet | The long adapters: closed-book 34.3 against 36.8 (-2.6 [-4.8, -0.4]); 5 calls 66.8 on commerce (+1.3), 39.4 on OpenBot (-29.9) | It does not help the adapter place its recall; it costs 11,000-22,000 tokens on every call; on OpenBot it pushes tool results out of the 64K window. It cannot be built for a large repository at all |
| The practice exam's answer points shown beside the code (a second scripted call) | With all the code on screen, most lost credit is things the answer never asserts; the points read like a check-list | Unstudied model, 5 calls: 76.4 against 78.1 (-1.7 [-3.6, +0.1]); against a second result of code -2.7 [-4.3, -1.0] | The points take a call's worth of code off the screen (74% of deciding lines against 79-83%) |
| Two or three search results scripted, not one | Five results show 81-87% of the deciding lines | 79.1 and 78.8 against 78.1 (+1.0 [-0.5, +2.5]) | Models already ask for what they need after one result; within noise |
| The answer points as extra keys | They name the code's own identifiers | One result shows 49-52% against 53-54% | They dilute the questions' text, which is what matches |
| The nearest practice questions vote for their own evidence lines | Exact spans, not fixed windows | 52-56% in one result; no better | Same information, ranked the same |
| A result made of what the shown code refers to (the code graph) | 92% of missed deciding files are neighbours of code on screen | 60-61% after two calls, against 68-73% with a second search result | The neighbours are many; the search's next result is better aimed |
| Training the adapter to read what the search missed (`study_teach --notebook --aimed`, `study-recite2-nb`, commerce, $37) | The last place the weights could add accuracy at a tool budget; for a practice question the missed lines are known | 5 calls 73.8 against 77.7 (-3.9 [-6.1, -1.7]); 20 calls +0.3 | It learned the move (213 of 249 second turns), and what it reads from memory shows less (73.9% of deciding lines) than what the untrained adapter reads by itself (77.3%). Two readers had also found a fifth of the taught places unrelated to their question: a practice question's evidence lists such lines |
| A check-list at the head of the taught final turn (`sft --taught-points`) | Omissions are the largest loss once the code is on screen | Not trained | Two readers: in four final turns of eight the teacher's reasoning doubts or contradicts the list above it (the list is the practice question's, the reasoning was written without it); 8 of 74 points wrong |

## Closed-book

### What worked (12-11)

- **Quoting the source** (`sft --code 120 --code-rounds 6`): every practice question's closed-book thinking quotes
  its deciding lines from the files, under their places, instead of reciting the notes' facts. A stage from the
  first stage's state (`study-recite2-code`, $37; `study-recite-ob-code`, $69): commerce **37.2 against 31.2, +6.1
  [+3.4, +8.8]**; OpenBot 36.4 against 35.2, +1.2 [-1.6, +4.0]; both +3.7 [+1.7, +5.7]. 5 calls (no notebook)
  +4.4 and +3.3. Why: the score follows the share of deciding lines quoted word for word (commerce: none 25.3,
  under half 37.3, half or more 53.6; OpenBot 23.5, 38.5, 49.2); 71-76% of quoted lines are real lines of the
  file named.
- **(Set aside by the user on 12-11: "forget temperature". Kept here as a measured result, not part of any
  system.) A lower sampling temperature, chosen by the system itself** on a practice round it has not studied
  (`study_decode`). The long adapters choose 0.6: 41.5 against 36.8, +4.7 [+2.9, +6.4] (no study 33.0, cheatsheet
  36.0). The quoting adapters at 0.6 and 0.3 (not self-chosen: no unstudied practice round was left for them):
  43.8 and 46.0 on both codebases (quoted lines true to the file on commerce: 76% / 87% / 90% at 1.0 / 0.6 /
  0.3). The temperature is the larger part; at a matched temperature quoting is worth about six points on
  commerce and three on OpenBot. The baselines do not gain from a lower temperature (12-07).

- **Its price** (`study-recite2-code-long`, commerce, $57: quoting, then the teacher's rows at five and twenty
  calls, three checkpoints): closed-book 40.1 against the long adapter's 33.9 (+6.1 [+3.0, +9.4]; 44.2 at 0.6),
  but with the notebook 72.8 at 5 calls against 77.7 (-4.9 [-7.3, -2.6]) and 83.8 at 20 calls against 87.5 (-3.7
  [-6.0, -1.5]). Why: after the search it shows less of the deciding code (72.9% against 77.3%; 91.5% against
  96.2%). It asks the notebook again with a few words of its own (44% of its calls), and when it cannot
  (`--notebook-scripted`) it reads from memory and does worse (70.1, 71.1% of the deciding lines). With all the
  code on screen it scores as the long adapter does. A stage that drills places and lines from memory makes the
  adapter search from memory.
- **The order that keeps both** (`study-recite2-long-code`, commerce, free tier): the teacher's rows first, then
  the quoting, with the rows that teach an opening move from memory left out of the last stage. Closed-book 38.3
  against the long adapter's 33.9 (+4.4 [+1.5, +7.1]); 5 calls with the notebook 76.3 against 77.7 (-1.4 [-4.0,
  +1.1]); deciding lines on screen 77.5% against 77.3%. What had cost the search was the opening move from
  memory (several narrow reads at once, no thinking, a fifth failing), drilled for nine epochs in the other
  order. One codebase, one seed; 20 calls not measured.

### Tried and closed

| Idea | Why it was reasonable | Result | Why it failed |
|---|---|---|---|
| The practice questions' own answer points as the recital, for all 5,300 questions (`sft --points 6`, `study-points`, commerce, $46) | 30,000 points written with the code in view and never studied; recalled by hand from the nearest practice questions they are worth +4.2 [+2.0, +6.5] | 29.1 against 31.2 (-2.0 [-4.5, +0.4]) | On an unseen question the adapter writes eleven sentences in the points' manner without their content. The +4.2 was found by likeness outside the weights; inside them it does not come back |
| Twice the practice questions' locations in training (same run) | More question-to-place pairs should sharpen aim | Files named closed-book: 50% of the deciding files against 52%; lines 44% against 45% | The adapter's own aim is saturated; the notebook, which keys the same questions outside the weights, keeps improving with more of them |
| Dense notes as recall and as knowledge (12-05) | Seven times the facts | Closed-book 28.0 against 32.1 (-4.1); 5 calls level | The recital broke: 78% of recited facts matched no studied fact (blends) |
| The right facts handed over (a diagnostic, 12-05) | To find the ceiling | 45.8 with twenty facts aimed by the evidence; nothing with the adapter's own aim | Closed-book is lost on which knowledge to bring, not on having it |

## Twenty calls

| Idea | Result | Why |
|---|---|---|
| The teacher's rows at twenty calls beside those at five (12-10; kept: the "long" adapters) | 86.2 against 83.2, +3.0 [+1.0, +5.0] | The adapter's answer no longer depends on a test having been read |
| The teacher's verified answers as the text of the final turn (12-10) | 76.4 (-9.8 [-12.3, -7.5]); 5 calls -5.7 | Training on 134 repaired answers also changed when to stop reasoning. Median final-turn reasoning length fell from 29,271 to 8,854 characters while median visible answer length grew by 47% ([Appendix G.1](../archive/draft-2/main.pdf#page=30)) |
| The adapter opens, the unstudied model answers (diagnostics, 12-10) | 86.7-88.1 at 20 calls | Ruled out by the user as a system: no unstudied model at the exam |

## Earlier variants whose checkpoints are no longer stored

Commerce, development sets a and b, Terra (closed-book @ tokens, 5 calls @ tokens, E2), recomputed on 12-11
from the graded runs on disk (`runs/dev-<name>-e90`, `runs/dev-b-<name>-e90`) before the checkpoints were deleted:

| Variant | Closed-book | 5 calls | E2 | What it showed |
|---|--:|--:|--:|---|
| study-f2, seed 0 (kept: the first result on the four exams) | 24.2 @ 1,897 | 50.4 @ 4,190 | 43.0 | the reference |
| study-f2, second seed (`study-f2s`) | 21.9 @ 1,982 | 50.0 @ 4,323 | 41.4 | seed noise of a recipe: about 1.5 E2 here, 3-5 on one set |
| recitation, seed 0 (`study-core-recite`) | 30.3 @ 2,534 | 50.0 @ 3,407 | 47.6 | recalling notes before answering raises the closed-book answer by 6-7 over f2 |
| recitation, seed 1 (`study-recite2`; kept: the recipe's first checkpoint) | 31.2 @ 2,459 | 47.7 @ 3,311 | 46.2 | the same, replicated |
| recitation, 5 epochs (`study-recite2-more`; sampler kept) | 32.1 @ 2,532 | 50.4 @ 3,390 | 48.3 | more passes: +1 to +2, the plateau (8 epochs were flat) |
| arm A: f2's answers studied on recitation (`study-recite-f2a`, `-f2a2`) | 29.3, 30.9 | 48.5 @ 4,649, 53.1 @ 4,762 | 41.7, 44.9 | accuracy at 5 calls bought with 1,300 tokens; expertise falls |
| arm B: a second look after the first reads (`study-recite-look`, `-look2`) | 28.1, 29.1 | 49.3 @ 4,912, 49.1 @ 4,602 | 41.0, 42.2 | the gain at 5 calls was not confirmed (+1.5 [-0.7, +3.6]); 1,300-1,600 tokens dearer |

OpenBot: the first distillation stage (`study-recite-ob-taught`, 12-05) scored 38.5 @ 2,378 and 67.2 @ 13,232,
E2 45.7; the recipe's (`study-recite-ob-taught3`, kept) 40.0 @ 2,482 and 69.9 @ 17,406, E2 46.0: studying the
taught rows beside the whole recitation material, not a 300-row replay, kept the adapter's notes.

## Before 12-10 (from the notebook; the checkpoints were deleted on 12-04 and after)

Commerce unless a line says otherwise; development sets a and b, Terra. Each line's numbers are those recorded in
`NOTES.md` under its date; the run names there lead to the graded runs on disk.

| Idea (date) | Why it was reasonable | Result | What it showed |
|---|---|---|---|
| Six policy-gradient runs after supervised training (11-30 to 12-05) | Try rewarding the first search or the complete answer. On 415 five-call answers, the agent agreed with the evaluation judge on the ordering of 79% of pairs separated by at least ten points. | No consistent accuracy gain after 25–40 updates. Two 40-update runs cut closed-book costs by 6–7%. At five calls the score changed by [−0.47 points with execution checks](pooled/2026-12-04-rl40.json) and [+0.17 with cost-weighted grades](pooled/2026-12-05-rl-expertise.json). | Each attempt could retrieve different code. Holding the search history fixed would help isolate what the agent learns about using that code. The separate 12-07 experiment used supervised training on selected answers. |
| The symbol index studied into the weights (11-29) | Programs fail on wrong imports and names | E2 +0.16 [-3.06, +3.01] and +1.81 [-2.34, +5.49] on the two sets; programs that run: 6% before and after even with every import repaired by hand | A program of the adapter's is wrong in several places at once; no single kind of name knowledge makes it run |
| Arm A and arm B (12-01, 12-02) | See the table above | | |
| 273 more verified answers (12-05) | More practice | 29.7 / 47.2 @ 3,792, E2 43.5 against 32.1 / 50.4, 48.3 | More of the same kind of question does not help; aim on unseen questions did not move |
| Dense notes as recall and as knowledge (12-05) | Seven times the facts | See "Closed-book" above | |
| Opening moves that go through the question (`--aims`); the cheatsheet in the adapter's prompt; a recall before the taught reasoning (12-05) | Each a way to improve aim or recall | Negative or not trained (NOTES, 12-05) | Seven trainings of commerce's stage lie between 63.3 and 68.6 at 5 calls: the stage's own noise |
| The second looks studied beside the teacher's rows (12-05) | Read again after the first reads | 5 calls -1.8, E2 -2.4 against the stage | |
| Wider reads (12-05) | More lines a call | 5 calls +1.0, E2 -2.4 | A read is cut at 8,000 characters, so the extra lines do not arrive |
| The adapter's own search tries, chosen by the evidence they found, as a third checkpoint (12-05) | On-policy search with a privileged reward | 5 calls +0.9, E2 -1.4 | Within noise |
| The opening move replaced by its five most-sampled windows (a ceiling, 12-06) | Sampling noise in aim | 54.6 @ 3,799 against 50.5 @ 3,428 (+4.1 [+1.6, +6.6]); deciding lines on screen 67.6% against 56.4% | The one lever found on aim before the notebook; never taught |
| The adapter studying its own answers written at temperature 0.3 (12-06) | Bake the steadier decoding into the weights | Closed-book +2.2, 5 calls +2.2, within noise | A third of the decoding gain; the temperature itself is simpler |
| Eight recitation epochs against five (12-06) | More passes | Closed-book +1.3, 5 calls -1.5, E2 -1.0 | The plateau |
| The adapter's own best answers, ranked by the model as the exam's judge, as study (12-07; at twenty calls 12-10) | Filter by the model’s rubric score | Closed-book -1.4 [-3.6, +0.8], 5 calls -0.8, E2 -1.7; at twenty calls one question in 24 yields a usable row | The ranking is right (first choice of three: 41.1 against 35.2 under Terra), but 5-14% of the answers' programs run under the practice rules |
| Temperature as a study step (12-07) | The paper's harness includes inference policies | See the closed-book experiments above | |

## A fault in the measurements, found and corrected (12-11)

For about five hours a wrapper script had the unstudied model answer OpenBot under run names that said an adapter
answered. It was found from a trial's own `model` field. The OpenBot halves were answered again by the adapters,
the mislabelled trials are kept in `runs/_mislabelled-openbot-unstudied/`, and every figure above is from the
corrected runs. `python -m studybench.experiments.who_answered runs/NAME` reports who answered in a run.

## Replication on new developer questions, December 11

The [replication](confirmation/report.md) used 100 previously unevaluated Commerce and OpenBot questions, the two saved long adapters, the original baselines and matched raw and studied search. It answered two different questions.

- **Absolute accuracy.** The trained system with the studied notebook achieved 60.27 points at five calls, below the 72.81 retention threshold. The old 77.81 was optimistic for the new panel. The questions and reference answers differ across panels.
- **Value of training.** With ordinary tools, training scored 25.10 direct, 51.50 at five and 71.43 at twenty. It gained 13.56 at five over no study, but lost 2.33 direct and 3.48 at twenty. At five the training gain was +0.06 under shared raw search and −3.21 under shared studied search. The index helps the base weights too. The paper treats the notebook as a separate experiment with matched access.

Ordinary-tool E3 rose from 7.16 to 27.62. Adding cheap direct controls to each curve narrowed that gain from 20.46 to 3.80. Capping final turns at the same total budget led to many empty responses. Starting directly in the visible answer removed that problem and changed some comparisons. Keep both results separate from the original policies.

## Practice corrections, December 12

We isolated application decisions in previously working study programs and required a source intervention to change what a run returned. For 62 decisions the student made a readable mistake on reserved files. The [controlled diagnostic](contrast/report.md) found that two examples including a mistake improved exact prediction on other inputs by 10.24 points versus one example, and by 4.94 points versus two ordinary examples. Only the first contrast had a positive lower 95% endpoint. Showing source helped far more. This justified testing a [small training stage](contrast/continuation.md) with a control for the amount of study.

[Training on corrections](contrast/report.md#results-of-the-third-stage) lowered closed-book scores by 5.3 points on the 100 controls and by 4.4 on the 162 earlier development questions. Training on pairs chosen in advance produced a similar decline. We kept the two-stage adapter.
