# What did the model learn by studying a repository?

Initial research review · 11 December 2026 · Inkling 2 Mini · [Evidence and methods](review/evidence.md) · [Original proposal](review/protocol.md)

**Historical recommendation.** This review predates the [100-question replication](confirmation/report.md). The [new manuscript](confirmation/manuscript.md) compares training under identical ordinary tools. Both models receive the same search assistance in a separate experiment. The earlier recommendation below is retained to document how the research question changed.

**Start writing. Freeze the two-stage adapter trained at five and twenty calls, with one notebook search counted against the budget. Stop the broad search over training recipes.** The best use of the next evaluation is to find out whether the extra accuracy from self-written search terms survives on fresh questions. I would write an empirical paper about how preparation changes recall, search and answer quality. I would hold a claim of general superiority until there is new evidence.

The most interesting result is a comparison between two ways of using the same study work. In the development data, training helps a lot when the agent must find its own starting point. A plain code index searched with the whole question nearly erases that advantage. Adding the model's writing to the index still helps both the trained and the original model. Meanwhile, closed book, the trained model recalls many repository-specific names and still often gets the behavior wrong.

## The research question

[Li, Battle and Khattab](https://openreview.net/forum?id=e7duOnFgL7) ask whether an agent can use a corpus **before it knows the questions** to become more effective across inference budgets. The [authors' essay](https://jacobxli.com/blog/2026/machine-studying/) stresses that even an expert can consult the material. Its literature experiment separates encountering the right paper from recognizing why it matters. The same distinction is useful here. A studied system can include weights, external assets, tools and an inference policy. Storing the model's self-written questions as search terms fits the definition. A raw index is a critical control for how much the study itself contributes.

Here the downstream genre is known. The agent practices explaining behavior with offline programs. The question instances are withheld from study. This is a StudyBench-style extension with a different model, harness, cost measure and questions. The defensible target is **better answers at a fixed cost on new questions, with the same studied agent still able to benefit from extra time**. I would make the five-call score the primary accuracy outcome, report closed-book and twenty-call scores separately, and keep expertise as an efficiency summary.

## What the four exams establish

Each entry is mean weighted rubric credit out of 100 and mean inference cost in thousands of weighted tokens. These are 200 questions with three answers per system and budget. Cost is output tokens plus one sixth of input tokens. E2 combines closed book and five calls. E3 also includes twenty calls. The earlier recipe here uses five-call teaching. **The long adapter and notebook have no graded four-exam result.**

| System | Closed book | Up to 5 calls | Up to 20 calls | E2 | E3 |
|---|---:|---:|---:|---:|---:|
| No study | 33.79 / 36.1k | 46.87 / 23.8k | 80.04 / 83.8k | 6.10 | 7.30 |
| Cheatsheet | 27.72 / 50.1k | 53.88 / 36.9k | 79.48 / 103.1k | 4.42 | 5.16 |
| Initial training (f2) | 22.30 / 2.7k | 40.68 / 5.9k | — | 31.50 | — |
| Recitation | 27.55 / 3.3k | 37.63 / 4.3k | — | 31.73 | — |
| Recitation plus five-call teaching | 30.31 / 3.3k | 49.37 / 29.1k | 67.01 / 81.7k | 29.52 | 30.19 |

The original efficiency result holds on all four repositories. But the recipe trails no study by **3.48** closed book, trails the sheet by **4.51** at five calls, and trails no study by **13.02** at twenty. Its five-call advantage over no study is +2.50 with a paired 95% interval of −0.51 to +5.43, at higher cost on every repository. The 20-call deficit appears on all four.

**Why E3 can give the opposite impression.** E3 credits the best measured score affordable at each cost, assigning zero below the cheapest measured point. At the project's 3,000-token anchor, a point at 30,000 tokens can affect at most 10% of the total weight. The baselines' direct answers cost more and score less than their five-call answers. The recipe supplies a cheap direct option that adds **24.24 E3 points**. On the same two open-book points alone the recipe earns **5.95**, no study **7.30** and the sheet **5.16**. This sensitivity is specific to this recipe and grid. Recitation and f2 also have cheap open-book answers.

One missing baseline matters more than another small adapter gain. A no-study system that could score **26.40** at a cost of 3,000 on each repository would tie the recipe's E3 while retaining its measured open-book points. That is a break-even calculation. Nobody has established that it can do this. Give every system a real opportunity to finish under the same low budget.

## What changed on the 162 development questions

At five calls the following cells use the same corrected Commerce and OpenBot trials. The first search, when present, uses the entire question and costs one call. The code index and notebook return source text through the same interface.

| Answering weights | Original tools | Plain code index | Index plus self-written notes and questions | Gain from the writing |
|---|---:|---:|---:|---:|
| Base, diagnostic control | 51.60 | 70.48 | 78.13 | +7.64 [5.06, 10.26] |
| Long adapter | 67.36 | 70.50 | 77.81 | +7.31 [4.84, 9.89] |
| Adapter advantage | +15.75 | +0.02 | −0.31 | |

The change in the adapter advantage after adding plain search is **−15.73 points [−19.47, −11.92]**. That is the comparison I would lead with. It suggests the first search supplies much of what the adapter contributed with the original tools. The plain-index intervention includes an extra tool and a scripted opening. The cleaner comparison holds both fixed and changes the indexed text. The writing adds credit on both repositories and both question sets. With long, mean cost moves from 19,723 to 20,032, about 1.6% more. The estimates leave room for smaller weight effects. On claims with every cited line in the first result the adapter holds a small advantage at five calls, with substantial variation by repository on the remaining claims. [See the identical-page comparison](review/evidence.md#where-the-remaining-credit-goes).

| Development system | Closed book | 5 calls | 20 calls | E3 |
|---|---:|---:|---:|---:|
| No study | 33.03 / 20.7k | 51.60 / 17.7k | 88.40 / 72.2k | 10.38 |
| Cheatsheet | 36.05 / 38.0k | 65.58 / 27.0k | 87.88 / 83.2k | 8.08 |
| Long adapter | 36.84 / 2.5k | 67.36 / 18.7k | 86.22 / 59.7k | 42.86 |
| **Long adapter plus notebook** | **36.84 / 2.5k** | **77.81 / 20.0k** | **87.59 / 65.5k** | **43.54** |

The long adapter with the notebook beats the sheet by **12.23** at five calls. It costs 13% more than no study and 26% less than the sheet. At twenty calls its gap to no study is −0.81 [−2.28, +0.60]. That is encouraging, with uncertainty about a small loss. Direct results vary. The long adapter trails the sheet by 4.93 on Commerce and beats it by 6.80 on OpenBot. Calling this a win at every budget would overstate the results.

## Three findings that change what I would try

1. **Names are easier than behavior.** Closed book, the long adapter reproduces 64.6% of the distinctive-format identifiers in both a reference answer and its supporting source but absent from the question. No study reproduces 9.4%. The difference persists against other answers on the same topic. Yet among 56 answers recovering every target on questions with at least three, mean credit is just 51.83. One Commerce answer named all seven targets and scored 12.5. It picked the first item ID where the code compares the lengths of the first matches of different patterns. Knowing which function to invoke leaves a real decision to learn.
2. **The notebook helps where it has something to say.** The first page covers 54.1% of cited spans, versus 10.2% for raw search. Reassign the study writing within each file and most of that advantage disappears. Remove the keys from a file but leave its code available and its cited spans disappear from the first five notebook pages in a simulated coverage gap. This matters because nearly every development span is in a file with notes. A broad repository can have a very different mix.
3. **More search has diminishing value at twenty calls.** Of the 12.41 points still lost by the long adapter with the notebook, 10.84 concern claims for which every cited line number appeared in tool output. Of those 10.84 points, 9.86 are lost to partial credit. At five calls there is still substantial room to find missing evidence. At twenty, inspect whether the answer checks the right cases, in the right order, with the right state. Some rubrics also demand details the question never fixed.

## One study method worth a bounded attempt

**Practice two nearly identical cases that the model confuses.** Start with its own working programs. Keep the repository and setup fixed. Change one input or piece of state, check both outcomes against the real code, and ask the model to identify the shortest source passage that explains the difference. Include pairs whose result stays the same. Favor cases where the model already knows the names yet predicts the wrong outcome. Train only a short evidence-and-consequence step, protecting the long adapter's search and final reasoning.

For example, a selection rule can stop at the latest user message even when it contains no text. A useful pair changes only that message from text to an image, leaving the earlier text and assistant turn intact. Scoring both cases catches a model that always falls back to an older message. This illustrates the method. Development examples must stay out of study.

This is a hypothesis. The repository has tried contrasts, mutation checks, quoting and verified programs separately. The change is **selecting a demonstrated confusion and teaching the smallest distinction that fixes it**. First compare a correction against ordinary practice on untouched self-written cases under identical evidence. If that fails, stop before training. The [protocol](review/protocol.md) specifies controls and stopping decisions. If only one evaluation is affordable, use it on the frozen system.

## Publication decision

**There is a credible empirical paper here.** A focused workshop paper or preprint can report the four-exam efficiency result, the failure to keep scaling, and the exploratory mechanism study. I would want an independent replication before arguing for a general method at a main conference. A possible title is *What Does a Coding Agent Learn by Studying? Recall, Search, and Accuracy Across Inference Budgets*.

The contribution has to be narrow. [Document expansion](https://arxiv.org/abs/1904.08375) and [ExCS](https://www.nature.com/articles/s41598-024-73907-6) already add predicted queries to documents and code. [Scaling Proactive Compute](https://arxiv.org/html/2612.00191v1) already studies advance preparation on StudyBench and reports a strong dense retrieval control. The opportunity is the **measured interaction of trained weights, self-written retrieval keys and inference budget**, plus evidence showing where each helps. I found no basis for a priority claim.

Before submitting, disclose prior exam access and the corrected OpenBot runs, separate rubric credit from runnable code, report empty answers and study costs, and test the strongest alternative explanations. If the seven-point increment goes away on fresh questions, publish that boundary alongside the efficiency finding. Another leaderboard search would make the evidence harder to trust.

[Detailed audit, related work and reproducibility](review/evidence.md) · [Proposed tests and stopping rules](review/protocol.md) · [Aggregate results](review/results.json)

## A possible abstract for the current evidence

Can an agent study a repository before seeing a developer's question and then use the code more effectively when answering? We compare adaptation of model weights with indexing the agent's own notes and practice questions. On four repository exams totaling 200 questions, a recitation and self-teaching procedure raises cost-weighted expertise from 7.3 to 30.2, largely by producing a cheap closed-book answer. With twenty tool calls it trails the untreated model by 13.0 rubric points. We investigate the gap on 162 development questions across two repositories with an adapter also taught from longer trajectories. With five calls, its 15.8-point advantage over the base model drops to 0.02 when both open with the same source search. Indexing self-written study material then adds 7.3 points for the adapter and 7.6 for the base model. These results motivate evaluating repository study separately for what agents can recall, which evidence they find, and what they do with it.
