> Earlier draft. See the [current paper](../../paper/main.pdf) for the results and the [current analysis](../../paper/analysis/) to reproduce them.

# Machine Studying for Coding Agents

[Anonymous ICML manuscript](main.pdf) · [LaTeX source](paper-source.zip) · [Numerical supplement](numerical-supplement.zip) · [Data dictionary](analysis/README.md) · [Evidence and audit limits](../../docs/manuscript-audit.md)


## How to read the results

The central observation is easiest to see on the 50 released StudyBench questions. The adapter scores lower on average at each call limit, yet its expertise rises from 10.9 to 25.8. The base agent spends more on a closed-book answer than on a five-call answer. The adapter gives up some credit for a much cheaper answer. Raising the minimum budget from 3,000 to 30,000 weighted tokens changes its estimated advantage on StudyBench from +14.9 to −5.4 points.

The planned comparison on 100 Commerce and OpenBot controls holds the adapter fixed and adds notes and practice questions to a source index. At five calls this raises its score by 10.14 points [6.85, 13.50] at a 23% higher mean cost. Its score of 60.27 falls short of the retention threshold of 72.81. The base agent with the same expanded index scores 63.48.

Two exploratory comparisons help explain the advantage over the base agent. Giving both agents a shared source index cuts the five-call lead from 13.6 points to 0.1 [−2.6, 2.8]. Under standard search, adding inexpensive closed-book policies cuts the expertise lead from 20.5 points to 6.9. A fourth option, added after a blind prediction exercise, brings it to 3.8, an 81% reduction overall. [Appendix F.5](main.pdf#page=29) combines the two comparisons and tests how much the result depends on which policies are available.

A second way to compare the agents is to fix the score. At a target of 50 points out of 100 in each control repository, we estimate that the adapter saves 45.2% of the base agent's inference cost with standard tools. With a common source index both agents need about 24,100 weighted tokens per request on average. The fitted adapter cost is 12.3% higher on Commerce and 17.6% lower on OpenBot. These estimates allow each agent to mix policies at random, using a different mix on each repository. Appendix B prices the same target at uncached rates. With standard tools, the estimated savings offset recorded study costs after about 12,700 Commerce requests and 10,600 OpenBot requests. Both intervals for savings include zero with a shared source index.

[Appendix G.1](main.pdf#page=30) describes a failed attempt to improve accuracy by teaching 134 repaired final answers. The twenty-call score fell by 9.8 points on 162 development questions. In the final turn the median visible answer grew by 47% and the median reasoning length fell by 70%. This experiment changed the supervision for both the answer and the end of reasoning.

[Appendix H](main.pdf#page=32) asks whether a correction helps on new inputs to the same code. Showing two correct outputs instead of one improved exact pair accuracy by 10.2 percentage points. The advantage over two examples chosen before the agent made its mistake was uncertain. Training on corrections lowered closed-book scores by 5.3 points and raised the mean cost from 3,291 to 14,461 weighted tokens. Both continuations performed poorly, so we kept two training stages. The [practice protocol](../../docs/contrast/protocol.md) and [selection rule](../../docs/contrast/continuation.md) describe the later use of the controls for this decision.

[Section 8](main.pdf#page=8) asks how to improve accuracy once an agent has found the right code. In two short reinforcement learning runs, the agent could retrieve different code on every attempt. One run lowered mean five-call cost by 6.3% on 83 Commerce development questions. Its score changed by +0.17 points [−2.69, 2.95]. The proposed experiment would hold the search history fixed and score solutions on tests prepared during study. A second question is how to divide study time between new exercises and old mistakes as a repository changes.

Three qualifications matter when citing these numbers.

- The 200 project questions informed development. Appendix A documents the prior exposure. The independently written StudyBench questions also concern familiar repositories. We do not estimate transfer to new repositories.
- The matched-budget analysis and the between-agent index comparisons are exploratory. At an average allowance of 20,000 weighted tokens, the estimated adapter advantage changes from 10.13 to 0.45 points with a common source index. A cap on each response is a different experiment. Appendix F gives both results and tests the choice of policy on held-out topics.
- The retrieval replay isolates which annotations lead to the right code. The practice-question index alone reaches 35.5% first-page coverage and the full index reaches 36.1%. Only the source and full indexes have answer scores on these 100 controls. [Appendix E.3](main.pdf#page=22) gives scores for all four annotation choices on the 162 earlier development questions. The common-evidence analysis in Appendix E also allows the agents to see different surrounding material.

## Which records are included?

The main analysis uses 19,650 responses, plus 3,600 previously generated final turns under a common ceiling. The [analysis plan](../../docs/confirmation/protocol.md) and [construction notes](../../docs/confirmation/methods.md) describe how we chose the controls. We reanalyzed saved measurements and replayed the first retrieval queries. The revision used no new model calls, training, grading or execution of trial programs.

The development results reuse observations across analyses. The [data dictionary](analysis/README.md#observations) identifies these overlaps.

- The 162-question comparison uses 7,290 trials for five systems at three budgets. Another file contains 5,607 records for varying guides, indexes and final answers. This includes a completed [reader diagnostic](main.pdf#page=31) on 249 openings from the first-stage Commerce adapter. A separate [fixed-history experiment](../../docs/confirmation/reading-plan.md) on the 100 controls has only 963 of 1,200 grades and remains excluded.
- The self-assessment comparison uses 3,486 saved grades covering [execution checks](../../docs/pooled/2026-12-04-rl40.json), [cost-weighted grades](../../docs/pooled/2026-12-05-rl-expertise.json) and [supervised training on selected answers](../../docs/pooled/2026-12-07-taught7-best.json).
- The third-stage comparison pairs 3,744 additional responses with 2,358 earlier ones. The latter include 900 responses from the main controls and 1,458 responses from the development comparison.

## StudyBench and follow-up work

[Machine Studying](https://openreview.net/forum?id=e7duOnFgL7) defines the benchmark and expertise. See the [released questions](https://huggingface.co/datasets/jacobli/studybench) and [authors’ essay](https://jacobxli.com/blog/2026/machine-studying/). Section 3 distinguishes the published supervised baseline from the essay’s proposal to study without a larger teacher.

A search of the [October 2026 full-text snapshot](https://huggingface.co/datasets/woog/open-text-detector-papers/blob/main/README.md) of 42,344 public ICLR 2027 submissions covered the benchmark, paper title, author names and OpenReview identifier. Checking the matching passages and references identified five manuscripts that cited the original paper. Two use StudyBench for evaluation, with different agents and budgets from this study. Their scores are unsuitable as direct baselines.

| Manuscript | How it uses the work |
| --- | --- |
| [Scaling Proactive Compute](https://arxiv.org/abs/2612.00191) | Evaluates StudyBench and compares a reusable study trace with retrieval. We cite the public preprint. Appendix C borrows its weighting of budget doublings while retaining our input charges and observed policy means. |
| [Test-Time Self Improvement by Scaling Unsupervised World Internalization](https://openreview.net/forum?id=agspVpI0sT) | Reports StudyBench results with and without tools. U-WIN trains a full model on notes and practice trajectories without filtering for success. Section 2 compares its approach to ours. The paper is cited as an anonymous submission. |
| [Studying Without a Syllabus](https://arxiv.org/abs/2609.10824) | Studies preparation before seeing tasks and reuse of fixed resources across solvers. |
| [Studying from Trajectories](https://openreview.net/forum?id=6NWlPIrBhQ) | Uses earlier interactions to generate focused exercises on AppWorld. |
| [On the Fragility of Self-Improving Agents](https://openreview.net/forum?id=st9i6DXgw7) | The submission discusses StudyBench in its review of agent evaluation. Its experiments vary the order of tasks and repeat the process of improving an agent through memory. |

The archive represents one snapshot. Related preprints found separately include [Librarian Agents](https://arxiv.org/abs/2610.22273) and [Recursa](https://arxiv.org/abs/2611.04035), both of which cite the original paper and study other tasks. [StudyLoop](https://samadsyed.com/blog/2026/studyloop/) and [The Library and The Lab](https://raw.works/machine-studying-the-library-and-the-lab/) describe experiments on the released coding tasks in project reports. [Understanding a Law Firm through Study](https://engram.com/blog/legal-agents-with-memory) describes combining training, notes and search on legal tasks.

## Build and verify

From the repository root, run

```sh
# Compile using saved table rows and vector figures, then package both archives.
./archive/draft-2/build.sh --fast

# Re-export data, replay retrieval, verify the analysis and regenerate all figures and tables.
./archive/draft-2/build.sh

# Reconcile the main exports with local trial files, grades and training records.
python3 -B archive/draft-2/scripts/check_records.py

# Also reconstruct the supervised targets using the project's training dependencies.
PYTHON_DOTENV_DISABLED=1 uv run --no-sync python -B archive/draft-2/scripts/check_records.py --filters

# Check the numerical results independently of LaTeX.
uv run --no-project --with numpy python archive/draft-2/analysis/check.py
```

The quick build uses Python 3 and either pdfLaTeX with BibTeX or Tectonic. The two local record checks require the private run files. The optional `--filters` check needs the training dependencies installed in the project environment. The complete build also needs uv, NumPy, the pinned repository checkouts, local questions and run files, and the stored analysis records. It writes its output in this directory. For a standalone build, expand `paper-source.zip` and follow `README.txt`. For standalone numerical checks, expand `numerical-supplement.zip` and follow `README.md`.

Edit [main.tex](main.tex), [appendix.tex](appendix.tex) and [refs.bib](refs.bib) for prose and references. The [figure generator](scripts/figures.py) writes vector graphics directly in TikZ. Change [analysis](analysis/analyze.py), [tables](scripts/tables.py) and [sensitivity calculations](scripts/sensitivity.py) before regenerating numerical content.
