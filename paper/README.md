# Machine Studying for Coding Agents

[Read the paper](main.pdf) · [Plain text](reading-copy.txt) · [LaTeX source](paper-source.zip) · [Numerical supplement](numerical-supplement.zip) · [Data dictionary](analysis/README.md)

The main text takes eight pages in the anonymous ICML review format. The [impact and AI disclosure statements](main.pdf#page=9) and references follow. The [appendix contents](main.pdf#page=12) and PDF bookmarks link to the supporting experiments.

## Reading the paper

On both released StudyBench coding exams, the base model scores higher on average at each tool-call limit. Its cheapest policy allows five calls. Fine-tuning shortens reasoning without tools enough for the adapter to answer at budgets below the mean cost of any base policy. These budgets account for the entire gain in expertise. The base model leads on average over the remaining budgets.

| Question | Evidence |
| --- | --- |
| How did we write 50 questions per repository? | [Cart example](main.pdf#page=3), [candidate selection](main.pdf#page=13) and [comparison with StudyBench](main.pdf#page=14) |
| Why use a different procedure for practice? | [Source of supervision](main.pdf#page=17), [repository graph](main.pdf#page=18) and [exercise generation and overlap with exams](main.pdf#page=19) |
| How do the programs run and what do their tests catch? | [Practice environments](main.pdf#page=20) and [two programs run against the same edits](main.pdf#page=21) |
| What does Inkling train on? | [Two stages](main.pdf#page=2), [training targets](main.pdf#page=22), [teacher supervision](main.pdf#page=23) and [loss curves](main.pdf#page=24) |
| What happened on the 30 DSPy and 20 OpenClaw questions? | [Scores and uncertainty](main.pdf#page=5), [matched topics](main.pdf#page=30) and [scores by repository](main.pdf#page=31) |
| What changed with longer demonstrations? | [Training stages](main.pdf#page=6), [compute](main.pdf#page=24) and [paired differences](main.pdf#page=32) |
| Why do score and expertise disagree? | [Budget ranges](main.pdf#page=6), [reasoning length](main.pdf#page=7), [worked example](main.pdf#page=26) and [uncertainty by range](main.pdf#page=27) |
| Does the ranking depend on the budget or the price of reading? | [Minimum budget](main.pdf#page=8), [token prices](main.pdf#page=28) and [other budget distributions](main.pdf#page=29) |
| What if we use the adapter for recall and the base model for search? | [Retrospective comparison](main.pdf#page=7), [checkpoint choices](main.pdf#page=33) and [call limits chosen on another exam](main.pdf#page=34) |
| Could the base model answer more cheaply? | [Separate controls](main.pdf#page=35), [alternative prompts](main.pdf#page=39) and [matched mean budgets](main.pdf#page=42) |
| When does preparation pay for itself? | [Costs and break-even estimates](main.pdf#page=25) and [matching answer quality](main.pdf#page=44) |
| What else did we try? | [Training variants](main.pdf#page=47), [self-assessment](main.pdf#page=49) and [learning from execution errors](main.pdf#page=50) |

The project exams informed development. We fixed the training procedure before the reported StudyBench evaluation. In earlier work the released questions had already informed model selection. The [evaluation history](main.pdf#page=12) records these uses. The checkpoint comparisons reuse the saved responses. The additional prompts and indexes were tested on separate questions about Commerce and OpenBot.

## Editing

Edit [main.tex](main.tex) for all the prose, equations, captions and appendix sections. Edit [refs.bib](refs.bib) for references. The ICML template controls typesetting.

The [analysis](analysis/analyze.py) feeds the [table generator](scripts/tables.py), [sensitivity calculations](scripts/sensitivity.py) and [plotter](analysis/figures.py). Edit the generator for any data in `generated/`. The [packager](scripts/package.py) expands those rows into a single `main.tex` in the source archive. It checks for missing or unreferenced tables, figures and bibliography entries.

## Rebuilding

For the scores and costs in Figure 1 and Table 2, and the budget breakdown in Figure 5, run the following from the repository root. [This script](analysis/headline.py) needs only the Python standard library (3.11 or newer). It computes the thresholds and both contributions in Section 6.1 from individual trial costs and grades, then checks its calculations against `results.json`.

```sh
python3 paper/analysis/headline.py
```

Use the quick build for edits to the text. It requires Python 3 and either pdfLaTeX with BibTeX or Tectonic. It verifies the [figure checksums](figures/manifest.json) against the archived plots and inputs before compiling. It does not rerun the analysis.

```sh
./paper/build.sh --fast
```

The [reading copy](reading-copy.txt) contains the main text, equations, impact statement and AI disclosure, with the figure and table captions collected at the end. See the PDF for plots, tables, references and appendices. After a pdfLaTeX and BibTeX build, the [converter](scripts/reading_copy.py) uses `main.aux` to resolve cross-references and author–year citations. Regenerate the copy with

```sh
python3 paper/scripts/reading_copy.py > paper/reading-copy.txt
```

The full build is for the authors. It needs experiment records and pinned code snapshots that are absent from this checkout. It runs offline with a populated uv and TeX cache. The record checks use Python 3.13 and the locked project dependencies in isolated environments. The numerical analysis and plotting use Python 3.12, NumPy 2.5.5 and Matplotlib 3.11.2. With pdfLaTeX on the path, the build redraws the figures through PGF. With Tectonic alone, it verifies and includes the saved PDFs. Both builds produce `main.pdf` and the two archives. Neither calls a model or grading service.

```sh
./paper/build.sh
uv run --no-project --with pymupdf python -B paper/scripts/check_release.py
```

To work without the private logs, unpack [paper-source.zip](paper-source.zip) and follow its `README.txt`. In a separate directory, unpack [numerical-supplement.zip](numerical-supplement.zip) and follow its `README.md`. That archive includes the response measurements, statistical tests and plot code. It excludes model weights, private session text, raw prompts, replies and repository source. It supports reanalysis of saved trials. Training and grading new responses require additional materials.

## Checking the original records

The commands in this section require the authors’ local run directories. For a clean checkout, use the [numerical checks](analysis/README.md#full-analysis).

The first command below works with the numerical supplement alone. Its [data dictionary](analysis/README.md#exam-overlap) also shows how to reproduce Table 18 from the anonymous counts. The other commands require local records. The last three use the research environment.

```sh
uv run --no-project --python 3.12 --with numpy==2.5.5 python -B paper/analysis/check.py
python3 -B paper/scripts/exams.py
python3 -B paper/scripts/check_records.py
PYTHON_DOTENV_DISABLED=1 uv run --no-env-file --no-sync python -B paper/scripts/check_records.py --filters
PYTHON_DOTENV_DISABLED=1 uv run --no-env-file --no-sync python -B paper/scripts/practice_records.py --reindex
PYTHON_DOTENV_DISABLED=1 uv run --no-env-file --no-sync python -B paper/scripts/replay_training.py
```

The full build uses the saved graphs. [Reindexing](scripts/practice_records.py) also parses the pinned sources in memory, checks the resulting edges and unit boundaries and regenerates `source_groups.csv.gz` and `practice_overlap.csv.gz`. [Training replay](scripts/replay_training.py) checks the filtered mixture against the logs and compares the training subset with `trained_overlap.csv.gz`. Use `--save-overlap` to regenerate the latter file.

The optional [Commerce check](scripts/replay_commerce.py) runs the two archived programs from Figure 10 in the original macOS sandbox. It checks the repository revision, tracked files and program hashes first. Both paper builds use the saved outcomes. To compare them with fresh executions on the local installation, run

```sh
PYTHON_DOTENV_DISABLED=1 uv run --no-env-file --no-sync python -B paper/scripts/replay_commerce.py
```

[Exam reconstruction](scripts/check_construction.py) takes `--archive /path/to/generation-checkout`. It replays selection and revision and compares the six exam files. The optional `--sessions /path/to/state_5.sqlite` checks the model and effort for the matching thread IDs in read-only mode. [Token recounting](scripts/retokenize.py) requires the pinned tokenizer and saved closed-book responses. Use `--output` to write a separate comparison file.

The original plans cover [control questions](../docs/confirmation/protocol.md), [question construction](../docs/confirmation/methods.md), [reading a shared search history](../docs/confirmation/reading-plan.md), [error correction](../docs/contrast/protocol.md) and [checkpoint selection](../docs/contrast/continuation.md). The [earlier audit](../docs/manuscript-audit.md) describes the previous draft. The new replay reconstructs the OpenBot inventory at training time.

## StudyBench and follow-up work

[Machine Studying](https://openreview.net/forum?id=e7duOnFgL7) defines the benchmark and expertise. See the [released questions](https://huggingface.co/datasets/jacobli/studybench) and [authors’ essay](https://jacobxli.com/blog/2026/machine-studying/). Section 7 distinguishes the published supervised baseline from the essay’s proposal to study without a larger teacher.

The previous draft records a search of the [October 2026 full-text snapshot](https://huggingface.co/datasets/woog/open-text-detector-papers/blob/main/README.md) of 42,344 public ICLR 2027 submissions for the benchmark, paper title, author names and OpenReview identifier. Checking the matching passages and references identified five manuscripts that cited the original paper. Two use StudyBench for evaluation, with different agents and budgets from this study. Their scores are unsuitable as direct baselines.

| Manuscript | How it uses the work |
| --- | --- |
| [Scaling Proactive Compute](https://arxiv.org/abs/2612.00191) | Evaluates StudyBench and compares a reusable study trace with retrieval. We cite the public preprint. Appendix C borrows its weighting of budget doublings while retaining our input charges and observed policy means. |
| [Test-Time Self Improvement by Scaling Unsupervised World Internalization](https://openreview.net/forum?id=agspVpI0sT) | Reports StudyBench results with and without tools. U-WIN trains on notes and practice trajectories. Section 7 compares its supervision with ours. The paper is cited as an anonymous submission. |
| [Studying Without a Syllabus](https://arxiv.org/abs/2609.10824) | Studies preparation before seeing tasks and reuse of fixed resources across solvers. |
| [Studying from Trajectories](https://openreview.net/forum?id=6NWlPIrBhQ) | Uses earlier interactions to generate focused exercises on AppWorld. |
| [On the Fragility of Self-Improving Agents](https://openreview.net/forum?id=st9i6DXgw7) | The submission discusses StudyBench in its review of agent evaluation. Its experiments vary the order of tasks and repeat the process of improving an agent through memory. |

The archive represents one snapshot. Related preprints found separately include [Librarian Agents](https://arxiv.org/abs/2610.22273) and [Recursa](https://arxiv.org/abs/2611.04035), both of which cite the original paper and study other tasks. [StudyLoop](https://samadsyed.com/blog/2026/studyloop/) and [The Library and The Lab](https://raw.works/machine-studying-the-library-and-the-lab/) describe experiments on the released coding tasks in project reports. [Understanding a Law Firm through Study](https://engram.com/blog/legal-agents-with-memory) describes combining training, notes and search on legal tasks.
