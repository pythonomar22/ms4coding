# Machine Studying for Coding Agents

[Paper](paper/main.pdf) · [Figures and appendices](paper/README.md) · [Numerical supplement](paper/numerical-supplement.zip) · [Exam questions](testsets/) · [Training code](studybench/train/)

We let Inkling 2 Mini study a repository before seeing any questions. It writes practice problems from the source, runs its solutions and learns to search from the files it chooses to open. We train one adapter per repository.

On both coding exams in [StudyBench](https://openreview.net/forum?id=e7duOnFgL7), the base model earned more credit on average at every tool-call limit. The adapter spent far fewer reasoning tokens answering without tools. That made it affordable at budgets where none of the base model’s policies fit.

| StudyBench | No tools | Up to 5 calls | Up to 20 calls | Expertise |
|:--|--:|--:|--:|--:|
| Inkling 2 Mini | 27.1 | 48.4 | 70.4 | 10.9 |
| With a repository adapter | 23.1 | 45.0 | 63.3 | 25.8 |

The first three columns show mean rubric scores. Expertise averages the best affordable mean score over inference budgets. Each exam gets equal weight. The [budget breakdown](paper/main.pdf#page=6) shows where the advantage reverses.

## Reproduce the results

From the repository root, run this with Python 3.11 or newer. It uses the standard library and the included grades and token counts. No credentials, GPU or model calls are needed.

```sh
python3 paper/analysis/headline.py
```

This reproduces the table, the budget breakdown and the results on the four project exams. To check the full analysis, run the following with [uv](https://docs.astral.sh/uv/).

```sh
uv run --no-project --python 3.12 --with numpy==2.5.5 python paper/analysis/check.py
```

The [data dictionary](paper/analysis/README.md) explains the measurements and how to regenerate the figures. The [paper build](paper/README.md#rebuilding) uses the checked-in tables and vector figures.

## Experiments

| Step | Code and records |
|:--|:--|
| Construct the exams | [Question sets, source commits and licenses](testsets/README.md) · [Construction and review](paper/main.pdf#page=12) |
| Generate practice problems | [Source graph](studybench/practice/graph.py) · [Units](studybench/practice/units.py) · [Notes](studybench/train/study_notes.py) · [Exercises](studybench/train/study_exam.py) |
| Verify solutions | [Worked answers](studybench/train/study_work.py) · [Program execution](studybench/practice/sandbox.py) · [Mutation tests](studybench/practice/mutation.py) |
| Train an adapter | [Training examples](studybench/train/study_set.py) · [Search demonstrations](studybench/train/study_teach.py) · [Supervised fine-tuning](studybench/train/sft.py) |
| Run and grade an exam | [Agent](studybench/agent.py) · [Tools](studybench/tools.py) · [Rubric grader](studybench/grade.py) · [Expertise](studybench/expertise.py) |

We used the four project exams during development. The training procedure was fixed before the reported evaluation on the released DSPy and OpenClaw questions. Earlier experiments had already used those questions for model selection. [Appendix A](paper/main.pdf#page=12) gives the evaluation history.

## Running the code

The experiment harness uses Python 3.13 and the dependencies in `uv.lock`. Run the tests from the repository root.

```sh
uv run --frozen --isolated --python 3.13 --group train --with pytest python -m pytest -q tests
```

See the [experiment guide](docs/README.md) for new model runs, the training settings and the development experiments. The repository includes the numerical records used in the paper. Raw model conversations, local checkpoints and credentials stay outside Git. The [archive](archive/) contains the two earlier drafts.
