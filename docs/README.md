# Experiment guide

To reproduce the paper’s estimates from saved scores and token counts, start with the [offline analysis](../paper/analysis/README.md). The steps below describe how to collect new responses. They use external services and can incur charges.

## Evaluation

Run commands from the repository root. The [runner](../run.sh) uses Git, uv and Python 3.13. Generation needs `TINKER_API_KEY` in the environment or a local `.env` file. The default grader uses a signed-in Codex CLI. Check the [model identifiers and grader](../studybench/config.py) before running, since access to the original endpoints may change.

This example answers one released DSPy question with the base model, grades the answer and summarizes the run. The runner prepares the pinned repository checkouts in `codebases/` on first use. Generation and grading write to `runs/`. Use a new run name when changing settings.

```sh
./run.sh dspy-example --exam original --codebases dspy --conditions nostudy \
  --budgets direct --limit 1 --rollouts 1 --concurrency 1
./run.sh grade runs/dspy-example
./run.sh report runs/dspy-example
```

The [exam index](../testsets/README.md) lists the available repositories. Use `--exam original` with `--codebases dspy,openclaw` for StudyBench. The default `--exam test` selects the four project exams. `direct` disables tools, while `k5` and `k20` allow up to five and twenty calls. The example above checks the configuration on a single question. The [reported comparison](final-results.md) uses three trials per question, different context limits by budget and a separate adapter for each repository.

## Training

The [training procedure](../paper/main.pdf#page=2) and [Appendix B](../paper/main.pdf#page=17) specify the data mixture, supervision masks, optimization and compute. The [experiment record](final-results.md#what-was-examined) lists the settings of both stages, including the OpenClaw sampling limits.

1. [Build a graph](../studybench/practice/graph.py) of definitions and references in each repository. [Group source files](../studybench/practice/units.py) into units and use the model to [write exercises](../studybench/train/study_exam.py) about linked units.
2. [Execute the proposed programs](../studybench/train/study_work.py) and construct [training examples](../studybench/train/study_set.py) for recall, file selection and solving exercises. The original [runtime setup](../studybench/practice/setup.sh) and [sandbox](../studybench/practice/sandbox.py) target macOS. The sandbox runs model-generated programs. Review the isolation and dependency requirements before running this step.
3. [Train the first adapter](../studybench/train/sft.py). On new practice problems, let it open files and [collect continuations](../studybench/train/study_teach.py) from the base model. Continue training on selected search turns and reasoning prefixes mixed with examples from the first stage.

Full training requires regenerating the practice records and obtaining model access. The paper’s [analysis files](../paper/analysis/) contain the saved measurements for checking results. They omit trained weights, service handles and raw conversation logs.

## Prior experiments

The [experiment log](tried.md) describes the development runs. The [control study](confirmation/protocol.md), [error-correction study](contrast/protocol.md) and [transfer study](transfer/protocol.md) have separate analysis plans. See the [experiment code](../studybench/experiments/) for individual methods.

Earlier reports refer to the original local run names, commit hashes and lab notebook. Those references document when a decision was made. The shared repository starts from a clean snapshot and excludes the lab notebook and run directories. The two private sampler identifiers in [the control study manifest](confirmation/inputs.json) have been removed.
