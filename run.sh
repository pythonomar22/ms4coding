#!/usr/bin/env bash
# Inkling 2 Mini, no-study and cheatsheet baselines, on all four codebase exams.
# Generation and grading are separate steps.
#
#   ./run.sh                      generate the full run -> runs/main/ (resumes if interrupted)
#   ./run.sh smoke                generate 1 question x 1 rollout per cell -> runs/smoke/
#   ./run.sh <name> [flags]       generate a custom run, e.g. ./run.sh dspy-only --codebases dspy
#                                 (flags: see `uv run python -m studybench.run -h`)
#   ./run.sh grade runs/<name> [--judge codex:gpt-6.1-terra] [--concurrency 64]
#                                 grade every ungraded trial -> runs/<name>/grades/<judge>/
#   ./run.sh report runs/<name> [--judge ...]
#                                 accuracy, cost and expertise -> runs/<name>/grades/<judge>/summary.md
#   ./run.sh bench                ramp request concurrency to find the rate limit
#   ./run.sh practice <stage> <codebase...> [flags]
#                                 practice environments (see `uv run python -m studybench.practice -h`)
#   ./run.sh train <codebase> --run <name> [flags]
#                                 on-policy self-distillation on the practice tasks (see `... -m studybench.train -h`)
#   ./run.sh train-dashboard      live training dashboard (Trackio, local) at http://127.0.0.1:7860
#   ./run.sh train-validate <codebase> --name <label> [--model tinker://...]
#                                 a model on the held-out practice tasks, direct and k5
#   ./run.sh study <codebase>     the model writes its study material: notes on every source unit, then a practice
#                                 exam and its answers with the right code in view -> runs/study/<codebase>/
#   ./run.sh sft <codebase> --run <name>
#                                 supervised study on that material (the defaults are the recipe)
#                                 -> runs/train/<name>/<codebase>/ (a LoRA)
#   ./run.sh recall <codebase> --name <label> [--model tinker://...]
#                                 closed-book recall of studied and held-out facts, and the tokens it takes
#   ./run.sh search-probe <codebase> [--model tinker://...]
#                                 the share of each question's evidence the model's opening move reads (no grading)
#   ./run.sh study-work <codebase>  worked answers to the practice exam: programs that assert, write-ups made after
#                                 the run, a short working as the thinking -> runs/study/<codebase>/worked.jsonl
#   ./run.sh study-index <codebase>  the symbol index: every public definition's lines, opening lines and import
#                                   line (no model; `sft --sources notes,exam,index` studies it)
#   ./run.sh study-moves <codebase> --model tinker://... --label NAME
#                                 a studied adapter's own opening moves on its practice questions (for sft --alternates)
#   ./run.sh self-test <codebase> --round R [--model tinker://...]
#                                 an adapter sits a practice round it has not studied; marked without a judge
#   ./run.sh search-rl <codebase> --run NAME --from-state tinker://...
#   ./run.sh exam-rl <codebase> --run NAME --from-state tinker://...
#                                 policy gradient on whole practice answers, marked by the base model itself
#                                 policy-gradient study of the opening move (reward: evidence shown less a price a read)
#   ./run.sh devset <codebase...> write the strict development questions (Terra via codex) -> devsets/b/
#   ./run.sh pooled --arm "f2=runs/dev-f2-e90,runs/dev-b-f2-e90;runs/dev-f2s-e90,runs/dev-b-f2s-e90" --arm ... --reference f2
#                                 recipes over every development set, codebase and seed, with the milestone check
#   ./run.sh frontier --arm "name=runs/a:nostudy,runs/b:nostudy" --arm ...
#                                 expertise of systems run at several efforts, with intervals over questions
#   ./run.sh examine <name> --exam dev|dev-b|test <codebase>=<tinker://checkpoint> ...
#                                 answer an exam with each codebase's studied adapter at default effort, grade,
#                                 and compare with the baseline runs at that effort
# An exam run takes --exam test|dev|dev-b (the exams, or the development questions) and --effort E.
set -euo pipefail
cd "$(dirname "$0")"
uv sync -q --all-groups  # every group (train, resume): a sync must never remove what a running job imports

case "${1:-main}" in
  grade)  shift; exec uv run python -m studybench.grade "$@" ;;
  report) shift; exec uv run python -m studybench.report "$@" ;;
  bench)  shift; exec uv run python -m studybench.bench "$@" ;;
  practice) shift; exec uv run python -m studybench.practice "$@" ;;
  train)  shift; exec uv run --group train python -m studybench.train "$@" ;;
  train-dashboard) shift; exec uv run --group train python -m studybench.train.dashboard "$@" ;;
  train-validate) shift; exec uv run --group train python -m studybench.train.validate "$@" ;;
  study)  shift; cb="$1"; shift
          uv run --group train python -m studybench.train.study_notes "$cb" "$@"
          uv run --group train python -m studybench.train.study_exam "$cb" write --per-group 9
          uv run --group train python -m studybench.train.study_exam "$cb" write --width 5 --per-group 8
          exec uv run --group train python -m studybench.train.study_exam "$cb" answer --samples 2 ;;
  sft)    shift; exec uv run --group train python -m studybench.train.sft "$@" ;;
  recall) shift; exec uv run --group train python -m studybench.train.recall "$@" ;;
  search-probe) shift; exec uv run --group train python -m studybench.train.search_probe "$@" ;;
  study-work)  shift; exec uv run --group train python -m studybench.train.study_work "$@" ;;
  study-forward) shift; exec uv run --group train python -m studybench.train.study_forward "$@" ;;
  study-index) shift; exec uv run --group train python -m studybench.train.study_index "$@" ;;
  study-moves) shift; exec uv run --group train python -m studybench.train.study_moves "$@" ;;
  self-test)   shift; exec uv run --group train python -m studybench.train.self_test "$@" ;;
  search-rl)   shift; exec uv run --group train python -m studybench.train.search_rl "$@" ;;
  exam-rl)     shift; exec uv run --group train python -m studybench.train.exam_rl "$@" ;;
  devset) shift; exec uv run --group train python -m studybench.devset "$@" ;;
  frontier) shift; exec uv run python -m studybench.frontier "$@" ;;
  pooled) shift; exec uv run python -m studybench.pooled "$@" ;;
  examine) shift; exec uv run --group train python -m studybench.train.examine "$@" ;;
  *)      name="${1:-main}"; shift || true
          uv run python -m studybench.clone
          exec uv run python -m studybench.run --run "$name" "$@" ;;
esac
