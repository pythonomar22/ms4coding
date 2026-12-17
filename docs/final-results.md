# Final results: the recipe on the four exams, and on the original StudyBench questions

These are the experiment records as of 12 December 2026. For the current estimates and uncertainty intervals, see the [paper](../paper/main.pdf) and [analysis](../paper/analysis/README.md).

The [manuscript audit](manuscript-audit.md) explains the exposure to earlier evaluation results, differences in
training compute and additional analyses. The figures below are for the 200 project and 50 released questions.
The [additional controls](confirmation/report.md) use a separate set of 100 questions.

## What was examined

**The recipe** (two checkpoints per codebase, one adapter per codebase, Inkling 2 Mini studying by itself):

1. **Recitation**: `sft --rounds 2 --worked --wide-answers --tidy --recite 6`, three epochs.
2. **Distillation.** We resume from the recitation checkpoint and mix earlier examples with new ones.
   On separate practice questions the first-stage adapter makes the opening
   reads. The base model continues from that history with the calls remaining out of five or twenty.
   The five-call archive (`study_teach --label base`) has 712 Commerce, 709 OpenBot, 700 DSPy and
   700 OpenClaw openings. The twenty-call archive (`study_teach --budget 20 --window 1000000
   --exclude base --label long --questions 500`) has 341 DSPy openings and 500 on each other repository.
   We retain complete teacher answers graded at least 0.5 and at least as high as the student when its grade is available.
   Of 3,575 retained records, 47 have no student grade. The [training filters](../archive/draft-2/main.pdf#page=14)
   select later search turns and reasoning prefixes as separate examples. We omit the final answer.
   The training flags are `sft --taught base,long --replay 0 --dose exam-taught=1 --max-tokens 60000
   --epochs 3 --lr 2e-4 --batch-tokens 120000`. OpenClaw uses `--units 1500 --per-unit 3 --per-question 1`.

| codebase | adapter | training run |
|---|---|---|
| commerce | `study-recite2-long-commerce` | `runs/train/study-recite2-long/commerce` |
| OpenBot | `study-recite-ob-long-openbot` | `runs/train/study-recite-ob-long/openbot` |
| DSPy | `study-long-dspy` | `runs/train/study-long/dspy` |
| OpenClaw | `study-long-openclaw` | `runs/train/study-long/openclaw` |

These are local run names. The numerical analysis uses the [recorded measurements](../paper/analysis/README.md#observations) and needs no checkpoints.

**Conditions**, the same for every system: 50 questions an exam, 3 rollouts, default effort (0.9) and default
sampling; closed book and five calls under the free id (64K window), twenty calls under the paid id with at most
65,536 tokens a call and nothing removed from the context; the studied adapter answers by itself at every
budget. Judge: GPT-6.1 Terra on each question's rubric. Token cost = input tokens / 6 + output tokens. E2 is the
expertise of the first two budgets, E3 of the three; intervals are 95% bootstrap intervals over questions, and
differences resample the same questions for both sides.

## Table 1: the four exams (`testsets/`, 200 questions written by us)

| system | direct | k5 | k20 | E2 | E3 |
|---|--:|--:|--:|--:|--:|
| no study | 33.8% | 46.9% | 80.0% | 6.10 [5.70, 6.54] | 7.30 [6.94, 7.71] |
| cheatsheet | 27.7% | 53.9% | 79.5% | 4.42 [4.13, 4.73] | 5.16 [4.90, 5.44] |
| **the recipe** | **30.7%** | **50.4%** | **71.9%** | **28.72 [26.39, 31.28]** | **29.55 [27.24, 32.08]** |
| (the recipe with rows at five calls only, exam looks 10 and 11) | 30.3% | 49.4% | 67.0% | 29.52 | 30.19 |

Accuracy is over all 200 questions; expertise is the mean of the four exams'.

| | direct | k5 | k20 | E2 | E3 |
|---|--:|--:|--:|--:|--:|
| **commerce** | | | | | |
| no study | 38.1% @ 34,812 | 48.7% @ 28,447 | 78.7% @ 93,191 | 5.14 | 6.10 |
| cheatsheet | 29.9% @ 53,524 | 57.3% @ 41,396 | 78.8% @ 102,287 | 4.15 | 4.78 |
| the recipe | 32.3% @ 3,592 | 56.9% @ 32,076 | 74.1% @ 76,148 | 29.25 | 29.93 |
| **OpenBot** | | | | | |
| no study | 28.7% @ 37,564 | 39.4% @ 20,035 | 76.5% @ 83,115 | 5.89 | 7.23 |
| cheatsheet | 25.1% @ 53,095 | 51.9% @ 35,047 | 77.5% @ 98,236 | 4.44 | 5.22 |
| the recipe | 34.6% @ 3,314 | 56.9% @ 22,775 | 72.6% @ 70,207 | 34.23 | 34.90 |
| **DSPy** | | | | | |
| no study | 34.1% @ 42,173 | 54.3% @ 29,497 | 83.1% @ 82,030 | 5.53 | 6.58 |
| cheatsheet | 26.4% @ 53,727 | 58.6% @ 41,685 | 81.4% @ 106,310 | 4.22 | 4.86 |
| the recipe | 31.6% @ 3,508 | 53.0% @ 38,270 | 70.2% @ 87,953 | 28.68 | 29.26 |
| **OpenClaw** | | | | | |
| no study | 34.2% @ 29,667 | 45.1% @ 17,200 | 81.9% @ 76,819 | 7.86 | 9.30 |
| cheatsheet | 29.4% @ 39,970 | 47.7% @ 29,471 | 80.3% @ 105,547 | 4.86 | 5.78 |
| the recipe | 24.5% @ 3,406 | 35.0% @ 27,247 | 70.6% @ 79,158 | 22.73 | 24.08 |

**The recipe's paired differences**, in points:

| against | direct | k5 | k20 | E3 |
|---|--:|--:|--:|--:|
| no study, four exams | -3.1 [-5.2, -0.9] | +3.6 [+0.7, +6.4] | -8.2 [-10.5, -5.9] | +22.2 [+20.0, +24.7] |
| cheatsheet, four exams | +3.0 [+0.7, +5.4] | -3.4 [-6.0, -0.9] | -7.6 [-9.9, -5.3] | +24.4 [+22.1, +26.8] |
| no study, commerce | -5.9 [-9.9, -1.8] | +8.2 [+3.2, +13.3] | -4.6 [-8.6, -0.5] | +23.8 [+19.4, +28.2] |
| cheatsheet, commerce | +2.4 [-2.4, +7.3] | -0.4 [-4.4, +3.8] | -4.7 [-9.2, -0.1] | +25.1 [+20.7, +29.6] |
| no study, OpenBot | +5.8 [+1.6, +10.2] | +17.5 [+11.3, +23.9] | -3.8 [-8.5, +1.0] | +27.7 [+24.4, +31.2] |
| cheatsheet, OpenBot | +9.4 [+5.1, +14.0] | +5.0 [-0.8, +11.0] | -4.8 [-9.6, +0.0] | +29.7 [+26.7, +33.1] |
| no study, DSPy | -2.6 [-7.6, +2.6] | -1.3 [-7.0, +3.9] | -13.0 [-17.0, -9.2] | +22.7 [+18.2, +27.3] |
| cheatsheet, DSPy | +5.2 [-0.4, +10.9] | -5.6 [-10.6, -0.8] | -11.2 [-15.7, -7.0] | +24.4 [+20.1, +28.9] |
| no study, OpenClaw | -9.7 [-13.1, -6.5] | -10.1 [-15.6, -4.7] | -11.3 [-17.0, -5.9] | +14.8 [+8.9, +19.9] |
| cheatsheet, OpenClaw | -4.9 [-8.0, -1.9] | -12.7 [-18.4, -7.2] | -9.7 [-14.8, -4.7] | +18.3 [+12.5, +23.5] |
| the recipe with rows at five calls only, four exams | +0.4 [-0.8, +1.7] | +1.1 [-1.2, +3.4] | +4.8 [+2.5, +7.2] | -0.6 [-3.2, +2.1] |

**What the table supports.**

- **Expertise: four times no study's and nearly six times the cheatsheet's**, clear on every exam. It comes
  from the cost of the closed-book answer (about 3,400 tokens against 30,000 to 54,000), not from accuracy.
- **Accuracy is not above the baselines.** Closed book the recipe is 3.1 under no study and 3.0 over the
  cheatsheet; at five calls 3.6 over no study and 3.4 under the cheatsheet; at twenty calls 8.2 and 7.6 under.
  By exam, at five calls: OpenBot over no study (+17.5) and, within noise, over the cheatsheet (+5.0 [-0.8,
  +11.0]); commerce over no study and level with the cheatsheet; DSPy level with no study and 5.6 under the
  cheatsheet; OpenClaw under both.
- **The run with demonstrations at both budgets scored 4.8 points higher at twenty calls** than the run
  with only five-call demonstrations. All four point estimates were positive (+3.5 to +7.3). This narrowed
  the gap to the base agent from 13.0 to 8.2 points. The longer run also used 57% more training tokens and
  62% more steps in the second stage. Its E3 difference was −0.6 points [−3.2, 2.1].
- **OpenClaw is the weak exam**, about ten points under no study at every budget; it is the one codebase
  studied under caps.
- From five calls to twenty the recipe gains 21.4 points, no study 33.2, the cheatsheet 25.6.

## Table 2: the original StudyBench questions (reported apart)

The questions the paper's authors released (<https://huggingface.co/datasets/jacobli/studybench>: DSPy 30,
OpenClaw 20, at the same pinned commits), stored unchanged in `testsets/original/` and run as `--exam original`.
They share no question with our exams and were never used before this look. The same conditions, judge and
adapters as above; the cheatsheets are the four exams' own.

| | direct | k5 | k20 | E2 | E3 |
|---|--:|--:|--:|--:|--:|
| **DSPy, 30 questions** | | | | | |
| no study | 29.1% @ 28,760 | 57.6% @ 17,995 | 76.7% @ 65,228 | 9.61 | 10.48 |
| cheatsheet | 35.5% @ 39,455 | 60.8% @ 29,223 | 77.2% @ 89,387 | 6.24 | 6.79 |
| the recipe | 28.1% @ 2,571 | 57.0% @ 22,974 | 68.1% @ 69,864 | 31.92 | 32.40 |
| **OpenClaw, 20 questions** | | | | | |
| no study | 24.0% @ 11,009 | 34.5% @ 10,178 | 60.9% @ 68,446 | 10.18 | 11.33 |
| cheatsheet | 26.9% @ 23,683 | 39.4% @ 20,242 | 65.9% @ 92,053 | 5.85 | 6.71 |
| the recipe | 15.6% @ 2,584 | 27.0% @ 14,214 | 56.0% @ 68,119 | 18.00 | 19.27 |
| **both, 50 questions** | | | | | |
| no study | 27.1% | 48.4% | 70.4% | 9.89 [8.21, 12.22] | 10.91 [9.27, 13.18] |
| cheatsheet | 32.1% | 52.2% | 72.7% | 6.04 [5.09, 7.13] | 6.75 [5.83, 7.80] |
| the recipe | 23.1% | 45.0% | 63.3% | 24.96 [21.67, 27.86] | 25.84 [22.56, 28.72] |

| the recipe against | direct | k5 | k20 | E3 |
|---|--:|--:|--:|--:|
| no study, both | -4.0 [-8.3, +0.5] | -3.3 [-10.2, +3.3] | -7.1 [-12.9, -1.3] | +14.9 [+11.8, +17.2] |
| cheatsheet, both | -8.9 [-13.4, -4.4] | -7.2 [-14.6, -0.0] | -9.4 [-14.5, -4.5] | +19.1 [+16.0, +21.7] |
| no study, DSPy | -1.0 [-6.6, +4.9] | -0.6 [-9.8, +8.3] | -8.6 [-16.5, -0.8] | +21.9 [+17.9, +25.8] |
| cheatsheet, DSPy | -7.4 [-13.9, -0.8] | -3.7 [-14.0, +6.9] | -9.1 [-16.8, -1.4] | +25.6 [+21.2, +29.9] |
| no study, OpenClaw | -8.4 [-15.9, -1.8] | -7.5 [-18.0, +1.7] | -4.9 [-12.1, +4.0] | +7.9 [+3.0, +10.7] |
| cheatsheet, OpenClaw | -11.3 [-16.2, -6.2] | -12.4 [-21.5, -3.8] | -9.9 [-15.2, -4.8] | +12.6 [+8.5, +15.6] |

The same picture as on our exams: 2.4 times no study's expertise and 3.8 times the cheatsheet's, by cost;
accuracy level with no study on DSPy up to five calls and under both baselines elsewhere; OpenClaw the weak one.

**With the paper's cost metric** (generated tokens only, the tokens read cost nothing; `--generated`), the
baselines' tool budgets become cheap and the lead narrows:

| E3, generated tokens only | DSPy (30) | OpenClaw (20) | both (50) |
|---|--:|--:|--:|
| no study | 15.00 | 22.23 | 18.62 |
| cheatsheet | 10.54 | 14.82 | 12.68 |
| the recipe | 33.88 | 22.53 | 28.21 |
| the recipe minus no study | +18.9 [+14.5, +23.0] | +0.3 [-5.3, +3.9] | +9.6 [+6.0, +12.3] |
| the recipe minus the cheatsheet | +23.3 [+19.0, +27.7] | +7.7 [+3.3, +10.9] | +15.5 [+12.3, +18.2] |

On OpenClaw's 20 questions the recipe's expertise is then level with no study's.

These numbers are not comparable with the paper's Table 1: that is another model (Qwen3.5-9B), four budgets (a
forced twenty calls as well) and its lenient grader; this is Inkling 2 Mini at three budgets with Terra on the
rubric and no compilation check. Only the systems within this table compare.

## Where everything is

| what | where |
|---|---|
| the recipe's exam answers and grades | `runs/test-long-e90` (direct, k5), `runs/test-long-k20-e90` (k20) |
| no study and the cheatsheet on the exams | `runs/test-base-e90`, `runs/test-base-k20-e90` |
| the recipe with rows at five calls only | `runs/test-recipe-e90`, `runs/test-recipe-k20-e90` |
| original questions, baselines | `runs/orig-base-e90`, `runs/orig-base-k20-e90` |
| original questions, the recipe | `runs/orig-long-e90`, `runs/orig-long-k20-e90` |
| numbers behind Table 1 | `docs/pooled/2026-12-12-exam12.json` |
| numbers behind Table 2 | `docs/pooled/2026-12-12-original-studybench.json`, `...-studybench-generated.json` |

```bash
python -m studybench.experiments.staged.exam_table --long                    # Table 1
python -m studybench.experiments.staged.exam_table --original [--generated]  # Table 2
```

Exam looks: this was the twelfth look at our four exams (the list is in `NOTES.md`) and the first and only look
at the original questions. The recipe was frozen on 2026-12-10 before any of its exam answers was graded, and
nothing was tuned on these numbers.
