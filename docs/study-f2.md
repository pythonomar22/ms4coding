# study-f2: the first recipe that holds on all four exams

2026-11-29. Recipe frozen 2026-11-28 17:10 (commit 93cc476), before any of its exam runs. The log of how it was
arrived at, and every exam look, is in `NOTES.md` ("study-f2: the recipe, frozen" and "Exam look 9").

## Result

Each codebase's adapter answered its 50 exam questions once the adapter was trained, three rollouts, default
effort (0.9), judge GPT-6.1 Terra, against no study and the self-written cheatsheet on the same harness and effort
(`runs/test-base-e90`, 2,400 trials). Cells are accuracy @ cost, cost = input tokens / 6 + output tokens per
question. Expertise is E2 (`studybench/expertise.py`) with 95% intervals over questions.

| Codebase | System | Direct | k5 | Expertise (E2) |
|---|---|--:|--:|--:|
| Commerce | no study | 38.1% @ 34,812 | 48.7% @ 28,447 | 5.14 [4.58, 5.78] |
| Commerce | cheatsheet | 29.9% @ 53,524 | 57.3% @ 41,396 | 4.15 [3.57, 4.78] |
| Commerce | **study-f2** | 25.8% @ 2,705 | 43.3% @ 5,851 | **34.78** [32.00, 37.51] |
| OpenBot | no study | 28.7% @ 37,564 | 39.4% @ 20,035 | 5.89 [5.08, 6.81] |
| OpenBot | cheatsheet | 25.1% @ 53,095 | 51.9% @ 35,047 | 4.44 [3.86, 5.04] |
| OpenBot | **study-f2** | 21.8% @ 2,536 | 42.7% @ 5,472 | **33.26** [30.61, 35.97] |
| DSPy | no study | 34.1% @ 42,173 | 54.3% @ 29,497 | 5.53 [4.84, 6.33] |
| DSPy | cheatsheet | 26.4% @ 53,727 | 58.6% @ 41,685 | 4.22 [3.71, 4.79] |
| DSPy | **study-f2** | 20.2% @ 2,572 | 45.3% @ 7,208 | **30.66** [27.51, 33.98] |
| OpenClaw | no study | 34.2% @ 29,667 | 45.1% @ 17,200 | 7.86 [6.86, 8.96] |
| OpenClaw | cheatsheet | 29.4% @ 39,970 | 47.7% @ 29,471 | 4.86 [4.18, 5.57] |
| OpenClaw | **study-f2** | 21.3% @ 2,863 | 31.4% @ 5,079 | **27.29** [24.51, 29.97] |

| Expertise (E2) | Commerce | OpenBot | DSPy | OpenClaw | Mean |
|---|--:|--:|--:|--:|--:|
| no study | 5.14 | 5.89 | 5.53 | 7.86 | 6.10 [5.70, 6.53] |
| cheatsheet | 4.15 | 4.44 | 4.22 | 4.86 | 4.42 [4.12, 4.73] |
| study-f2 | 34.78 | 33.26 | 30.66 | 27.29 | 31.50 [30.03, 32.96] |
| f2 minus no study (paired) | +29.64 [+27.17, +31.98] | +27.37 [+24.69, +30.13] | +25.13 [+22.30, +28.03] | +19.43 [+16.67, +21.99] | +25.39 [+24.09, +26.74] |
| f2 minus cheatsheet (paired) | +30.63 [+28.07, +33.14] | +28.82 [+26.42, +31.31] | +26.44 [+23.57, +29.40] | +22.43 [+19.65, +24.92] | +27.08 [+25.79, +28.44] |

Source: `runs/test-f2-e90/frontier.json`, `runs/test-f2-e90/grades/codex_gpt-6.1-terra/summary.md`.

**What the result is.** The studied adapter has 3.5 to 7 times the expertise of no study and 5.6 to 8.4 times
the cheatsheet's, with paired intervals far from zero on every codebase. **What it is not:** a gain in accuracy. The whole gain is cost. A
studied answer costs 2.5-2.9K tokens direct and 5-7K at k5; an unstudied one at default effort costs 17-42K, most
of it thinking. At k5 the adapter is 3 points more accurate than no study on OpenBot and 5, 9 and 14 points less
on commerce, DSPy and OpenClaw; the cheatsheet is the most accurate system at k5 everywhere (and the least expert,
because it is the dearest). Direct answers are 7-14 points below no study on all four.

OpenClaw is the weakest (k5 31.4%). It is also the only codebase not studied whole: 1,500 of its 5,732 source
units, three note facts each, one verified answer a question (caps fixed before training, by size).

## The recipe

Everything is written by Inkling 2 Mini itself, on the free tier; programs run in the practice sandbox against the
real code. No larger model writes or checks anything the adapter studies.

1. **Notes** (`train/study_notes.py`). One call per source unit with its code in view: a summary and 4-12 facts,
   each with the definition and lines it is about and the same thing asked as a user would ask it.
2. **Practice exam** (`train/study_exam.py`). Questions in the exams' genre with the lines that decide them:
   narrow (a unit and its two most-linked units, 9 a group) and wide (five linked units, evidence in three files,
   8 a group).
3. **Verified answers.** For each narrow group's first three questions: an opening move that says where the code
   is and reads a window around it, then the base model at low effort answers from those reads. The answer's
   program is run; a failure goes back with the error, at most twice; a corrected answer is then written again as
   a first answer (so no training answer begins by acknowledging a correction). Only answers whose program runs
   clean are kept.
4. **Supervised study** (`train/study_set.py`, `train/sft.py`). All of it as exam conversations, closed book and
   with tools, cross-entropy on the model's own turns: one rank-32 LoRA per codebase, 3 epochs, batch 128,
   learning rate 4e-4 falling to a tenth, the short examples (search moves, note facts) three times an epoch.

| | Commerce | OpenBot | DSPy | OpenClaw |
|---|--:|--:|--:|--:|
| Source units with notes | 112 | 246 | 132 | 5,732 (1,500 used) |
| Note facts | 788 | 1,996 | 949 | 37,649 |
| Practice questions, narrow / wide | 992 / 572 | 2,162 / 1,091 | 1,171 / 648 | 3,553 / 2,042 |
| Answers that run clean (questions) | 820 (477) | 809 (506) | 370 (219) | 1,525 (931) |
| Training examples an epoch | 11,978 | 27,770 | 14,098 | 87,588 |
| Tokens an epoch | 11.7M | 23.5M | 12.4M | 50.6M |
| Steps (3 epochs) | 282 | 651 | 333 | 2,055 |
| Training time | 73 min | 3.1 h | 93 min | 8.5 h |

(A training step takes about ten seconds whatever it holds, so time follows the number of steps.)

## How it was chosen

On exam-shaped development questions for commerce and OpenBot only (`devsets/a`, `devsets/b`, written by Terra,
never shown to the studied model). DSPy and OpenClaw had no development set: the exam was the recipe's first
contact with them. Development results (default effort, three rollouts):

| | Direct | k5 | Expertise (E2) |
|---|--:|--:|--:|
| Commerce, set a: no study | 36.5% @ 20,073 | 50.8% @ 20,514 | 7.55 |
| Commerce, set a: study-f2 | 22.6% @ 1,944 | 47.5% @ 4,310 | 39.91 [35.95, 44.30] |
| Commerce, set b: no study | 31.7% @ 21,189 | 58.8% @ 19,153 | 9.21 |
| Commerce, set b: study-f2 | 25.8% @ 1,850 | 53.4% @ 4,067 | 46.17 [41.15, 51.67] |
| OpenBot, set a: study-f2 | 24.0% @ 1,988 | 47.9% @ 4,325 | 40.56 [36.70, 45.30] |
| OpenBot, set b: study-f2 | 28.3% @ 2,124 | 64.1% @ 4,320 | 53.15 [48.65, 58.13] |

The exams are harder on cost than the development sets (commerce k5: 5,851 tokens against 4,310) and close on
accuracy.

## What is known about where the remaining accuracy goes

From privileged probes and readings of the adapters' own answers (`NOTES.md`, "After study-f2"):

- **The opening move.** One opening move shows about half of a new question's evidence. With the evidence read
  for it, commerce's k5 accuracy on set a is 64.9% instead of 47.5%.
- **Closed book.** Cued with a studied fact's subject the adapter reproduces 77-83% of its key terms, but on a
  new question it does not bring the right facts: the unstudied model handed the right note facts reaches 41-46%
  direct, the adapter by itself 23-24%.
- **The program.** An answer's program runs against the real code about one time in seven. Where it runs, the
  answer scores 71 (set a) against 44 where it does not.

## Reproduce

```bash
bash studybench/practice/setup.sh
./run.sh practice prepare <codebase>
./run.sh study <codebase>
./run.sh sft <codebase> --run study-f2            # OpenClaw: --units 1500 --per-unit 3 --per-question 1 --save-every 1
./run.sh examine f2 --exam test <codebase>=tinker://<checkpoint>
```

Artifacts: study material in `runs/study/<codebase>/` (questions of round 1 only), training logs and checkpoint
paths in `runs/train/study-f2/<codebase>/`, exam trials and grades in `runs/test-f2-e90/`. Adapters expire seven
days after training unless their time-to-live is extended.

## Not in this document

- **k20.** Not run (it is paid for and waits for a go-ahead).
- **The tokens spent studying**, for an account of when studying pays for itself. The logs for commerce and
  OpenBot now include later question rounds written after f2 and have to be separated first.
- **Seeds.** One training run per codebase.
