# Probes and drivers behind the notes of 2026-11-28/29 (after study-f2)

One-off diagnostics, kept so the numbers in `NOTES.md` ("After study-f2" onward) and `docs/study-f2.md` can be
recomputed. Not maintained and not part of any recipe. Run from the repository root with `.venv/bin/python
studybench/experiments/after_f2/<script> ...`; caches go to `runs/validate/probes/`. Those marked * use development
questions' evidence or rubrics (privileged: for measuring, never for study material).

| script | what it measures | notes section |
|---|---|---|
| `oracle_reads.py` * | k5 accuracy if the opening move read the evidence (the ceiling of search) | Three ceilings for the f2 adapters |
| `oracle_second_move.py` * | the same for a second move that reads what the first missed | Three ceilings |
| `consensus_move.py` | the adapter's own most-voted windows over several sampled moves | The adapter knows more places than it reads |
| `oracle_notes.py` * | the unstudied model closed book with the right note facts in its prompt | Three ceilings |
| `recall_notes.py` | share of a studied fact's key terms the adapter reproduces when cued | Three ceilings |
| `mutkill.py`, `mutkill_f2.py` | what mutants of the evidence do to kept study programs | A reviewer's objections |
| `runs_vs_grade.py` * | score of answers whose program runs against the rest, by evidence read | A program that runs is where the score is |
| `why_fail.py` * | what stops a development answer's program | A program that runs is where the score is |
| `fail_symbols.py` | whether the names that break programs were in studied programs | The adapter does not know where names live |
| `symbol_recall.py` | closed-book "where is X defined" over the repository's names | The adapter does not know where names live |
| `import_repair.py` * | programs that run once every failing import is rewritten from the index | Repairing every import ... |
| `self_judge.py` * | whether the base model at low effort can pick the better of several answers | (see notes) |
| `short_prose.py` * | a development run copied with each answer's prose shortened, to be graded | (see notes) |
| `digest.py` | hash of the examples a recipe builds (a code change must leave study-f2's as they were) | |
| `writeup_table.py` | markdown tables from a `frontier.json` | docs/study-f2.md |

Drivers (shell): `train.sh` (sft, then `evaluate.sh`), `evaluate.sh` (search probe, both development sets, self-test),
`pg_eval.sh` (the policy-gradient stage from a saved state, then the same evaluation), `stage_eval.sh` (a short
supervised stage from a saved state, light evaluation), `compare.sh` (paired comparison with study-f2 on both sets), `forward_run.sh` (step 2 of the plan of record: the recitation recipe with forward final turns, one seed, its evaluation and the fixed-reads probe).
Check what is sampling before starting one beside a training run (NOTES.md: the stalls of 2026-11-29).
