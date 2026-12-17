# Archived experiments (2026-11-27 and 11-28)

The later [publication review](../../docs/research-review.md) has its own [offline analyses](publication/)
and [reproduction instructions](../../docs/review/evidence.md#publication-hygiene-and-reproduction).
The [fresh evaluation](confirm/) follows its own [frozen plan](../../docs/confirmation/protocol.md).
The [contrastive practice experiment](contrast/) follows its [decision plan](../../docs/contrast/protocol.md).
The [four-exam comparison](transfer/) has a separate [evaluation plan](../../docs/transfer/protocol.md).
These are separate from the historical inventory below.

142 one-off modules, moved here from `studybench/train/` on 2026-11-28. Each belongs to one write-up in `docs/`
(see the [inventory](../../docs/studying-inventory.md)). They still import
and their tests pass, and each runs as `python -m studybench.experiments.<module>`, but they are not maintained:
most hard-code their run directory, question lists and counts. None of them beat both baselines.

Shared helpers live inside the experiments that first needed them and are imported from there:
`agreement` (seed, REPOS, append), `opening_query` (freeze, ledger), `explanation_pool` (read, completion, Judge),
`paired_behavior` (run_all), `memory_replica_report` and `budget_bounds` (bootstrap intervals, E2 frontier),
`explanation_eval` and `rule_transfer` (generic evaluators).

Three caveats apply to these results.
- Most validation questions cost the unstudied model under 3,000 tokens, where the expertise weight is capped, and
  it already scores 85-100% at k5 on many. The real exams cost 20-37K tokens at 34-47%. Those sets cannot predict
  the exam.
- Many runs used reasoning effort 0.5 on the final turn; the exam harness uses 0.9. Effort alone moves E2 more than
  any study method here did.
- Samples are small (8 to 65 questions over 5 to 17 code operations); two runs of the same unstudied model differ
  by 3 E2 or more in about a third of splits.

## Families

**Search and stopping (14).** Picking a better first query, stopping after the first read, smaller reads, search
lessons, oracle file locations. Search turns are about 19% of a real k5 episode's cost, so even perfect locations
leave 85-92% of the cost. Nothing replicated.
`agreement`, `agreement_stats`, `opening_query`, `opening_cohort`, `opening_stats`, `read_fork`, `search_depth`,
`search_depth_report`, `search_lessons`, `search_lesson_eval`, `evidence_stopping`, `oracle_locations`,
`study_read_ranges`, `study_trace_coverage`

**Weight training and checkpoint evaluations (31).** Answer-only and whole-turn supervised training (at most 40
optimizer steps on 37 examples), reasoning-effort pools, and every evaluation of the saved adapters. No adapter
recalled its own training items; adapters did take on the length of their training targets. The on-policy
distillation loop itself is `studybench/train/opsd.py` (at most 16 steps).
`worked`, `worked_pool`, `worked_report`, `worked_retention`, `effort_data`, `effort_pool`, `effort_report`,
`effort_train`, `rehearsal_train`, `rehearsal_eval`, `rehearsal_behavior`, `rehearsal_behavior_eval`,
`note_rehearsal`, `retention_report`, `checkpoint_complementarity`, `checkpoint_effort`, `checkpoint_effort_audit`,
`checkpoint_explanation`, `checkpoint_operation_retention`, `checkpoint_recall`, `checkpoint_replication`,
`closed_transfer`, `inference_repeatability`, `locator_recall`, `api_cues`, `api_cue_likelihood`, `paired_api_audit`,
`paired_api_inputs`, `paired_api_source`, `relationship_cases`, `relationship_pilot`

**Notes from practice and gating (22).** Notes written from the model's own verified practice programs, passages of
the cheatsheet, condensed cheatsheets, and gates that decide when to show a note. A note helps when it is about
the exact code asked about and hurts otherwise; shuffled notes did as well as matched ones on program tasks.
`practice_memory`, `practice_memory_report`, `memory_replica`, `memory_replica_report`, `memory_seed_sensitivity`,
`cheatsheet_passages`, `cheatsheet_passage_report`, `condensed_sheets`, `condensed_evidence`, `condensed_eval`,
`index`, `equal_exposure`, `retrieval_applicability`, `applicability_report`, `guide_applicability`,
`guide_coverage_curve`, `portable_abstention`, `selective_notes`, `note_ceiling`, `hybrid_notebook`,
`compact_study_cost`, `shortlist_reader`

**Notes and passages from source (23).** Notes written from source functions, raw source passages retrieved by
BM25, model-written passage descriptions, test-guided and caller-plus-callee notes, file menus and source maps.
Raw retrieval won only on single-function questions written from the retrieved passage; written notes never beat
showing the same code.
`source_notes`, `source_note_eval`, `source_menu`, `source_menu_eval`, `source_excerpt_control`, `corpus_passages`,
`paired_passages`, `passage_content`, `passage_study`, `passage_study_screen`, `compact_source_replication`,
`linked_source`, `linked_notes`, `linked_eval`, `coverage_source`, `coverage_notes`, `coverage_eval`,
`structural_coverage`, `address_study`, `address_aliases`, `address_screen`, `paired_behavior`, `paired_note_eval`

**Executable rules and verified behaviour lessons (31).** Short rules and lessons from running production functions,
shown at question time; version-specific lessons; searches for trainable targets. Every gain is on questions about
the exact studied operation; the notebooks covered about 1% of a repository and admitted 0 of 100 exam questions.
`behavior_controls`, `behavior_explanations`, `behavior_target_supply`, `behavioral_teacher`, `portable_behavior`,
`portable_behavior_eval`, `predict_correct_study`, `predict_correct_eval`, `pretest_curriculum`, `curriculum_study`,
`curriculum_eval`, `rule_guides`, `rule_inputs`, `rule_locators`, `rule_report`, `rule_specificity`, `rule_transfer`,
`rule_dspy`, `rule_dspy_inputs`, `schema_runtime`, `schema_study`, `typed_transfer`, `typed_transfer_report`,
`typed_publication`, `version_lessons`, `version_lesson_eval`, `version_novelty`, `historical_behavior`,
`historical_behavior_eval`, `upstream_study`, `verified_short_answer`

**Explanatory question pools (7).** Generation, grading and evaluation of the self-written explanatory and
integration questions most of the above were scored on (Inkling as judge, two claims per question).
`explanation_pool`, `explanation_eval`, `explanation_sensitivity`, `explanatory_supply`, `integration_eval`,
`dspy_confirmation`, `dspy_workflows`

**Runs on the real exams, and analyses against them (14).** Cheatsheet routing, retrieved maintainer tests,
retrieved practice cards, the verified notebook, overlap of study artifacts with exam citations, the learned
passage ranker. All had null or negative results.
`usage_example_index`, `usage_example_exam`, `contract_exam`, `full_sheet_exam`, `verified_notebook_exam`,
`graph_exam_overlap`, `evidence_ceiling`, `evidence_index`, `evidence_questions`, `evidence_ranker`, `evidence_study`,
`baseline_headroom`, `expertise_components`, `budget_bounds`

## After the inventory (2026-11-30)

| module | what it measures | notes section |
|---|---|---|
| `judge_agreement` | the interim judge (Inkling 2 Mini) against Terra on the same answers: levels, correlation, and the differences between systems | The interim judge (2026-11-30) |
| `inkling_compare` | arms under the interim judge on the answers it graded: rollout 0 of each question (and an arm's mean over its rollouts), accuracy @ cost, paired differences and E2 against a reference | Arm A (2026-12-01) |
| `judge_free` * | a run's behaviour without grading: cost, search turns and the share with a second one, calls, evidence shown over the whole episode, final thinking length | The ruler, the answer turn alone (codex unavailable 2026-11-30 to 12-04) |
| `fixed_reads` * | an adapter's answer turn alone: a scripted move shows every evidence line (windows that fit under the read tool's cut) and the opening lines of the API the gold program imports; accuracy only, cost is not the exam's | Inventory and a ninth reading; Fixed reads |

(* uses development questions' evidence and gold programs: privileged, for measuring only.)

## Staged post-training (2026-12-04)

`staged/`: one-offs for the staged plan (supervised study, then policy gradient on whole answers, then on-policy
distillation). `reward_check.py`: whether the stage's reward (train/reward.py's exact
rungs and the model's own mark) orders a development question's answers as the judge of record does.
`evaluate.sh`: one adapter measured (probes, both development sets, fixed reads; the 20-call part only when asked).
`teacher_probe.py`: before stage 3, the adapter against itself shown a practice question's deciding lines: its
marks, and the tokens of the student's own answer it would correct (most are the opening line: which code decides).
`swap_answer.py`: the adapter's own reads answered by the adapter, by the base model, and by the base model after
the adapter's thinking (development sets): which turn is weak, and whether the gap is thinking or writing.
`mirror_answer.py`: from the saved trials where the base model went on after the adapter's move, the final turn taken
again by the adapter, with and without the base model's reasoning before its first draft of code: the ceiling of
what study_teach lets a student study.
`judge_check.py`: the exam's grader prompt put to the base model (exam_rl.judged) against Terra on development
answers, by effort: the check of a reward judged as the exam is. `think_budget.py`: an adapter's own long final
thinking cut to a budget of tokens, the answer written from there: what accuracy a thousand tokens buy.
`first_try.py`: of a later generation of verified answers (study_work --out), the rows fit to study as a file of
their own: the program passed at the first try and catches no error it does not name (the audit of 12-05).
`top_moves.py`: an adapter's opening move replaced by the N windows that K samples of it ask for most, then its
own play from there: the ceiling of teaching the move to read the places it believes in (after_f2/consensus_move.py
again, under the judge of record, at N = 3 and 5, on the 12-05 adapters).
`recite_prefill.py`: an adapter's saved development answers taken again with the answer turn's thinking begun from
the question's evidence (where the code is; the studied facts about it; at k5 the facts about what its reads
missed): what recalling the right facts would be worth, set by hand.
`recital.py`: what a studied adapter recites closed book on the development questions: the share of its "- fact"
lines that are studied notes word for word, and whether they are about the deciding lines (no grading read): the
monitor of 12-06 for how well the notes are known (it rises with epochs and with a lower sampling temperature).
`programs_run.py`: each development answer's program run in the practice sandbox, by system and budget: the share
that runs the repository's code clean and the judge of record's score of those against the rest (12-07, as
corrected: at k5 the recipe's adapter 35% on commerce and 57% on OpenBot, the cheatsheet arm 35% and 30%, no study
23% and 16%, recitation alone 8% and 22%; closed book hardly any, for any system).
`exam_table.py`: the exam looks as tables: look 10 (12-08), recitation and the recipe beside no study, the
cheatsheet and study-f2 on each codebase's exam and over the four (accuracy @ cost, E2 with intervals over
questions, paired differences); with `--k20`, look 11 (12-09), the recipe beside the two baselines at three budgets
(E2, E3, each system's gain from five calls to twenty). Reads the exam runs' trials and Terra's grades, answers and
grades nothing.

## The long budget (2026-12-09)

`k20/`: one-offs for the 20-call budget on the development sets.
`dev_table.py`: the development sets as a three-budget table (accuracy @ cost closed book, at five calls and at
twenty, E2 and E3, paired differences and the gain from five to twenty), for any arms named on the command line;
staged/exam_table.py's code with the two sets joined. `on_screen.py`: what each system has in front of it when it
answers a development question (calls, tool mix, files read, the share of the deciding spans its reads returned)
and the judge's score by that share: whether two systems differ in what they find or in what they write.

## The notebook (2026-12-10)

`notebook/`: one-offs around `studybench/notebook.py`, the codebase indexed by the model's own study writing.
`retrieval_probe.py`: the share of a development question's
deciding spans one lexical search shows, by what a window is found by (its own text, the notes, the practice
questions); no model, no grading. `vote_probe.py`: the same with the nearest practice questions voting for their
own evidence lines (no better; closed). `paraphrase_probe.py`: the unstudied model rewrites each development
question shorter and in other words, and the search is run again (run with PYTHONPATH=. and an output file for the
rewritten questions, which stay out of the repository). `study_map.py`: a map of the codebase from the notes'
summaries, written where `run.py --conditions cheatsheet` picks it up as the sheet (the map in the prompt:
negative).
`staged/quote_fidelity.py`: for an adapter trained with `sft --code` (closed-book thinking that quotes the deciding
lines), what it quotes on the development questions against the files: lines word for word, and the deciding spans
its quotes hold.
`who_answered.py`: which system really answered in a run, by its trials' own `model` field and flags (adapter or
unstudied model, per codebase and budget; notebook and temperature settings). Run it before reading a run's
numbers: on 12-11 a wrapper script had the unstudied model answer under adapter run names.
