# Can repository study learn which source passages to show Inkling?

## Decision

The learned passage ranker missed the four-repository development criterion. Against the stronger of no study and the original cheatsheet, its two-budget expertise changed by +13.42 on commerce, +7.05 on OpenClaw, −0.05 on DSPy and −16.77 on OpenBot. Against ordinary BM25 retrieval, the equal-repository mean change was −6.04. The study artifact for inference is a local ranker and an index per repository. Inkling's answer weights stayed fixed.

| Two-budget expertise | No study | Original sheet | BM25, 1,600-token cap | Learned, 1,600-token cap | Reference-selected source |
| --- | ---: | ---: | ---: | ---: | ---: |
| DSPy | 89.20 | 93.75 | 90.01 | 93.70 | 96.88 |
| OpenClaw | 75.17 | 74.98 | 88.00 | 82.22 | 96.88 |
| Commerce | 76.10 | 66.69 | 95.99 | 89.51 | 97.52 |
| OpenBot | 72.09 | 64.91 | 70.93 | 55.32 | 96.14 |

Each row comes from eight development questions, two paired samples per question at direct and two at k5. The task score is weighted claim credit. Expertise integrates that score over model inference cost, measured as output tokens plus input tokens divided by six. A passage displayed on multiple calls is charged each time. Retrieval uses local CPU, with no separate model call during inference. The ranker and keyword systems search a prebuilt source index on the visible question even at direct. Direct allows zero additional tool calls by the answerer. The original full-sheet and no-study systems use the benchmark harness. The candidate missed the advancement criterion before the official four exams or paid k20.

## What the evidence comparison tested

The first rule, frozen before answer sampling, advanced the ranker experiment if the reference-selected passages beat both baseline systems on every repository and ordinary BM25 on the equal-repository mean. The smallest baseline margin was 3.12 points on DSPy. Its paired question-bootstrap interval against the sheet spanned −5.23 to +21.71. The mean reference advantage over BM25 was 10.62. This establishes useful headroom on the selected questions. An exam-time retriever cannot access the annotations used to select these passages.

The eligible corpus included pinned production source and upstream test code. SQLite FTS5 ranked overlapping 36-line windows using the visible question. For the reference condition, only the annotated source lines and their paths reached the answerer. The rubric and answer were confined to evaluation. Both conditions used the same 1,600-token maximum, but reference passages averaged 365–620 tokens per repository. A diagnostic reran BM25 using the exact token count of each reference bundle as its maximum. Reference-selected text still scored 5.88, 10.25, 5.64 and 11.08 points higher on DSPy, OpenClaw, commerce and OpenBot, respectively. Picking the right code matters even after accounting for prompt length. This diagnostic uses privileged length information.

The DSPy, commerce and OpenBot cohorts were selected deterministically from existing development pools. OpenClaw had eight newly authored questions grounded in pinned source. Across the repositories 26 of 32 questions cited multiple files. The OpenClaw check ran eight relevant upstream test suites, with 98 passing cases. Inkling graded anonymized answers against a fixed claim rubric. A calibration on known correct and incorrect answers flagged one DSPy question. Dropping it moved learned versus sheet from −0.05 to +0.02, effectively a tie either way. Paired intervals resample the eight questions in each repository and condition on this grader, the recorded draws and the fitted ranker. Some of these questions had already appeared in prior development work. They cannot establish paper-level generalization.

## How the ranker studied

1. Before using a development question for retrieval, sample cross-file calls from each repository's existing graph. Require an import relationship and a named reference in the displayed source. Favor distinct file pairs and enroll ordinary product and library behavior from production code.
2. Show the same base model the two source extracts. Ask for two natural-language questions about an outcome that depends on both and a short verbatim quote from each. Keep pairs with two well-formed questions and both quotes present. These string checks establish provenance. They do not verify that each quote is logically necessary. The model accepted 216 of 253 pairs, yielding 432 questions. This used 253 generation calls, 164,484 input tokens and 331,745 output tokens.
3. Use the quote locations as positive passages and mine hard negatives in other files from keyword, graph and synthetic-question candidates. Fit a regularized pairwise logistic ranker for each repository. Ranking features include lexical rank, overlap with the path, graph proximity, similarity to stored questions and whether the file is a test. Omit both paraphrases of a pair when retrieving its own study memory during training. A separate study check held out entire pairs. Refit all pairs, freeze the model and select passages for the visible development questions. The learned and full-keyword arms use the same packing rule.
4. Run both systems and controls with the free 65,536-token Inkling model, normal renderer, temperature one, 32,768 maximum output tokens per call, terminal effort 0.5 and tool effort 0.9. The answer and grader ledgers retain every attempt, the displayed text, claim credit and inference usage.

## Where retrieval failed

On the 84 held-back synthetic questions, the ranker retrieved both quoted source lines in its first five windows zero times. BM25 did it four times. Some alternate passages could be sufficient to answer. The 216 accepted study pairs had any line overlap with the development references on four of eight questions each in commerce and DSPy, and on zero in OpenBot and OpenClaw. The ranker had to transfer to unstudied code to win.

The post-evaluation audit below counts questions for which the retrieved text included at least one annotated line from **every** required file. The candidate column includes all lexical, graph, and practice-question candidates before applying the context budget. Showing all candidates could exceed the available budget.

| Questions with evidence from every required file | Learned candidate pool | Shown by the learned ranker |
| --- | ---: | ---: |
| DSPy | 5/8 | 2/8 |
| OpenClaw | 4/8 | 0/8 |
| Commerce | 7/8 | 1/8 |
| OpenBot | 3/8 | 1/8 |

Both finding and selecting passages limited this recipe. In 13 of the 32 questions the pool already lacked some cited evidence. In another 15 the pool had at least some evidence from each file and the selector omitted it. The learned objective mined negatives from other files and drew positive pairs from production code, leaving little supervision for distinguishing the right span from a nearby span or recognizing evidence in tests. These are design limitations. They do not establish the cause of any individual score change.

On OpenBot, no study and the learned system both received 60.94 direct credit. Mean direct inference cost increased from 1,365 to 4,049 effective tokens. On the mount-history question alone, the learned system generated 9,128 and 11,219 output tokens, versus 1,265 and 1,014 without study. Across eight questions the learned-versus-no-study expertise interval was −35.29 to +5.65. The observed loss was large enough to reject promotion on this trial. Its exact size is uncertain.

Paired decisions, per-budget credit, cost, and intervals (`runs/train/four-repo-evidence-pilot/analysis/matched-learned-comparison.json`)

## Follow-up controls

A question-independent 512-token cap made BM25 deployable at a length similar to the reference bundles. We selected this control after seeing the earlier results. It scored 89.41 on DSPy, 79.56 on OpenClaw, 91.24 on commerce and 78.09 on OpenBot. Shortening the context gained 7.16 points on OpenBot relative to the 1,600-token cap and lost 8.44 on OpenClaw. Both caps missed the original DSPy sheet. Complete fixed-cap results (`runs/train/four-repo-evidence-pilot/analysis/matched-learned-short-comparison.json`)

The practice graph was built for programs that run against OpenBot's server and shared packages. I reused it for a development cohort with six app questions. The BM25 index included the app, but the graph supplied zero app practice pairs. A local rebuild on pinned TypeScript/TSX increased the number of files with indexed definitions from 324 to 787. All cited files were present on eight questions, up from two. Before any model calls the deterministic study sampler produced 16 app-containing pairs out of 64. File presence and actual passage selection are separate measurements. [Practice roots](../studybench/practice/corpus.py) · Graph coverage (`runs/train/four-repo-evidence-pilot/openbot/graph-scope-audit.json`)

The isolated OpenBot rerun retained the same source-pair budget, question writer, training features, passage allowance and evaluation draws. Of 64 proposed pairs, 55 passed the quote checks, including 14 from the app. The studied excerpts now intersected the reference lines on three questions, up from zero. The candidate pool contained at least some reference lines in every required file on four questions, up from three. Both fitted versions still delivered such evidence to the answerer on just one question. OpenBot retrieval audit after the scope repair (`runs/train/four-repo-evidence-pilot/openbot/expanded/retrieval-audit.json`)

The expanded OpenBot ranker scored **73.30** expertise, up from **55.32** in the original run. It was 1.21 above no study (paired question interval −14.77 to +8.65), 2.38 above full-budget BM25 and 4.79 below the fixed 512-token BM25 control. Direct credit reached 64.06 at 2,845 effective tokens, and k5 credit reached 87.50 at 7,609. The 17.98-point improvement over the original ranker had an interval of −2.21 to +27.29. This was an exploratory repair on the same eight questions. Substituting the repaired OpenBot score into the original four-repository comparison moves the mean learned-minus-full-keyword margin from −6.04 to −1.55. Across all conditions, 928 answers and 928 grades were recorded. Expanded-graph scores and intervals (`runs/train/four-repo-evidence-pilot/openbot/expanded/comparison.json`)

I would use BM25 as the control for any further selection work. A narrowly targeted alternative is to teach selection using the passages that keyword search actually returned, with plausible but incomplete same-file passages as negatives. The cheap screening metric would be the fraction of fresh questions where the displayed bundle contains cited evidence from every required file, measured at the same token allowance. The downstream decision still requires an expertise gain over both original controls.

## Reproduction

From the repository root with the training dependencies and pinned practice graphs installed, build the index separately for each repository with `python -m studybench.experiments.evidence_index REPO`. Use `python -m studybench.experiments.evidence_ceiling prepare`, then `run` to collect the four primary arms and `matched` for the length diagnostic. Use `python -m studybench.experiments.evidence_study` for question generation, then `python -m studybench.experiments.evidence_ranker train REPO` and `apply REPO` on each repository. Run `python -m studybench.experiments.evidence_ceiling learned` and `combined` for the primary comparison. Run `python -m studybench.experiments.evidence_ranker audit REPO` for passage coverage. The fixed-cap control uses the ceiling command `short`. The separately recorded OpenBot graph repair uses `python -m studybench.experiments.evidence_ranker expanded openbot`.
