# Evidence behind the second draft

This audit covers [draft 2](../archive/draft-2/main.pdf). The [current paper](../paper/main.pdf) includes subsequent checks.

[Paper](../archive/draft-2/main.pdf) · [Numerical results](../archive/draft-2/analysis/results.json) · [Data dictionary](../archive/draft-2/analysis/README.md) · [Build instructions](../archive/draft-2/README.md#build-and-verify)

The audit started from `74cc5ad`. The [revised manuscript](../archive/draft-2/main.pdf) is in `19237d2`. The revised analysis retains all 6,736 numerical values in the earlier `results.json`. The changes concern what the comparisons establish, how the training records were counted, and a mislabeled statistic in Appendix G. We also recovered additional comparisons from saved trials. No new answers, grades, training runs or execution outcomes were generated.

## Which observations support the claims?

| Questions | Role | Evidence |
| --- | --- | --- |
| 200 project questions, 50 per repository | Earlier evaluations informed the choice of directories and the decision to train with longer trajectories. These results are exploratory. | [Evaluation history](../archive/draft-2/main.pdf#page=11) and [four-repository estimates](pooled/2026-12-12-exam12.json) |
| 50 released StudyBench questions | Independently written tasks on two familiar repositories, 30 on DSPy and 20 on OpenClaw. Only the twenty-call score difference excludes zero. | [Repository estimates](../archive/draft-2/main.pdf#page=20) and [original analysis](pooled/2026-12-12-original-studybench.json) |
| 162 earlier development questions | 83 on Commerce and 79 on OpenBot. These informed training choices and provide the historical reference for the controls. | [Stage comparison](../archive/draft-2/main.pdf#page=30), [longer demonstrations](pooled/2026-12-10-dev-long-stage.json) and [answer supervision](pooled/2026-12-10-dev-verified-stage.json) |
| 100 later controls | With the trained adapter fixed, the planned five-call comparison changes the index. Comparing agents under shared search and combining decoding options are exploratory. The controls later informed a decision to stop after two stages. | [Plan](confirmation/protocol.md), [selection](confirmation/methods.md), [results](confirmation/report.md) and [third-stage decision](contrast/report.md#results-of-the-third-stage) |

Scores average rubric points over questions. Expertise uses the best affordable mean score in each repository, then weights repositories equally. The [worked example](../archive/draft-2/main.pdf#page=16) shows why the distinction matters. On the released questions the trained agent scored lower at all three call limits, yet expertise rose from 10.9 to 25.8. Removing the closed-book policy changed the comparison to 10.9 versus 7.5.

## Corrections and qualifications

- **What training used.** Of 10,888 recorded practice attempts, 4,845 passed the filters. The [practice checker](../studybench/train/study_work.py) distinguishes failures at program checks from other failures under mutation. The [teacher selector](../studybench/train/study_teach.py) kept 3,575 trajectories by grade, including 47 without a student grade. Only 302 retained teacher answers passed the separate execution checks. Reconstructing the [training targets](../studybench/train/study_set.py) yields 2,663 search examples and 1,499 reasoning examples before the length filter. A trajectory can contribute both or neither. The main adapter never trains on the teacher's final answer.
- **Longer demonstrations.** The twenty-call score rose by 4.8 points [2.5, 7.2] on the 200 project questions. The second stage also processed 57% more tokens, took 62% more steps and raised the sequence limit from 40,000 to 60,000. This comparison cannot isolate the effect of demonstration length.
- **Answer supervision.** In a separate variant, the [verification procedure](../studybench/train/study_verify.py) repaired and rewrote all 134 additional targets. It also changed where the agent learned to end its reasoning. Across 486 twenty-call trials per model, median final-turn reasoning length fell from 29,271 to 8,853.5 characters. The earlier draft called these means. Median visible answer length rose from 6,561.5 to 9,654.5 characters. The score fell by 9.85 points while expertise rose by 1.78.
- **Context.** In an earlier development run one five-call response used 74,780 tokens in the final turn. We retained its 36.5 points. Varying that grade over its full range would change the pooled five-call score by less than 0.14 points. All 14,700 closed-book and five-call trials in the main analysis stayed within 65,536 tokens per turn.
- **Search.** Both agents receive the same charged first result. This replaces a first action the adapter already used effectively. At five calls the adapter's lead fell from 13.56 to 0.06 points [−2.65, 2.75] with a shared source index. For the fixed adapter, adding study text raised the score by 10.14 points [6.85, 13.50] at 23% higher cost. This met the planned improvement criterion. The score of 60.27 missed the separate retention threshold of 72.81.
- **Rubric and execution.** Of 152 full-credit responses across 17 conditions, 105 failed extraction, import or static checks, 14 reached execution and failed, and 33 passed. The [screen](../archive/draft-2/main.pdf#page=24) can reject a working program written for another layout. Passing it does not establish that a program addresses every claim.

## Additional comparisons

[Appendix A.2](../archive/draft-2/main.pdf#page=12) reports variation across three guide pairs. [Appendix E.3](../archive/draft-2/main.pdf#page=22) separates search coverage on the 100 controls from answer scores for four annotation choices on the 162 earlier questions. [Appendix F.5](../archive/draft-2/main.pdf#page=29) varies the policies available to both agents. At a target score of 60 with expanded search, adding two capped five-call policies reduced the estimated adapter premium from 29.7% to 4.3% [−27.4%, 31.8%].

[Appendix G.2](../archive/draft-2/main.pdf#page=31) reports a completed diagnostic on 249 Commerce openings. Replacing the final turn with the base model raised the score by 10.82 points and used almost nine times as many output tokens. The separate [fixed-history experiment](confirmation/reading-plan.md) on the controls has only 963 of 1,200 grades. We excluded that comparison. The evaluated adapter always searches and answers with its own weights.

## What can be checked

[The local checker](../archive/draft-2/scripts/check_records.py) compares the 19,650 main responses with run configurations, sampler identifiers, prompts, tool use, grades and token accounting. The 8,700 control grades have answer hashes. The 10,950 earlier grades link to trials by file path. It also checks the histories, answer hashes and charges for 3,600 regenerated final turns. Its optional `--filters` mode reconstructs the supervision counts from local records.

[The numerical supplement](../archive/draft-2/numerical-supplement.zip) runs without access to private trials. Its tests recompute the estimates and paired intervals, check the 28,440 claim rows and verify overlaps between development analyses. Counts from these files cannot be added to obtain a sample size. See the [commands](../archive/draft-2/README.md#build-and-verify) for both checks.

The records cannot establish agreement with human graders, rule out pretraining exposure, reconstruct the precise first-stage OpenBot question inventory or price unrecorded work. This note stays outside the anonymous archives.
