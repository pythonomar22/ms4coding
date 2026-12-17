# Carrying verified practice into a new task

Almost none of the direct answers in the final-reasoning experiment demonstrated the requested repository behavior under mutation. With the same model and a search history, 17 commerce and 21 OpenBot practice questions yielded a fully verified answer. This study asks whether Inkling can reuse the API knowledge in those answers on questions about different definitions. It changes the student's study notes and leaves the weights at their base values.

## Frozen procedure

Build a bank per repository from the 32 grouped-training questions in the final-reasoning study. For each question keep the shortest complete k5 final turn that passed every hidden case, tracked the calibrated mutation and cleared the existing rule checks, across the six frozen draws at efforts 0.5 and 0.9. Use effort and draw index to break length ties. The bank stores the visible question and the program the student wrote. Its writer sees neither reference solutions nor hidden inputs, hidden outputs, mutation records, repository files or test questions.

Have the same free Inkling write a reusable note about each working program at effort 0.5, temperature zero, up to 12K generated tokens. Ask for exact imports, calls and conventions supported by the program. Keep up to 240 visible tokens. If a completion is cut off, requests tools or contains no note, both arms retain the example and the notes arm uses its program. Report fallbacks. Stop before evaluation if more than one quarter of cards in either bank fall back.

Retrieve two records using BM25 over their visible study questions. Use the first paragraph, capped at 256 tokens, for both the index text and the query. Tokenize ordinary words and split identifier components. Use binary query terms, k1=1.2 and b=0.75 with stable tie-breaking by study question ID. Both memory conditions retrieve the same records. One prepends Inkling's two short notes as its cheatsheet. The other prepends both complete verified programs, without any answer-time access to the repository outside the ordinary tool budget. Keep the original full-sheet and no-study conditions. All four use effort 0.5 on tool-free calls and 0.9 on tool-enabled calls. The deployed procedure has no input specifying a target definition or search budget.

## Training-side transfer screen

Use 16 previously calibrated ordinary application questions per repository from the fresh opening-query replication. All annotated source definitions are disjoint from the entire worked-example pool. Stratify by whether a question shares any annotated file with the selected study bank. Take up to eight from each stratum, then fill from the rest. Prefer multi-file questions within each stratum, breaking ties by a fixed hash. The recipe receives only each ordinary visible prompt. Freeze study examples, transfer IDs, file-overlap flags, question digests and both retrieved record IDs before sampling transfer answers. The primary contrasts include all selected questions, including queries retrieving weakly related records. Report overlap and file-transfer slices separately.

On each question run two ordinary direct draws and two k5 draws for all four arms, paired by task, budget and replicate. Use the free 64K window, the standard tool harness and actual full-episode cost of generated tokens plus input tokens divided by six. Report note-writing and practice costs separately, including all unsuccessful attempts, and record offline retrieval time. Grade every response on the original cases and the calibrated source change. Raw E2 and strict E2 use the two-budget cost–accuracy envelope with a 3K anchor. Bootstrap whole questions for paired differences.

A candidate advances to the previously frozen application challenge if it exceeds both matched no-study and full-sheet E2 on each repository, its equal-repository mean strict E2 difference against no study is nonnegative, and it loses at most five percentage points of k5 raw credit against no study on either repository. If both candidates qualify, advance the one with the larger equal-repository E2 improvement over no study. An imprecise transfer-screen lead warrants independent confirmation. Report the paired short-note versus verified-program contrast before attributing a benefit to the note writer. The private exams and paid k20 remain reserved.

## Study inventory and reproduction

Inkling produced 17 commerce and 21 OpenBot notes, all without a fallback. Writing the notes took 28,362 input and 27,748 output tokens. The complete verified programs span 32–1,414 tokens on commerce and 46–1,617 on OpenBot. The memory requires the 384 k5 candidate draws, including unsuccessful ones. They consumed 3,934,194 input and 3,149,093 output tokens plus their archived search prefixes (1,272,333 input and 25,770 output tokens). These figures exclude creation of the underlying practice tasks and the separate 384 direct draws collected for the reasoning experiment. Median local retrieval time for the notes was approximately 1.1 ms on commerce and 1.4 ms on OpenBot during the transfer screen. Every model input containing notes is charged in episode cost. Record retrieval uses only the visible question. Eight commerce transfer questions and one OpenBot transfer question share a source file with the bank. Each repository contributes two multi-file questions. These counts limit conclusions about multi-file and same-file transfer. The notes themselves did not receive an executable verification test.

Create the notes with `python -m studybench.experiments.practice_memory`. Run `python -m studybench.train.validate REPO --name practice-memory-screen-ARM --split memory-transfer --budgets 0,5 --samples 2 --seed 2791 --render-order server --final-effort 500`. Use `--practice-memory card` or `--practice-memory program` for the retrieval conditions, `--cheatsheet` for the full sheet and no additional flag for base. Audit each condition with `python -m studybench.train.dependence REPO score --split memory-transfer --label practice-memory-screen-ARM`. Then run `python -m studybench.experiments.practice_memory_report screen`.

## Transfer-screen inventory

All 512 episodes finished, including eight empty answers and two capped episodes. Every row was mutation-audited. All conditions used the same terminal-effort policy. The columns below give raw E2 and strict E2.

| Repository, 16 questions each | No study | Original sheet | Verified programs | Short notes | Short notes minus no study, raw E2, task-paired 95% interval |
|---|---:|---:|---:|---:|---:|
| Commerce | 21.11 / 12.06 | 17.50 / 10.56 | 20.50 / 14.31 | 26.70 / 21.20 | +5.59 [+1.00, +12.99] |
| OpenBot | 25.90 / 16.87 | 20.83 / 17.17 | 26.48 / 19.24 | 26.72 / 18.15 | +0.82 [−4.09, +6.40] |

The short notes passed the screening rule. Relative to no study their k5 raw credit changed by −1.6 points on commerce and +2.3 points on OpenBot. The original sheet had higher k5 accuracy on both repositories. On commerce the notes' mean k5 cost was 8.7K, versus 18.0K for the sheet. The complete programs failed the commerce gate. The top two retrieved records shared an annotated file with the transfer question on 3/16 commerce and 0/16 OpenBot questions. Correct module retrieval cannot explain the OpenBot point estimate under this proxy. The intervals include a substantial OpenBot loss or gain.

## Application-challenge comparison frozen before sampling

Advance the short notes to the 28 commerce and 29 OpenBot application questions previously frozen for the final-effort study. Preserve the entire bank, retriever, effort rule, temperature, 64K window, two ordinary draws and seed 2791. Compare to the archived no-study and original-sheet conditions at both 0.5 and 0.9 terminal effort. Add one placebo to test whether topical matching matters: inside each repository, sort the challenge IDs by a fixed hash and give each question the next question's pair of cards, wrapping at the end. This preserves the exact multiset of note texts and the sum of their first-call token lengths. Some pairs can coincide. Record the counts and charge all actual repeated inputs at inference.

Report raw and strict E2, direct/k5 credit and cost, paired question and primary-definition intervals, and both the topical-versus-shuffled contrast and the fraction of questions that actually change notes. Record nominal file overlap with the bank. An independently regenerated bank is warranted only if the topical notes beat both effort-matched baselines on raw E2 on both repositories, have a nonnegative equal-repository mean strict E2 difference versus matched no study, and lose at most five percentage points of k5 raw credit against matched no study on either repository. Compare to the historical ordinary-effort baselines separately. These development data can choose an independent replication. They cannot substitute for it or for a sealed exam.

## Held-out application results

All 456 new episodes finished and were mutation-audited. Five were empty and none were capped. Assignments differed for every question, and the two note conditions used the same multiset of texts. All conditions below use the same moderate terminal effort.

| Repository | Condition | Direct credit / mean cost | k5 credit / mean cost | E2 | Strict E2 |
|---|---|---:|---:|---:|---:|
| Commerce | No study | 30.4% / 12.0K | 72.3% / 9.5K | 22.75 | 11.73 |
| Commerce | Full sheet | 56.2% / 11.3K | 81.7% / 14.9K | 20.11 | 10.22 |
| Commerce | Topical notes | 34.4% / 9.8K | 73.7% / 8.6K | 25.81 | 13.37 |
| Commerce | Shuffled notes | 23.2% / 10.1K | 79.2% / 9.4K | 25.42 | 13.46 |
| OpenBot | No study | 29.5% / 9.9K | 65.1% / 10.2K | 19.38 | 11.59 |
| OpenBot | Full sheet | 32.8% / 12.8K | 81.7% / 12.4K | 19.83 | 14.65 |
| OpenBot | Topical notes | 31.2% / 8.5K | 80.8% / 9.2K | 27.29 | 15.94 |
| OpenBot | Shuffled notes | 29.5% / 9.9K | 70.7% / 9.8K | 21.57 | 13.02 |

Commerce topical notes gained +3.05 E2 over matched no study (95% task interval −2.14 to +8.62), +5.70 over the sheet (+0.89 to +10.60), and +0.39 over shuffled notes (−5.30 to +6.05). OpenBot gained +7.91 over no study (+2.57 to +12.96), +7.46 over the sheet (+4.19 to +11.29), and +5.72 over shuffled notes (+1.64 to +9.56). The OpenBot definition-clustered intervals against no study and shuffled notes include zero. The original sheet gave the highest raw k5 credit on both repositories. Strict E2 increased over matched no study on both, with intervals that include zero. These results qualify for independent study and inference replication. Commerce (`runs/validate/comparisons/commerce/practice-memory-challenge-result.json`) · OpenBot (`runs/validate/comparisons/openbot/practice-memory-challenge-result.json`) · [Replication protocol](practice-note-replication.md)
