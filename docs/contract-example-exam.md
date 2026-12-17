# Can a verified practice program help answer an exam question?

The external study material consists of all 354 Commerce and 567 OpenBot published graph practice contracts. Each card includes the original task, full reference program, and the first of the two previously shown input/output pairs, faithfully serialized. Before answering any exam question, freeze the card fingerprints and selection rules. No weight update is involved.

The automatic arm uses BM25 over the task and the source paths and qualified definition names confirmed by mutation. The visible question selects one card from its repository. There is no reader model or learned similarity function. The evidence-informed arm measures a different assignment of the exact same material. For each rubric claim, count its weight only if one contract's confirmed definitions overlap at least half the lines of every cited span and a verified decision line occurs in one of those spans. Choose the highest total weight, breaking ties by shorter displayed card and then ID. This is a diagnostic match and only the practice card reaches the answerer. Keep all questions with maximum weight of at least 25 out of 100. Five OpenBot requests involving security-boundary reproduction are excluded from all conditions. The studied population is 13 Commerce and 14 OpenBot questions, out of 32 originally eligible.

Compare automatic, evidence-informed, no study and the original full cheatsheet at identical effort. Use native base Inkling, the free 64K window, direct and k5, two independent matched seeds per question and budget, ordinary temperature one, tool-enabled effort 0.9 and tool-free terminal effort 0.5. Charge all actual answer calls including repeated prompt context. Use the original blinded claim grader and report direct and k5 rubric credit, effective tokens, direct/k5 expertise, paired question intervals and the equal-repository mean. Use the results to distinguish a useful card from an effective automatic selection procedure. A positive diagnostic is evidence on the deliberately covered subset. Deployment across the four repositories requires a separate unfiltered comparison.

Before inspecting study outcomes, we also defined a secondary measure of how the example affects the parts of the question it is expected to help. Score the same evidence-linked rubric claims for every arm, normalize within question by their summed weight, and report mean credit at each budget. This diagnostic can distinguish changes on the targeted behavior from changes in the rest of an answer. It leaves the primary expertise comparison unchanged.

## Results

All 432 fresh answers were graded. One was empty, one hit a generation limit, and no service failure was recorded. BM25 picked exactly the evidence-informed card for two of 27 questions. Its card met the 25-point source linkage rule for nine. A different card can teach the same behavior even when it lacks that recorded source linkage.

| Selected real questions | No study E2 | Full cheatsheet E2 | Automatic example E2 | Evidence-informed example E2 |
|---|---:|---:|---:|---:|
| Commerce, 13 | 14.12 | 7.64 | 11.76 | 13.14 |
| OpenBot, 14 | 12.39 | 10.87 | 13.97 | 14.98 |
| Equal-repository mean | 13.25 | 9.26 | 12.86 | 14.06 |

The two-budget expertise difference between automatic retrieval and no study was −0.39 (paired 95% question interval −3.28 to +1.96). Against the full sheet it was +3.61 (+1.78 to +5.33). With the evidence-informed page, the difference from no study was +0.81 (−2.14 to +3.12). Only the automatic system uses information available during a real exam. Both comparisons ran on questions intentionally selected for favorable source coverage.

The example helped at k5. Automatic mean rubric credit was 53.60%, up from 38.42% for no study, a gain of 15.19 percentage points (+8.42 to +22.48). The evidence-informed choice reached 56.70%, and the sheet 58.20%. Effective k5 costs were 13,492, 12,755, 13,319 and 19,598, respectively, in the order automatic, no study, evidence-informed and sheet.

At direct, automatic retrieval scored 28.27% against 27.95% for no study while raising mean effective cost from 7,754 to 11,953. Of the extra 4,198 effective tokens, 3,955 came from model output. Retokenizing the visible answer and stored reasoning fields separately gives approximately 350 more written-answer tokens and 3,605 more reasoning tokens. Message-marker tokens and separate retokenization account for small differences. A shorter page matters only insofar as it also changes the model’s generation or accuracy.

For the same source-linked rubric items across arms, the evidence-informed page gained 10.22 direct credit points (+1.1 to +19.0) and 22.66 k5 points (+13.5 to +32.1) over no study. The automatic page gained 0.01 and 11.22 points, respectively. This gives a reason to study more targeted examples and their effect on reasoning length. This full-program version did not establish a broad expertise gain. Complete paired results (`runs/contract-example-exam/analysis/decision.json`)
