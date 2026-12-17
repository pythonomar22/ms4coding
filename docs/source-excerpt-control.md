# Does model-written study material add value beyond storing the same code?

Test two alternatives on the already used 27 upstream, 65 broader explanatory and 64 executable development questions. Freeze the same public test traces, deterministic function selection, model, answer settings and seeds as the coverage notebook. This is a mechanism comparison on development populations. Keep the new integrated scenarios separate while determining whether either procedure merits an independent test.

1. **Fixed retrieval, verbatim text.** Replay the original notebook’s two-passage selection and applicability decisions for every question. If the reader accepts, show the same selected production definitions and local dependencies in verbatim form, including their locators. The reader still sees the original authored passages and its full original cost is charged. This isolates what the model answers with after the notebook has located material. The selected verbatim source may cost more tokens and may contain details absent from the prose.
2. **Code notebook with no model study calls.** Store the same trace-selected source functions, including those for which the note writer failed its format checks. At deployment, use a unique full symbol match if present and then the top distinct positive BM25 results on locator plus source, up to two entries total. Run the same two-order 0.90 applicability reader on the selected code, charge its entire cost, and otherwise use the ordinary answer protocol. This procedure uses no generative study calls. It uses the same source-scope and profiling resources and has a larger persistent memory. Report the size of both notebooks and the costs of material actually sent.

Show the same plain passage instruction in each condition. Compute the original exposure and source-replacement conditions on new answers only when their assigned contexts differ from previously observed branches. Score the original fixed reference answers and all interventions at matched seeds; verify source digests and account for each serving call. Compare both with no study, full sheets and the written notebook. The primary comparisons are verbatim replacement minus authored notebook on the 27 questions and the raw-only system minus no study there. A claim that writing improves deployment needs a positive paired module-clustered interval for authored minus replacement. A standalone raw recipe would need the same qualifying conditions as the written coverage notebook before a separate confirmation. No parameter updates or private exam reads.

The two new arms were dispatched concurrently. In three question assignments they independently selected identical nonempty source text (one commerce upstream, one OpenBot upstream and one OpenBot executable). Retain these requests and use their agreement at common seeds as a serving reproducibility check. All previously observed empty-context answers are replayed.

## Completed comparison

On the 27 questions from the coverage-driving modules, written minus verbatim replacement was −0.89 E2 [−2.71, +0.74]. That comparison preserves exactly what was retrieved and when it was shown. A second procedure selected code directly without any generative study calls. It scored +2.52 versus no study [−1.72, +6.01] and +14.44 versus the original sheet [5.46, 21.73]. Neither the independent-transfer criterion for raw retrieval nor the criterion for attributing an advantage to the writer passed.

| Population | Repository | No study | Original sheet | Written notebook | Same retrieval, verbatim | Code-only notebook |
|---|---|---:|---:|---:|---:|---:|
| Upstream | Commerce | 76.93 | 61.69 | 77.54 | 77.66 | 81.51 |
| Upstream | OpenBot | 92.88 | 84.26 | 95.52 | 97.18 | 93.33 |
| Broader explanations | Commerce | 67.89 | 56.13 | 68.42 | 69.00 | 67.07 |
| Broader explanations | OpenBot | 70.62 | 62.50 | 70.36 | 70.36 | 69.57 |
| Execution-scored | Commerce | 72.96 | 60.69 | 79.50 | 81.53 | 80.33 |
| Execution-scored | OpenBot | 80.06 | 69.15 | 85.08 | 83.01 | 79.85 |

The code-only candidate lost 0.93 against no study on the broader questions [−1.80, +0.20], and gained 3.58 on execution-scored questions [−2.21, +9.12]. Compressing an entry has a real storage benefit. Commerce required 5,809 native text tokens for notes, locators and lookup questions against 26,538 for the code bank. OpenBot used 5,041 against 7,284. These include different numbers of entries on commerce and omit search-engine indexing overhead. All 12 common-seed pairs with identical nonempty prompts across the two new arms returned identical answer strings. Complete result (`runs/train/source-excerpt-control-v1/analysis/decision.json`)
