# Can Inkling study source so users can find the second piece of evidence?

The raw production index supported a large gain on explanatory application questions. It missed some cited sources on every practical application and documented DSPy question. A file name alone can be recognizable without giving the answerer usable code. Test whether a single question-blind pass by Inkling can improve which raw passages a future user retrieves. Prepare an index for all three repositories before using any later question as a query. The paper comparison needs to distinguish the benefit of study from the benefit of merely selecting a different file.

Use the complete frozen production banks. Within each file group at most eight consecutive entries per request. Show the actual passages and their paths and ask the untrained Inkling to write a short natural-language search description for each. The description should name the ordinary workflow, observable condition and outcome supported by the text. It sees no questions, evidence annotations, answer grades, private test data or previous recipes' outputs. Use fixed study seeds, record tokens and completeness, and allow a second attempt for missing descriptions. The raw text is the only content the subsequent answerer sees. A blank or missing description contributes no search terms. Materials from the study must carry native token costs separately from answering.

Keep the original raw top passage in position one. Compare these prespecified choices for position two.

- The original second raw passage, which can be in the same file.
- The highest remaining raw match in another file, using the original raw index.
- The highest description match in another file, using BM25 on only the stored description. Break ties by passage key. Fall back to the raw cross-file choice when the description index finds no candidate from another file.
- The same procedure with descriptions reassigned by a fixed permutation across files before indexing. Preserve the amount of study text, the first passage, the raw corpus and the answering format.

If raw search returns no first passage, all four variants return no context. If a different file has no positive-scoring candidate under either applicable index, supply the first passage only. Report the full-corpus study size and how closely the matched methods agree. Never put guessed alias text in the answerer's context.

First screen every variant on the existing 32 explanatory and 13 practical application questions and 20 documented DSPy questions. Primary statistic for this retrieval screen is the share of gold evidence lines covered, averaging within each question before the previously fixed source and repository aggregation. Also report any hit, half of every span and coverage by the second passage, plus the distribution for questions with evidence across more than one file. Require a five-percentage-point gain over raw cross-file on practical applications or on DSPy, positive margins over reassigned descriptions on that population and at least zero margin over raw cross-file in the other, with primary application coverage within five points of the original retrieval. These are development gates. If they fail, record the study cost and stop this design before sampling answers. If they pass, evaluate all three new routing policies on all three populations using the original matched answer seeds, direct and k5, ordinary model effort and charged raw context. Compare against the original full index, no study and original sheet. Require a positive source-clustered E2 margin over raw cross-file and no study on the populations that motivated the study, and preserve the primary application gain. A success would still need an untouched replication before a private exam or k20 decision.

## Results

Inkling described 4,229 of 4,240 production passages across the three codebases. Two capped requests were retried and every passage received an attributable response. The final index held 112,649 description tokens. Building it used 756 study calls, 2,014,534 input tokens and 1,049,359 output tokens.

| Mean fraction of annotated lines visible | Original pair | Raw cross-file pair | Studied cross-file pair | Permuted descriptions |
| --- | ---: | ---: | ---: | ---: |
| Application explanations | 74.2% | 74.2% | 71.4% | 68.1% |
| Practical application questions | 22.9% | 22.9% | 18.7% | 16.2% |
| Documented DSPy workflows | 9.2% | 9.2% | 13.7% | 9.2% |

Real descriptions helped relative to their permutation in every population, but the practical application result fell 4.1 points against ordinary cross-file search. The DSPy improvement was 4.5 points. Neither harder population passed the five-point screen, and their effects moved in opposite directions. The registered stopping rule ended this variant before answer sampling. These are retrieval measurements. They say how often relevant lines reached the reader, while leaving downstream accuracy unmeasured. Screen and decision (`runs/train/passage-study-index-v1/analysis/decision.json`)
