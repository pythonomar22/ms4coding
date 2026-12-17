# How much exam evidence would graph-generated examples cover?

We replayed the source-selection stage of the original cross-file practice generator on our four pinned repository graphs and compared its proposed writing material with all 200 real exam questions. All 1,162 annotated evidence excerpts were checked against the pinned source. No examples were generated. The generator targets functions together with related definitions in other files. The results below measure whether the example writer could see the relevant source. Writing, verification, retrieval and answering can each change the outcome.

## Source available at the original study budget

A packet is the source available for one proposed example. A cited span counts as substantially covered when the packet contains at least half its lines. “Any line” is intentionally weaker. For the single-packet columns, choose the best available packet with the benefit of the exam annotations. For the last column, combine all the selected packets.

| Actual exam | Distinct packets | Any cited line anywhere | One packet covers at least half the spans | One packet covers every span | All packets together cover every span |
|---|---:|---:|---:|---:|---:|
| DSPy (50) | 133 | 50 | 31 | 1 | 16 |
| OpenClaw (50) | 200 | 19 | 5 | 1 | 1 |
| Commerce (50) | 101 | 50 | 25 | 0 | 15 |
| OpenBot (50) | 212 | 49 | 38 | 5 | 18 |
| **Total (200)** | **646** | **168** | **99** | **7** | **50** |

The original generation script requests 133, 200, 200 and 212 draws, respectively. Commerce exhausted its 101 distinct packets and began a second sweep, which creates another writing opportunity with the same source. OpenClaw has 6,419 distinct packets. Including all of them increases its counts from 19 to 50 for any cited line, from 5 to 35 for half the spans and from 1 to 5 for all spans in one packet. Across the four repositories exhaustive indexing yields 11 single-packet all-span matches, compared with seven at the original study budget. Holding the selected home chunks fixed and dropping their cross-file neighbors lowers the half-the-spans count from 99 to 65.

Some questions cite upstream tests. The original method selects production definitions. Restricting measurement to production citations gives ten single-packet all-span matches and 93 all-packets-combined matches out of 200 at the original budget. The primary table uses every citation. A model can answer correctly from other evidence or prior knowledge, and a generated example can omit a branch that its writer saw.

## Coverage of what we already generated

| Existing bank | Questions | Examples or pages | Any cited line somewhere in the bank | One example’s definitions substantially cover every span |
|---|---:|---:|---:|---:|
| Verified notebook, Commerce | 50 | 15 | 3 | 0 |
| Verified notebook, OpenBot | 50 | 15 | 3 | 0 |
| Graph practice contracts, Commerce | 50 | 354 | 49 | 1 |
| Graph practice contracts, OpenBot | 50 | 567 | 46 | 2 |

The last two rows use the score-changing source definitions recorded by the mutation validator. Narrowing the comparison further to the exact decision-site lines that passed that check, the existing contracts hit a citation on 46 Commerce and 41 OpenBot questions. A hit locates the behavior inside the annotated source. It does not establish that the example reproduces the whole scenario. The deployed notebook’s applicability reader admitted zero pages on 100 questions even though the notebook’s source definitions overlapped six. [Notebook exam](verified-notebook-exam.md)

## From available source to a selected example

Using only the visible exam question, BM25 over packet paths and symbol names selected a substantially all-span-covering packet for 4/200 questions. Combining its first three selections covered all spans on 7/200. Ranking the same packets by the text of the source instead yielded 3/200 and 6/200. By comparison, an annotation-informed selector could cover every span with at most three original packets for at least 37/200 questions. This uses an exact minimum set cover under the requirement that one member of the set independently covers half of each assigned span. Pieces from different packets can sometimes add up to the threshold for a span, so the count is conservative.

For example, the commerce question about previewing a telecom plan and completing a comparison card cites six spans across enrichment, presentation and execution. The best single source packet touched four spans. Its source covered the citations for 30% of rubric weight. The entire bank covered the citations for 100%. The three name-ranked packets covered citations for 15%. Those percentages describe where rubric evidence lives. No answer was scored by this diagnostic.

## Adaptation using maintainer tests

We also constructed possible examples from a particular upstream test and the production packets containing the functions it calls. We matched names spelled as calls in the captured test body to unambiguous production targets linked from its test file by the repository graph. Starting with those targets, we added up to three cross-file packets covering the most remaining names, plus the visible excerpt from the test. This lexical and graph-based match is approximate. It supplies a concrete behavior for a future writer to reproduce. We used the whole available test index in this diagnostic, so the bank is substantially larger and individual packets can contain more source.

| Actual exam | Eligible test packets | Best packet covers at least half the spans | Best packet covers every span | Top question-only retrieved packet covers every span |
|---|---:|---:|---:|---:|
| DSPy | 591 | 28 | 2 | 0 |
| OpenClaw | 22,745 | 24 | 7 | 1 |
| Commerce | 460 | 35 | 0 | 0 |
| OpenBot | 2,200 | 36 | 5 | 1 |
| **Total** | **25,996** | **123** | **14** | **2** |

Combining three retrieved test packets raises all-span coverage to 8/200. The exhaustive original graph bank reached 11/200 with its best single packet. The larger test-anchored adaptation provides a modest increase in complete source coverage given ideal selection. Blanket generation would still spend heavily on material the current retriever fails to identify.

A useful next comparison is a short verified workflow example versus a short single-operation example versus no study at identical answer effort. Use the existing graph and verified contracts on workflows where the relevant operation is known, then compare evidence-informed assignment with question-only retrieval. This measures separately whether a connected example improves the answer and whether it can be selected when needed.

## Reproducibility

The source-packet rule follows the original `seedgraph/make_practice.sh` cross-file sweep at revision `71f876f24099595fdeae2f3149e4d1e826b97caf`. Pack up to 300 home-file definition lines, retain an oversized definition intact, fill toward 400 with the strongest cross-file reference or inheritance neighbors, and sample without replacement using summed log-size weights mixed with a 30% uniform distribution. On the local pinned graphs we independently cross-checked every constructed packet, probability vector and selected packet ID against the original implementation. These are reconstructed writing inputs. Our source-language filters, roots and graph snapshots determine the populations. The already verified 921 contracts come from the later local decision-site and mutation-validation pipeline. The source-coverage diagnostic can be rerun with `python -m studybench.experiments.graph_exam_overlap REPO` after building the practice graphs and the usage-example indexes.

Aggregate JSON and compressed question-level measurements are saved for each repository. Counts count questions; the two rubric-weight and fractional measures in the aggregate files are sums over questions and can be divided by 50 for means. DSPy (`runs/graph-exam-overlap/analysis/dspy.json`) · OpenClaw (`runs/graph-exam-overlap/analysis/openclaw.json`) · Commerce (`runs/graph-exam-overlap/analysis/commerce.json`) · OpenBot (`runs/graph-exam-overlap/analysis/openbot.json`)
