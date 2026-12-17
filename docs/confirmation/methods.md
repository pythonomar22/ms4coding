# Construction and controls

[Plan](protocol.md) · [Frozen inputs](inputs.json)

## Before sampling the new questions

The November 30 reserve consists of two sets of 96 questions written in separate copies of the pinned code by GPT-6.2 Astra at maximum effort. These are newly evaluated questions about familiar repositories. The drafts predate the final model selection. We checked the recorded question text, draft keys, prior development identifiers, author logs, study writing and source overlap. The writers and reviewers are models. There has been no independent human review.

The original archive contains 4,107 recorded command entries including repairs. A new screen found no paths to the evaluation or study folders. The earlier audit in the research log records access to OpenBot dependency type declarations. References that passed static checks ran again in the existing offline sandbox with its isolated environment, return-code check and assertion checks. We repaired 18 successful OpenBot references by importing an installed dependency directly from the server package. This changed neither the request nor the asserted behavior.

Astra wrote initial rubrics. Terra reviewed the requests, references, rubric, numbered evidence and observed execution separately, without any candidate answers. The first four Commerce pilots failed review even after a rubric edit and were excluded. Some failures were substantive. For example, the request asked about searches around expiration, while the rubric required the formula for the actual duration. One reviewer also asked for constructor excerpts for a program we had already executed. After those pilots the reviewers got surrounding code in addition to the cited excerpts. The four OpenBot pilot reviews were already underway with the shorter context. Reviewers could count successful execution as evidence for observed behavior and fixture setup. The reference, decoy and repository-blind checks used the existing grading prompt and thresholds.

Some repository-blind attempts declined to speculate. A zero for such an answer provides weak evidence that a question resists guessing. For this reason we added a second, prespecified **diagnostic** after observing construction pilots. On the locked set we ask a fresh Terra session for its best concrete prediction of each requested outcome, even when uncertain, plus the requested program. We record these scores separately and do not use them to select questions. Look at the sensitivity among questions with scores at most 40 under this stronger test.

## Short answers

A six-answer pilot on old development set A included one question per repository and each of three systems. The brevity instruction alone still allowed long outputs. Imposing a hard limit on the same prompts led to three empty responses, one from the base model and two with the sheet. We therefore kept both of these measurements and added a diagnostic that starts directly in the answer channel.

* **Brief** uses the ordinary prompt followed by the same concise-answer instruction for every system. The model can take as long as usual.
* **Capped** uses that exact prompt. Its generation limit is 3,000 minus the ceiling of input tokens divided by six. The input count comes from a prior brief call on the same messages. The cap includes thinking and visible tokens. A truncated answer is graded as received and an empty answer earns zero.
* **Text first** uses the same content and default effort marker, and pre-fills two format tokens that start visible answer text. Those tokens count as input. No content or answers are prefilled. This changes decoding behavior and is reported as a diagnostic. The six old-question pilots all produced text. Three hit the cap.

The expertise calculations use repository-level mean cost and mean credit, followed by an equal-repository average. The primary E2 and E3 results use the original direct operating point. Alternate short curves are additional controls. A frontier including every available operating point is an optimistic sensitivity analysis. No selection uses individual answer grades.

## Resources

The two smaller budgets run under the free 65,536-token model ID. The twenty-call budget uses the paid one-million-token model ID. The per-request completion ceiling there is 65,536. For [Tinker's published rates](https://tinker-docs.thinkingmachines.ai/tinker/models/models_and_pricing/), the local reservation system charges all prompt tokens as uncached at $0.15 per million plus $0.50 per million completion tokens. Realized billing may be lower when the prefill cache is used. The research cost metric counts all input at one sixth even on free requests. The evaluation subscription is a separate resource.

## Additional checks decided before evaluating the panel

We count complete 100-point answers separately from weighted credit. We also measure the share of cited spans visible after the first observation and by the last observation. A span is visible when the actual tool output includes at least half its numbered lines. A claim is covered if each of its cited spans meets that threshold. This describes the evidence supplied to the model. Citations can omit context or contain redundant lines.

For the ordinary direct, five-call and twenty-call conditions we use the [existing extractor](../../studybench/experiments/staged/programs_run.py) on the final answer. It chooses the last fenced block marked as code, falling back to the last fence. A counted program must import the repository, pass the project's static checks, and exit cleanly with output under the existing offline sandbox. We retain every trial in the denominator. A secondary score counts the original credit only on trials that pass this screen. A failed extraction or a public API called from a different working directory can depress that number, while a passing program can still be wrong. The primary grade is unchanged.

The historical pooled five-call scores for the studied notebook were 73.57 on set A and 82.50 on set B. An 8.93-point swing across those sets motivates presenting the old and fresh controls together. We compare both absolute scores and changes in the notebook advantage over the plain index. We draw independent question replicates from the two populations and preserve the original weighting within each.

The archive has 788 note keys and 5,324 practice questions on Commerce, and 1,996 note keys and 6,804 practice questions on OpenBot. All of these keys were available to the studied index. The five-call and twenty-call teacher files contain 536 and 412 retained rows for Commerce, and 534 and 419 for OpenBot, before construction of the training batches. A key can come from a round whose examples were absent from the adapter's training. The plain index uses the identical source text, access rules and first-call query with none of those extra search terms. The tool description refers to a studied notebook even for raw code. Sharing that description keeps the prompt identical within the main contrast.

For a consistency check we repeat Terra's grade for the first rollout of every five-call notebook and matched code-only answer, 200 trials chosen before grading. Repeated grades are stored separately. They never replace the primary scores. This measures how much the same judge varies across calls. It gives no estimate of agreement with a human reviewer.

A literal-text check compared all 192 requests with the archived notes, practice questions, worked answers and both teaching files, using both JSON encodings of non-ASCII characters. No complete request occurred in those files. Shared subject matter and source evidence remain possible. The [panel manifest](panel.json) records the largest word-trigram Jaccard match with prior development and practice questions and the largest share of the smaller set of cited lines shared with a prior development question.
