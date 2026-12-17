# Did the answer-only checkpoints learn their own examples?

The earlier verified worked-example checkpoint failed to improve held-out expertise on both repositories. Its small training minibatch showed a modest fall in supervised loss. These observations leave open whether the model acquired the practiced behavior under ordinary generation. Supervision started after a supplied assistant text header. At deployment Inkling normally generates its own header and reasoning first.

## Diagnostic frozen before running checkpoint queries

Use every question shared by the archived worked-example training pairs and the routine application cohort from the final-effort study. This gives 19 commerce and 25 OpenBot questions. Each has two known student-visible states, the original direct prompt and the exact final tool-free prompt from an ordinary k5 search. Verify these states equal the original training contexts after appending the two assistant text-header tokens. Round-trip both archived target programs through the native completion parser. Record whether the verified and unfiltered checkpoints practiced identical answers on each question.

Compare three saved policies: base, the one-epoch verified worked-example adapter and its token- and compute-matched unfiltered adapter. Use each policy in two conditions. In the ordinary condition it can think and answer naturally at effort 0.9. In the second, supply exactly the assistant text header used in its answer-only training, then sample. This second condition tests whether the learned behavior can be elicited in the training format. It is a diagnostic intervention. All conditions share the same search history for a question and the first two frozen continuation seeds in the earlier effort study, with temperature one, a 40K generation cap and the free 64K window. Reuse the 176 matching ordinary base draws. Save and grade all 880 new draws. Charge the two prefilled tokens as input and include the original k5 search prefix in episode cost.

Use each model's ordinary hidden-case credit, stricter unflagged mutation-tracking credit, fully verified completion rate, cost and empty/capped counts. Compare the two checkpoints with base within each prompt format and budget. Report the verified-versus-unfiltered contrast and the interaction between adapter and header on strict credit. Bootstrap whole questions, keeping draws, budgets, formats and all models together. Separately score the same verified written target by teacher forcing under each of the three policies on each exact supervised context, recording mean log loss across the target and across questions. This contrasts fitting the token target with independently producing a correct working program.

A positive result on these practiced questions measures retention. If the verified adapter improves only after the header is supplied, study the mismatch between supervised and ordinary generation before increasing scale. If it fails to improve materially even in its training format, check update strength against this training-side diagnostic before spending another held-out comparison. If its ordinary behavior improves on its practiced questions while the earlier held-out result remains weak, prioritize coverage and transfer. Inspect intervals and report inconclusive outcomes. No training, checkpoint selection, private exam or paid inference belongs to this diagnostic.

## Completed retention inventory

The study graded 1,056 continuations, including 176 archived base draws, and completed all 264 likelihood replays. Native token, answer, prompt, seed and cost checks cover the whole grid. Two OpenBot programs timed out in local grading. Some answers returned to reasoning after emitting visible text. The OpenAI-style message conversion initially rejected that ordering. Grading was completed offline from the exact saved samples. Four capped prefill grades were superseded after separating later private reasoning from visible text. Replaying the 51 capped ordinary samples from the earlier final-effort grid preserved every recorded visible-answer digest.

| Repository / view | Base raw / strict | Verified adapter raw / strict | Unfiltered adapter raw / strict |
|---|---:|---:|---:|
| Commerce direct, ordinary | 43.8% / 0.0% | 50.0% / 0.0% | 46.7% / 0.0% |
| Commerce direct, supplied header | 38.6% / 0.0% | 14.8% / 0.0% | 13.5% / 0.0% |
| Commerce k5 final, ordinary | 83.9% / 31.6% | 81.2% / 44.7% | 81.9% / 44.7% |
| Commerce k5 final, supplied header | 75.3% / 34.2% | 49.7% / 30.6% | 58.2% / 26.3% |
| OpenBot direct, ordinary | 49.2% / 2.0% | 36.8% / 2.0% | 46.5% / 0.0% |
| OpenBot direct, supplied header | 42.8% / 0.0% | 1.5% / 0.0% | 5.0% / 0.0% |
| OpenBot k5 final, ordinary | 83.5% / 75.5% | 84.8% / 68.0% | 86.5% / 71.2% |
| OpenBot k5 final, supplied header | 76.8% / 61.5% | 61.8% / 48.5% | 66.5% / 49.8% |

The verified checkpoint reduced direct teacher-forced loss on the exact correct targets by 0.062 nats/token on commerce (95% task interval 0.049 to 0.079) and 0.081 on OpenBot (0.062 to 0.106), averaging one score per task. Unaided strict direct credit was unchanged on both. With the prefilled header, OpenBot mean direct cost fell from 19.6K to 0.7K and raw credit fell from 42.8% to 1.5%. Both answer-only adapters learned to finish quickly in that format. This fit did not yield usable recall of the practiced interfaces under the original protocol. The k5 ordinary strict differences for the verified checkpoint were +13.2 points on commerce (−7.9 to +34.2) and −7.5 points on OpenBot (−21.0 to +3.5). These data do not support a general rejection of agentic distillation. They identify a failure of behavioral retention in this specific answer-only training experiment. Commerce (`runs/train/worked-retention-v1/commerce/summary.json`) · OpenBot (`runs/train/worked-retention-v1/openbot/summary.json`)
