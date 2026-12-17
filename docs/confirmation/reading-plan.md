# Does study help after the search is held fixed?

This is a mechanism check proposed **after** the main development results and before generating responses for this check. It uses the original two-stage adapter and the base model on development data only. It cannot influence the training decision, exam settings or reported expertise of any system. It uses neither of the supplementary indexes.

## Question

Changing the first result changed the observed training effect. But even after the same first result, the agents may receive different passages. What happens if both readers receive *all* the same search results? We can separately change whose recorded searches are shown and which weights produce the answer. These are diagnostic interventions on stored messages. No system using another agent's work is a proposed inference policy.

## Intervention

Take all three saved five-call histories for every question and each set of weights under ordinary tools, 600 histories in all. Remove the answer. Remove all free text from the intermediate assistant turns, including private reasoning. Preserve the system and developer messages, the exact requests to tools and the tool outputs in order. Every intermediate assistant message has an action. No history has elided outputs. All 600 originally carried reasoning and three also contained visible prose. Removing these fields changes the input, so obtain **fresh answers in every condition**.

Complete each history once with each reader. Verify identical final prompts and lengths within history. Use the default endpoint, settings, final user instruction, full remaining context window and grading procedure. Allow no new tool calls. Retain partial and empty responses. Use all 1,200 grades. Check a small sample of input construction and rendering before the full run. Preserve the original costs of acquiring the histories when computing total cost. The stored thoughts have already cost tokens even though the readers do not see them.

## Analysis

With the base reader fixed, measure the change in mean rubric credit from showing the trained search history in place of the base history. Repeat for the trained reader. Average these two differences to summarize the effect of **which search history is shown**. Analogously average the two within-history reader differences to summarize the effect of **which reader sees it**. Report the interaction between these factors, their contrast and the difference between the two diagonal conditions. Report each repository, paired 95% question intervals and whole-topic sensitivity. Average the three responses per question, draw questions within each repository and preserve all four pairings in each of 10,000 draws.

A contrast favoring trained search histories with a smaller reader difference would support an acquisition advantage. A gain for the trained reader at fixed history would support improved use of the available information or more useful background knowledge. Compare the two new diagonal conditions with the original answers to gauge sensitivity to removing earlier prose. The search histories include the wording of queries, sequence of actions and evidence volume. They can contain hints and cannot isolate source relevance from those other differences. The resulting prompt may also be more familiar to one reader than the other. No part of the contrast measures a causal fraction of the original gain.
