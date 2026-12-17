# Can old repository practice supply verified answers that the unaided student misses?

The closed-book adapter trained on programs but did poorly at predicting fresh outputs of the same operations. Giving the answering model external verified examples was more effective. Before training new weights, test whether the same base model can generate native, verified targets about the behavior itself that it systematically misses unaided. This is a supply and fidelity experiment. Any parameter study will require its own held-out evaluation.

Use all 17 operations in the independent training-side curriculum. For each operation take its archived, verified old inputs and sort by a stable hash before pairing without replacement. Retain all pairs and disclose any odd singleton. No assessment input, output, grader score, or assessment wording may enter the question, context, selection or target. Check exact input disjointness against the prior fresh assessment after constructing the old-only training set. Use the original self-authored workflow specification and requested output path as the user-facing prompt. It describes the computation and is visible in all arms.

Compare ordinary Inkling with a teacher that sees the verified reference program, the pinned production definitions and up to four other old input/output observations for this operation. Exclude the two target inputs from all visible observations, choose varied output labels first, and record whether each target label appears among the displayed labels. Use the same model with a source-and-example packet assigned from another source file as a negative control. Pair donor packets by the operation's pair index cyclically when operation lengths differ. Charge all inputs and completion tokens. Sample two native, direct draws per pair at terminal effort 0.9, with the full available free context, matched seeds and unchanged visible answer format. Preserve the full sampled token sequences locally. Training targets must parse as the exact two output values, finish normally, contain a final answer and native termination, and come from the correctly informed condition.

Compare old-input exact credit, whole-pair success and generation expense for every arm, including both unseen-label positions and cases where the base fails. To count a pair as a reproducible teaching opportunity, require both correct-context samples to solve both outputs, neither base sample to solve the pair, and at most one whole-pair success with reassigned context. Select the first qualifying correct sample by draw index, retaining every eligible pair and recording omitted counts. A broad enough pilot needs at least four distinct operations with such a pair per repository, positive whole-pair success margins over both controls in each repository, and at least one strictly eligible pair with an output label absent from the teacher's displayed examples in each. Report direct costs, per-operation averages and counts even if qualification fails. Keep no teacher context in the prospective student prompt and do not start another optimizer run from this diagnostic.

## Target supply passed

All 492 native completions finished without reaching the generation cap. Input pairs from the original study set were disjoint from each operation's previous fresh assessment. Every correct-context packet withheld its own two target inputs. The table weights operations equally.

| Training-side result | Commerce | OpenBot |
|---|---:|---:|
| Whole pair solved, unaided | 50.0% | 45.6% |
| Whole pair solved, correct source and examples | 100.0% | 92.2% |
| Whole pair solved, different operation's packet | 48.8% | 40.0% |
| Mean effective answering tokens, unaided | 6,683 | 9,459 |
| Mean effective answering tokens, correct packet | 1,292 | 2,078 |
| Reproducible training pairs | 15 of 37 | 18 of 45 |
| Distinct operations represented | 6 of 8 | 6 of 9 |
| Selected pairs containing a label absent from the displayed examples | 6 | 9 |

All 33 selected pairs had two correct teacher completions and two unsuccessful unassisted whole-pair completions. The policy retained the first correct native turn, its unassisted student prompt fingerprint, and its provenance. Every selected target can be replayed from the local token archive. This is enough signal for a small, controlled weight-retention experiment. The teacher saw reference code as well as examples. Some outputs are recognizable by their repeated labels, and the original detailed task specification itself supplies facts about the operation. Fresh inputs and an independently worded assessment are needed to interpret subsequent learning. Registered selection and repository counts (`runs/train/verified-behavior-targets-v1/analysis/decision.json`)
