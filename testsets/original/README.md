# The original StudyBench questions

The questions released by the authors of [*Machine Studying*](https://openreview.net/forum?id=e7duOnFgL7), as published at
<https://huggingface.co/datasets/jacobli/studybench> (CC-BY-4.0; the embedded source excerpts are MIT, from DSPy
and OpenClaw). Downloaded unchanged on 2026-12-11:

| file | questions | topics | sha256 |
|---|--:|--:|---|
| `dspy.jsonl` | 30 | 6 | `c814c8da2d49aa892930a9d4408f087707720d9e6f84511de7479d0854580325` |
| `openclaw.jsonl` | 20 | 4 | `d08f953f9480623a54762fae9fa8b35a9538b375692c4d058895aeba5a1dc50f` |

Same schema as `testsets/*.jsonl` (id, topic, question, gold_answer, rubric with weights summing to 100, evidence),
and the same pinned commits as `codebases/` (DSPy `9cdb0aac`, OpenClaw `da228660`): all 183 and 111 evidence
excerpts are identical to our checkouts. No id and no question text is shared with the project exams
(`testsets/dspy.jsonl`, `testsets/openclaw.jsonl`), and none of these questions was in this repository before.

Run as `--exam original` (`studybench/config.py`); results are reported apart from the four exams.
