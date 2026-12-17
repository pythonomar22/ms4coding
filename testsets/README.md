# Coding exams

Each JSONL row contains a user question, a reference answer with a program, a weighted rubric and supporting source excerpts. During evaluation the agent sees the question. The grader uses the answer key. See [Appendix A](../paper/main.pdf#page=12) for question selection, review and differences from the StudyBench procedure.

| Repository | Project exam (`--exam test`) | StudyBench (`--exam original`) | Pinned source | License for source excerpts |
|:--|--:|--:|:--|:--|
| DSPy | [50](dspy.jsonl) | [30](original/dspy.jsonl) | [9cdb0aac](https://github.com/stanfordnlp/dspy/tree/9cdb0aac28b2a04b064e40697ccd301872cf6a43) | [MIT](licenses/dspy/LICENSE) |
| OpenClaw | [50](openclaw.jsonl) | [20](original/openclaw.jsonl) | [da228660](https://github.com/openclaw/openclaw/tree/da228660306b55a9cce3b973946f3aacfc515848) | [MIT](licenses/openclaw/LICENSE) |
| Commerce | [50](commerce.jsonl) | — | [fd4d5922](https://github.com/anthropics/commerce-agents/tree/fd4d59224ab96b43c6dc6888207c67b3bd5a24cf) | [Apache 2.0](licenses/commerce/LICENSE) |
| OpenBot | [50](openbot.jsonl) | — | [1a15d8fe](https://github.com/CopilotKit/OpenBot/tree/1a15d8fec70fdb57298922d101b5ae54726fdf63) | [MIT](licenses/openbot/LICENSE) |

The [original exams](original/README.md) come from Li et al., [Machine Studying](https://openreview.net/forum?id=e7duOnFgL7). The [dataset](https://huggingface.co/datasets/jacobli/studybench) is released under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We include the original question files unchanged and record their checksums alongside them.

[Development questions](../devsets/) and the model’s training exercises serve separate purposes. The [practice generator](../studybench/train/study_exam.py) works from the source code. The [development generator](../studybench/devset.py) is for experimental controls. The process used to write the four project exams is documented in the paper.
