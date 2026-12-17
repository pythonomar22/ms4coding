"""Every fixed choice of the evaluation lives here."""
import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CODEBASE_DIR = ROOT / "codebases"
TESTSET_DIR = ROOT / "testsets"   # the exams: the test set, run only on frozen recipes
# Exam-shaped development questions (devset.py): what recipes are chosen on. Two sets per codebase:
#   a  written as the paper's generator prompt writes them; like the exams, a request may say what to show, and a
#      plausible answer with no knowledge of the code earns about a third of the credit;
#   b  written under the rule that a question never states an outcome, and kept only if an answer written from the
#      question alone scores at most 40: a gain here cannot come from reading the question well.
DEVSET_DIR = ROOT / "devsets"
# original: the questions the paper's authors released (jacobli/studybench: DSPy 30, OpenClaw 20, at the same pinned
# commits; testsets/original/README.md). Reported apart from "test", the exams the user wrote.
EXAMS = {"test": TESTSET_DIR, "dev": DEVSET_DIR / "a", "dev-b": DEVSET_DIR / "b", "dev-c": DEVSET_DIR / "c",
         "original": TESTSET_DIR / "original"}
RUNS_DIR = ROOT / "runs"


@dataclass(frozen=True)
class Codebase:
    name: str  # key used for folders, testsets and CLI flags
    title: str  # how prompts refer to the project
    url: str
    commit: str  # snapshot whose files match every testset evidence excerpt
    hidden: tuple[str, ...] = ()  # top-level paths the agent cannot see


CODEBASES = {c.name: c for c in [
    Codebase("dspy", "DSPy", "https://github.com/stanfordnlp/dspy.git",
             "9cdb0aac28b2a04b064e40697ccd301872cf6a43", hidden=("docs",)),  # paper: source + tests only
    Codebase("openclaw", "OpenClaw", "https://github.com/openclaw/openclaw.git",
             "da228660306b55a9cce3b973946f3aacfc515848"),
    Codebase("commerce", "commerce-agents", "https://github.com/anthropics/commerce-agents.git",
             "fd4d59224ab96b43c6dc6888207c67b3bd5a24cf"),
    Codebase("openbot", "OpenBot", "https://github.com/CopilotKit/OpenBot.git",
             "1a15d8fec70fdb57298922d101b5ae54726fdf63"),
]}

# Model endpoint (Tinker's OpenAI-compatible API). Sampling uses server defaults:
# temperature 1.0, top_p 1, reasoning_effort "high" (0.9).
BASE_URL = "https://tinker.thinkingmachines.dev/services/tinker-prod/oai/api/v1"
MODEL = "thinkingmachines/Inkling-2-Mini:peft:65536:free"  # free tier
PAID_MODEL = "thinkingmachines/Inkling-2-Mini"  # same weights: greedy outputs + logprobs bit-identical
# Grader, named "<backend>:<model>" (see judges.py). Codex runs on the ChatGPT subscription.
# The judge of record is Terra. While codex was unavailable (2026-11-30 to 12-04) the user had Inkling 2 Mini grade
# instead (STUDYBENCH_JUDGE=tinker:thinkingmachines/Inkling-2-Mini:peft:65536:free): its grades go to their own folder
# (runs/<run>/grades/<judge>/), comparisons are made under one judge only, and its grades are redone by Terra later.
JUDGE = os.environ.get("STUDYBENCH_JUDGE", "codex:gpt-6.1-terra")
INKLING_JUDGE = "tinker:thinkingmachines/Inkling-2-Mini:peft:65536:free"
# Context window per call (prompt + generation). Every call may generate up to the rest of the
# window (the server caps the request to fit). The prompt is held to half the window by eliding
# the oldest tool outputs (on the free tier: 32,768, ~the paper's per-turn cap; on the paid
# model it never triggers for our budgets). Estimate: chars / 3 (measured 2.8-3.3 chars/token).
CONTEXT_TOKENS = {MODEL: 65536, PAID_MODEL: 1_000_000}


def context_tokens(model: str) -> int:
    """The window of a model ID, a trained checkpoint (`tinker://...`, sampled on the free tier's base) or
    `<base model>;<checkpoint>` (the base's window)."""
    if ";" in model:
        return CONTEXT_TOKENS[model.split(";", 1)[0]]
    return CONTEXT_TOKENS.get(model, CONTEXT_TOKENS[MODEL] if model.startswith("tinker://") else None) or CONTEXT_TOKENS[model]

# Inference budgets: maximum tool calls before the agent must answer.
BUDGETS = {"direct": 0, "k5": 5, "k20": 20}


def tool_calls(budget: str) -> int:
    """The calls a budget allows: the protocol's three, or kN for a diagnostic run at N calls (k1: one look-up)."""
    return BUDGETS[budget] if budget in BUDGETS else int(budget.removeprefix("k"))
CONDITIONS = ("nostudy", "cheatsheet")
ROLLOUTS = 3
STUDY_TOOL_CALLS = 50  # forced, no early exit (paper, Appendix B)

# Token cost on the x-axis: input tokens are discounted 6x relative to output tokens.
INPUT_TOKEN_WEIGHT = 1 / 6
EXPERTISE_ANCHOR_TOKENS = 3000  # x = 0 of the log-compute axis (paper, Appendix C)

# Version of the exam harness's tools (tools.py). Runs at a tool budget compare only within a version.
HARNESS = 2

# Tool output caps, so 20 observations fit the 64K window.
MAX_READ_LINES = 200
MAX_OBSERVATION_CHARS = 8000
