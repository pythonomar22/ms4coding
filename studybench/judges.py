"""Judges answer one grading prompt with text, plus a usage record.

A judge is named by a spec "<backend>:<model>":
  codex:<model>   `codex exec` on the ChatGPT subscription (no API credits), e.g. codex:gpt-6.1-terra
  tinker:<model>  Tinker's OpenAI-compatible API, e.g. tinker:thinkingmachines/Inkling-2-Mini:peft:65536:free
"""
import asyncio
import json
import tempfile
import time
from pathlib import Path

from .llm import LLM, Throttle


class JudgeError(Exception):
    pass


async def codex(prompt: str, schema: dict, model: str, cwd: Path | None = None, effort: str | None = None,
                timeout: float = 3600) -> tuple[str, dict]:
    """One `codex exec` process: the final message, constrained to `schema`, and its usage (turn.completed).
    Read-only sandbox, no user config, nothing kept. `cwd`: the directory the agent works in (default: an empty
    scratch directory, for prompts that carry everything they need). The prompt goes on stdin."""
    with tempfile.TemporaryDirectory() as tmp:
        schema_path, answer_path = Path(tmp, "schema.json"), Path(tmp, "answer.json")
        schema_path.write_text(json.dumps(schema))
        start = time.monotonic()
        proc = await asyncio.create_subprocess_exec(
            "codex", "exec", "-m", model, "-s", "read-only", "-C", str(cwd or tmp),
            "--skip-git-repo-check", "--ephemeral", "--ignore-user-config", "--json",
            *(["-c", f'model_reasoning_effort="{effort}"'] if effort else []),
            "--output-schema", str(schema_path), "-o", str(answer_path), "-",
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE)
        try:
            stdout, stderr = await asyncio.wait_for(proc.communicate(prompt.encode()), timeout)
        except asyncio.TimeoutError:
            proc.kill()
            await proc.wait()
            raise JudgeError(f"codex exec gave no answer in {timeout:.0f} s") from None
        events = [json.loads(line) for line in stdout.splitlines() if line.startswith(b"{")]
        usage = next((e["usage"] for e in events if e.get("type") == "turn.completed"), None)
        if proc.returncode != 0 or usage is None or not answer_path.exists():
            errors = [e for e in events if e.get("type") in ("error", "turn.failed")]
            raise JudgeError(f"codex exit {proc.returncode}: {json.dumps(errors)[:500]} "
                             f"{stderr.decode(errors='replace')[-500:]}")
        commands = [e["item"]["command"] for e in events if e.get("type") == "item.completed"
                    and e.get("item", {}).get("type") == "command_execution"]  # what the agent ran, to audit
        return answer_path.read_text(), {**usage, "latency_s": round(time.monotonic() - start, 2),
                                         **({"commands": commands} if commands else {})}


class CodexJudge:
    """One `codex exec` process per prompt, in an empty read-only scratch directory."""

    def __init__(self, model: str, concurrency: int):
        self.model, self._slots = model, asyncio.Semaphore(concurrency)

    async def ask(self, prompt: str, schema: dict) -> tuple[str, dict]:
        async with self._slots:
            return await codex(prompt, schema, self.model)


class TinkerJudge:
    """Chat completion on Tinker; the server ignores output schemas, so the parser enforces it."""

    def __init__(self, model: str, concurrency: int):
        self.llm = LLM(model, Throttle(concurrency))

    async def ask(self, prompt: str, schema: dict) -> tuple[str, dict]:
        async with self.llm.throttle:
            message, record = await self.llm.chat([{"role": "user", "content": prompt}])
        return message["content"], record


def make_judge(spec: str, concurrency: int):
    backend, _, model = spec.partition(":")
    return {"codex": CodexJudge, "tinker": TinkerJudge}[backend](model, concurrency)


def judge_dirname(spec: str) -> str:
    """Folder name for a judge's grades, e.g. codex_gpt-6.1-terra."""
    return spec.replace("/", "_").replace(":", "_")
