"""Render Inkling 2 chat prompts and parse its replies."""
from tml_renderers import chat, renderers
from tml_renderers.parse_errors import ParseError

RENDERER = renderers.Inkling2()
TOKENIZER = RENDERER.tokenizer
STOP = RENDERER.stop()
EFFORT = 900  # the server's default effort ("high", 0.9): the exam is answered at this effort
ANSWER = TOKENIZER.encode_special("content_text")
THINKING = TOKENIZER.encode_special("content_thinking")
END_MESSAGE = TOKENIZER.encode_special("end_message")


def conversation(messages: list[dict], tools: list[dict] | None = None, effort: int = EFFORT,
                 *, render_order: str = "server") -> tuple[list[int], object]:
    """The server inserts reasoning effort after leading system messages, including tool declarations.
    The original practice protocol inserted it first. Both orders have identical token counts."""
    msgs = [m for o in chat.OpenAIMessage.from_openai_chat_dicts(messages, tools=tools) for m in o.to_messages()]
    effort_msg = chat.Message(content=chat.ThinkingEffort(effort), author=chat.Author(chat.AuthorKind.System))
    if render_order not in ("server", "legacy"):
        raise ValueError(f"Unknown render order: {render_order}")
    k = (next((i for i, m in enumerate(msgs) if m.author.kind != chat.AuthorKind.System), len(msgs))
         if render_order == "server" else 0)
    spans, parser = RENDERER.render_for_completion(msgs[:k] + [effort_msg] + msgs[k:])
    return [i for s in spans for i in (s.span.int_tokens() if callable(s.span.int_tokens) else s.span.int_tokens)], parser


def sft(messages: list[dict], tools: list[dict] | None = None, effort: int = EFFORT,
        thinking_only: bool = False) -> tuple[list[int], list[float]]:
    """A whole conversation as one supervised sequence: (tokens, loss weight per token). The weight is 1 on every
    assistant turn (its thinking, text, tool calls and end tokens) and 0 on everything the model is given. The
    effort message sits where the server puts it, so the prompt part equals `conversation(messages[:-1])`.
    `thinking_only`: the sequence ends with the last turn's thinking text, before the token that closes it, so the
    thinking is studied and nothing is taught about what follows it (more thinking, or the answer).
    An assistant turn marked `"given": True` (the student's own sampled move, kept as context) carries no loss, nor
    does anything before it."""
    given = max((i for i, m in enumerate(messages) if m.get("given")), default=-1)
    if given >= 0:
        clean = [{k: v for k, v in m.items() if k != "given"} for m in messages]
        head, _ = sft(clean[:given + 1], tools, effort)
        ids, weights = sft(clean, tools, effort, thinking_only)
        if ids[:len(head)] != head:
            raise ValueError("The conversation up to the given turn does not render as a prefix of the whole")
        return ids, [0.0] * len(head) + weights[len(head):]
    msgs = [m for o in chat.OpenAIMessage.from_openai_chat_dicts(messages, tools=tools) for m in o.to_messages()]
    effort_msg = chat.Message(content=chat.ThinkingEffort(effort), author=chat.Author(chat.AuthorKind.System))
    k = next((i for i, m in enumerate(msgs) if m.author.kind != chat.AuthorKind.System), len(msgs))
    (example,) = RENDERER.render_for_sft(msgs[:k] + [effort_msg] + msgs[k:])
    ids = [i for s in example.input_token_spans
           for i in (s.span.int_tokens() if callable(s.span.int_tokens) else s.span.int_tokens)]
    weights = [float(w) for w in example.per_token_loss_weight_unshifted]
    if len(ids) != len(weights):
        raise ValueError("The renderer returned a different number of tokens and loss weights")
    if thinking_only:
        answer = len(ids) - 1 - ids[::-1].index(ANSWER)  # the last answer marker
        before = ids[:answer]
        thinking = len(before) - before[::-1].index(THINKING) if THINKING in before else 0
        if not thinking or ANSWER in before[thinking:] or END_MESSAGE not in before[thinking:]:
            raise ValueError("A thinking-only example needs thinking right before its answer")
        end = thinking + before[thinking:].index(END_MESSAGE)  # the token that closes the thinking
        ids, weights = ids[:end], weights[:end]
    return ids, weights


def prompt_tokens(text: str, effort: int = EFFORT) -> tuple[list[int], object]:
    """(tokens of a one-message user prompt, ready for the model's reply; the parser for that reply)."""
    return conversation([{"role": "user", "content": text}], None, effort)


def text_of(content) -> str:
    """An OpenAI message content as text: a string, or the text parts of a list (several text messages in one reply)."""
    if isinstance(content, list):
        return "".join(p.get("text", "") for p in content if isinstance(p, dict))
    return content or ""


def reply(parser, tokens: list[int], turn: int = 0) -> dict:
    """A sampled completion as the exam's client records the server's reply: {role, content, reasoning_content
    [, tool_calls]} (studybench.llm.LLM.chat). Tool-call ids are made unique per turn; they are not rendered."""
    try:
        msgs = parser.parse_tokens(tokens).messages
    except Exception:  # cut off at max_tokens: no complete message, so no tool call
        thinking, answer = parse(parser, tokens)
        return {"role": "assistant", "content": answer, "reasoning_content": thinking}
    out = {"role": "assistant", "content": "", "reasoning_content": ""}
    calls = []
    try:
        parts = chat.OpenAIMessage.to_openai_chat_dicts(chat.OpenAIMessage.from_messages(msgs))
    except ValueError:
        # A native reply can return to thinking after visible text. Each native part
        # still has a well-defined role, even when the whole reply has no single Chat encoding.
        parts = [d for m in msgs for d in chat.OpenAIMessage.to_openai_chat_dicts(chat.OpenAIMessage.from_messages([m]))]
    for d in parts:
        out["content"] += text_of(d.get("content"))
        out["reasoning_content"] += text_of(d.get("reasoning_content"))
        calls += d.get("tool_calls") or []
    if calls:
        out["tool_calls"] = [{"id": f"call_{turn}_{i}", "type": "function",
                              "function": {"name": c["function"]["name"], "arguments": c["function"]["arguments"]}}
                             for i, c in enumerate(calls)]
    return out


SPECIAL_FROM = min(TOKENIZER.encode_special(n) for n in ("message_model", "content_thinking", "content_text", "end_message"))


def partial_messages(parser, tokens, error):
    for suffix in (STOP, [END_MESSAGE, *STOP]):
        try:
            return parser.parse_tokens(tokens + suffix).messages
        except ParseError:
            continue
    return error.completed_messages


def parse(parser, tokens: list[int]) -> tuple[str, str]:
    """(thinking, answer) of a sampled completion. A completion cut off at max_tokens is not a complete message, which
    the renderer's parser rejects: then the text is split at the answer marker and decoded without special tokens."""
    try:
        msgs = parser.parse_tokens(tokens).messages
    except Exception as exc:  # tml_renderers.parse_errors.ParseError: unterminated content
        k = split_point(tokens)
        if isinstance(exc, ParseError) and THINKING in tokens[k:]:
            msgs = partial_messages(parser, tokens, exc)
        else:
            text = lambda ids: TOKENIZER.decode([i for i in ids if i < SPECIAL_FROM])  # noqa: E731
            return text(tokens[:k]), text(tokens[k:])
    return ("".join(m.content.text for m in msgs if isinstance(m.content, chat.Thinking)),
            "".join(m.content.text for m in msgs if isinstance(m.content, chat.Text)))


def split_point(tokens: list[int]) -> int:
    """Index where the answer starts (its text-content token); the whole completion when it never got there."""
    return next((i for i, t in enumerate(tokens) if t == ANSWER), len(tokens))
