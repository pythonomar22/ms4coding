"""Independent development material and source provenance for the four-repository pilot."""

import json

from ..config import ROOT
from .agreement import seed
from .evidence_index import lines

# The OpenClaw questions were written against the pinned source before any retrieval or answer scores.
CLAW = [
    (
        "poll-preview",
        "I am previewing a three-option poll on a channel that supports polls but allows at most two options. One option is only whitespace. What happens in dry-run mode, and what changes if all three options have text?",
        [
            (
                "Whitespace is stripped and blank options removed, so the two remaining options meet the cap.",
                [("src/polls.ts", 36, 51)],
            ),
            (
                "The channel's cap is applied before the dry-run return; three real options fail validation, while a valid preview returns without sending.",
                [("src/infra/outbound/message.ts", 353, 379)],
            ),
        ],
        "Both previews pass, keep all three original option strings, and skip validation until delivery.",
    ),
    (
        "schedule-display",
        "Two saved cron jobs use 0 * * * * in Europe/Paris. One leaves the stagger unset, and the other explicitly sets it to zero. How will the cron list distinguish their timing?",
        [
            (
                "The recurring top-of-hour expression defaults to a five-minute stagger, while explicit zero takes precedence.",
                [("src/cron/stagger.ts", 3, 19), ("src/cron/stagger.ts", 35, 46)],
            ),
            (
                "The list displays the cron expression and timezone for both; the first shows a stagger of five minutes and the second is marked exact.",
                [("src/cli/cron-cli/shared.ts", 185, 199)],
            ),
        ],
        "Both are shown as exact and the timezone is omitted when a cron expression is used.",
    ),
    (
        "session-picker",
        "In the terminal session picker, one session was updated ten days ago and has a preview split across several lines. A second has the same preview but no update timestamp. What descriptions will I see?",
        [
            (
                "The older dated entry uses a short month/day date and the cleaned single-line preview, separated by a middle dot.",
                [
                    ("src/tui/tui-command-handlers.ts", 174, 181),
                    ("src/infra/format-time/format-relative.ts", 97, 110),
                ],
            ),
            (
                "A missing timestamp leaves just the trimmed whitespace-collapsed preview, with no date or separator.",
                [("src/tui/tui-command-handlers.ts", 174, 181)],
            ),
        ],
        "Both previews preserve newlines. The old one always shows an elapsed day count and the undated one prefixes an unknown date.",
    ),
    (
        "chat-phases",
        "An assistant message in the terminal chat has separate commentary and final-answer text blocks. Which text is displayed, and what happens for an older successful message that just has plain unphased text?",
        [
            (
                "Visible-text extraction prefers the explicitly final-answer blocks and leaves out commentary.",
                [
                    ("src/shared/chat-message-content.ts", 156, 179),
                    ("src/shared/chat-message-content.ts", 182, 188),
                ],
            ),
            (
                "If no final block exists it tries unphased text; a nonempty result is cleaned and displayed by the terminal.",
                [
                    ("src/shared/chat-message-content.ts", 121, 133),
                    ("src/shared/chat-message-content.ts", 182, 188),
                    ("src/tui/tui-formatters.ts", 299, 305),
                ],
            ),
        ],
        "The screen joins commentary and final text together and suppresses unphased legacy messages.",
    ),
    (
        "heartbeat-history",
        "During history cleanup, a recognized scheduled heartbeat prompt is followed immediately by a text reply ending in HEARTBEAT_OK with just a tiny note within the acknowledgment length allowance. What happens to the pair, and what if the same reply also contains an image?",
        [
            (
                "A short remaining note within the limit still counts as a skippable acknowledgment; the adjacent prompt and reply are both removed.",
                [
                    ("src/auto-reply/heartbeat.ts", 165, 184),
                    ("src/auto-reply/heartbeat-filter.ts", 81, 94),
                ],
            ),
            (
                "A non-text block prevents the reply qualifying, so the pair stays in history.",
                [
                    ("src/auto-reply/heartbeat-filter.ts", 57, 69),
                    ("src/auto-reply/heartbeat-filter.ts", 81, 94),
                ],
            ),
        ],
        "Any trailing note forces the pair to stay, while a reply containing an image is silently dropped.",
    ),
    (
        "log-tail",
        "I pipe the live logs command into a program that stops reading early. If stdout reports EPIPE, how does the CLI report it, and what happens to later lines written through its shared output writer?",
        [
            (
                "The log CLI attempts a stderr notice naming stdout, the error code and stopping the tail, clearing the progress line.",
                [("src/cli/logs-cli.ts", 180, 193)],
            ),
            (
                "The writer marks itself closed, notifies only once and declines subsequent writes through that writer.",
                [("src/terminal/stream-writer.ts", 13, 51)],
            ),
        ],
        "It retries the closed pipe indefinitely and emits a fresh notice on stdout for every later line.",
    ),
    (
        "irc-table",
        "I send a Markdown table to IRC as a reply with a reply target, and this account has table rendering set to block. What happens to the table and where is the reply reference put?",
        [
            (
                "Block mode is converted to code-table rendering for the detected Markdown table.",
                [("src/markdown/tables.ts", 13, 28), ("src/markdown/ir.ts", 714, 722)],
            ),
            (
                "IRC converts the trimmed message first and appends two newlines followed by [reply:TARGET] to the prepared message.",
                [("extensions/irc/src/send.ts", 69, 79)],
            ),
        ],
        "Block mode turns it into a bullet list and the reply ID is prepended as a heading.",
    ),
    (
        "telegram-length",
        "I send rich Markdown to Telegram. A portion looks short enough in plain text but the HTML tags push its rendered length past the message limit. Which representation drives splitting, and what does the resulting chunk expose?",
        [
            (
                "The Telegram formatter measures rendered HTML length and the shared chunker tries to split an oversized rendered chunk further.",
                [
                    ("extensions/telegram/src/format.ts", 441, 453),
                    ("src/markdown/render-aware-chunking.ts", 28, 56),
                ],
            ),
            (
                "Each result exposes the rendered HTML and the corresponding source chunk's text separately.",
                [("extensions/telegram/src/format.ts", 445, 453)],
            ),
        ],
        "Only the plain-text count is used and the formatter returns HTML alone.",
    ),
]


def claw():
    out = {}
    for key, query, claims, wrong in CLAW:
        evidence, rubric, known = [], [], {}
        for i, (claim, spans) in enumerate(claims, 1):
            ids = []
            for path, lo, hi in spans:
                if (path, lo, hi) not in known:
                    src = lines("openclaw", path)
                    if not 1 <= lo <= hi <= len(src):
                        raise ValueError((path, lo, hi, len(src)))
                    sid = known[path, lo, hi] = f"s{len(evidence) + 1}"
                    evidence.append(
                        {
                            "span_id": sid,
                            "path": path,
                            "start_line": lo,
                            "end_line": hi,
                            "excerpt": "\n".join(src[lo - 1 : hi]),
                        }
                    )
                ids.append(known[path, lo, hi])
            rubric.append(
                {
                    "claim_id": str(i),
                    "claim_type": "behavior",
                    "weight": 50,
                    "statement": claim,
                    "span_ids": ids,
                }
            )
        out[key] = {
            "id": key,
            "question": query,
            "topic": "product behavior",
            "definition": key,
            "gold_answer": " ".join(c[0] for c in claims),
            "wrong": wrong,
            "evidence": evidence,
            "rubric": rubric,
        }
    return out


def questions(name):
    if name == "openclaw":
        return claw()
    pools = (
        ["dspy-documented-workflows-v1"]
        if name == "dspy"
        else ["integration-questions-v1", "compact-source-replication-v1"]
    )
    bank = {}
    for pool in pools:
        bank.update(
            json.loads(
                (ROOT / "runs/train" / pool / name / "questions.json").read_text()
            )
        )
    # Select six multi-file and two single-file questions where available. Prefer new topics within each stratum.
    ordered = sorted(bank, key=lambda k: seed("evidence-pilot-cohort-9413", name, k))
    selected = []
    topics = set()
    for multi, target in ((True, 6), (False, 2)):
        group = [
            k
            for k in ordered
            if (len({e["path"] for e in bank[k]["evidence"]}) > 1) == multi
        ]
        picked = []
        for k in group:
            if bank[k]["definition"] not in topics and len(picked) < target:
                picked.append(k)
                topics.add(bank[k]["definition"])
        picked.extend(k for k in group if k not in picked and len(picked) < target)
        selected.extend(picked)
    selected.extend(k for k in ordered if k not in selected and len(selected) < 8)
    if len(selected) != 8:
        raise ValueError("Incomplete development cohort")
    return {k: bank[k] for k in selected}
