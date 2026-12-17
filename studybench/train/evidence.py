"""What an episode looked at: whether its tool outputs showed the code the task's answer depends on (`source_defs`).

A definition counts as seen when a read_file output covered any of its lines, or a grep output had a hit inside it.
Budget-independent measures of search quality: did the search find the evidence, did the answer use it (pass rate
when found vs not), and did the model answer without having seen it.
"""
import re

READ = re.compile(r"^(.+) \(lines (\d+)-(\d+) of \d+\)$")
NUMBERED = re.compile(r"^ *(\d+)  ")
HIT = re.compile(r"^([^:\n]+):(\d+):", re.M)


def spans(messages: list[dict]) -> list[tuple[str, int, int]]:
    """(path, first line, last line) of everything the tool outputs showed."""
    out = []
    for m in messages:
        if m["role"] != "tool":
            continue
        text = m["content"]
        header, _, body = text.partition("\n")
        if r := READ.fullmatch(header):
            start = int(r[2])
            end = start - 1
            for line in body.splitlines():
                number = NUMBERED.match(line)
                if not number or int(number[1]) != end + 1:
                    break
                end += 1
            if end >= start:
                out.append((r[1].removeprefix("./"), start, end))
        elif "matching lines" in header:
            out += [(p, int(n), int(n)) for p, n in HIT.findall(text)]
    return out


def seen(defs: list[dict], messages: list[dict]) -> list[bool]:
    shown = spans(messages)
    return [any(p == d["path"] and a <= d["end"] and b >= d["start"] for p, a, b in shown) for d in defs]
