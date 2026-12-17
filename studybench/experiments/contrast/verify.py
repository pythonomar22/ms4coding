"""Obtain scalar labels from repeatable native runs and test one decision in an isolated copy."""
import ast
import math
import re
from collections import Counter
from functools import cache

from ...practice import checks, contracts, mutation, rules
from ...practice.contracts import canon
from ...practice.corpus import CORPORA
from ...train.study_work import replica
from .exercise import split
from .source import source


def scalar(value):
    return (value is None or isinstance(value, bool)
            or type(value) in (int, float) and abs(value) < 2**53 and math.isfinite(value)
            or isinstance(value, str) and len(value) <= 120)


@cache
def decision_lines(name, path):
    """Cheap prefilter. An accepted proposal must still survive an actual condition edit."""
    src = source(name, path)
    if path.endswith(".py"):
        return {n.lineno for n in ast.walk(ast.parse(src))
                if isinstance(n, (ast.If, ast.IfExp, ast.BoolOp, ast.Compare))}
    stack = [mutation.ts_parser(".ts").parse(src.encode()).root_node]
    lines = set()
    while stack:
        node = stack.pop()
        stack.extend(node.named_children)
        if node.type in ("if_statement", "ternary_expression") or (
                node.type == "binary_expression" and (op := node.child_by_field_name("operator"))
                and op.text.decode() in mutation.SWAP_TS):
            lines.add(node.start_point[0] + 1)
    return lines


def targets(name, item):
    lines = decision_lines(name, item["path"])
    return sorted({i for s in item["spans"] for i in range(s["start"], s["end"] + 1) if i in lines})


def problems(name, item, proposal):
    program = proposal["program"]
    values = proposal["values"]
    line = proposal["line"]
    if re.search(r"[\ud800-\udfff\x00]", program):
        return ["Use valid source text without nulls or isolated surrogate code points."]
    if type(line) is not int or not any(s["start"] <= line <= s["end"] for s in item["spans"]):
        return ["Choose one starred line in the primary source file."]
    if (not 8 <= len(values) <= 16 or not all(map(scalar, values))
            or len({canon(x) for x in values}) != len(values)):
        return ["Use 8 to 16 distinct small JSON scalar values for the one varying input."]
    if len(program) > 6000 or not re.search(CORPORA[name].imports, program, re.M):
        return ["Keep the wrapper under 6,000 characters and import the actual repository."]
    if not re.search(r"\b(?:def|function)\s+solve\s*\(", program):
        return ["Define solve as requested."]
    if re.search(r"\b(?:assert|eval|exec|__import__|print|require)\b|console\.\w+|_bc_|BC_", program):
        return ["Remove assertions, dynamic loading, printing and harness references."]
    errors = rules.problems(name, program)
    if checks.private(name, program):
        errors.append("Use public members only.")
    if replica(name, program, item["spans"]):
        errors.append("Use the imported definitions directly.")
    return errors


def interventions(name, path, line):
    """Only change the specified condition. Ignore candidates that rewrite returns, constants or whole calls."""
    for pos, before, after, src in mutation.mutants(path, source(name, path), line, line, {line}):
        conditional = (after.startswith(("(not (", "(!(")) or after in ("(False)", "(True)", "(true)", "(false)")
                       or before in mutation.SWAP_TS or (path.endswith(".py") and after.startswith("(")
                       and re.search(r"[=!<>]|\bis\b|\bin\b|\band\b|\bor\b", before)))
        if pos == line and conditional and before.count("\n") < 4:
            yield before, after, src


def distinct_effect(native, changed):
    """A crash earns no credit. Reject changes that leave all valid scalar outcomes intact."""
    return [i for i, (x, y) in enumerate(zip(native, changed)) if scalar(y) and canon(x) != canon(y)]


async def run(name, program, values, root=None):
    cases = [{"value": v} for v in values]
    out, code, text = await contracts.outputs(name, program, cases, timeout=20, root=root)
    if code == 97 or "sandbox_apply" in text or "sandbox-exec:" in text:
        raise RuntimeError("Practice sandbox unavailable")
    return out, text[-750:]


async def verify(name, item, proposal):
    errors = problems(name, item, proposal)
    if errors:
        return None, errors[0]
    path, line = item["path"], proposal["line"]
    options = list(interventions(name, path, line))
    if not options:
        return None, "Select a single-line if condition or comparison on a starred line."
    program, values = proposal["program"], proposal["values"]
    native, text = await run(name, program, values)
    if native is None or not all(map(scalar, native)):
        return None, "Require a small scalar for every input, without unhandled exceptions.\n" + text
    labels = Counter(map(canon, native))
    if len(labels) < 2 or sum(n // 2 for n in labels.values()) < 2:
        return None, "Choose inputs giving different outcomes and several repeated outputs."
    if all(canon(x) == canon(y) for x, y in zip(values, native)):
        return None, "Measure an actual consequence. This output only echoes its input."
    reverse, _ = await run(name, program, values[::-1])
    if not reverse or canon(native) != canon(reverse[::-1]):
        return None, "Different results replaying in reverse. Recreate all state within solve."
    copy = await mutation.Copies.take(name)
    issue = "Changing that exact condition did not change any valid scalar. Target the rule that decides it."
    try:
        for before, after, replacement in options[:4]:
            copy.swap(path, replacement)
            try:
                changed, _ = await run(name, program, values, root=copy.root)
            finally:
                copy.restore(path)
            if changed is not None and (affected := distinct_effect(native, changed)):
                record = {**proposal, "outputs": native, "before": before, "after": after, "affected": affected,
                          "alternate": [changed[i] for i in affected]}
                if pairs := split({"id": item["id"], **record}):
                    return {**record, **pairs}, ""
                issue = "Vary inputs on both sides of the decision and include several values per outcome."
    finally:
        mutation.Copies.give(name, copy)
    return None, issue
