"""Freeze a question-independent sample of ordinary public functions callable with JSON data."""

import ast
import re
import subprocess
from collections import defaultdict
from pathlib import Path

from ..config import CODEBASES, ROOT
from ..practice import graph, sandbox
from ..practice.corpus import CORPORA
from . import agreement
from ..train import dependence
from .opening_query import freeze

OUT = ROOT / "runs/train/paired-api-study-v2"
REPOS = ("commerce", "openbot", "dspy")
DOMAIN = re.compile(
    r"retail|travel|telecom|entertainment|demo_common|shopping|merchant|presentation|enrichment|primitives|metrics|signatures|predict|datasets|format|normaliz|text|message|catalog|model|schedule|routine|time|date|label|theme|voice|channel|hotkey|sort|parse|summary|transcript|content|color|language|group|display",
    re.IGNORECASE,
)
EXCLUDE = re.compile(
    r"auth|credential|secret|permission|sandbox|remote-exec|computer.exec|shell|attack|exploit|vulnerab|inject|network|cookie|private.key|encrypt|decrypt|attachment|payment|checkout|wallet|capabilit|trust.bound|session.token|download|upload|websocket|subprocess|child_process|file.system|worker.pool|/server\.py|telemetry|adapter|finetun|backdoor|traversal|malware|identity|firewall",
    re.IGNORECASE,
)
EFFECT = re.compile(
    r"\b(?:open|exec|eval|compile|__import__|input|print|fetch|WebSocket|XMLHttpRequest|require|socket|requests|httpx|subprocess|importlib|pickle|random|uuid|Date\.now|datetime\.now|new Date\(\)|Math\.random|process|os\.environ|os\.path|pathlib|Path|sqlite3|child_process|setTimeout|setInterval)\s*(?:\b|\()|\.\s*(?:execute|commit|save|write|send|delete|insert|connect|read_text|write_text|readFile|writeFile|unlink|mkdir|rmdir)\s*\(|\b(?:await|yield|global|nonlocal|while)\b",
    re.IGNORECASE,
)
PARAM = re.compile(
    r"^(?:self|cls|client|conn|db|database|cursor|transaction|ctx|repo|path|filename|directory|socket|stream|llm|model_client|provider|callback|fn|handle|storage|fs|transport|config_path)$",
    re.IGNORECASE,
)
NAME = re.compile(
    r"^(?:create(?:client|server|store)|delete|remove|save|write|send|connect|start|shutdown|load_from|register|import_|run_command|open_file|launch)",
    re.IGNORECASE,
)
BRANCH = re.compile(
    r"\b(if|else|case|for|switch|filter|map|reduce|sorted|split|replace|lower|upper|strip|join|trim|includes|some|every)\b|[<>]=?|===?|\?"
)
VALUE_NAME = re.compile(
    r"format|normaliz|parse|label|match|classif|suffix|prefix|split|join|quot|score|date|price|duration|schedule|color|text|truncate|trim|extract|quantity|calcul|hours|days|limit|convert|group|rank|canonical|title|equiv|keys|row|payload|available|amount|display|summar|deadline|reconcile|count|bucket|number|serializ|firing|occurrence|content|line|units|routingLabel|^F1$|^EM$",
    re.IGNORECASE,
)
INFRA = re.compile(
    r"callback.token|api.?key|theme.?css|admissib|guardrail|provenance|grounding|check.*sql|validate|/gates|tenant.package|/plugins/catalogue|/testing\.py|runtime.agent.sdk|runtime.messages.api|/agent_config|/host\.py|/executor\.py|/api/main\.py|/routing/model|/clients/|/teleprompt/|/streaming/|/propose/|/signature\.py|/voice/provider|configur|agent.tool|tool.call|tool.input|control.char|command|redact|sanitize|escape.html|system.prompt|private|endpoint|url|spawn|background",
    re.IGNORECASE,
)


def transforms_py(f):
    for x in ast.walk(f):
        if isinstance(
            x, (ast.If, ast.IfExp, ast.Compare, ast.comprehension, ast.For, ast.Match)
        ):
            return True
        if isinstance(x, ast.Call) and isinstance(x.func, (ast.Name, ast.Attribute)):
            name = x.func.id if isinstance(x.func, ast.Name) else x.func.attr
            if name in {
                "sorted",
                "map",
                "filter",
                "split",
                "strip",
                "join",
                "lower",
                "upper",
                "replace",
                "round",
                "sum",
                "min",
                "max",
            }:
                return True
    return False


def transforms_ts(f):
    body = f.child_by_field_name("body")
    if body is None or any(x.type == "async" for x in f.children):
        return False
    return any(
        x.type
        in {
            "if_statement",
            "ternary_expression",
            "switch_statement",
            "binary_expression",
            "for_statement",
            "for_in_statement",
        }
        or x.type == "property_identifier"
        and x.text
        in {
            b"slice",
            b"split",
            b"map",
            b"filter",
            b"reduce",
            b"join",
            b"trim",
            b"replace",
            b"sort",
            b"some",
            b"every",
        }
        for x in graph.descendants(body)
    )


N = 32


def py_module(n, path):
    repo = CORPORA[n].repo
    for directory in sandbox.python_paths(n, repo):
        try:
            rel = (repo / path).relative_to(directory).with_suffix("")
        except ValueError:
            continue
        parts = list(rel.parts)
        if parts[-1:] == ["__init__"]:
            parts.pop()
        if parts and all(p.isidentifier() for p in parts):
            return ".".join(parts)
    return None


def py_functions(text):
    tree = ast.parse(text)
    lines = text.splitlines()
    for f in tree.body:
        if (
            not isinstance(f, ast.FunctionDef)
            or f.name.startswith("_")
            or f.decorator_list
        ):
            continue
        if not transforms_py(f) or f.args.vararg or f.args.kwarg or f.args.kwonlyargs:
            continue
        params = [a.arg for a in (*f.args.posonlyargs, *f.args.args)]
        yield (
            f.name,
            f.lineno,
            f.end_lineno,
            params,
            len(params) - len(f.args.defaults),
            "\n".join(lines[f.lineno - 1 : f.end_lineno]),
        )


def ts_functions(text, path):
    data = text.encode()
    tree = graph.ts_parser(Path(path).suffix).parse(data)
    for statement in tree.root_node.named_children:
        if statement.type != "export_statement":
            continue
        decl = statement.child_by_field_name("declaration")
        if decl is None:
            continue
        defs = []
        if decl.type == "function_declaration":
            defs = [(decl.child_by_field_name("name"), decl)]
        elif decl.type == "lexical_declaration":
            for var in decl.named_children:
                value = var.child_by_field_name("value")
                if value is not None and value.type in (
                    "arrow_function",
                    "function_expression",
                ):
                    defs.append((var.child_by_field_name("name"), value))
        for name, f in defs:
            args = f.child_by_field_name("parameters")
            if name is None or args is None or not transforms_ts(f):
                continue
            params = []
            required = 0
            for arg in args.named_children:
                if arg.type not in ("required_parameter", "optional_parameter"):
                    break
                var = arg.child_by_field_name("pattern")
                if var is None or var.type not in (
                    "identifier",
                    "object_pattern",
                    "array_pattern",
                ):
                    break
                params.append(var.text.decode())
                required += (
                    arg.type == "required_parameter"
                    and arg.child_by_field_name("value") is None
                )
            else:
                yield (
                    name.text.decode(),
                    statement.start_point.row + 1,
                    statement.end_point.row + 1,
                    params,
                    required,
                    statement.text.decode(),
                )


def frame(n):
    corpus = CORPORA[n]
    repo = corpus.repo
    rev = subprocess.check_output(
        ["git", "-C", repo, "rev-parse", "HEAD"], text=True
    ).strip()
    if rev != CODEBASES[n].commit:
        raise ValueError("Source checkout changed")
    tracked = set(
        subprocess.check_output(["git", "-C", repo, "ls-files"], text=True).splitlines()
    )
    changed = set(
        subprocess.check_output(
            ["git", "-C", repo, "diff", "--name-only", "HEAD"], text=True
        ).splitlines()
    )
    byfile = defaultdict(list)
    for path in graph.code_files(n):
        if path not in tracked:
            continue
        if path in changed:
            raise ValueError(f"Working source differs from pinned revision: {path}")
        if (
            graph.is_test_path(path)
            or EXCLUDE.search(path)
            or not path.endswith((".py", ".ts"))
            or path.endswith(".d.ts")
        ):
            continue
        mod = py_module(n, path) if corpus.lang == "python" else "./" + path
        if not mod:
            continue
        text = (repo / path).read_text()
        family = (
            py_functions(text) if corpus.lang == "python" else ts_functions(text, path)
        )
        for name, lo, hi, params, required, source in family:
            if not (
                3 <= hi - lo + 1 <= 70
                and 1 <= len(params) <= 4
                and len(source) <= 4800
                and BRANCH.search(source)
                and VALUE_NAME.search(name)
                and not INFRA.search(path + " " + name)
                and DOMAIN.search(path + " " + name)
                and not NAME.search(name)
                and not EXCLUDE.search(name + " " + source)
                and not EFFECT.search(source)
                and not any(PARAM.fullmatch(p) for p in params)
            ):
                continue
            k = path + "::" + name
            byfile[path].append(
                {
                    "id": k,
                    "path": path,
                    "symbol": name,
                    "module": mod,
                    "source": source,
                    "start": lo,
                    "end": hi,
                    "required": required,
                    "params": params,
                    "sha256": dependence.digest(source),
                }
            )
    files = sorted(
        byfile, key=lambda p: (agreement.seed("paired-api-files-v1", n, p), p)
    )
    for p in files:
        byfile[p].sort(
            key=lambda v: (
                agreement.seed("paired-api-function-v1", n, v["id"]),
                v["id"],
            )
        )
    selected = []
    for i in range(max(map(len, byfile.values()), default=0)):
        for p in files:
            if i < len(byfile[p]) and len(selected) < N:
                selected.append(byfile[p][i])
    if len({v["id"] for v in selected}) != len(selected):
        raise ValueError("Duplicate public source function")
    cfg = {
        "revision": rev,
        "roots": list(corpus.roots),
        "eligible": {p: [r["id"] for r in byfile[p]] for p in files},
        "selected": {r["id"]: r for r in selected},
        "max_functions": N,
        "domain": DOMAIN.pattern,
        "excluded": EXCLUDE.pattern,
        "effect_filter": EFFECT.pattern,
        "name_filter": NAME.pattern,
        "param_filter": PARAM.pattern,
        "structural_filter": BRANCH.pattern,
        "value_name": VALUE_NAME.pattern,
        "infrastructure_exclusion": INFRA.pattern,
    }
    freeze(OUT / n / "config.json", cfg)
    return cfg


if __name__ == "__main__":
    for n in REPOS:
        c = frame(n)
        print(
            n,
            len(c["eligible"]),
            sum(map(len, c["eligible"].values())),
            len(c["selected"]),
            flush=True,
        )
