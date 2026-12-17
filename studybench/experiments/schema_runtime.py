"""Standalone typed-API adapter bundled inside an offline corpus-specific Python process."""

import dataclasses
import datetime
import decimal
import enum
import importlib
import inspect
import json
import os
import re
import types
import typing
from collections import abc

from pydantic import BaseModel, TypeAdapter
from pydantic_core import to_jsonable_python

PACKAGES = {
    "commerce_common",
    "shopping_agent",
    "merchant_agent",
    "retail",
    "telecom",
    "travel",
    "entertainment",
    "demo_common",
    "dspy",
}
PRIMITIVE = {str, int, bool, float, bytes, type(None), typing.Any}
CONTAINERS = {
    list,
    tuple,
    dict,
    set,
    frozenset,
    abc.Iterable,
    abc.Sequence,
    abc.Mapping,
    abc.MutableMapping,
    typing.Union,
    types.UnionType,
}
RICH = {
    datetime.date,
    datetime.time,
    datetime.datetime,
    datetime.timedelta,
    decimal.Decimal,
}
FIELD = re.compile(
    r"password|credential|api[_-]?key|secret[_-]?(key|token)|access[_-]?token|shell[_-]?command|connection[_-]?string",
    re.IGNORECASE,
)


def classify(t):
    if t in PRIMITIVE or t is Ellipsis:
        return True, False
    if t in RICH:
        return True, True
    base = typing.get_origin(t)
    args = typing.get_args(t)
    if base is typing.Literal:
        return True, False
    if base is typing.Annotated:
        return classify(args[0])
    if base in CONTAINERS:
        children = [classify(a) for a in args]
        return all(v[0] for v in children), any(v[1] for v in children)
    if t in CONTAINERS:
        return True, False
    if (
        inspect.isclass(t)
        and t.__module__.split(".")[0] in PACKAGES
        and (issubclass(t, (BaseModel, enum.Enum)) or dataclasses.is_dataclass(t))
    ):
        return True, True
    return False, False


def check_schema(v):
    if isinstance(v, dict):
        if any(FIELD.search(k) for k in v.get("properties", {})):
            return False
        return all(check_schema(x) for x in v.values())
    if isinstance(v, list):
        return all(check_schema(x) for x in v)
    return True


def request(cfg):
    fn = getattr(importlib.import_module(cfg["module"]), cfg["symbol"])
    if os.path.realpath(inspect.getsourcefile(fn)) != cfg["file"]:
        raise RuntimeError("Source module differs")
    hints = typing.get_type_hints(fn)
    schema = {}
    adapters = []
    names = {}
    rich = False
    for key in cfg["params"]:
        t = hints.get(key, typing.Any)
        ok, complex_input = classify(t)
        if not ok:
            return {
                "status": "unsupported_annotation",
                "parameter": key,
                "type": str(t),
            }
        rich |= complex_input
        try:
            adapter = TypeAdapter(t)
            shape = adapter.json_schema(mode="validation")
        except Exception as exc:
            return {"status": "schema_unavailable", "type": type(exc).__name__}
        if not check_schema(shape):
            return {"status": "excluded_schema"}
        schema[key] = shape
        names[key] = str(t)
        adapters.append(adapter)
    if not rich:
        return {"status": "plain_types_only"}
    if "inputs" not in cfg:
        return {"status": "eligible", "schemas": schema, "types": names}
    records = []
    for args in cfg["inputs"]:
        try:
            hydrated = [
                adapter.validate_json(json.dumps(v, allow_nan=False))
                for adapter, v in zip(adapters[: len(args)], args, strict=True)
            ]
        except Exception as exc:
            records.append({"ok": False, "error": "validation/" + type(exc).__name__})
            continue
        try:
            result = to_jsonable_python(fn(*hydrated))
            if len(json.dumps(result, allow_nan=False)) > 16000:
                raise ValueError("Output exceeds study limit")
            records.append({"ok": True, "value": result})
        except Exception as exc:
            records.append({"ok": False, "error": "call/" + type(exc).__name__})
    return {"status": "executed", "records": records}
