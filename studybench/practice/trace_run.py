"""Run a Python program as `python program.py` would, recording which repository lines it executes.

    python trace_run.py <out.json> <program.py> <root> [<root> ...]

Writes {path relative to its root: [line, ...]} for the function-body lines (not module or class bodies, which run on
import) under any root that executed. Mutation testing mutates only lines a program reaches. sys.monitoring (3.12+)
reports each line location once, so the overhead is small. Runs inside the sandbox (sandbox.run(..., trace=True)).
"""
import atexit
import inspect
import json
import os
import runpy
import sys

out, program = sys.argv[1], os.path.abspath(sys.argv[2])
roots = tuple(os.path.realpath(r) + os.sep for r in sys.argv[3:])
seen: dict[str, set[int]] = {}
mon = sys.monitoring


def on_line(code, line):
    if code.co_flags & inspect.CO_OPTIMIZED:  # a function body
        f = os.path.realpath(code.co_filename)
        root = next((r for r in roots if f.startswith(r)), None)
        if root:
            seen.setdefault(f[len(root):], set()).add(line)
    return mon.DISABLE


def dump():
    mon.set_events(mon.DEBUGGER_ID, 0)
    with open(out, "w") as fh:
        json.dump({k: sorted(v) for k, v in seen.items()}, fh)


mon.use_tool_id(mon.DEBUGGER_ID, "practice-trace")
mon.register_callback(mon.DEBUGGER_ID, mon.events.LINE, on_line)
mon.set_events(mon.DEBUGGER_ID, mon.events.LINE)
atexit.register(dump)
sys.argv = [program]
sys.path[0] = os.path.dirname(program)  # as `python program.py`: the program's directory first
runpy.run_path(program, run_name="__main__")
