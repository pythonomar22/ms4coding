"""Source-executed retail and scheduling cases for the bounded workspace-memory pilot."""

import ast
import json
import subprocess

from ..config import CODEBASE_DIR

MATRIX = "examples/telecom/api/plan_matrix.py"
CART = "examples/telecom/storefront-web/lib/format.ts"
CRON = "server/src/routines/schedule.ts"
STATUS = "app/src/components/routines/routines-list.tsx"


def wire(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def ts(repo, body, arg):
    # Argument JSON is passed as data, separately from the pinned source.
    proc = subprocess.run(
        ["bun", "-e", body, wire(arg)],
        cwd=CODEBASE_DIR / repo,
        check=True,
        capture_output=True,
        text=True,
        timeout=15,
    )
    return json.loads(proc.stdout)


def commerce():
    tree = ast.parse((CODEBASE_DIR / "commerce" / MATRIX).read_text())
    nodes = [
        n
        for n in tree.body
        if (isinstance(n, ast.AnnAssign) and n.target.id in ("_UNITS", "_ALIASES"))
        or (
            isinstance(n, ast.FunctionDef)
            and n.name in ("_normalize_key", "_format_value")
        )
    ]
    scope = {}
    exec(compile(ast.Module(nodes, []), MATRIX, "exec"), scope)  # noqa: S102 - pinned source is the scoring oracle
    raw = (CODEBASE_DIR / "commerce" / CART).read_text()
    billing = raw[
        raw.index("export function priceUnitOf") : raw.index("/** Average monthly data")
    ]
    js = (
        billing
        + "\nconst [a,i,c]=JSON.parse(process.argv.at(-1));console.log(JSON.stringify(billAfterOrder(a,i,c)));"
    )

    def matrix(key, value):
        return scope["_format_value"](scope["_normalize_key"](key), value)

    def bill(code, before, old, line, catalog):
        pid = "TEL-" + code + "-27"
        products = (
            {}
            if catalog == "absent"
            else {
                pid: {
                    "attributes": {}
                    if catalog == "missing"
                    else {"price_unit": catalog}
                }
            }
        )
        account = {"monthly_bill_usd": before, "current_plan": {"price_per_month": old}}
        result = ts(
            "commerce",
            js,
            [account, [{"product_id": pid, "line_total": line}], products],
        )
        return result["after"] if result else None

    def cell(key, val):
        return (
            (
                f"Plan comparison: requested dimension {wire(key)}, attribute value {wire(val)}. "
                "What literal cell text does the backend produce before filtering empty rows?"
            ),
            matrix(key, val),
        )

    def charge(code, before, old, line, catalog):
        desc = {
            "absent": "catalog has not loaded",
            "missing": "catalog has this item but its price_unit is absent",
        }.get(catalog, f"catalog price_unit is {catalog}")
        return (
            (
                f"Order preview: bill now {before}, existing plan costs {old} per month. Stage just TEL-{code}-27 at line total {line}; {desc}. "
                "What is the projected monthly bill in dollars?"
            ),
            bill(code, before, old, line, catalog),
        )

    warm = [
        cell("tethering", "0"),
        cell("hotspot", None),
        cell("latency", "5"),
        cell("data", "0"),
        cell("download", "114"),
        cell("premium data", "9"),
        charge("PLAN", 78, 22, 37, "absent"),
        charge("NET", 60, 25, 14, "absent"),
        charge("PLAN", 79, 24, 17, "missing"),
        charge("BOX", 51, 17, 23, "per_month"),
        charge("BOX", 57, 12, 9, "absent"),
        charge("PLAN", 80, 14, 26, "per_month"),
    ]
    practice = [
        cell("tethering", "0.0"),
        cell("download", "27"),
        cell("data", "11"),
        cell("latency", None),
        charge("PLAN", 46, 21, 19, "missing"),
        charge("NET", 64, 18, 16, "absent"),
        charge("BOX", 63, 17, 26, "per_month"),
        charge("PLAN", 58, 13, 24, "absent"),
    ]
    # Independent product-language prompts. Each answer composes facts from both studied files.
    exam = []
    for key, val, code, b, o, l, cat in [
        ("hotspot data", "0", "PLAN", 98, 31, 46, "absent"),
        ("download", "87", "NET", 72, 21, 32, "missing"),
        ("premium data", "17", "BOX", 67, 12, 23, "per_month"),
        ("latency", "32", "PLAN", 91, 18, 27, "missing"),
        ("tethering", None, "NET", 88, 22, 12, "absent"),
        ("data allowance", "0.0", "BOX", 75, 20, 18, "absent"),
        ("hotspot", "unlimited", "PLAN", 89, 25, 16, "per_month"),
        ("high speed data", "32", "NET", 74, 15, 9, "per_month"),
    ]:
        catdesc = {
            "absent": "the catalog is still empty",
            "missing": "the catalog contains the item without a billing-unit attribute",
            "per_month": "the catalog marks the item per_month",
        }[cat]
        q = (
            f"A telecom shopper is comparing plans and previewing a checkout. On the comparison card they ask about {key}; "
            f"one plan supplies {wire(val)} for that field (another plan has a value, so the row stays). "
            f"Their bill is ${b} with a ${o} current plan. Their only cart line is TEL-{code}-27 for ${l}, and {catdesc}. "
            "Give the exact comparison cell text and the projected monthly bill number, in that order."
        )
        exam.append((q, [matrix(key, val), bill(code, b, o, l, cat)]))
    return warm, practice, exam


def openbot():
    raw = (CODEBASE_DIR / "openbot" / STATUS).read_text()
    body = raw[
        raw.index("function lastRunLabel") : raw.index(
            "/**\n * One fac", raw.index("function lastRunLabel")
        )
    ]
    js = (
        f'import {{describeCron}} from "./{CRON}";\n'
        + body
        + "\nconst [c,s]=JSON.parse(process.argv.at(-1));console.log(JSON.stringify([describeCron(c),lastRunLabel(s).text]));"
    )

    def result(cron, status):
        record = None if status == "absent" else {"at": None, "status": status}
        return ts("openbot", js, [cron, record])

    def schedule(c):
        return (
            f"For a saved routine with cron {c}, what exact schedule description does the routine list display?",
            result(c, "absent")[0],
        )

    def label(s):
        rec = None if s == "absent" else {"at": None, "status": s}
        return (
            f"In the routines list, what exact last-run label is shown for lastRun = {wire(rec)}?",
            result("0 9 * * *", s)[1],
        )

    warm = [
        schedule(c)
        for c in (
            "10 8 * * 6,7",
            "0 7 * * 0,7",
            "*/40 * * * *",
            "0,30 9 * * *",
            "5 10 12 * *",
            "0 7 * * 1-5",
        )
    ]
    warm += [
        label(s) for s in ("absent", None, "failed", "succeeded", "skipped", "unknown")
    ]
    practice = [
        schedule(c)
        for c in ("9 6 * * 0,7", "*/35 * * * *", "25,5 9 * * *", "5 7 13 * *")
    ]
    practice += [label(s) for s in ("absent", None, "succeeded", "failed")]
    exam = []
    for c, s in [
        ("11 14 * * 2,5", "skipped"),
        ("*/25 * * * *", None),
        ("30,5 11 * * *", "failed"),
        ("6 8 23 * *", "absent"),
        ("18 16 * * 0,7", "succeeded"),
        ("4 13 * * 1-5", "unknown"),
        ("0 8,19 * * *", "skipped"),
        ("9 6 * * 6,7", None),
    ]:
        state = (
            "there is no last-run record"
            if s == "absent"
            else "there is a last-run record whose outcome is still null"
            if s is None
            else f"there is a last-run record carrying the outcome {wire(s)}"
        )
        exam.append(
            (
                (
                    f"A teammate opens the routines page for an entry stored with schedule {wire(c)}. "
                    f"In the response {state}. There is no timestamp on any last-run record. "
                    "What two exact strings appear for the schedule and the last run, respectively?"
                ),
                result(c, s),
            )
        )
    return warm, practice, exam


def dataset(name):
    warm, practice, exam = {"openbot": openbot, "commerce": commerce}[name]()
    return {"warm": warm, "practice": practice, "exam": exam}
