"""Cross-check the numerical supplement and typeset retrospective comparisons."""
import ast
import hashlib
import json
import math
from tables import EXAMS, PAPER, SYSTEMS, SHORT_NAMES, BUDGETS, confirm, load, row, signed, write


def check(actual, expected, label):
    if isinstance(expected, list):
        for x, y in zip(actual, expected, strict=True):
            check(x, y, label)
    elif not math.isclose(actual, expected, rel_tol=1e-9, abs_tol=1e-8):
        raise ValueError(f"{label}: calculated {actual}, archived {expected}")


def check_instructions():
    """Compare the quoted interventions without importing the evaluation harness."""
    source = PAPER.parent / "studybench/experiments/confirm/evaluate.py"
    instructions = {node.targets[0].id: ast.literal_eval(node.value).strip()
                    for node in ast.parse(source.read_text()).body if isinstance(node, ast.Assign)
                    and isinstance(node.targets[0], ast.Name)
                    and node.targets[0].id in ("SHORT", "PREDICT")}
    appendix = " ".join((PAPER / "main.tex").read_text().split())
    if len(instructions) != 2 or any(v not in appendix for v in instructions.values()):
        raise ValueError("Quoted closed-book instructions do not match the evaluation harness")


def excerpt(label):
    """Find the single code excerpt within a named appendix subsection."""
    source = (PAPER / "main.tex").read_text()
    _, section = source.split(r"\label{" + label + "}")
    _, code = section.split(r"\subsection{", 1)[0].split(r"\begin{verbatim}")
    block, _ = code.split(r"\end{verbatim}")
    return block.strip().splitlines()


def check_setup():
    """The shorter OpenBot example inlines two observations from the archived setup."""
    kit = (PAPER.parent / "runs/practice/openbot/kit/kit.md").read_text()
    program, = [snippet for snippet in kit.split("```") if "import { emailDomainAllowed }" in snippet]
    imports = [line for line in program.splitlines() if line.startswith(("import ", "const domains ="))]
    expected = list(imports)
    for name, result in (("basic", "true"), ("lookalike", "false")):
        call, = [line.strip().removeprefix(name + ": ").removesuffix(",")
                 for line in program.splitlines() if line.strip().startswith(name + ": ")]
        if f"assert.strictEqual(observed.{name}, {result}," not in program:
            raise ValueError(f"Missing OpenBot assertion for {name}")
        expected.append(f"assert.equal({call}, {result});")
    if len(imports) != 3 or expected != excerpt("app:environment"):
        raise ValueError("OpenBot excerpt differs from its setup example")


def check_example():
    """Check the Commerce excerpt against the first-round program."""
    quoted = excerpt("app:example")
    folder = PAPER.parent / "runs/study/commerce"
    key = "examples/telecom/api/agent_config.py:1-89#1"
    with (folder / "questions.jsonl").open() as f:
        prompt, = [q for q in map(json.loads, f) if q["id"] == key]
    if prompt.get("round", 1) != 1:
        raise ValueError("Wrong practice round in the Commerce example")
    with (folder / "worked.jsonl").open() as f:
        program, = [p for p in map(json.loads, f) if p["id"] == key and p["sample"] == 0]
    if not program["runs"] or program["mutants"] != "caught":
        raise ValueError("Commerce example did not pass the program and mutation checks")
    lines = iter(program["program"].splitlines())
    if len(quoted) != 5 or not all(line in lines for line in quoted):
        raise ValueError("Commerce program excerpt differs from the practice record")


def check_cart():
    """Identify the three paraphrased replies and their claim scores in the worked example."""
    root = PAPER.parent
    tree = root / "codebases/commerce/shopping-agent/core/shopping_agent"
    executor = (tree / "executor.py").read_text().split("async def _update_cart_item(", 1)[1].split("async def ", 1)[0]
    gate = (tree / "gates.py").read_text().split("async def gated_update_cart_item(", 1)[1].split("async def ", 1)[0]
    if 'quantity=int(tool_input.get("quantity") or 1)' not in executor or "requested = max(1, quantity)" not in gate:
        raise ValueError("Recheck the updates in the Commerce example")
    for run, policy, credit, digest in (
        ("long", "direct", .5, "f0d4dcb98232f9d992044a9f6709a640a963744c5043a5dc414ec8d54ab9a6ed"),
        ("long-k20", "k20", .5, "47a894446f2fbffb17a1730d3c9de681a2e37aef83c31a6f9be3a88dee0fe4e7"),
        ("base-k20", "k20", 1., "1d40002b0135db47a74fef39f042747acaa026c8393aae619b52ff1833d8b9a6"),
    ):
        path = root / "runs" / f"test-{run}-e90"
        item = f"commerce/nostudy/{policy}/commerce_ho_24da53c45e9b__r0.json"
        answer = json.loads((path / "trials" / item).read_text())["answer"]
        grades = json.loads((path / "grades/codex_gpt-6.1-terra" / item).read_text())["claims"]
        if hashlib.sha256(answer.encode()).hexdigest() != digest:
            raise ValueError(f"Commerce reply changed for {run}")
        claim, = [c for c in grades if c["claim_id"] == "c8"]
        check(claim["score"], credit, f"{run}/cart/quantity")


def validate(data):
    check_cart()
    check_instructions()
    check_setup()
    check_example()
    for name, filename in (("four", "exam12"), ("released", "original-studybench")):
        original = load("2026-12-12-" + filename + ".json")
        d = data[name]
        for model, (key, _) in zip(SHORT_NAMES, SYSTEMS):
            record = original["all"]["arms"][key]
            check(d["menus"]["default"][model], record["E3"], name + "/" + model)
            check(d["menus"]["two"][model], record["E2"], name + "/" + model)
            for p in BUDGETS:
                cell = d["cells"][f"{model}/ordinary/{p}"]
                check(cell["score"], record[p], f"{model}/{p}/score")
                cost = sum(r["arms"][key]["cost"][p] * original["questions"][repo]
                           for repo, r in original["codebases"].items()) / sum(original["questions"].values())
                check(cell["cost"], cost, f"{model}/{p}/cost")
        for ref, field in (("no study", "gap"), ("cheatsheet", "vs_sheet")):
            dif = original["all"]["differences"]["recipe, long rows minus " + ref]
            check(d["menus"]["default"][field], dif["E3"], ref)
            if field == "gap":
                for p in BUDGETS:
                    check(d["effects"][f"adapter/ordinary/{p}/score"], dif[p], p)
    d = data["controls"]
    archived = confirm("results")
    for repo, comparison in d["expansion_by_repo"].items():
        check(comparison, archived["contrasts"]["book vs code/k5"][repo], repo+"/expansion")
    for order, file, title in (
        ("before", "codelong", "quoting + long + notebook"),
        ("after", "longcode", "rows then quoting, no search rows + notebook"),
    ):
        pilot = load(f"2026-12-11-dev-{file}-commerce.json")
        changes = pilot["all"]["differences"][title+" minus long + notebook"]
        for p in pilot["budgets"]:
            check(d["quotations"][p][order]["change"], changes[p], f"quotation {order}/{p}")
    for m, raw in (("adapter", "long"), ("base", "base"), ("sheet", "sheet")):
        for p in (*BUDGETS, "brief", "cap", "text", "predict"):
            v = archived["cells"][f"{raw}/{p}"]["both"]
            for f in ("score", "cost", "shown", "empty", "capped"):
                check(d["cells"][f"{m}/ordinary/{p}"][f], v[f], f"{m}/{p}/{f}")
    for s, ref in (("ordinary", "long vs base"), ("source", "code vs base-code"), ("expanded", "book vs base-book")):
        for p in BUDGETS[1:]:
            for f in ("score", "shown"):
                key = f"{ref}/{p}" + ("/shown" if f == "shown" else "")
                check(d["effects"][f"adapter/{s}/{p}/{f}"], archived["contrasts"][key]["questions"], key)
    for menu, orig in (("default", "direct"), ("visible", "all"), ("expanded", "extended")):
        check(d["menus"][menu]["gap"], archived["expertise"][orig]["long vs base"]["E3"], menu)
    for menu, record in confirm("decomposition")["questions"].items():
        if menu != "mean_budget":
            for field, src in (("cost_part", "cost_component"), ("score_part", "score_component")):
                check(d["menus"][menu][field], record["base"][src], field)
    # Reconcile the bootstrap against the separate archives for stages, ceilings and robustness.
    for run, records, arms in (
        ("2026-12-08-exam10.json", "four", (("early", "study-f2"), ("recitation", "recitation"))),
        ("2026-12-12-exam12.json", "four", (("distill5", "the recipe"),
                                            *((m, k) for m, (k, _) in zip(SHORT_NAMES, SYSTEMS)))),
        ("2026-12-12-original-studybench.json", "released", tuple(
            (m, k) for m, (k, _) in zip(SHORT_NAMES, SYSTEMS)))):
        previous, now = load(run), data[records]
        for model, ref in arms:
            target = previous["all"]["arms"][ref]
            for metric, estimate in now["stages"][model].items():
                check(estimate, target[metric], f"{records}/{model}/{metric}")
            for repo, by_repo in previous["codebases"].items():
                new = now["repositories"][repo]["models"][model]
                old = by_repo["arms"][ref]
                for p, cost in new["cost"].items():
                    if "cost" in old:
                        value = [old["cost"][p], old[p]]
                    else:
                        value = old[p]
                    check([cost, new[p][0]], value, f"{repo}/{model}/{p}")
                for metric in now["stages"][model]:
                    check(new[metric], old[metric], f"{repo}/{model}/{metric}")
                if "cost" in old and model != "adapter":
                    difference = by_repo["differences"]["recipe, long rows minus " + ref]
                    for k, v in now["repositories"][repo]["gaps"][model].items():
                        check(v, difference[k], f"{repo}/{model}/gap/{k}")
    for start, path in (("standard", "allowance"), ("visible", "allowance-visible")):
        saved = confirm(path)
        for search, a, b in [("ordinary", "long", "base"), ("source", "code", "base-code"),
                             ("expanded", "book", "base-book")]:
            prefix = f"{start}/{search}"
            rows = d["ceilings"]
            for m, reference in (("base", b), ("adapter", a)):
                for field in ("score", "cost", "empty", "capped"):
                    scale = 300 if field in {"empty", "capped"} else 1
                    check(rows[f"{prefix}/{m}"][field], scale * saved[reference][field], f"{prefix}/{m}/{field}")
            check(rows[prefix+"/gap"], saved["contrasts"][a+" vs "+b]["questions"], prefix+"/gap")
    for limit, row in confirm("decomposition")["questions"]["mean_budget"].items():
        for k, ref in (("adapter", "long"), ("base", "base"), ("sheet", "sheet"), ("gap", "long vs base")):
            check(d["mixtures"][limit][k], row[ref], f"mixture/{limit}/{k}")
    history = archived["historical"]["pooled"]
    for model, old in (("base", "base"), ("adapter", "long"), ("sheet", "sheet"),
                       ("base_source", "base_code"), ("adapter_source", "long_code"),
                       ("base_expanded", "base_book"), ("adapter_expanded", "long_book")):
        cell = d["development"][model]
        check(cell["development"], history["prior"][old], model + "/development")
        check(cell["change"], history["change"][old], model + "/development-change")
    check(d["development"]["adapter_gain"]["change"], history["change_in_gain"], "expansion change")
    sensitivity = archived["sensitivity"]
    for label, saved in (("blind", "stronger_blind_at_most_40"), ("overlap", "at_most_60pct_shared_lines")):
        now, past = d["robustness"][label], sensitivity[saved]
        check(now["questions"], past["n"], label)
        check(now["training"], past["training"]["k5"]["questions"], label+"/training")
        check(now["expansion"], past["paired"]["questions"], label+"/expansion")
    for k, v in (("training", "long vs base/k5"), ("expansion", "book vs code/k5")):
        check(d["robustness"]["topics"][k], archived["contrasts"][v]["topics"], k)
    judge = sensitivity["judge"]
    a, b = (d["cells"][f"adapter/{s}/k5"] for s in ("expanded", "source"))
    check((a["regrade_mae"]+b["regrade_mae"])/2, judge["mae"], "regrade/MAE")
    check(a["first"]-b["first"], judge["first_delta"][0], "regrade/original")
    check(a["regrade"]-b["regrade"], judge["repeat_delta"][0], "regrade/repeat")
    for short, full in (("adapter", "long"), ("base", "base"), ("sheet", "sheet")):
        for p in BUDGETS:
            saved = archived["cells"][full+"/"+p]["both"]
            current = d["cells"][short+"/ordinary/"+p]
            check(current["name_recall"], saved["name_recall"], short+"/name_recall")
            check(current["ran"]*100, saved["runs"], short+"/executed")
            check(current["passed_credit"], saved["execution_credit"], short+"/execution_credit")
            check(current["perfect"]*100, saved["perfect"], short+"/perfect")
    # These development pilots use a different panel and draw count from the main comparisons.
    for stem, model, label, parent, baseline in (
        ("2026-12-04-rl40", "checks", "recitation + RL 40", "recitation", "recitation"),
        ("2026-12-05-rl-expertise", "weighted", "recitation + RL on expertise", "recitation", "recitation"),
        ("2026-12-07-taught7-best", "ranked", "best", "distilled", "taught7"),
    ):
        previous = load(stem + ".json")
        for p, pilot in d["self_assessment"].items():
            check(pilot["effects"][model], previous["versus"][label][baseline][p+" all"], stem+"/"+p)
            for m, arm in ((model, label), (parent, baseline)):
                point = previous["arms"][arm]["points"]["all "+p]
                check(pilot["means"][m]["score"], point["accuracy"], stem+"/"+p+"/score")
                check(pilot["means"][m]["cost"], point["cost"], stem+"/"+p+"/cost")
    print("Verified score, cost, expertise, stages, pilot comparisons, matched budgets, execution and paired intervals.")



def sensitivity(data):
    def estimate(label, values):
        return row(label, *(f"{values[m][0]:.2f}" for m in SHORT_NAMES), signed(values["gap"]))

    table = []
    allocation = []
    for name, label in (("four", "Four repositories"), ("released", "StudyBench"), ("controls", "Controls")):
        d = data[name]
        for i, key in enumerate(("default", "tools")):
            v = d["menus"][key]
            allocation.append(row("" if i else label, ("All", "Tools")[i], signed(v["gap"]),
                                  signed(v["cost_part"]), signed(v["score_part"])))
        allocation.append(r"\addlinespace")
        if name == "controls":
            continue
        table.append(rf"\multicolumn{{5}}{{@{{}}l}}{{\itshape {label}}} \\")
        for x, text in ((0, "Output only"), (1/6, "Input weight $1/6$"), (.3, "Input weight $0.30$"),
                        (1, "Equal weights")):
            table.append(estimate(text, d["weights"][str(x)]))
        table.append(estimate("Cache discount", d["cache"]))
        table.append(r"\addlinespace")
        for a in (1000, 10000, 30000, 60000):
            table.append(estimate(f"Minimum {a:,}", d["anchors"][str(a)]))
        table.append(r"\addlinespace")
    anchors = []
    for name, subset in (("released", EXAMS[2:]), ("four", EXAMS), ("controls", EXAMS[:2])):
        for repo, title in subset:
            values = data[name]["repositories"][repo]["anchors"]
            title = {"four":"Project", "released":"StudyBench", "controls":"Controls"}[name] + ", " + title
            anchors.append(row(title, *(f"${values[str(a)][0]:+.1f}$" for a in (1000, 3000)),
                               *(signed(values[str(a)]) for a in (10000, 30000))))
        anchors.append(r"\addlinespace")
    write("anchors", anchors[:-1])
    write("weights", table[:-1])
    write("decomposition", allocation[:-1])
    write("tools", [row(title, *(f"{data[key]['menus']['tools'][m][0]:.2f}" for m in SHORT_NAMES),
                        f"{data[key]['menus']['default']['adapter'][0]-data[key]['menus']['tools']['adapter'][0]:.1f}",
                        signed(data[key]["menus"]["tools"]["gap"])) for key, title in
                    (("four", "Four repositories"), ("released", "StudyBench"), ("controls", "Controls"))])


if __name__ == "__main__":
    data = json.loads((PAPER / "analysis/results.json").read_text())
    validate(data)
    sensitivity(data)
