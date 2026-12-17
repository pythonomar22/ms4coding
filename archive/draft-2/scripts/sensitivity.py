"""Cross-check the numerical supplement and typeset retrospective comparisons."""
import ast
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
    appendix = " ".join((PAPER / "appendix.tex").read_text().split())
    if len(instructions) != 2 or any(v not in appendix for v in instructions.values()):
        raise ValueError("Quoted closed-book instructions do not match the evaluation harness")


def validate(data):
    check_instructions()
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
            table.append(estimate(f"Anchor {a:,}", d["anchors"][str(a)]))
        table.append(r"\addlinespace")
    anchors = []
    for name, subset in (("four", EXAMS), ("released", EXAMS[2:])):
        for repo, title in subset:
            values = data[name]["repositories"][repo]["anchors"]
            title = title if name == "four" else "Released " + title
            anchors.append(row(title, *(f"${values[str(a)][0]:+.1f}$" for a in (1000, 3000)),
                               *(signed(values[str(a)]) for a in (10000, 30000))))
        anchors.append(r"\addlinespace")
    write("anchors", anchors[:-1])
    write("weights", table[:-1])
    write("decomposition", allocation[:-1])
    write("tools", [row(title, *(f"{data[key]['menus']['tools'][m][0]:.2f}" for m in SHORT_NAMES),
                        signed(data[key]["menus"]["tools"]["gap"])) for key, title in
                    (("four", "Four repositories"), ("released", "StudyBench"), ("controls", "Controls"))])


if __name__ == "__main__":
    data = json.loads((PAPER / "analysis/results.json").read_text())
    validate(data)
    sensitivity(data)
