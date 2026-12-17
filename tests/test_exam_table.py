"""exam_table.table on made-up cells: the expertise of two and of three points, the paired differences, the gains."""
from studybench.expertise import expertise
from studybench.experiments.staged import exam_table


def cell(scores: dict[str, float], cost: float) -> dict:
    return {q: [(s, cost), (s, cost)] for q, s in scores.items()}  # two rollouts a question


def test_three_budgets_give_e2_e3_and_gains():
    base = {"direct": cell({"a": 20, "b": 40}, 30_000), "k5": cell({"a": 40, "b": 60}, 20_000), "k20": cell({"a": 80, "b": 60}, 90_000)}
    studied = {"direct": cell({"a": 30, "b": 30}, 3_000), "k5": cell({"a": 50, "b": 70}, 30_000), "k20": cell({"a": 60, "b": 80}, 75_000)}
    data = {"no study": {"x": base}, "the recipe": {"x": studied}}
    out = exam_table.table(data, ("x",), ("direct", "k5", "k20"), ("the recipe",), ("no study",), boots=50)
    arm = out["codebases"]["x"]["arms"]["the recipe"]
    assert arm["direct"] == 30 and arm["k5"] == 60 and arm["k20"] == 70 and arm["cost"]["k20"] == 75_000
    assert abs(arm["E2"][0] - expertise([(3_000, 30), (30_000, 60)])) < 1e-9
    assert abs(arm["E3"][0] - expertise([(3_000, 30), (30_000, 60), (75_000, 70)])) < 1e-9
    assert arm["E2"][1] <= arm["E2"][0] <= arm["E2"][2]
    diff = out["codebases"]["x"]["differences"]["the recipe minus no study"]
    assert diff["k20"][0] == 70 - 70 and diff["direct"][0] == 30 - 30 and diff["k5"][0] == 60 - 50
    gains = out["codebases"]["x"]["gains"]
    assert gains["the recipe, k5 to k20"][0] == 10 and gains["no study, k5 to k20"][0] == 20
    assert gains["the recipe's gain less no study's, k5 to k20"][0] == -10
    assert out["all"]["arms"]["the recipe"]["E3"][0] == arm["E3"][0]  # one codebase: the mean is its own
    assert "k5 to k20" in exam_table.show(out)


def test_two_budgets_give_e2_only_and_leave_out_a_system_without_a_budget():
    full = {"direct": cell({"a": 10}, 3_000), "k5": cell({"a": 50}, 6_000)}
    data = {"no study": {"x": full}, "study-f2": {"x": {"direct": cell({"a": 10}, 3_000)}}, "the recipe": {"x": full}}
    out = exam_table.table(data, ("x",), ("direct", "k5"), ("the recipe",), ("no study", "study-f2"), boots=20)
    arms = out["codebases"]["x"]["arms"]
    assert set(arms) == {"no study", "the recipe"} and "E3" not in arms["the recipe"] and not out["codebases"]["x"]["gains"]
    assert list(out["codebases"]["x"]["differences"]) == ["the recipe minus no study"]
