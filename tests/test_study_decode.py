from studybench.train.study_decode import choice, points


def rows(budget, temperature, scores, cost, cut=0):
    return [{"id": f"q{i}", "budget": budget, "temperature": temperature, "score": s, "cost": cost,
             "cut": i < cut, "empty": s is None and i < cut} for i, s in enumerate(scores)]


def test_the_pair_of_highest_expertise_is_chosen():
    data = (rows(0, 1.0, [0.3, 0.3], 2500) + rows(0, 0.3, [0.4, 0.4], 2500)      # closed book: the lower is better
            + rows(5, 1.0, [0.7, 0.7], 20000) + rows(5, 0.3, [0.3, 0.3], 40000))  # with tools: the lower one breaks
    picked, e = choice(data)
    assert picked == {0: 0.3, 5: 1.0}
    assert abs(e - (40 * (1 - 3000 / 20000) + 70 * 3000 / 20000)) < 1e-6


def test_equals_go_to_the_default_and_unwritten_answers_score_zero():
    data = rows(0, 1.0, [0.5, 0.5], 2500) + rows(0, 0.3, [0.5, 0.5], 2500)
    assert choice(data)[0] == {0: 1.0}
    cut = rows(0, 0.3, [0.9, None], 30000, cut=2)          # one answer ran to the window's end and was never written
    assert points(cut)[0, 0.3] == (30000, 45.0, 2, 2)
    unjudged = [{"id": "q", "budget": 0, "temperature": 1.0, "score": None, "cost": 2000, "cut": False, "empty": False}]
    assert points(unjudged) == {}                           # written but not scored by the judge: left out
